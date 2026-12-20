"""Single- or multi-node LoRA training on harvested clean/attacked chat pairs."""

from __future__ import annotations

import json
import math
import os
import random
import re
import sys
import time
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor

from penance.config import ModelSpec, PenanceRecipeConfig, TrainConfig, load_config
from penance.models import detect_model_adapter, get_model_adapter
from penance.train.dataset import Tokenized, build_training_examples
from penance.train.losses import (
    chunked_kl_divergence, completion_token_logprobs, compute_reference_logprobs, dpo_nll_loss,
)

DistributedMode = Literal["none", "ddp", "fsdp2"]


@dataclass(frozen=True)
class _DistributedContext:
    rank: int = 0
    world_size: int = 1
    local_rank: int = 0
    local_world_size: int = 1
    mode: DistributedMode = "none"
    owns_pg: bool = False

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def _xpu_available() -> bool:
    xpu = getattr(torch, "xpu", None)
    return bool(xpu is not None and xpu.is_available())


def _xccl_available() -> bool:
    fn = getattr(dist, "is_xccl_available", None)
    return bool(callable(fn) and fn())


def _mps_available() -> bool:
    mps = getattr(torch.backends, "mps", None)
    return bool(mps is not None and mps.is_available())


def _resolve_device_type(device: str) -> str:
    if device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if _xpu_available():
            return "xpu"
        if _mps_available():
            return "mps"
        return "cpu"
    if device not in ("cpu", "cuda", "mps", "xpu"):
        raise ValueError("device must be 'auto', 'cuda', 'mps', 'xpu' or 'cpu'")
    return device


def _setup_distributed(distributed: str, device: str) -> tuple[_DistributedContext, torch.device]:
    if distributed not in ("auto", "none", "ddp", "fsdp2"):
        raise ValueError(f"Unknown distributed mode {distributed!r}; expected auto, none, ddp, or fsdp2")
    device = _resolve_device_type(device)

    if dist.is_available() and dist.is_initialized():
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
        local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
        owns_pg = False
    else:
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        rank = int(os.environ.get("RANK", "0"))
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
        owns_pg = False

    if world_size <= 1:
        if distributed in ("ddp", "fsdp2") and not (dist.is_available() and dist.is_initialized()):
            raise ValueError(
                f"distributed={distributed!r} requires WORLD_SIZE > 1 (launch via torchrun)"
            )
        mode: DistributedMode = distributed if distributed in ("ddp", "fsdp2") else "none"
        if device == "cuda":
            target = torch.device("cuda", local_rank)
            torch.cuda.set_device(target)
        elif device == "xpu":
            if not _xpu_available():
                raise ValueError("XPU device requested but torch.xpu is not available")
            target = torch.device("xpu", local_rank)
            torch.xpu.set_device(target)
        elif device == "mps":
            if not _mps_available():
                raise ValueError("MPS device requested but torch.backends.mps is not available")
            target = torch.device("mps")
        else:
            target = torch.device("cpu")
        return _DistributedContext(
            rank=rank, world_size=1, local_rank=local_rank, local_world_size=1, mode=mode, owns_pg=False,
        ), target

    if distributed == "none":
        raise ValueError("distributed='none' cannot be used when WORLD_SIZE > 1")
    if device == "mps":
        raise ValueError(
            "Multi-rank distributed training is not supported on 'mps'; "
            "run single-process or use 'cuda', 'xpu', or 'cpu'"
        )
    mode = "ddp" if distributed == "auto" else distributed  # type: ignore[assignment]
    if device == "cuda":
        torch.cuda.set_device(local_rank)
        target = torch.device("cuda", local_rank)
        backend = "nccl"
    elif device == "xpu":
        if not _xpu_available():
            raise ValueError("XPU device requested but torch.xpu is not available")
        if not dist.is_initialized() and not _xccl_available():
            raise ValueError(
                "Multi-rank distributed training on 'xpu' requires an XCCL-enabled PyTorch build "
                "(typically PyTorch 2.8+ with torch.distributed.is_xccl_available() == True); "
                "run single-process or upgrade PyTorch"
            )
        torch.xpu.set_device(local_rank)
        target = torch.device("xpu", local_rank)
        backend = "xccl"
    else:
        target = torch.device("cpu")
        backend = "gloo"

    if not dist.is_initialized():
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
        owns_pg = True
    return _DistributedContext(
        rank=rank, world_size=world_size, local_rank=local_rank,
        local_world_size=max(1, min(local_world_size, world_size)), mode=mode, owns_pg=owns_pg,
    ), target


def _find_decoder_layers(model) -> torch.nn.ModuleList | None:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    candidates = [
        ("model", "language_model", "layers"),
        ("model", "layers"),
        ("language_model", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
        ("layers",),
    ]
    for path in candidates:
        obj = base
        for attr in path:
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if isinstance(obj, torch.nn.ModuleList) and len(obj) > 0:
            return obj
    return None


# Frozen nn.Embedding tables at or above this element count (e.g. Qwen4's 20B PLE n-gram table)
# are row-sharded across FSDP2 ranks using sparse all_to_all lookups instead of all-gathering
# the full multi-GB table every pass.
_LARGE_FROZEN_EMBED_MIN_NUMEL = 1_000_000_000


class _RowShardedFrozenEmbedding(torch.nn.Module):
    """Row-sharded frozen embedding using sparse all-to-all lookups across FSDP2 ranks."""

    def __init__(
        self,
        weight_shard: Tensor,
        *,
        start: int,
        chunk: int,
        world_size: int,
        padding_idx: int | None = None,
        weight_scale: Tensor | None = None,
    ) -> None:
        super().__init__()
        self.start = start
        self.chunk = chunk
        self.world_size = world_size
        self.embedding_dim = int(weight_shard.shape[1])
        local_end = start + int(weight_shard.shape[0])
        self.local_padding_idx = (
            padding_idx - start if padding_idx is not None and start <= padding_idx < local_end else None
        )
        self.weight = torch.nn.Parameter(weight_shard, requires_grad=False)
        if weight_scale is not None:
            self.weight_scale: torch.nn.Parameter | None = torch.nn.Parameter(weight_scale, requires_grad=False)
        else:
            self.weight_scale = None

    @torch.no_grad()
    def forward(self, input_ids: Tensor) -> Tensor:
        orig_shape = input_ids.shape
        device = self.weight.device
        flat = input_ids.reshape(-1).to(device=device, dtype=torch.long)
        unique_ids, inv = torch.unique(flat, sorted=True, return_inverse=True)
        owners = torch.div(unique_ids, self.chunk, rounding_mode="floor")
        send_counts = torch.bincount(owners, minlength=self.world_size)
        recv_counts = torch.empty_like(send_counts)
        dist.all_to_all_single(recv_counts, send_counts)
        send_splits = send_counts.tolist()
        recv_splits = recv_counts.tolist()

        total_recv = sum(recv_splits)
        recv_ids = torch.empty(total_recv, dtype=torch.long, device=device)
        dist.all_to_all_single(recv_ids, unique_ids, output_split_sizes=recv_splits, input_split_sizes=send_splits)

        out_dtype = self.weight_scale.dtype if self.weight_scale is not None else self.weight.dtype
        if total_recv > 0:
            local_rows = F.embedding(recv_ids - self.start, self.weight, padding_idx=self.local_padding_idx)
            if self.weight_scale is not None:
                local_rows = local_rows.to(out_dtype) * self.weight_scale
        else:
            local_rows = torch.empty((0, self.embedding_dim), dtype=out_dtype, device=device)

        gathered_rows = torch.empty((unique_ids.numel(), self.embedding_dim), dtype=out_dtype, device=device)
        dist.all_to_all_single(
            gathered_rows, local_rows, output_split_sizes=send_splits, input_split_sizes=recv_splits,
        )
        return gathered_rows[inv].reshape(*orig_shape, self.embedding_dim)


def _shard_large_frozen_embeddings(
    model: torch.nn.Module,
    dist_ctx: _DistributedContext,
    target: torch.device,
    *,
    min_numel: int | None = None,
) -> set[torch.nn.Parameter]:
    """Row-shard huge frozen lookup embeddings (e.g. PLE n-gram tables) and return ignored FSDP params."""
    threshold = _LARGE_FROZEN_EMBED_MIN_NUMEL if min_numel is None else min_numel
    if dist_ctx.world_size <= 1 or threshold <= 0:
        return set()

    param_refs: Counter[int] = Counter()
    for mod in model.modules():
        for p in mod.parameters(recurse=False):
            param_refs[id(p)] += 1

    replacements: list[tuple[torch.nn.Module, str, torch.nn.Embedding]] = []
    for parent_name, parent in model.named_modules():
        for child_name, child in list(parent.named_children()):
            if not isinstance(child, torch.nn.Embedding) or isinstance(child, _RowShardedFrozenEmbedding):
                continue
            weight = child.weight
            if weight.requires_grad or weight.numel() < threshold:
                continue
            if param_refs[id(weight)] > 1:
                continue
            if any(p.requires_grad for p in child.parameters()):
                continue
            replacements.append((parent, child_name, child))

    ignored: set[torch.nn.Parameter] = set()
    for parent, child_name, child in replacements:
        num_embeddings = int(child.weight.shape[0])
        chunk = (num_embeddings + dist_ctx.world_size - 1) // dist_ctx.world_size
        start = min(dist_ctx.rank * chunk, num_embeddings)
        end = min((dist_ctx.rank + 1) * chunk, num_embeddings)
        weight_shard = child.weight.detach()[start:end].contiguous().to(target)
        raw_scale = getattr(child, "weight_scale", None)
        scale_param = raw_scale.detach().clone().to(target) if isinstance(raw_scale, Tensor) else None
        sharded = _RowShardedFrozenEmbedding(
            weight_shard,
            start=start,
            chunk=chunk,
            world_size=dist_ctx.world_size,
            padding_idx=child.padding_idx,
            weight_scale=scale_param,
        )
        setattr(parent, child_name, sharded)
        ignored.add(sharded.weight)
        if sharded.weight_scale is not None:
            ignored.add(sharded.weight_scale)
    return ignored


def _apply_fsdp2_wrapping(
    model: torch.nn.Module,
    *,
    mesh,
    ignored: set[torch.nn.Parameter],
) -> torch.nn.Module:
    from torch.distributed.fsdp import fully_shard

    layers = _find_decoder_layers(model)
    if layers is not None:
        for layer in layers:
            layer_ignored = (ignored & set(layer.parameters())) if ignored else set()
            fully_shard(layer, mesh=mesh, ignored_params=layer_ignored or None)
    fully_shard(model, mesh=mesh, ignored_params=ignored or None)
    if layers is not None and len(layers) > 1:
        for i in range(len(layers) - 1):
            if hasattr(layers[i], "set_modules_to_forward_prefetch"):
                layers[i].set_modules_to_forward_prefetch([layers[i + 1]])
        for i in range(1, len(layers)):
            if hasattr(layers[i], "set_modules_to_backward_prefetch"):
                layers[i].set_modules_to_backward_prefetch([layers[i - 1]])
    return model


def _wrap_distributed(model, dist_ctx: _DistributedContext, target: torch.device, *, mesh=None):
    if dist_ctx.mode == "none" or dist_ctx.world_size <= 1:
        return model
    if dist_ctx.mode == "ddp":
        with torch.no_grad():
            for param in model.parameters():
                if param.requires_grad:
                    dist.broadcast(param.data, src=0)
        return model
    if dist_ctx.mode == "fsdp2":
        from torch.distributed.device_mesh import init_device_mesh

        if mesh is None:
            mesh = init_device_mesh(target.type, (dist_ctx.world_size,))
        ignored = _shard_large_frozen_embeddings(model, dist_ctx, target)
        return _apply_fsdp2_wrapping(model, mesh=mesh, ignored=ignored)
    raise ValueError(f"Unsupported distributed mode {dist_ctx.mode!r}")


def _sync_ddp_gradients(parameters: list[torch.nn.Parameter], dist_ctx: _DistributedContext) -> None:
    if dist_ctx.mode != "ddp" or dist_ctx.world_size <= 1:
        return
    for param in parameters:
        if param.grad is None:
            param.grad = torch.zeros_like(param)
        dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)


def _gather_metrics(sums: Counter, observations: Counter, dist_ctx: _DistributedContext) -> dict[str, float]:
    if dist_ctx.world_size <= 1:
        return {k: sums[k] / observations[k] for k in sums}
    gathered: list[tuple[dict[str, float], dict[str, int]]] = [({}, {}) for _ in range(dist_ctx.world_size)]
    dist.all_gather_object(gathered, (dict(sums), dict(observations)))
    total_sums: Counter[str] = Counter()
    total_obs: Counter[str] = Counter()
    for rank_sums, rank_obs in gathered:
        total_sums.update(rank_sums)
        total_obs.update(rank_obs)
    return {k: total_sums[k] / total_obs[k] for k in sorted(total_sums)}


def _save_lora_checkpoint(model, dest: Path, dist_ctx: _DistributedContext) -> None:
    if dist_ctx.mode == "fsdp2":
        lora_state = {
            name: (param.detach().full_tensor().cpu() if hasattr(param.detach(), "full_tensor") else param.detach().cpu())
            for name, param in model.named_parameters()
            if param.requires_grad
        }
        if dist_ctx.is_main:
            model.save_pretrained(dest, state_dict=lora_state, save_embedding_layers=False)
    elif dist_ctx.is_main:
        model.save_pretrained(dest, save_embedding_layers=False)
    if dist_ctx.is_main and dest.is_dir():
        for artifact in dest.iterdir():
            if artifact.is_file():
                try:
                    artifact.chmod(0o644)
                except OSError:
                    pass
    if dist_ctx.world_size > 1:
        dist.barrier()


def _load_scalar_from_checkpoint(model_path: str | Path, key: str) -> Tensor:
    from safetensors import safe_open

    root = Path(model_path)
    index_path = root / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map") or {}
        if key not in weight_map:
            raise KeyError(f"Scalar weight {key!r} not found in {index_path}")
        shard_path = root / weight_map[key]
    else:
        shard_path = root / "model.safetensors"
    with safe_open(shard_path, framework="pt", device="cpu") as handle:
        return handle.get_tensor(key)


def _restore_scalar_mismatches(model, model_path: str | Path, mismatched_keys: Sequence[tuple]) -> None:
    if not mismatched_keys:
        return
    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    unhandled = []
    for entry in mismatched_keys:
        key, ckpt_shape, model_shape = entry[0], tuple(entry[1]), tuple(entry[2])
        if math.prod(ckpt_shape) == 1 and math.prod(model_shape) == 1 and Path(model_path).is_dir():
            target = params.get(key) if key in params else buffers.get(key)
            if target is not None:
                value = _load_scalar_from_checkpoint(model_path, key)
                with torch.no_grad():
                    target.data.copy_(value.reshape(target.shape).to(device=target.device, dtype=target.dtype))
                continue
        unhandled.append(entry)
    if unhandled:
        raise RuntimeError(f"Unexpected mismatched checkpoint tensor sizes: {unhandled}")


def _resolve_adapter_and_loader(spec: ModelSpec):
    import transformers

    path = spec.base_model_path
    hf_config = transformers.AutoConfig.from_pretrained(path)
    if spec.adapter_type != "auto":
        adapter = get_model_adapter(spec.adapter_type)
    elif Path(path).is_dir():
        adapter = detect_model_adapter(path)
    else:
        adapter = get_model_adapter(hf_config.model_type)

    has_vision = getattr(hf_config, "vision_config", None) is not None
    if hf_config.model_type in ("inkling2_loop", "inkling2") or has_vision:
        if hasattr(transformers, "AutoModelForMultimodalLM"):
            loader = transformers.AutoModelForMultimodalLM
        else:  # Transformers v4 name
            loader = transformers.AutoModelForImageTextToText
    else:
        loader = transformers.AutoModelForCausalLM
    hf_config.get_text_config(decoder=True).use_cache = False
    return hf_config, adapter, loader


def _install_frozen_trunk(model: torch.nn.Module, tail_start_layer: int) -> None:
    layers = _find_decoder_layers(model)
    if layers is None:
        raise RuntimeError("Could not locate decoder layers ModuleList for tail_start_layer")
    if tail_start_layer <= 0 or tail_start_layer >= len(layers):
        raise ValueError(
            f"tail_start_layer={tail_start_layer} must be in 1..{len(layers) - 1}"
        )
    for idx in range(tail_start_layer):
        layer = layers[idx]
        if hasattr(layer, "gradient_checkpointing"):
            layer.gradient_checkpointing = False
        orig_forward = layer.forward

        def _make_no_grad_forward(fn):
            def _wrapped(*args, **kwargs):
                with torch.no_grad():
                    return fn(*args, **kwargs)
            return _wrapped

        layer.forward = _make_no_grad_forward(orig_forward)

    def _enable_tail_grad(_module, args, kwargs):
        if not torch.is_grad_enabled():
            return args, kwargs
        if args and torch.is_tensor(args[0]):
            new_args = (args[0].detach().requires_grad_(True), *args[1:])
            return new_args, kwargs
        if "hidden_states" in kwargs and torch.is_tensor(kwargs["hidden_states"]):
            new_kwargs = dict(kwargs)
            new_kwargs["hidden_states"] = kwargs["hidden_states"].detach().requires_grad_(True)
            return args, new_kwargs
        return args, kwargs

    layers[tail_start_layer].register_forward_pre_hook(_enable_tail_grad, with_kwargs=True)


def _configure_base_model(
    model: torch.nn.Module, hf_config: Any, config: TrainConfig, effective_target: torch.device,
) -> None:
    if effective_target.type == "cuda" and hasattr(model, "set_experts_implementation"):
        text_cfg = hf_config.get_text_config(decoder=True)
        if getattr(text_cfg, "num_experts", 0) or getattr(text_cfg, "num_local_experts", 0):
            try:
                model.set_experts_implementation("grouped_mm")
            except (ValueError, KeyError, NotImplementedError):
                pass
    model.requires_grad_(False)
    if config.grad_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if config.tail_start_layer is None and hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    if config.tail_start_layer is not None:
        _install_frozen_trunk(model, config.tail_start_layer)


def _load_model(
    spec: ModelSpec, config: TrainConfig, device: torch.device, *, target_device: torch.device | None = None,
):
    from peft import LoraConfig, TaskType, get_peft_model

    path = spec.base_model_path
    hf_config, adapter, loader = _resolve_adapter_and_loader(spec)
    model, loading_info = loader.from_pretrained(
        path, config=hf_config, dtype=torch.bfloat16 if config.bf16 else torch.float32,
        device_map={"": str(device)}, ignore_mismatched_sizes=True, output_loading_info=True,
    )
    _restore_scalar_mismatches(model, path, loading_info.get("mismatched_keys", ()))
    _configure_base_model(model, hf_config, config, target_device or device)
    lora = LoraConfig(
        r=spec.lora_r, lora_alpha=spec.lora_alpha, lora_dropout=spec.lora_dropout,
        target_modules=adapter.resolve_target_modules(model, spec), bias="none", task_type=TaskType.CAUSAL_LM,
    )
    return get_peft_model(model, lora)


def _resolve_safetensors_weight_map(model_dir: Path) -> dict[str, str] | None:
    from safetensors import safe_open

    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = data.get("weight_map")
        return dict(weight_map) if isinstance(weight_map, dict) and weight_map else None
    single_path = model_dir / "model.safetensors"
    if single_path.is_file():
        with safe_open(single_path, framework="pt", device="cpu") as handle:
            return {k: "model.safetensors" for k in handle.keys()}
    return None


def _resolve_checkpoint_sources(key: str, weight_map: dict[str, str]) -> list[tuple[str, str]] | None:
    if key in weight_map:
        return [(key, weight_map[key])]
    if key.endswith(".weight"):
        stem = key[: -len(".weight")]
        pat = re.compile(rf"^{re.escape(stem)}\.shard_(\d+)\.weight$")
        matches: list[tuple[int, str, str]] = []
        for ckpt_key, filename in weight_map.items():
            m = pat.match(ckpt_key)
            if m:
                matches.append((int(m.group(1)), ckpt_key, filename))
        if matches:
            matches.sort(key=lambda item: item[0])
            if [idx for idx, _, _ in matches] != list(range(len(matches))):
                raise RuntimeError(f"Non-contiguous shard indices for {key!r}: {[idx for idx, _, _ in matches]}")
            return [(ckpt_key, filename) for _, ckpt_key, filename in matches]
    return None


def _get_safetensors_handle(root: Path, filename: str, handles: dict[str, Any], stack: Any):
    from safetensors import safe_open

    handle = handles.get(filename)
    if handle is None:
        handle = stack.enter_context(safe_open(root / filename, framework="pt", device="cpu"))
        handles[filename] = handle
    return handle


def _stream_dim0_slice(
    root: Path,
    sources: list[tuple[str, str]],
    start: int,
    end: int,
    *,
    expected_full_rows: int | None,
    dtype: torch.dtype,
    device: torch.device,
    handles: dict[str, Any],
    stack: Any,
    out: Tensor | None = None,
) -> Tensor:
    if len(sources) == 1:
        ckpt_key, filename = sources[0]
        handle = _get_safetensors_handle(root, filename, handles, stack)
        sl = handle.get_slice(ckpt_key)
        shape = tuple(sl.get_shape())
        if len(shape) == 0:
            loaded = handle.get_tensor(ckpt_key)
            if out is not None:
                if loaded.numel() == 1 and out.numel() == 1:
                    out.copy_(loaded.reshape(out.shape).to(device=out.device, dtype=out.dtype))
                    return out
                raise RuntimeError(f"Scalar tensor {ckpt_key!r} cannot populate shape {tuple(out.shape)}")
            return loaded.to(device=device, dtype=dtype)
        if expected_full_rows is not None and shape[0] != expected_full_rows:
            if math.prod(shape) == 1 and out is not None and out.numel() == 1:
                loaded = handle.get_tensor(ckpt_key)
                out.copy_(loaded.reshape(out.shape).to(device=out.device, dtype=out.dtype))
                return out
            raise RuntimeError(
                f"Shape mismatch for {ckpt_key!r}: checkpoint dim0={shape[0]} != expected {expected_full_rows}"
            )
        chunk = sl[start:end]
        if out is not None:
            if tuple(chunk.shape) != tuple(out.shape):
                if chunk.numel() == 1 and out.numel() == 1:
                    chunk = chunk.reshape(out.shape)
                else:
                    raise RuntimeError(
                        f"Slice shape mismatch for {ckpt_key!r}: {tuple(chunk.shape)} != {tuple(out.shape)}"
                    )
            out.copy_(chunk.to(dtype=out.dtype), non_blocking=False)
            return out
        return chunk.to(device=device, dtype=dtype, copy=True)

    # Multi-shard row-concatenated tensor (e.g. Qwen4 ngram_embedding.shard_0..127.weight)
    shard_shapes: list[tuple[str, str, int, tuple[int, ...]]] = []
    total_rows = 0
    tail_shape: tuple[int, ...] | None = None
    for ckpt_key, filename in sources:
        handle = _get_safetensors_handle(root, filename, handles, stack)
        shape = tuple(handle.get_slice(ckpt_key).get_shape())
        if len(shape) < 1:
            raise RuntimeError(f"Expected >=1D sharded tensor for {ckpt_key!r}, got {shape}")
        if tail_shape is None:
            tail_shape = shape[1:]
        elif shape[1:] != tail_shape:
            raise RuntimeError(f"Inconsistent shard tail shapes for {ckpt_key!r}: {shape[1:]} vs {tail_shape}")
        shard_shapes.append((ckpt_key, filename, total_rows, shape))
        total_rows += shape[0]
    if expected_full_rows is not None and total_rows != expected_full_rows:
        raise RuntimeError(
            f"Sharded tensor total rows {total_rows} != expected {expected_full_rows} ({sources[0][0]})"
        )
    assert tail_shape is not None
    dest = out if out is not None else torch.empty((end - start, *tail_shape), dtype=dtype, device=device)
    if tuple(dest.shape) != (end - start, *tail_shape):
        raise RuntimeError(
            f"Sharded destination shape {tuple(dest.shape)} != expected {(end - start, *tail_shape)}"
        )
    for ckpt_key, filename, shard_start, shape in shard_shapes:
        shard_end = shard_start + shape[0]
        ov_s = max(start, shard_start)
        ov_e = min(end, shard_end)
        if ov_s >= ov_e:
            continue
        handle = _get_safetensors_handle(root, filename, handles, stack)
        chunk = handle.get_slice(ckpt_key)[ov_s - shard_start : ov_e - shard_start]
        dest[ov_s - start : ov_e - start].copy_(chunk.to(dtype=dest.dtype), non_blocking=False)
        del chunk
    return dest


def _load_tensor_into_target(
    root: Path,
    sources: list[tuple[str, str]],
    target_tensor: Tensor,
    dist_ctx: _DistributedContext,
    handles: dict[str, Any],
    stack: Any,
) -> None:
    from torch.distributed.tensor import DTensor, Shard

    with torch.no_grad():
        raw = target_tensor.data
        if isinstance(raw, DTensor):
            local = raw.to_local()
            full_shape = tuple(raw.shape)
            placements = raw.placements
            if len(placements) != 1:
                raise RuntimeError(f"Expected 1-D DTensor placement, got {placements}")
            placement = placements[0]
            if isinstance(placement, Shard):
                dim = placement.dim
                local_size, offset = placement.local_shard_size_and_offset(
                    full_shape[dim], dist_ctx.world_size, dist_ctx.rank,
                )
                if local_size == 0:
                    return
                if dim == 0:
                    _stream_dim0_slice(
                        root, sources, offset, offset + local_size,
                        expected_full_rows=full_shape[0], dtype=local.dtype, device=local.device,
                        handles=handles, stack=stack, out=local,
                    )
                else:
                    full = _stream_dim0_slice(
                        root, sources, 0, full_shape[0],
                        expected_full_rows=full_shape[0], dtype=local.dtype, device=torch.device("cpu"),
                        handles=handles, stack=stack,
                    )
                    local.copy_(full.narrow(dim, offset, local_size).to(device=local.device, dtype=local.dtype))
                return
            # Replicate placement
            rows = full_shape[0] if full_shape else 0
            _stream_dim0_slice(
                root, sources, 0, rows,
                expected_full_rows=rows if full_shape else None, dtype=local.dtype, device=local.device,
                handles=handles, stack=stack, out=local,
            )
            return

        full_shape = tuple(raw.shape)
        rows = full_shape[0] if full_shape else 0
        _stream_dim0_slice(
            root, sources, 0, rows,
            expected_full_rows=rows if full_shape else None, dtype=raw.dtype, device=raw.device,
            handles=handles, stack=stack, out=raw,
        )


def _copy_full_tensor_into_dtensor(full: Tensor, param: torch.nn.Parameter, dist_ctx: _DistributedContext) -> None:
    from torch.distributed.tensor import DTensor, Shard

    with torch.no_grad():
        raw = param.data
        if isinstance(raw, DTensor):
            local = raw.to_local()
            placement = raw.placements[0]
            if isinstance(placement, Shard):
                dim = placement.dim
                local_size, offset = placement.local_shard_size_and_offset(
                    raw.shape[dim], dist_ctx.world_size, dist_ctx.rank,
                )
                if local_size == 0:
                    return
                local.copy_(full.narrow(dim, offset, local_size).to(device=local.device, dtype=local.dtype))
            else:
                local.copy_(full.to(device=local.device, dtype=local.dtype))
        else:
            raw.copy_(full.to(device=raw.device, dtype=raw.dtype))


def _reinit_non_persistent_buffers(model: torch.nn.Module, target: torch.device) -> set[tuple[int, str]]:
    populated: set[tuple[int, str]] = set()
    with torch.no_grad():
        for mod_name, mod in model.named_modules():
            non_pers = getattr(mod, "_non_persistent_buffers_set", None)
            if not non_pers:
                continue
            active = {b: mod._buffers[b] for b in non_pers if mod._buffers.get(b) is not None}
            if not active:
                continue
            if not hasattr(mod, "config"):
                raise RuntimeError(
                    f"Cannot re-initialize non-persistent buffers {sorted(active)} on {mod_name} ({type(mod).__name__})"
                )
            fresh = type(mod)(mod.config)
            for bname, buf in active.items():
                src = fresh._buffers.get(bname)
                if src is None or tuple(src.shape) != tuple(buf.shape):
                    raise RuntimeError(
                        f"Re-initialized buffer {mod_name}.{bname} shape mismatch: "
                        f"{None if src is None else tuple(src.shape)} vs {tuple(buf.shape)}"
                    )
                buf.copy_(src.to(device=target, dtype=buf.dtype))
                populated.add((id(mod), bname))
    return populated


def _init_lora_parameters_fsdp2(
    model: torch.nn.Module, dist_ctx: _DistributedContext, *, rng_state: Tensor,
) -> set[tuple[int, str]]:
    from peft.tuners.lora.layer import LoraLayer

    populated: set[tuple[int, str]] = set()
    torch.set_rng_state(rng_state)
    with torch.no_grad():
        for mod in model.modules():
            if not isinstance(mod, LoraLayer):
                continue
            for adapter_name in mod.lora_A:
                a_layer = mod.lora_A[adapter_name]
                b_layer = mod.lora_B[adapter_name]
                a_param = a_layer.weight
                b_param = b_layer.weight
                # Mirror PEFT's Linear(in, r), Linear(r, out), and reset_lora_parameters RNG sequence exactly
                # so streaming FSDP2 matches single-rank get_peft_model bit-for-bit.
                a_full = torch.nn.Linear(a_param.shape[1], a_param.shape[0], bias=False, dtype=a_param.dtype).weight
                _ = torch.nn.Linear(b_param.shape[1], b_param.shape[0], bias=False, dtype=b_param.dtype)
                torch.nn.init.kaiming_uniform_(a_full, a=math.sqrt(5))
                _copy_full_tensor_into_dtensor(a_full, a_param, dist_ctx)
                del a_full
                if hasattr(b_param.data, "to_local"):
                    b_param.data.to_local().zero_()
                else:
                    b_param.data.zero_()
                populated.add((id(a_layer), "weight"))
                populated.add((id(b_layer), "weight"))
                for sub in (a_layer, b_layer):
                    if sub.bias is not None:
                        if hasattr(sub.bias.data, "to_local"):
                            sub.bias.data.to_local().zero_()
                        else:
                            sub.bias.data.zero_()
                        populated.add((id(sub), "bias"))
    return populated


def _try_load_model_fsdp2_streaming(
    spec: ModelSpec,
    config: TrainConfig,
    dist_ctx: _DistributedContext,
    target: torch.device,
    *,
    mesh,
    min_embed_numel: int | None = None,
) -> torch.nn.Module | None:
    """Meta-device shard-streaming FSDP2 loader: materializes only 1/world_size of weights per rank."""
    import contextlib

    from peft import LoraConfig, TaskType, get_peft_model

    model_dir = Path(spec.base_model_path)
    if not model_dir.is_dir():
        return None
    weight_map = _resolve_safetensors_weight_map(model_dir)
    if weight_map is None:
        return None

    hf_config, adapter, loader = _resolve_adapter_and_loader(spec)
    text_cfg = hf_config.get_text_config(decoder=True)
    if getattr(hf_config, "quantization_config", None) is not None or getattr(
        text_cfg, "quantization_config", None
    ) is not None:
        return None

    dtype = torch.bfloat16 if config.bf16 else torch.float32
    rng_state_before_meta = torch.get_rng_state()

    with torch.device("meta"):
        try:
            base_model = loader.from_config(hf_config, dtype=dtype)
        except TypeError:
            base_model = loader.from_config(hf_config, torch_dtype=dtype)
        _configure_base_model(base_model, hf_config, config, target)

        # Resolve every base parameter and persistent buffer to safetensors sources before PEFT/FSDP renaming.
        param_id_to_names: dict[int, list[str]] = {}
        param_refs: Counter[int] = Counter()
        for name, param in base_model.named_parameters(remove_duplicate=False):
            param_id_to_names.setdefault(id(param), []).append(name)
            param_refs[id(param)] += 1

        param_id_to_sources: dict[int, list[tuple[str, str]]] = {}
        for pid, names in param_id_to_names.items():
            resolved = None
            for name in names:
                resolved = _resolve_checkpoint_sources(name, weight_map)
                if resolved is not None:
                    break
            if resolved is None:
                return None
            param_id_to_sources[pid] = resolved

        persistent_buf_slots: list[tuple[torch.nn.Module, str, list[tuple[str, str]]]] = []
        for mod_name, mod in base_model.named_modules():
            non_pers = getattr(mod, "_non_persistent_buffers_set", set())
            for bname, buf in mod._buffers.items():
                if buf is None or bname in non_pers:
                    continue
                full_name = f"{mod_name}.{bname}" if mod_name else bname
                sources = _resolve_checkpoint_sources(full_name, weight_map)
                if sources is None:
                    return None
                persistent_buf_slots.append((mod, bname, sources))

        # Replace huge frozen untied nn.Embedding tables on meta with row-sharded local meta tables.
        threshold = _LARGE_FROZEN_EMBED_MIN_NUMEL if min_embed_numel is None else min_embed_numel
        ignored: set[torch.nn.Parameter] = set()
        row_sharded_loads: list[tuple[_RowShardedFrozenEmbedding, list[tuple[str, str]], int, int, int, list[tuple[str, str]] | None]] = []
        replaced_param_ids: set[int] = set()
        if dist_ctx.world_size > 1 and threshold > 0:
            for parent in base_model.modules():
                for child_name, child in list(parent.named_children()):
                    if not isinstance(child, torch.nn.Embedding) or isinstance(child, _RowShardedFrozenEmbedding):
                        continue
                    weight = child.weight
                    if weight.requires_grad or weight.numel() < threshold or param_refs[id(weight)] > 1:
                        continue
                    if any(p.requires_grad for p in child.parameters()):
                        continue
                    num_embeddings, emb_dim = int(weight.shape[0]), int(weight.shape[1])
                    chunk = (num_embeddings + dist_ctx.world_size - 1) // dist_ctx.world_size
                    start = min(dist_ctx.rank * chunk, num_embeddings)
                    end = min((dist_ctx.rank + 1) * chunk, num_embeddings)
                    weight_meta = torch.empty((end - start, emb_dim), dtype=weight.dtype, device="meta")
                    raw_scale = getattr(child, "weight_scale", None)
                    scale_meta = (
                        torch.empty(tuple(raw_scale.shape), dtype=raw_scale.dtype, device="meta")
                        if isinstance(raw_scale, Tensor)
                        else None
                    )
                    weight_sources = param_id_to_sources[id(weight)]
                    scale_sources = param_id_to_sources[id(raw_scale)] if isinstance(raw_scale, torch.nn.Parameter) else None
                    replaced_param_ids.add(id(weight))
                    if isinstance(raw_scale, torch.nn.Parameter):
                        replaced_param_ids.add(id(raw_scale))
                    sharded = _RowShardedFrozenEmbedding(
                        weight_meta,
                        start=start,
                        chunk=chunk,
                        world_size=dist_ctx.world_size,
                        padding_idx=child.padding_idx,
                        weight_scale=scale_meta,
                    )
                    setattr(parent, child_name, sharded)
                    ignored.add(sharded.weight)
                    if sharded.weight_scale is not None:
                        ignored.add(sharded.weight_scale)
                    row_sharded_loads.append((sharded, weight_sources, start, end, num_embeddings, scale_sources))

        # Record remaining base parameter slots (stable across PEFT wrapping and FSDP2 sharding).
        base_param_slots: list[tuple[torch.nn.Module, str, list[tuple[str, str]]]] = []
        for mod in base_model.modules():
            if isinstance(mod, _RowShardedFrozenEmbedding):
                continue
            for attr_name, param in mod._parameters.items():
                if param is None or id(param) in replaced_param_ids:
                    continue
                base_param_slots.append((mod, attr_name, param_id_to_sources[id(param)]))

        lora = LoraConfig(
            r=spec.lora_r, lora_alpha=spec.lora_alpha, lora_dropout=spec.lora_dropout,
            target_modules=adapter.resolve_target_modules(base_model, spec), bias="none", task_type=TaskType.CAUSAL_LM,
        )
        model = get_peft_model(base_model, lora)
        model = _apply_fsdp2_wrapping(model, mesh=mesh, ignored=ignored)

    # Allocate ONLY 1/world_size local storage on target, then stream weights directly into local shards.
    model.to_empty(device=target)
    populated_params: set[tuple[int, str]] = set()
    populated_bufs: set[tuple[int, str]] = _reinit_non_persistent_buffers(model, target)

    with contextlib.ExitStack() as stack:
        handles: dict[str, Any] = {}
        with torch.no_grad():
            for sharded, weight_sources, start, end, num_embeddings, scale_sources in row_sharded_loads:
                if end > start:
                    _stream_dim0_slice(
                        model_dir, weight_sources, start, end,
                        expected_full_rows=num_embeddings, dtype=sharded.weight.dtype,
                        device=sharded.weight.device, handles=handles, stack=stack, out=sharded.weight.data,
                    )
                populated_params.add((id(sharded), "weight"))
                if sharded.weight_scale is not None and scale_sources is not None:
                    _load_tensor_into_target(model_dir, scale_sources, sharded.weight_scale, dist_ctx, handles, stack)
                    populated_params.add((id(sharded), "weight_scale"))

        loaded_param_obj_ids: set[int] = set()
        for mod, attr_name, sources in base_param_slots:
            param = mod._parameters[attr_name]
            assert param is not None
            if id(param) not in loaded_param_obj_ids:
                _load_tensor_into_target(model_dir, sources, param, dist_ctx, handles, stack)
                loaded_param_obj_ids.add(id(param))
            populated_params.add((id(mod), attr_name))

        for mod, bname, sources in persistent_buf_slots:
            buf = mod._buffers[bname]
            assert buf is not None
            _load_tensor_into_target(model_dir, sources, buf, dist_ctx, handles, stack)
            populated_bufs.add((id(mod), bname))

    populated_params.update(_init_lora_parameters_fsdp2(model, dist_ctx, rng_state=rng_state_before_meta))

    # Strict verification: guarantee zero uninitialized or remaining meta tensors anywhere.
    for mod_name, mod in model.named_modules():
        for attr_name, param in mod._parameters.items():
            if param is None:
                continue
            if (id(mod), attr_name) not in populated_params or param.device.type == "meta":
                raise RuntimeError(f"Unpopulated parameter after streaming FSDP2 load: {mod_name}.{attr_name}")
        for bname, buf in mod._buffers.items():
            if buf is None:
                continue
            if (id(mod), bname) not in populated_bufs or buf.device.type == "meta":
                raise RuntimeError(f"Unpopulated buffer after streaming FSDP2 load: {mod_name}.{bname}")

    if dist_ctx.world_size > 1:
        dist.barrier()
    return model


def _ids(sequence: Tokenized, device: torch.device) -> Tensor:
    return torch.tensor(sequence[0], dtype=torch.long, device=device).unsqueeze(0)


def _lr_multiplier(step: int, warmup_steps: int, max_steps: int) -> float:
    """1-indexed linear warmup followed by cosine decay; step 1 is always nonzero."""
    if warmup_steps <= 0:
        return 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max_steps))
    if step <= warmup_steps:
        return step / warmup_steps
    decay_steps = max(1, max_steps - warmup_steps + 1)
    return 0.5 * (1.0 + math.cos(math.pi * (step - warmup_steps) / decay_steps))


def _teacher_completion_logits(model, clean: Tokenized, cfg: TrainConfig, device: torch.device) -> Tensor:
    clean_ids, clean_prefix = clean
    comp_len = len(clean_ids) - clean_prefix
    start = clean_prefix - 1
    dtype = torch.bfloat16 if cfg.bf16 else torch.float32
    with model.disable_adapter(), torch.no_grad():
        logits = model(input_ids=_ids(clean, device)).logits
        # copy=True releases the prompt-prefix backing storage immediately.
        teacher = logits[:, start : start + comp_len, :].to(dtype=dtype, copy=True)
        del logits
    return teacher


def _aligned_clean_sequence(clean: Tokenized, student: Tokenized, max_seq_len: int) -> Tokenized | None:
    clean_ids, clean_prefix = clean
    student_ids, student_prefix = student
    comp = student_ids[student_prefix:]
    if clean_prefix < 1 or not comp or clean_prefix + len(comp) > max_seq_len:
        return None
    return clean_ids[:clean_prefix] + comp, clean_prefix


def _preference_reference_sequences(
    example: dict, cfg: TrainConfig,
) -> tuple[Tokenized, Tokenized] | None:
    chosen, rejected = example["attacked_chosen"], example["attacked_rejected"]
    if cfg.preference_reference_context == "attacked":
        return chosen, rejected
    if cfg.preference_reference_context == "clean":
        clean = example.get("clean_chosen")
        if clean is None:
            return None
        ref_w_seq = _aligned_clean_sequence(clean, chosen, cfg.max_seq_len)
        ref_l_seq = _aligned_clean_sequence(clean, rejected, cfg.max_seq_len)
        if ref_w_seq is None or ref_l_seq is None:
            return None
        return ref_w_seq, ref_l_seq
    raise ValueError(f"Unknown preference_reference_context {cfg.preference_reference_context!r}")


def _reference_logprobs_and_optional_teacher(
    model, seq: Tokenized, cfg: TrainConfig, device: torch.device, *, need_teacher: bool,
) -> tuple[Tensor, Tensor | None]:
    seq_ids = _ids(seq, device)
    prompt_len = seq[1]
    comp_len = len(seq[0]) - prompt_len
    start = prompt_len - 1
    dtype = torch.bfloat16 if cfg.bf16 else torch.float32
    with model.disable_adapter(), torch.no_grad():
        logits = model(input_ids=seq_ids).logits
        ref_lp = completion_token_logprobs(logits, seq_ids, prompt_len)
        teacher = (
            logits[:, start : start + comp_len, :].to(dtype=dtype, copy=True)
            if need_teacher
            else None
        )
        del logits
    return ref_lp, teacher


def _backward_clean_kl(
    model, attacked: Tokenized, clean: Tokenized, cfg: TrainConfig, device: torch.device, divisor: int,
) -> float:
    attacked_ids, attacked_prefix = attacked
    clean_ids, clean_prefix = clean
    if attacked_ids[attacked_prefix:] != clean_ids[clean_prefix:]:
        raise ValueError("Clean and attacked distillation completions must match token for token")
    comp_len = len(clean_ids) - clean_prefix
    model.eval()
    try:
        teacher = _teacher_completion_logits(model, clean, cfg, device)
    finally:
        model.train()
    student = model(input_ids=_ids(attacked, device)).logits
    kl = chunked_kl_divergence(student, teacher, attacked_prefix, 1, comp_len, mode="forward")
    (kl * (cfg.clean_kl_weight / divisor)).backward()
    return kl.item()


def _preference_kl_target(example: dict, cfg: TrainConfig) -> tuple[str | None, Tokenized | None]:
    if cfg.algorithm != "hybrid" or cfg.clean_kl_weight <= 0:
        return None, None
    chosen, rejected = example["attacked_chosen"], example["attacked_rejected"]
    if "attacked_rollout" in example and example["attacked_rollout"] == rejected:
        return "rejected", example["clean_rollout"]
    teacher_seq = _aligned_clean_sequence(example["clean_chosen"], chosen, cfg.max_seq_len)
    if teacher_seq is not None:
        return "chosen", teacher_seq
    return None, None


def _example_signature(example: dict, cfg: TrainConfig) -> str:
    """Signature of forward/backward collective calls so FSDP2 ranks stay in strict lockstep."""
    if example["kind"] == "benign":
        return "benign"
    if cfg.algorithm == "offline_clean_kl":
        return "clean_kl"
    ref_seqs = _preference_reference_sequences(example, cfg)
    _, teacher_seq = _preference_kl_target(example, cfg)
    if teacher_seq is None:
        return "pref_only"
    reuses_ref = ref_seqs is not None and (teacher_seq == ref_seqs[0] or teacher_seq == ref_seqs[1])
    return "pref_kl_shared_ref" if reuses_ref else "pref_kl"


def _backward_preference(model, example: dict, cfg: TrainConfig, device: torch.device, divisor: int) -> dict:
    chosen, rejected = example["attacked_chosen"], example["attacked_rejected"]
    ref_seqs = _preference_reference_sequences(example, cfg)
    if ref_seqs is None:
        raise ValueError(
            f"Cannot build {cfg.preference_reference_context!r} preference reference sequences for example"
        )
    ref_w_seq, ref_l_seq = ref_seqs
    chosen_ids, rejected_ids = _ids(chosen, device), _ids(rejected, device)
    kl_target, teacher_seq = _preference_kl_target(example, cfg)

    reuse_w = teacher_seq is not None and teacher_seq == ref_w_seq
    reuse_l = (not reuse_w) and teacher_seq is not None and teacher_seq == ref_l_seq

    model.eval()
    try:
        ref_w, teacher_w = _reference_logprobs_and_optional_teacher(
            model, ref_w_seq, cfg, device, need_teacher=reuse_w,
        )
        ref_l, teacher_l = _reference_logprobs_and_optional_teacher(
            model, ref_l_seq, cfg, device, need_teacher=reuse_l,
        )
        if reuse_w:
            teacher = teacher_w
        elif reuse_l:
            teacher = teacher_l
        elif teacher_seq is not None:
            teacher = _teacher_completion_logits(model, teacher_seq, cfg, device)
        else:
            teacher = None
    finally:
        model.train()

    kl: Tensor | None = None
    logits_w = model(input_ids=chosen_ids).logits
    pi_w = completion_token_logprobs(logits_w, chosen_ids, chosen[1])
    if kl_target == "chosen" and teacher is not None:
        kl = chunked_kl_divergence(logits_w, teacher, chosen[1], 1, len(chosen[0]) - chosen[1], mode="forward")
    del logits_w

    logits_l = model(input_ids=rejected_ids).logits
    pi_l = completion_token_logprobs(logits_l, rejected_ids, rejected[1])
    if kl_target == "rejected" and teacher is not None:
        kl = chunked_kl_divergence(logits_l, teacher, rejected[1], 1, len(rejected[0]) - rejected[1], mode="forward")
    del logits_l

    loss, metrics = dpo_nll_loss(pi_w, pi_l, ref_w, ref_l, beta=cfg.beta, nll_weight=cfg.nll_weight)
    total = loss if kl is None else loss + cfg.clean_kl_weight * kl
    (total / divisor).backward()

    result = {"loss": total.item(), **{k: metrics[k] for k in ("dpo_loss", "nll_loss", "margin", "reward_acc")}}
    if kl is not None:
        result["kl"] = kl.item()
    return result


def _backward_example(model, example: dict, cfg: TrainConfig, device: torch.device, divisor: int) -> dict:
    if example["kind"] == "benign":
        if cfg.clean_kl_weight <= 0:
            return {"loss": 0.0}
        kl = _backward_clean_kl(model, example["clean_chosen"], example["clean_chosen"], cfg, device, divisor)
        return {"loss": cfg.clean_kl_weight * kl, "kl": kl}
    if cfg.algorithm in ("dpo_nll", "hybrid"):
        return _backward_preference(model, example, cfg, device, divisor)
    if "attacked_rollout" in example and cfg.clean_kl_weight > 0:
        kl = _backward_clean_kl(model, example["attacked_rollout"], example["clean_rollout"], cfg, device, divisor)
        return {"loss": cfg.clean_kl_weight * kl, "kl": kl}
    return {"loss": 0.0}


def _eligible(example: dict, cfg: TrainConfig) -> bool:
    if example["kind"] == "benign":
        return cfg.clean_kl_weight > 0
    if cfg.algorithm == "offline_clean_kl":
        return cfg.clean_kl_weight > 0 and "attacked_rollout" in example
    return _preference_reference_sequences(example, cfg) is not None


def _shuffled_epochs(examples: list[dict], seed: int) -> Iterator[dict]:
    rng = random.Random(seed)
    while True:
        rng.shuffle(examples)
        yield from examples


def _lockstep_micro_batches(
    examples: list[dict], cfg: TrainConfig, world_size: int, seed: int,
) -> Iterator[list[dict]]:
    """Yield world_size-aligned homogeneous micro-batches so FSDP2 ranks execute identical collectives."""
    rng = random.Random(seed)
    buckets: dict[str, list[dict]] = {}
    for ex in examples:
        buckets.setdefault(_example_signature(ex, cfg), []).append(ex)
    while True:
        groups: list[list[dict]] = []
        for sig in sorted(buckets):
            items = list(buckets[sig])
            rng.shuffle(items)
            rem = len(items) % world_size
            if rem:
                need = world_size - rem
                orig_len = len(items)
                items.extend(items[i % orig_len] for i in range(need))
            for idx in range(0, len(items), world_size):
                groups.append(items[idx : idx + world_size])
        rng.shuffle(groups)
        yield from groups


def train_penance_lora(
    config: PenanceRecipeConfig | str | Path,
    jsonl_path: str | Path,
    out_dir: str | Path,
    *,
    device: str = "auto",
    distributed: str = "auto",
    allow_legacy_rollouts: bool = False,
) -> dict:
    """Train a local or multi-node LoRA adapter and return the aggregate summary saved in out_dir.

    Algorithms (inspired by Meta-SecAlign, SecPO, and SecOPD in an offline loop):
      - `dpo_nll`: length-normalized DPO + chosen-token NLL on `(attacked_chosen, attacked_rejected)`
        anchored to `M0(. | x_att)`.
      - `offline_clean_kl`: offline clean-context forward KL `KL(M0(. | x_clean) || M_theta(. | x_att))`
        on harvested `M0` rollouts.
      - `hybrid`: fuses DPO + chosen-token NLL with offline clean-context forward KL on the
        already-computed student logits (using `attacked_rejected` when it equals the harvested
        `attacked_rollout`, and `attacked_chosen` otherwise).

    Distributed modes (launch with `torchrun` when `WORLD_SIZE > 1`):
      - `auto`: single-device when `WORLD_SIZE == 1`; LoRA-grad `ddp` when `WORLD_SIZE > 1`.
      - `ddp`: replicates the frozen base model and all-reduces only trainable LoRA gradients.
      - `fsdp2`: shards decoder layers and adapter parameters via PyTorch `fully_shard` (DTensor).

    Benign examples contribute a clean-context KL anchor when `clean_kl_weight` is positive.
    """
    from peft.tuners.lora.layer import LoraLayer
    from transformers import AutoTokenizer, set_seed

    recipe = load_config(config) if isinstance(config, (str, Path)) else config
    cfg = recipe.train
    if min(cfg.batch_size, cfg.grad_accum, cfg.max_steps) < 1:
        raise ValueError("batch_size, grad_accum and max_steps must be positive")
    if not 0 <= cfg.warmup_ratio <= 1 or cfg.save_every < 0 or cfg.clean_kl_weight < 0:
        raise ValueError("Expected warmup_ratio in [0, 1] and nonnegative save_every and clean_kl_weight")
    effective_batch = cfg.batch_size * cfg.grad_accum

    dist_ctx, target = _setup_distributed(distributed, device)
    try:
        if effective_batch % dist_ctx.world_size != 0:
            raise ValueError(
                f"Effective batch ({effective_batch}) must be divisible by world_size ({dist_ctx.world_size})"
            )
        from penance.data.rollouts import validate_rollout_provenance

        rollouts_raw = Path(jsonl_path).read_bytes()
        rollout_prov = validate_rollout_provenance(
            jsonl_path,
            base_model_path=recipe.model.base_model_path,
            reasoning_effort=recipe.eval.reasoning_effort,
            allow_legacy_rollouts=allow_legacy_rollouts,
            raw_bytes=rollouts_raw,
        )
        set_seed(cfg.seed)
        tokenizer = AutoTokenizer.from_pretrained(recipe.model.base_model_path)
        examples, data_stats = build_training_examples(
            jsonl_path,
            tokenizer,
            reasoning_effort=recipe.eval.reasoning_effort,
            max_seq_len=cfg.max_seq_len,
            raw_bytes=rollouts_raw,
        )
        skipped_clean_ref = 0
        if cfg.preference_reference_context == "clean" and cfg.algorithm in ("dpo_nll", "hybrid"):
            skipped_clean_ref = sum(
                1
                for ex in examples
                if ex["kind"] != "benign" and _preference_reference_sequences(ex, cfg) is None
            )
            data_stats = {**data_stats, "clean_ref_skipped": skipped_clean_ref}
        eligible = [example for example in examples if _eligible(example, cfg)]
        if not eligible:
            raise ValueError(
                f"No usable examples for {cfg.algorithm} with clean_kl_weight={cfg.clean_kl_weight}: {data_stats}"
            )
        if cfg.algorithm == "offline_clean_kl" and not any(ex["kind"] != "benign" for ex in eligible):
            raise ValueError(
                f"offline_clean_kl requires at least one attacked rollout example; got only benign anchors: {data_stats}"
            )
        stream = _shuffled_epochs(eligible, cfg.seed)
        fsdp_groups = (
            _lockstep_micro_batches(eligible, cfg, dist_ctx.world_size, cfg.seed)
            if dist_ctx.mode == "fsdp2"
            else None
        )
        if dist_ctx.mode == "fsdp2":
            # Build the DeviceMesh in lockstep across all ranks, then prefer meta-device shard-streaming
            # (only 1/world_size of weights ever materialized per rank). Fall back to staggered CPU load
            # for quantized checkpoints (e.g. FP8/MXFP4) or remote HF repo IDs.
            import gc

            from torch.distributed.device_mesh import init_device_mesh

            mesh = init_device_mesh(target.type, (dist_ctx.world_size,))
            model = _try_load_model_fsdp2_streaming(recipe.model, cfg, dist_ctx, target, mesh=mesh)
            if model is None:
                for turn in range(dist_ctx.local_world_size):
                    if dist_ctx.local_rank == turn:
                        loaded = _load_model(recipe.model, cfg, torch.device("cpu"), target_device=target)
                        model = _wrap_distributed(loaded, dist_ctx, target, mesh=mesh)
                        del loaded
                        gc.collect()
                    if dist_ctx.world_size > 1:
                        dist.barrier()
            assert model is not None
        else:
            model = _load_model(recipe.model, cfg, target)
            model = _wrap_distributed(model, dist_ctx, target)
        model.train()
        parameters = [p for p in model.parameters() if p.requires_grad]
        counts = {
            "trainable_params": sum(p.numel() for p in parameters),
            "lora_modules": sum(isinstance(module, LoraLayer) for module in model.modules()),
            "distributed": dist_ctx.mode,
            "world_size": dist_ctx.world_size,
        }
        if dist_ctx.is_main:
            print(json.dumps(counts), flush=True)
        optimizer = torch.optim.AdamW(parameters, lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.95))
        warmup_steps = int(cfg.warmup_ratio * cfg.max_steps)
        out = Path(out_dir)
        if dist_ctx.is_main:
            out.mkdir(parents=True, exist_ok=True)
        if dist_ctx.world_size > 1:
            dist.barrier()

        log = (out / "metrics.jsonl").open("w", encoding="utf-8") if dist_ctx.is_main else None
        try:
            for step in range(1, cfg.max_steps + 1):
                started = time.perf_counter()
                lr = cfg.lr * _lr_multiplier(step, warmup_steps, cfg.max_steps)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                if fsdp_groups is not None:
                    n_micro = effective_batch // dist_ctx.world_size
                    local_examples = [next(fsdp_groups)[dist_ctx.rank] for _ in range(n_micro)]
                else:
                    step_examples = [next(stream) for _ in range(effective_batch)]
                    local_examples = step_examples[dist_ctx.rank :: dist_ctx.world_size]
                # DDP sums micro-gradients across ranks (divide by effective_batch);
                # FSDP2 reduce-scatter averages across ranks (divide by local micro-batch size).
                divisor = len(local_examples) if dist_ctx.mode == "fsdp2" else effective_batch
                sums, observations = Counter(), Counter()
                for micro_idx, example in enumerate(local_examples):
                    if dist_ctx.mode == "fsdp2":
                        model.set_requires_gradient_sync(micro_idx == len(local_examples) - 1)
                    values = _backward_example(model, example, cfg, target, divisor)
                    sums.update(values)
                    observations.update(values.keys())
                _sync_ddp_gradients(parameters, dist_ctx)
                grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
                optimizer.step()
                gnorm_val = grad_norm.full_tensor().item() if hasattr(grad_norm, "full_tensor") else grad_norm.item()
                metrics = {"step": step, **_gather_metrics(sums, observations, dist_ctx)}
                metrics.update(grad_norm=gnorm_val, lr=lr, step_time_s=time.perf_counter() - started)
                if dist_ctx.is_main:
                    line = json.dumps(metrics, allow_nan=False)
                    print(line, file=log, flush=True)
                    print(line, flush=True)
                if cfg.save_every and step % cfg.save_every == 0:
                    _save_lora_checkpoint(model, out / f"step_{step}", dist_ctx)
        finally:
            if log is not None:
                log.close()

        _save_lora_checkpoint(model, out / "final", dist_ctx)
        summary = {
            "algorithm": cfg.algorithm,
            "preference_reference_context": cfg.preference_reference_context,
            "beta": cfg.beta,
            "nll_weight": cfg.nll_weight,
            "clean_kl_weight": cfg.clean_kl_weight,
            "seed": cfg.seed,
            "steps": cfg.max_steps,
            **counts,
            "data_stats": data_stats,
            "eligible_examples": len(eligible),
            "rollout_provenance": rollout_prov,
            "last_metrics": metrics,
        }
        if dist_ctx.is_main:
            (out / "train_summary.json").write_text(
                json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8",
            )
        return summary
    finally:
        if dist_ctx.owns_pg and dist.is_initialized():
            dist.destroy_process_group()


def main(argv: Sequence[str] | None = None) -> None:
    from penance.cli import main as penance_main

    penance_main(["train", *(sys.argv[1:] if argv is None else argv)])


if __name__ == "__main__":
    main()
