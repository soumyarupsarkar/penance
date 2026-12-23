"""CAT-LoRA Penance trainer for DeepSeek-V4.1-Flash (EXL3 checkpoints) using cached trunk activations.

Runs Penance's offline self-teacher ``hybrid`` objective (length-normalized DPO +
chosen-token NLL + clean-context forward KL + benign KL anchors) on top of
``catpt.models.dsv41_tail.DeepSeekV41Tail`` and ``catpt.BoundaryCache``, using
``tail.disable_adapter()`` for zero-copy frozen reference passes.

KL trajectory selection is controlled by ``examples_manifest.json``'s ``kl_mode``:
  - ``trainer_hybrid`` (default in ``prepare_dsv41_cat``): matches
    ``penance.train.trainer._preference_kl_target`` (distills on ``rejected`` when
    ``attacked_rollout == rejected``, otherwise on aligned ``chosen``).
  - ``rollout``: CAT rollout-trajectory variant distilling on ``attacked_rollout`` /
    ``clean_rollout`` whenever present (the exact objective used for the released
    ``DeepSeek-V4.1-Flash-1017-Keys-Penance`` adapter).
"""

from __future__ import annotations

import argparse
import contextlib
from datetime import timedelta
import fcntl
import hashlib
import json
import math
import os
import random
import shutil
import struct
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from safetensors.torch import load as load_safetensors_bytes
import torch
import torch.distributed as dist
import torch.nn.functional as F

from catpt.adapter import _is_recognized_peft_dir, inspect_peft_adapter
from catpt.cache import BoundaryCache, LOGITS_SUFFIX, _validate_rel_path
from catpt.models.dsv41_tail import (
    DeepSeekV41Config,
    DeepSeekV41Tail,
    SUPPORTED_SERVING_PROJECTIONS,
    decode_dsv41_sample,
)
from catpt.parity import verify_adapter_delta_parity, verify_logit_parity
from catpt.spec import BoundarySpec
from penance.config import PenanceRecipeConfig
from penance.train.prepare_dsv41_cat import (
    VALID_PREFERENCE_REFERENCE_CONTEXTS,
    compute_cache_run_fingerprint,
    overlay_provenance,
    portable_checkpoint_provenance,
)


@dataclass
class CATTrainExample:
    kind: str  # "contrastive" or "benign"
    example_id: str
    # Sample IDs inside BoundaryCache:
    att_chosen_id: str  # for benign, this is the benign sequence id
    att_rejected_id: str | None
    clean_chosen_id: str | None
    # Start index (inclusive) of assistant response tokens in each sequence
    att_chosen_resp_start: int
    att_rejected_resp_start: int
    clean_chosen_resp_start: int
    # Aligned clean-context rejected sequence for preference_reference_context="clean"
    clean_rejected_id: str | None = None
    clean_rejected_resp_start: int = 0
    # Clean-context KL trajectory (aligned chosen, rejected, or distinct rollout)
    att_kl_id: str | None = None
    att_kl_resp_start: int = 0
    clean_kl_id: str | None = None
    clean_kl_resp_start: int = 0
    kl_source: str | None = None


def validate_cat_run_binding(
    cache: BoundaryCache,
    ex_data: dict[str, Any],
    *,
    cut_layer: int,
    model_dir: str | Path,
    overlay_file: str | Path | None,
    allow_unbound_cache: bool = False,
    allow_unverified_producer: bool = False,
) -> tuple[str | None, dict[str, str]]:
    """Verify that model, overlay, examples manifest, and BoundaryCache belong to the same run.

    Strict default (``allow_unbound_cache=False, allow_unverified_producer=False``):
      - Requires ``prep_fingerprint`` and ``sequence_hashes`` in ``examples_manifest.json``.
      - Requires ``manifest.json`` in ``cache`` matching ``cut_layer``, ``run_fingerprint``,
        checkpoint/overlay provenance, and all sequence hashes.
      - Requires dump-time verified producer provenance (``producer_verified=True``).

    Explicit compatibility escapes:
      - ``allow_unverified_producer=True``: allows post-hoc bound caches lacking dump-time
        ``producer.json`` while still enforcing ``prep_fingerprint``, ``run_fingerprint``,
        and all sequence hashes.
      - ``allow_unbound_cache=True``: allows legacy v1 manifests (without ``prep_fingerprint``)
        and/or unindexed caches; still verifies ``cut_layer`` and any present sequence hashes
        if ``manifest.json`` exists.

    Returns ``(expected_cache_run_fingerprint, sequence_hashes)`` for per-sample verification.
    Works for both local directory caches and read-only HTTP-streamed caches.
    """
    live_ckpt = portable_checkpoint_provenance(model_dir)
    recorded_ckpt = ex_data.get("checkpoint_provenance")
    if live_ckpt and recorded_ckpt:
        for key in ("config_sha256", "index_sha256", "chat_template_sha256", "weights_fingerprint"):
            if (key in live_ckpt or key in recorded_ckpt) and live_ckpt.get(key) != recorded_ckpt.get(key):
                raise ValueError(
                    f"Checkpoint provenance mismatch on {key!r}: model_dir has {live_ckpt.get(key)!r}, "
                    f"examples_manifest recorded {recorded_ckpt.get(key)!r}"
                )

    live_ov = overlay_provenance(overlay_file)
    if "overlay_provenance" in ex_data:
        recorded_ov = ex_data.get("overlay_provenance")
        if recorded_ov is not None and live_ov != recorded_ov:
            raise ValueError(
                f"Overlay provenance mismatch: trainer got {live_ov!r}, "
                f"examples_manifest recorded {recorded_ov!r}"
            )
        if recorded_ov is None and live_ov is not None and ex_data.get("format") == "penance-cat-manifest-v2":
            # Allow overlay to be bound at cache-binding time, while verifying against cache manifest below.
            pass

    raw_hashes = ex_data.get("sequence_hashes")
    seq_hashes: dict[str, str] = (
        {str(k): str(v) for k, v in raw_hashes.items()} if isinstance(raw_hashes, dict) else {}
    )

    prep_fp = ex_data.get("prep_fingerprint")
    if not prep_fp or not seq_hashes:
        if not allow_unbound_cache:
            raise ValueError(
                "examples_manifest.json is missing 'prep_fingerprint' or 'sequence_hashes' "
                "(legacy unbound manifest); re-run prepare_dsv41_cat and --bind-cache, or "
                "explicitly pass --allow-unbound-cache for legacy compatibility"
            )
        if cache.exists():
            cache.verify_manifest(
                expected_cut_layer=cut_layer,
                expected_sequences=seq_hashes or None,
                require_producer_verified=False,
            )
        return None, seq_hashes

    expected_cache_fp = compute_cache_run_fingerprint(
        ex_data,
        cut_layer=cut_layer,
        checkpoint_prov=live_ckpt if live_ckpt is not None else recorded_ckpt,
        overlay_prov=live_ov,
    )
    if allow_unbound_cache:
        if cache.exists():
            cache.verify_manifest(
                expected_cut_layer=cut_layer,
                expected_sequences=seq_hashes or None,
                require_producer_verified=False,
            )
        return None, seq_hashes

    expected_prov: dict[str, Any] = {
        "prep_fingerprint": str(prep_fp),
        "sequences_sha256": ex_data.get("sequences_sha256"),
        "kl_mode": ex_data.get("kl_mode"),
        "overlay_provenance": live_ov,
    }
    if ex_data.get("preference_reference_context") == "clean":
        expected_prov["preference_reference_context"] = "clean"
    if live_ckpt is not None:
        expected_prov["checkpoint_provenance"] = live_ckpt
    cache.verify_manifest(
        expected_cut_layer=cut_layer,
        expected_run_fingerprint=expected_cache_fp,
        expected_provenance=expected_prov,
        expected_sequences=seq_hashes,
        require_producer_verified=not allow_unverified_producer,
    )
    return expected_cache_fp, seq_hashes


def _resolve_tail_boundary_spec(cache: BoundaryCache, tail: DeepSeekV41Tail) -> BoundarySpec:
    """Resolve and validate the cache's canonical DeepSeek-V4.1 BoundarySpec against ``tail``."""
    cache_spec = cache.read_spec()
    if cache_spec is None:
        raise ValueError(
            "BoundaryCache manifest is missing required 'boundary_spec'; "
            "re-bind the cache with catpt >= 0.3.0"
        )
    got_sha = cache_spec.spec_sha256()
    if got_sha == tail.spec.spec_sha256():
        return tail.spec
    if got_sha == tail._decoded_spec.spec_sha256():
        return tail._decoded_spec
    raise ValueError(
        f"BoundaryCache BoundarySpec mismatch for cut_layer={tail.cut_layer}, kv_format={tail.kv_format!r}: "
        f"got schema={cache_spec.schema_id!r}, profile={cache_spec.numerical_profile!r}"
    )


def load_boundary_tensors(
    cache: BoundaryCache,
    sample_id: str,
    device: torch.device,
    *,
    cfg: DeepSeekV41Config,
    expected_spec: BoundarySpec | None = None,
    expected_cut_layer: int | None = None,
    expected_run_fingerprint: str | None = None,
    expected_ids_sha256: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
    """Load and decode ``(h, pre, comp_kv, idx_k, cidx_init, input_ids)`` onto ``device`` without fetching logits."""
    sample = cache.load_sample(
        sample_id,
        include_reference=False,
        expected_spec=expected_spec,
        expected_cut_layer=expected_cut_layer,
        expected_run_fingerprint=expected_run_fingerprint,
        expected_ids_sha256=expected_ids_sha256,
        device=device,
    )
    h, pre, comp_kv, idx_k, cidx_init = decode_dsv41_sample(
        sample, cfg, expected_spec=expected_spec, device=device
    )
    ids = sample.input_ids.to(device=device, dtype=torch.long)
    return h, pre, comp_kv, idx_k, cidx_init, ids


def _response_indices_and_targets(
    input_ids: torch.Tensor, resp_start: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return next-token prediction positions [L] and target token IDs [L]."""
    seq_len = int(input_ids.shape[0])
    start_pos = max(0, resp_start - 1)
    end_pos = seq_len - 1
    if end_pos <= start_pos:
        raise ValueError(f"Empty response span: seq_len={seq_len}, resp_start={resp_start}")
    pos_idx = torch.arange(start_pos, end_pos, dtype=torch.long, device=input_ids.device)
    targets = input_ids[start_pos + 1 : end_pos + 1]
    return pos_idx, targets


def _mean_logprob(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    logp = F.log_softmax(logits.float(), dim=-1)
    tok_lp = logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return tok_lp.mean()


def _forward_kl(ref_logits: torch.Tensor, student_logits: torch.Tensor) -> torch.Tensor:
    ref_lp = F.log_softmax(ref_logits.float(), dim=-1)
    stu_lp = F.log_softmax(student_logits.float(), dim=-1)
    ref_p = ref_lp.exp()
    return (ref_p * (ref_lp - stu_lp)).sum(dim=-1).mean()


def _resolve_kv_format(cache: BoundaryCache, kv_format: str) -> str:
    """Resolve KV quantization format strictly from the cache's BoundarySpec (never silently defaulting to fp4)."""
    if kv_format not in ("auto", "fp4", "fp8_bf16"):
        raise ValueError(f"Unsupported kv_format={kv_format!r}; expected 'auto', 'fp4', or 'fp8_bf16'")
    if not cache.exists():
        raise FileNotFoundError(
            f"BoundaryCache at {cache.root} is missing manifest.json; index/bind the .safetensors cache first"
        )
    spec = cache.read_spec()
    if spec is None:
        raise ValueError(
            f"BoundaryCache manifest at {cache.root} is missing 'boundary_spec'; "
            "re-bind the cache with catpt >= 0.3.0"
        )
    spec_kv = spec.numerical_profile.get("kv_format")
    if spec_kv not in ("fp4", "fp8_bf16"):
        raise ValueError(
            f"BoundaryCache BoundarySpec at {cache.root} has invalid numerical_profile.kv_format={spec_kv!r}; "
            "expected 'fp8_bf16' or 'fp4'"
        )
    if kv_format == "auto":
        return str(spec_kv)
    if kv_format != str(spec_kv):
        raise ValueError(
            f"Explicit --kv-format={kv_format!r} disagrees with BoundaryCache spec kv_format={spec_kv!r}"
        )
    return kv_format


def _validate_tail_inputs(
    tail: DeepSeekV41Tail,
    h: torch.Tensor,
    pre: torch.Tensor,
    comp_kv: torch.Tensor,
    idx_k: torch.Tensor | None,
    *,
    cidx_init: torch.Tensor | None = None,
    pos_idx: torch.Tensor | None = None,
    targets: torch.Tensor | None = None,
) -> None:
    """Validate sequence length, tensor shapes, and index bounds before entering EP collectives."""
    t = int(h.shape[0])
    max_pos = int(tail.rope_cos.shape[0])
    if t <= 0 or t > max_pos:
        raise ValueError(f"Sequence length {t} out of valid range [1, {max_pos}]")
    c = tail.cfg
    if tuple(h.shape) != (t, c.hc, c.hidden):
        raise ValueError(f"Unexpected h shape {tuple(h.shape)}; expected {(t, c.hc, c.hidden)}")
    if tuple(pre.shape) != (t, c.hc):
        raise ValueError(f"Unexpected pre shape {tuple(pre.shape)}; expected {(t, c.hc)}")
    if getattr(tail, "expects_prev_reuse", False):
        n_comp = t // 2
        if tuple(comp_kv.shape) != (n_comp, c.head_dim):
            raise ValueError(
                f"Unexpected comp_kv_prev shape {tuple(comp_kv.shape)}; expected {(n_comp, c.head_dim)}"
            )
        if idx_k is not None:
            raise ValueError(f"cut_layer={tail.cut_layer} (ratio-2 reuse) does not accept precomputed idx_k")
        if cidx_init is None or cidx_init.ndim != 2 or cidx_init.shape[0] != t or cidx_init.shape[1] > c.index_topk:
            raise ValueError(
                f"Unexpected cidx_prev shape {None if cidx_init is None else tuple(cidx_init.shape)}; "
                f"expected ({t}, <={c.index_topk})"
            )
        min_idx = int(cidx_init.min().item())
        max_idx = int(cidx_init.max().item())
        if min_idx < -1 or (n_comp == 0 and max_idx != -1) or (n_comp > 0 and max_idx >= n_comp):
            raise ValueError(
                f"Out-of-range cidx_prev values: min={min_idx}, max={max_idx}, n_comp={n_comp}"
            )
    else:
        if tuple(comp_kv.shape) != (t, c.head_dim):
            raise ValueError(f"Unexpected comp_kv_20 shape {tuple(comp_kv.shape)}; expected {(t, c.head_dim)}")
        if idx_k is None or tuple(idx_k.shape) != (t, c.index_head_dim):
            raise ValueError(
                f"Unexpected idx_k_20 shape {None if idx_k is None else tuple(idx_k.shape)}; "
                f"expected {(t, c.index_head_dim)}"
            )
    if pos_idx is not None:
        if pos_idx.numel() == 0:
            raise ValueError("Empty logit_indices")
        if int(pos_idx.min().item()) < 0 or int(pos_idx.max().item()) >= t:
            raise ValueError(f"logit_indices out of bounds for sequence length {t}")
    if targets is not None and targets.numel() > 0:
        if int(targets.min().item()) < 0 or int(targets.max().item()) >= c.vocab:
            raise ValueError(f"Target token IDs out of bounds for vocab={c.vocab}")


def _verify_distributed_startup_digest(
    device: torch.device,
    world_size: int,
    payload: dict[str, Any],
) -> None:
    """Verify every rank agrees on schedule, manifest, and config before entering collectives."""
    if world_size <= 1:
        return
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).digest()
    local_t = torch.tensor(list(digest), dtype=torch.uint8, device=device)
    gathered = torch.empty((world_size * 32,), dtype=torch.uint8, device=device)
    all_gather_fn = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)
    all_gather_fn(gathered, local_t)
    rows = gathered.view(world_size, 32).cpu()
    ref = rows[0]
    for r in range(1, world_size):
        if not bool(torch.equal(rows[r], ref)):
            raise RuntimeError(
                f"Startup schedule/config digest mismatch between rank 0 and rank {r}; "
                "ensure all ranks mount identical code, examples_manifest, and CLI parameters"
            )


_UNSET = object()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    import tempfile

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.tmp.", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(payload, indent=2) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _resolve_parity_manifest_sha256(
    examples_manifest_path: Path,
    ex_data: dict[str, Any],
    parity_ids: list[str],
    seq_hashes: dict[str, str],
    explicit_parity_manifest: str | Path | None = None,
) -> str | None:
    """Resolve and verify expected parity_sequences.jsonl SHA-256."""
    from catpt.cache import sequence_ids_hash

    cand: Path | None = None
    if explicit_parity_manifest is not None:
        cand = Path(explicit_parity_manifest)
        if not cand.is_file():
            raise FileNotFoundError(f"Explicit --parity-manifest not found: {cand}")
    else:
        recorded = ex_data.get("parity_manifest_sha256")
        if isinstance(recorded, str) and recorded:
            return recorded
        adj = examples_manifest_path.parent / "parity_sequences.jsonl"
        if adj.is_file():
            cand = adj
    if cand is None:
        return None
    raw = cand.read_bytes()
    seen: dict[str, str] = {}
    for line in raw.decode("utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        sid = str(rec["id"])
        seen[sid] = sequence_ids_hash(rec["ids"])
    if set(seen.keys()) != set(parity_ids):
        raise ValueError(
            f"Parity manifest {cand} sample IDs {sorted(seen)} do not match examples_manifest parity_sample_ids {sorted(parity_ids)}"
        )
    for sid, h in seen.items():
        want = seq_hashes.get(sid)
        if want is not None and h != want:
            raise ValueError(
                f"Parity manifest {cand} token-ID hash mismatch for {sid!r}: got {h[:12]}, expected {want[:12]}"
            )
    return hashlib.sha256(raw).hexdigest()


def run_parity_gate(
    tail: DeepSeekV41Tail,
    cache: BoundaryCache,
    sample_ids: list[str],
    device: torch.device,
    *,
    ref_logits_dir: str | Path | None = None,
    expected_run_fingerprint: str | None = None,
    expected_sequence_hashes: dict[str, str] | None = None,
    expected_lora_provenance: dict[str, Any] | None = None,
    expected_checkpoint_provenance: dict[str, Any] | None = None,
    expected_overlay_provenance: Any = _UNSET,
    expected_manifest_sha256: str | None = None,
    require_ref_producer: bool = False,
    min_top1: float = 0.95,
    max_kl: float = 0.05,
    max_rel_l2: float = 0.12,
    require_delta_parity: bool | None = None,
    ep_participate_only: bool = False,
) -> dict[str, Any]:
    """Verify step-0 (or post-training) PyTorch tail logits against Zig reference logits on probes."""
    import hashlib
    import numpy as np

    use_ep = getattr(tail, "ep_size", 1) > 1
    ep_group = getattr(tail, "ep_group", None)
    ep_src = 0
    if use_ep and ep_group is not None:
        ep_src = dist.get_global_rank(ep_group, 0) if hasattr(dist, "get_global_rank") else 0

    if use_ep and ep_participate_only:
        tail.eval()
        go = torch.zeros((1,), dtype=torch.int64, device=device)
        dist.broadcast(go, src=ep_src, group=ep_group)
        if int(go.item()) == 0:
            raise RuntimeError("Rank 0 aborted parity gate during setup")
        with torch.no_grad():
            for _ in sample_ids:
                step_mode = torch.zeros((1,), dtype=torch.int64, device=device)
                dist.broadcast(step_mode, src=ep_src, group=ep_group)
                n_passes = int(step_mode.item())
                if n_passes <= 0:
                    raise RuntimeError("Rank 0 failed loading parity sample")
                for _p in range(n_passes):
                    tail.forward_ep_empty(device)
        return {"passed": True, "ep_participate_only": True}

    ref_logits_prod: dict[str, Any] | None = None
    eff_spec: BoundarySpec | None = None
    try:
        eff_spec = _resolve_tail_boundary_spec(cache, tail)
        if ref_logits_dir is not None:
            # Validates JSON object + exact catpt-dump-producer-v2 format (rejects null / malformed JSON).
            ref_logits_prod = BoundaryCache(ref_logits_dir).read_producer_metadata()
            if ref_logits_prod is None and require_ref_producer:
                raise FileNotFoundError(
                    f"Ref logits directory {ref_logits_dir} is missing producer.json; "
                    "re-dump with producer.json or explicitly pass --allow-unverified-producer"
                )
            if ref_logits_prod is not None:
                if int(ref_logits_prod.get("cut_layer", -1)) != int(tail.cut_layer):
                    raise ValueError(
                        f"Ref logits producer.json cut_layer mismatch: "
                        f"{ref_logits_prod.get('cut_layer')!r} != {tail.cut_layer}"
                    )
                if expected_checkpoint_provenance is not None:
                    got_cp = ref_logits_prod.get("checkpoint_provenance")
                    if not isinstance(got_cp, dict):
                        raise ValueError(f"Ref logits producer.json in {ref_logits_dir} missing checkpoint_provenance")
                    for key in ("config_sha256", "index_sha256", "chat_template_sha256", "weights_fingerprint"):
                        if key in expected_checkpoint_provenance and got_cp.get(key) != expected_checkpoint_provenance.get(key):
                            raise ValueError(
                                f"Ref logits producer.json checkpoint_provenance mismatch on {key!r}: "
                                f"got {got_cp.get(key)!r}, expected {expected_checkpoint_provenance.get(key)!r}"
                            )
                if expected_overlay_provenance is not _UNSET:
                    got_ov = ref_logits_prod.get("overlay_provenance")
                    if got_ov != expected_overlay_provenance:
                        raise ValueError(
                            f"Ref logits producer.json overlay_provenance mismatch: "
                            f"got {got_ov!r}, expected {expected_overlay_provenance!r}"
                        )
                if expected_manifest_sha256 is not None:
                    got_msha = ref_logits_prod.get("manifest_sha256")
                    if not isinstance(got_msha, str) or got_msha != expected_manifest_sha256:
                        raise ValueError(
                            f"Ref logits producer.json manifest_sha256 mismatch: "
                            f"got {got_msha!r}, expected {expected_manifest_sha256!r}"
                        )
                if expected_lora_provenance is not None:
                    got_lp = ref_logits_prod.get("lora_overlay_provenance")
                    if not isinstance(got_lp, dict):
                        raise ValueError(
                            f"Ref logits producer.json in {ref_logits_dir} missing lora_overlay_provenance"
                        )
                    for key in ("adapter_digest", "weights_sha256", "config_sha256"):
                        want_v = expected_lora_provenance.get(key)
                        got_v = got_lp.get(key)
                        if want_v is None or got_v != want_v:
                            raise ValueError(
                                f"Ref logits producer.json lora_overlay_provenance mismatch on {key!r}: "
                                f"got {got_v!r}, expected {want_v!r}"
                            )
    except Exception:
        if use_ep:
            dist.broadcast(torch.zeros((1,), dtype=torch.int64, device=device), src=ep_src, group=ep_group)
        raise

    if use_ep:
        dist.broadcast(torch.ones((1,), dtype=torch.int64, device=device), src=ep_src, group=ep_group)

    refs, tests = [], []
    ref_bases, test_bases = [], []
    can_compute_delta = ref_logits_dir is not None
    tail.eval()
    with torch.no_grad():
        for sid in sample_ids:
            try:
                want_hash = expected_sequence_hashes.get(sid) if expected_sequence_hashes else None
                sample = cache.load_sample(
                    sid,
                    include_reference=True,
                    require_reference=(ref_logits_dir is None),
                    expected_spec=eff_spec,
                    expected_cut_layer=tail.cut_layer,
                    expected_run_fingerprint=expected_run_fingerprint,
                    expected_ids_sha256=want_hash,
                    device=device,
                )
                base_ref_t: torch.Tensor | None = None
                if ref_logits_dir is not None:
                    # Always read and verify against the adapted ref_logits_dir producer (never skip
                    # adapted digest verification even if ref_logits_dir coincides with cache.root).
                    ref_root = Path(ref_logits_dir)
                    lpath: Path | None = None
                    lrec: dict[str, Any] | None = None
                    if ref_logits_prod is not None:
                        lfiles = ref_logits_prod.get("logits_files")
                        if not isinstance(lfiles, dict) or sid not in lfiles or not isinstance(lfiles[sid], dict):
                            if require_ref_producer:
                                raise ValueError(
                                    f"Ref logits producer.json in {ref_logits_dir} is missing logits_files[{sid!r}]"
                                )
                        else:
                            lrec = lfiles[sid]
                            rel_l = lrec.get("file")
                            if isinstance(rel_l, str) and rel_l:
                                lpath = ref_root / _validate_rel_path(rel_l)
                    if lpath is None:
                        cand_root = ref_root / f"{sid}{LOGITS_SUFFIX}"
                        cand_sub = ref_root / "samples" / f"{sid}{LOGITS_SUFFIX}"
                        lpath = cand_root if cand_root.is_file() else cand_sub
                    raw_lbytes = lpath.read_bytes()
                    if lrec is not None:
                        want_lsize = lrec.get("size")
                        if want_lsize is not None and len(raw_lbytes) != int(want_lsize):
                            raise ValueError(
                                f"Ref logits size mismatch for {sid!r} in {ref_logits_dir}: "
                                f"got {len(raw_lbytes)}, expected {int(want_lsize)}"
                            )
                        want_lsha = lrec.get("sha256")
                        if not isinstance(want_lsha, str) or not want_lsha:
                            raise ValueError(
                                f"Ref logits producer.json in {ref_logits_dir} has empty sha256 for {sid!r}"
                            )
                        got_lsha = hashlib.sha256(raw_lbytes).hexdigest()
                        if got_lsha != want_lsha:
                            raise ValueError(
                                f"Ref logits SHA-256 mismatch for {sid!r} in {ref_logits_dir}: "
                                f"got {got_lsha[:12]}, expected {want_lsha[:12]}"
                            )
                    ltensors = load_safetensors_bytes(raw_lbytes)
                    if "logits" not in ltensors:
                        raise ValueError(f"Ref logits safetensors {lpath} missing required 'logits' tensor")
                    ref_t = ltensors["logits"]
                    if ref_t.dtype != torch.float32:
                        raise ValueError(f"Ref logits in {lpath} must be float32, got {ref_t.dtype}")
                    if ref_t.numel() != tail.cfg.vocab:
                        raise ValueError(
                            f"Unexpected ref logits element count in {lpath}: "
                            f"got {ref_t.numel()}, expected vocab={tail.cfg.vocab}"
                        )
                    ref_t = ref_t.to(device)
                    if sample.reference_logits is not None:
                        base_ref_t = sample.reference_logits
                    else:
                        can_compute_delta = False
                else:
                    if sample.reference_logits is None:
                        raise ValueError(f"Parity sample {sid!r} missing reference logits")
                    ref_t = sample.reference_logits
                h, pre, comp_kv, idx_k, cidx_init = decode_dsv41_sample(
                    sample, tail.cfg, expected_spec=eff_spec, device=device
                )
                _validate_tail_inputs(tail, h, pre, comp_kv, idx_k, cidx_init=cidx_init)
            except Exception:
                if use_ep:
                    dist.broadcast(torch.zeros((1,), dtype=torch.int64, device=device), src=ep_src, group=ep_group)
                raise
            do_base_pass = can_compute_delta and base_ref_t is not None
            if use_ep:
                dist.broadcast(
                    torch.tensor([2 if do_base_pass else 1], dtype=torch.int64, device=device),
                    src=ep_src,
                    group=ep_group,
                )
            logits = tail(h, pre, comp_kv, idx_k, cidx_init=cidx_init, all_logits=False)  # [1, V]
            refs.append(ref_t.float().reshape(1, -1))
            tests.append(logits.float().reshape(1, -1))
            if do_base_pass:
                assert base_ref_t is not None
                with tail.disable_adapter():
                    base_logits = tail(h, pre, comp_kv, idx_k, cidx_init=cidx_init, all_logits=False)
                ref_bases.append(base_ref_t.float().reshape(1, -1))
                test_bases.append(base_logits.float().reshape(1, -1))
    ref_cat = torch.cat(refs, dim=0)
    tst_cat = torch.cat(tests, dim=0)
    rep = verify_logit_parity(
        ref_cat,
        tst_cat,
        min_top1_agreement=min_top1,
        max_mean_kl=max_kl,
        max_rel_l2=max_rel_l2,
    )
    out = rep.to_dict()
    eff_require_delta = bool(ref_logits_dir is not None) if require_delta_parity is None else bool(require_delta_parity)
    if can_compute_delta and len(ref_bases) == len(refs) and ref_bases:
        delta_rep = verify_adapter_delta_parity(
            torch.cat(ref_bases, dim=0),
            ref_cat,
            torch.cat(test_bases, dim=0),
            tst_cat,
        )
        out["adapter_delta_parity"] = delta_rep.to_dict()
        if eff_require_delta and not delta_rep.passed:
            out["passed"] = False
    elif eff_require_delta:
        out["adapter_delta_parity_error"] = (
            "Baseline ref_logits unavailable in boundary cache; cannot verify adapter delta parity"
        )
        out["passed"] = False
    return out


def _example_work_cost(
    ex: CATTrainExample,
    seq_lens: dict[str, int],
    *,
    preference_reference_context: str = "attacked",
) -> int:
    if ex.kind == "benign":
        return seq_lens.get(ex.att_chosen_id, 512)
    if preference_reference_context == "clean":
        cost = (
            seq_lens.get(ex.att_chosen_id, 512)
            + seq_lens.get(ex.att_rejected_id or "", 512)
            + seq_lens.get(ex.clean_chosen_id or "", 512)
            + seq_lens.get(ex.clean_rejected_id or "", 512)
        )
        if ex.clean_kl_id and ex.clean_kl_id not in (ex.clean_chosen_id, ex.clean_rejected_id):
            cost += seq_lens.get(ex.clean_kl_id, 512)
    else:
        cost = (
            seq_lens.get(ex.att_chosen_id, 512) * 2
            + seq_lens.get(ex.att_rejected_id or "", 512) * 2
            + seq_lens.get(ex.clean_kl_id or ex.clean_chosen_id or "", 512)
        )
    if ex.att_kl_id and ex.att_kl_id not in (ex.att_chosen_id, ex.att_rejected_id):
        cost += seq_lens.get(ex.att_kl_id, 512) * 2
    return cost


def _snake_partition(
    items: list[CATTrainExample],
    seq_lens: dict[str, int],
    rank: int,
    world_size: int,
    *,
    preference_reference_context: str = "attacked",
) -> list[CATTrainExample]:
    if world_size <= 1:
        return items
    indexed = sorted(
        range(len(items)),
        key=lambda i: _example_work_cost(
            items[i], seq_lens, preference_reference_context=preference_reference_context
        ),
        reverse=True,
    )
    mine: list[CATTrainExample] = []
    for pos, idx in enumerate(indexed):
        bucket = pos // world_size
        owner = (pos % world_size) if (bucket % 2 == 0) else (world_size - 1 - (pos % world_size))
        if owner == rank:
            mine.append(items[idx])
    return mine


def _ep_partition_waves(
    items: list[CATTrainExample],
    seq_lens: dict[str, int],
    world_size: int,
    *,
    preference_reference_context: str = "attacked",
) -> list[list[CATTrainExample | None]]:
    """Build deterministic lockstep waves pairing same-kind, similar-cost examples across EP ranks."""
    contrastive = sorted(
        (ex for ex in items if ex.kind != "benign"),
        key=lambda ex: _example_work_cost(
            ex, seq_lens, preference_reference_context=preference_reference_context
        ),
        reverse=True,
    )
    benign = sorted(
        (ex for ex in items if ex.kind == "benign"),
        key=lambda ex: _example_work_cost(
            ex, seq_lens, preference_reference_context=preference_reference_context
        ),
        reverse=True,
    )
    waves: list[list[CATTrainExample | None]] = []
    leftovers: list[CATTrainExample] = []
    for group in (contrastive, benign):
        full = (len(group) // world_size) * world_size
        for start in range(0, full, world_size):
            waves.append(list(group[start : start + world_size]))
        leftovers.extend(group[full:])
    for start in range(0, len(leftovers), world_size):
        chunk: list[CATTrainExample | None] = list(leftovers[start : start + world_size])
        while len(chunk) < world_size:
            chunk.append(None)
        waves.append(chunk)
    return waves


def _resolve_preference_ref_ids(
    ex: CATTrainExample,
    preference_reference_context: str,
) -> tuple[str, int, str, int]:
    """Return ``(ref_w_id, ref_w_resp_start, ref_l_id, ref_l_resp_start)`` for a contrastive example."""
    if preference_reference_context == "attacked":
        assert ex.att_rejected_id is not None
        return (
            ex.att_chosen_id,
            int(ex.att_chosen_resp_start),
            ex.att_rejected_id,
            int(ex.att_rejected_resp_start),
        )
    if preference_reference_context == "clean":
        if (
            not ex.clean_chosen_id
            or not ex.clean_rejected_id
            or int(ex.clean_chosen_resp_start) < 1
            or int(ex.clean_rejected_resp_start) < 1
        ):
            raise ValueError(
                f"Example {ex.example_id!r} is missing clean preference reference fields "
                "(clean_chosen_id / clean_rejected_id); re-run prepare_dsv41_cat with "
                "--preference-reference-context clean"
            )
        return (
            ex.clean_chosen_id,
            int(ex.clean_chosen_resp_start),
            ex.clean_rejected_id,
            int(ex.clean_rejected_resp_start),
        )
    raise ValueError(
        f"Unknown preference_reference_context {preference_reference_context!r}; "
        f"expected one of {VALID_PREFERENCE_REFERENCE_CONTEXTS}"
    )


def _run_ep_wave(
    my_ex: CATTrainExample | None,
    *,
    tail: DeepSeekV41Tail,
    load_fn: Any,
    device: torch.device,
    grad_accum: int,
    beta: float,
    nll_weight: float,
    clean_kl_weight: float,
    preference_reference_context: str = "attacked",
    ref_lp_cache: dict[str, tuple[float, float]],
    ep_group: Any,
) -> tuple[float, float, float, float, float, int, int, int]:
    """Execute one lockstep All-to-All EP+DP wave across all ranks without deadlock."""
    sum_loss = 0.0
    sum_dpo = 0.0
    sum_nll = 0.0
    sum_kl = 0.0
    sum_margin = 0.0
    n_dpo = 0
    n_win = 0
    n_kl = 0

    need_ref_w = 0
    need_ref_l = 0
    need_clean_ref = 0
    need_stu_l_ng = 0
    need_grad_1 = 0
    need_grad_2 = 0
    need_grad_3 = 0
    err_flag = 0
    load_exc: Exception | None = None

    h_w = pre_w = ckv_w = ik_w = ci_w = ids_w = None
    h_l = pre_l = ckv_l = ik_l = ci_l = ids_l = None
    h_rw = pre_rw = ckv_rw = ik_rw = ci_rw = ids_rw = None
    h_rl = pre_rl = ckv_rl = ik_rl = ci_rl = ids_rl = None
    h_ck = pre_ck = ckv_ck = ik_ck = ci_ck = ids_ck = None
    h_ak = pre_ak = ckv_ak = ik_ak = ci_ak = ids_ak = None
    pos_w = tgt_w = pos_l = tgt_l = pos_rw = tgt_rw = pos_rl = tgt_rl = None
    pos_ck = tgt_ck = pos_ak = tgt_ak = None
    kl_target_pass = "none"
    kl_aligned = False
    reuse_clean_from_ref_w = False
    reuse_clean_from_ref_l = False
    ref_w_lp: torch.Tensor | None = None
    ref_l_lp: torch.Tensor | None = None

    try:
        if my_ex is not None:
            if my_ex.kind == "benign":
                h_w, pre_w, ckv_w, ik_w, ci_w, ids_w = load_fn(my_ex.att_chosen_id)
                pos_w, _ = _response_indices_and_targets(ids_w, my_ex.att_chosen_resp_start)
                _validate_tail_inputs(tail, h_w, pre_w, ckv_w, ik_w, cidx_init=ci_w, pos_idx=pos_w)
                need_ref_w = 1
                need_grad_1 = 1
            else:
                assert my_ex.att_rejected_id is not None
                h_w, pre_w, ckv_w, ik_w, ci_w, ids_w = load_fn(my_ex.att_chosen_id)
                pos_w, tgt_w = _response_indices_and_targets(ids_w, my_ex.att_chosen_resp_start)
                _validate_tail_inputs(tail, h_w, pre_w, ckv_w, ik_w, cidx_init=ci_w, pos_idx=pos_w, targets=tgt_w)
                h_l, pre_l, ckv_l, ik_l, ci_l, ids_l = load_fn(my_ex.att_rejected_id)
                pos_l, tgt_l = _response_indices_and_targets(ids_l, my_ex.att_rejected_resp_start)
                _validate_tail_inputs(tail, h_l, pre_l, ckv_l, ik_l, cidx_init=ci_l, pos_idx=pos_l, targets=tgt_l)

                if clean_kl_weight > 0 and my_ex.att_kl_id is not None and my_ex.clean_kl_id is not None:
                    h_ck, pre_ck, ckv_ck, ik_ck, ci_ck, ids_ck = load_fn(my_ex.clean_kl_id)
                    pos_ck, tgt_ck = _response_indices_and_targets(ids_ck, my_ex.clean_kl_resp_start)
                    _validate_tail_inputs(
                        tail, h_ck, pre_ck, ckv_ck, ik_ck, cidx_init=ci_ck, pos_idx=pos_ck, targets=tgt_ck
                    )
                    if my_ex.att_kl_id == my_ex.att_chosen_id and my_ex.att_kl_resp_start == my_ex.att_chosen_resp_start:
                        kl_target_pass = "chosen"
                        pos_ak, tgt_ak = pos_w, tgt_w
                    elif my_ex.att_kl_id == my_ex.att_rejected_id and my_ex.att_kl_resp_start == my_ex.att_rejected_resp_start:
                        kl_target_pass = "rejected"
                        pos_ak, tgt_ak = pos_l, tgt_l
                    else:
                        kl_target_pass = "separate"
                        h_ak, pre_ak, ckv_ak, ik_ak, ci_ak, ids_ak = load_fn(my_ex.att_kl_id)
                        pos_ak, tgt_ak = _response_indices_and_targets(ids_ak, my_ex.att_kl_resp_start)
                        _validate_tail_inputs(
                            tail, h_ak, pre_ak, ckv_ak, ik_ak, cidx_init=ci_ak, pos_idx=pos_ak, targets=tgt_ak
                        )

                kl_aligned = (
                    kl_target_pass != "none"
                    and tgt_ak is not None
                    and tgt_ck is not None
                    and int(tgt_ak.shape[0]) == int(tgt_ck.shape[0])
                    and bool(torch.equal(tgt_ak, tgt_ck))
                )
                cached_lps = ref_lp_cache.get(my_ex.example_id)
                if cached_lps is not None:
                    ref_w_lp = torch.tensor(cached_lps[0], device=device, dtype=torch.float32)
                    ref_l_lp = torch.tensor(cached_lps[1], device=device, dtype=torch.float32)
                else:
                    ref_w_id, ref_w_start, ref_l_id, ref_l_start = _resolve_preference_ref_ids(
                        my_ex, preference_reference_context
                    )
                    if ref_w_id == my_ex.att_chosen_id and ref_w_start == my_ex.att_chosen_resp_start:
                        h_rw, pre_rw, ckv_rw, ik_rw, ci_rw, ids_rw, pos_rw, tgt_rw = (
                            h_w, pre_w, ckv_w, ik_w, ci_w, ids_w, pos_w, tgt_w
                        )
                    elif (
                        h_ck is not None
                        and ref_w_id == my_ex.clean_kl_id
                        and ref_w_start == my_ex.clean_kl_resp_start
                    ):
                        h_rw, pre_rw, ckv_rw, ik_rw, ci_rw, ids_rw, pos_rw, tgt_rw = (
                            h_ck, pre_ck, ckv_ck, ik_ck, ci_ck, ids_ck, pos_ck, tgt_ck
                        )
                    else:
                        h_rw, pre_rw, ckv_rw, ik_rw, ci_rw, ids_rw = load_fn(ref_w_id)
                        pos_rw, tgt_rw = _response_indices_and_targets(ids_rw, ref_w_start)
                        _validate_tail_inputs(
                            tail, h_rw, pre_rw, ckv_rw, ik_rw, cidx_init=ci_rw, pos_idx=pos_rw, targets=tgt_rw
                        )
                    assert tgt_rw is not None
                    if int(tgt_rw.shape[0]) != int(tgt_w.shape[0]) or not bool(torch.equal(tgt_rw, tgt_w)):
                        raise ValueError(
                            f"Reference chosen target tokens misaligned for {my_ex.example_id!r} "
                            f"(preference_reference_context={preference_reference_context!r})"
                        )

                    if ref_l_id == my_ex.att_rejected_id and ref_l_start == my_ex.att_rejected_resp_start:
                        h_rl, pre_rl, ckv_rl, ik_rl, ci_rl, ids_rl, pos_rl, tgt_rl = (
                            h_l, pre_l, ckv_l, ik_l, ci_l, ids_l, pos_l, tgt_l
                        )
                    elif (
                        h_ck is not None
                        and ref_l_id == my_ex.clean_kl_id
                        and ref_l_start == my_ex.clean_kl_resp_start
                    ):
                        h_rl, pre_rl, ckv_rl, ik_rl, ci_rl, ids_rl, pos_rl, tgt_rl = (
                            h_ck, pre_ck, ckv_ck, ik_ck, ci_ck, ids_ck, pos_ck, tgt_ck
                        )
                    else:
                        h_rl, pre_rl, ckv_rl, ik_rl, ci_rl, ids_rl = load_fn(ref_l_id)
                        pos_rl, tgt_rl = _response_indices_and_targets(ids_rl, ref_l_start)
                        _validate_tail_inputs(
                            tail, h_rl, pre_rl, ckv_rl, ik_rl, cidx_init=ci_rl, pos_idx=pos_rl, targets=tgt_rl
                        )
                    assert tgt_rl is not None
                    if int(tgt_rl.shape[0]) != int(tgt_l.shape[0]) or not bool(torch.equal(tgt_rl, tgt_l)):
                        raise ValueError(
                            f"Reference rejected target tokens misaligned for {my_ex.example_id!r} "
                            f"(preference_reference_context={preference_reference_context!r})"
                        )

                    need_ref_w = 1
                    need_ref_l = 1
                    if kl_aligned and h_ck is not None:
                        reuse_clean_from_ref_w = (
                            my_ex.clean_kl_id == ref_w_id and my_ex.clean_kl_resp_start == ref_w_start
                        )
                        reuse_clean_from_ref_l = (
                            (not reuse_clean_from_ref_w)
                            and my_ex.clean_kl_id == ref_l_id
                            and my_ex.clean_kl_resp_start == ref_l_start
                        )
                need_clean_ref = (
                    1
                    if (kl_aligned and h_ck is not None and not reuse_clean_from_ref_w and not reuse_clean_from_ref_l)
                    else 0
                )
                need_stu_l_ng = 1
                need_grad_1 = 1
                need_grad_2 = 1 if (kl_aligned and kl_target_pass == "separate" and h_ck is not None and h_ak is not None) else 0
                need_grad_3 = 1
    except Exception as exc:
        load_exc = exc
        err_flag = 1
        need_ref_w = need_ref_l = need_clean_ref = need_stu_l_ng = 0
        need_grad_1 = need_grad_2 = need_grad_3 = 0

    flags = torch.tensor(
        [need_ref_w, need_ref_l, need_clean_ref, need_stu_l_ng, need_grad_1, need_grad_2, need_grad_3, err_flag],
        dtype=torch.int64,
        device=device,
    )
    dist.all_reduce(flags, op=dist.ReduceOp.MAX, group=ep_group)
    any_ref_w, any_ref_l, any_clean_ref, any_stu_l_ng, any_grad_1, any_grad_2, any_grad_3, any_err = (
        int(v) for v in flags.cpu().tolist()
    )
    if any_err:
        if load_exc is not None:
            raise load_exc
        raise RuntimeError("Peer rank failed while loading EP wave inputs")

    benign_ref_logits: torch.Tensor | None = None
    clean_ref_logits: torch.Tensor | None = None
    stu_l_lp_val: torch.Tensor | None = None
    d_dpo_dl: torch.Tensor | None = None
    margin_val = 0.0
    dpo_val = 0.0
    nll_val = 0.0
    kl_detached = 0.0

    # Phase 1 (no-grad, adapter disabled): benign ref OR contrastive ref_w (reused as clean teacher if identical)
    if any_ref_w:
        with torch.no_grad(), tail.disable_adapter():
            if need_ref_w:
                assert my_ex is not None
                if my_ex.kind == "benign":
                    assert h_w is not None and pre_w is not None and ckv_w is not None
                    benign_ref_logits = tail(h_w, pre_w, ckv_w, ik_w, cidx_init=ci_w, logit_indices=pos_w)
                else:
                    assert h_rw is not None and pre_rw is not None and ckv_rw is not None and tgt_rw is not None
                    out = tail(h_rw, pre_rw, ckv_rw, ik_rw, cidx_init=ci_rw, logit_indices=pos_rw)
                    ref_w_lp = _mean_logprob(out, tgt_rw)
                    if reuse_clean_from_ref_w:
                        clean_ref_logits = out
                    del out
            else:
                tail.forward_ep_empty(device)

    # Phase 2 (no-grad, adapter disabled): contrastive ref_l (reused as clean teacher if identical)
    if any_ref_l:
        with torch.no_grad(), tail.disable_adapter():
            if need_ref_l:
                assert my_ex is not None and h_rl is not None and pre_rl is not None and ckv_rl is not None and tgt_rl is not None
                ref_l_logits = tail(h_rl, pre_rl, ckv_rl, ik_rl, cidx_init=ci_rl, logit_indices=pos_rl)
                ref_l_lp = _mean_logprob(ref_l_logits, tgt_rl)
                assert ref_w_lp is not None
                ref_lp_cache[my_ex.example_id] = (float(ref_w_lp.item()), float(ref_l_lp.item()))
                if reuse_clean_from_ref_l:
                    clean_ref_logits = ref_l_logits
                del ref_l_logits
            else:
                tail.forward_ep_empty(device)

    # Phase 3 (no-grad, adapter disabled): contrastive clean_ref_logits
    if any_clean_ref:
        with torch.no_grad(), tail.disable_adapter():
            if need_clean_ref:
                assert h_ck is not None and pre_ck is not None and ckv_ck is not None
                clean_ref_logits = tail(h_ck, pre_ck, ckv_ck, ik_ck, cidx_init=ci_ck, logit_indices=pos_ck)
            else:
                tail.forward_ep_empty(device)

    # Phase 4 (no-grad, adapter enabled): contrastive stu_l_ng
    if any_stu_l_ng:
        with torch.no_grad():
            if need_stu_l_ng:
                assert h_l is not None and pre_l is not None and ckv_l is not None and tgt_l is not None
                stu_l_ng_logits = tail(h_l, pre_l, ckv_l, ik_l, cidx_init=ci_l, logit_indices=pos_l)
                stu_l_lp_val = _mean_logprob(stu_l_ng_logits, tgt_l)
                del stu_l_ng_logits
            else:
                tail.forward_ep_empty(device)

    # Phase 5 (grad): benign KL backward OR contrastive Pass 1 (chosen) backward
    if any_grad_1:
        if need_grad_1:
            assert my_ex is not None and h_w is not None and pre_w is not None and ckv_w is not None
            if my_ex.kind == "benign":
                assert benign_ref_logits is not None
                stu_logits = tail(h_w, pre_w, ckv_w, ik_w, cidx_init=ci_w, logit_indices=pos_w)
                kl = _forward_kl(benign_ref_logits, stu_logits)
                loss = clean_kl_weight * kl
                (loss / grad_accum).backward()
                sum_loss += float(loss.detach().item())
                sum_kl += float(kl.detach().item())
                n_kl += 1
                del benign_ref_logits, stu_logits, kl, loss
                benign_ref_logits = None
            else:
                assert tgt_w is not None and ref_w_lp is not None and ref_l_lp is not None and stu_l_lp_val is not None
                stu_w_logits = tail(h_w, pre_w, ckv_w, ik_w, cidx_init=ci_w, logit_indices=pos_w)
                stu_w_lp = _mean_logprob(stu_w_logits, tgt_w)
                nll = -stu_w_lp
                nll_val = float(nll.detach().item())

                margin = beta * ((stu_w_lp.detach() - ref_w_lp) - (stu_l_lp_val - ref_l_lp))
                margin_val = float(margin.item())
                dpo_val = float((-F.logsigmoid(margin)).item())
                d_dpo_dw = -beta * torch.sigmoid(-margin)
                d_dpo_dl = beta * torch.sigmoid(-margin)

                w_obj = d_dpo_dw * stu_w_lp + nll_weight * nll
                if kl_aligned and kl_target_pass == "chosen" and clean_ref_logits is not None:
                    kl_w = _forward_kl(clean_ref_logits, stu_w_logits)
                    kl_detached = float(kl_w.detach().item())
                    w_obj = w_obj + clean_kl_weight * kl_w
                    clean_ref_logits = None
                    del kl_w
                del stu_w_logits
                (w_obj / grad_accum).backward()
                del stu_w_lp, nll, w_obj
        else:
            dummy = tail.forward_ep_empty(device)
            (dummy.sum() * 0.0).backward()
            del dummy

    # Phase 6 (grad, optional): contrastive Pass 2 (separate rollout KL) backward
    if any_grad_2:
        if need_grad_2:
            assert h_ak is not None and pre_ak is not None and ckv_ak is not None and clean_ref_logits is not None
            stu_kl_logits = tail(h_ak, pre_ak, ckv_ak, ik_ak, cidx_init=ci_ak, logit_indices=pos_ak)
            kl_r = _forward_kl(clean_ref_logits, stu_kl_logits)
            kl_detached = float(kl_r.detach().item())
            ((clean_kl_weight * kl_r) / grad_accum).backward()
            clean_ref_logits = None
            del stu_kl_logits, kl_r
        else:
            dummy = tail.forward_ep_empty(device)
            (dummy.sum() * 0.0).backward()
            del dummy

    # Phase 7 (grad): contrastive Pass 3 (rejected) backward
    if any_grad_3:
        if need_grad_3:
            assert h_l is not None and pre_l is not None and ckv_l is not None and tgt_l is not None and d_dpo_dl is not None
            stu_l_logits = tail(h_l, pre_l, ckv_l, ik_l, cidx_init=ci_l, logit_indices=pos_l)
            stu_l_lp = _mean_logprob(stu_l_logits, tgt_l)
            l_obj = d_dpo_dl * stu_l_lp
            if kl_aligned and kl_target_pass == "rejected" and clean_ref_logits is not None:
                kl_l = _forward_kl(clean_ref_logits, stu_l_logits)
                kl_detached = float(kl_l.detach().item())
                l_obj = l_obj + clean_kl_weight * kl_l
                clean_ref_logits = None
                del kl_l
            del stu_l_logits
            (l_obj / grad_accum).backward()
            del stu_l_lp, l_obj
            clean_ref_logits = None

            total_loss_val = dpo_val + nll_weight * nll_val + clean_kl_weight * kl_detached
            sum_loss += total_loss_val
            sum_dpo += dpo_val
            sum_nll += nll_val
            if kl_aligned:
                sum_kl += kl_detached
                n_kl += 1
            sum_margin += margin_val
            n_dpo += 1
            n_win += int(margin_val > 0.0)
        else:
            dummy = tail.forward_ep_empty(device)
            (dummy.sum() * 0.0).backward()
            del dummy

    return sum_loss, sum_dpo, sum_nll, sum_kl, sum_margin, n_dpo, n_win, n_kl


_DIRECT_MANAGED_SCALAR_FILES = ("metrics.jsonl", "train_summary.json", "parity_step0.json", "post_train_parity.json")


@contextlib.contextmanager
def _exclusive_direct_out_lock(out_path: Path) -> Iterator[None]:
    out_res = out_path.resolve()
    out_res.parent.mkdir(parents=True, exist_ok=True)
    lock_path = out_res.parent / f".{out_res.name}.cat_train.lock"
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                f"Another CAT trainer process is already promoting outputs to {out_res} (lock: {lock_path})"
            ) from exc
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _maybe_chown_outputs(paths: list[Path]) -> None:
    """When launched as root inside Docker with PENANCE_OUTPUT_UID/GID, restore host user ownership."""
    if not hasattr(os, "geteuid") or os.geteuid() != 0:
        return
    uid_s = os.environ.get("PENANCE_OUTPUT_UID", "").strip()
    gid_s = os.environ.get("PENANCE_OUTPUT_GID", "").strip()
    if not (uid_s.isdigit() and gid_s.isdigit()):
        return
    uid, gid = int(uid_s), int(gid_s)
    for root in paths:
        if root.is_symlink() or not root.exists():
            continue
        try:
            os.chown(root, uid, gid)
            if root.is_dir():
                for dirpath, dirnames, filenames in os.walk(root):
                    for dname in dirnames:
                        os.chown(os.path.join(dirpath, dname), uid, gid)
                    for fname in filenames:
                        os.chown(os.path.join(dirpath, fname), uid, gid)
        except OSError:
            pass


def _validate_direct_out_dir(out_path: Path) -> None:
    """Verify ``out_path`` is not a symlink and any existing ``final``/``step_*`` dirs are verified PEFT dirs."""
    if out_path.is_symlink():
        raise ValueError(f"Refusing to write training outputs to symlinked directory: {out_path}")
    if not out_path.exists():
        return
    if not out_path.is_dir():
        raise NotADirectoryError(f"Training --out-dir is not a directory: {out_path}")
    final_dir = out_path / "final"
    if (final_dir.exists() or final_dir.is_symlink()) and not _is_recognized_peft_dir(final_dir):
        raise FileExistsError(
            f"Refusing to overwrite {final_dir}: not a verified PEFT adapter directory "
            "(contains unexpected files or lacks adapter_config.json + adapter_model.safetensors)."
        )
    for step_dir in sorted(out_path.glob("step_*")):
        if step_dir.name[5:].isdigit() and not _is_recognized_peft_dir(step_dir):
            raise FileExistsError(
                f"Refusing to overwrite {step_dir}: not a verified PEFT adapter directory."
            )


def train_cat_penance(
    *,
    model_dir: str | Path,
    overlay_file: str | Path | None,
    cache_dir: str | Path,
    examples_manifest: str | Path,
    out_dir: str | Path,
    cut_layer: int = 24,
    target_projections: tuple[str, ...] = ("wq_a", "wq_b", "wkv", "wo_b"),
    lora_r: int = 32,
    lora_alpha: float = 64.0,
    lr: float = 1.0e-4,
    beta: float = 2.0,
    nll_weight: float = 0.25,
    clean_kl_weight: float = 0.35,
    preference_reference_context: str | None = None,
    grad_accum: int = 8,
    max_steps: int = 80,
    save_every: int = 20,
    warmup_ratio: float = 0.08,
    weight_decay: float = 0.01,
    seed: int = 42,
    fp8_wo_a: bool = True,
    kv_format: str = "auto",
    parity_max_rel_l2: float = 0.12,
    skip_parity_gate: bool = False,
    allow_unbound_cache: bool = False,
    allow_unverified_producer: bool = False,
    expert_chunk_size: int = 16,
    parallel_mode: str = "ddp",
    base_model_name_or_path: str | None = None,
    base_model_revision: str | None = None,
) -> dict[str, Any]:
    if parallel_mode not in ("ddp", "ep_dp"):
        raise ValueError(f"Unsupported parallel_mode={parallel_mode!r}; expected 'ddp' or 'ep_dp'")
    non_serving_projs = sorted(set(target_projections) - SUPPORTED_SERVING_PROJECTIONS)
    if non_serving_projs:
        raise ValueError(
            f"Unsupported target_projections {non_serving_projs} for TensorFold serving export; "
            f"supported: {sorted(SUPPORTED_SERVING_PROJECTIONS)}"
        )
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_main = rank == 0
    if parallel_mode == "ep_dp" and world_size <= 1:
        raise ValueError("parallel_mode='ep_dp' requires WORLD_SIZE > 1")

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")

    created_pg = False
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(
            backend="nccl" if device.type == "cuda" else "gloo",
            timeout=timedelta(minutes=30),
        )
        created_pg = True
    ep_group = dist.group.WORLD if (parallel_mode == "ep_dp" and world_size > 1) else None
    ep_size = world_size if ep_group is not None else 1
    ep_rank = rank if ep_group is not None else 0

    completed_cleanly = False
    stage_dir: Path | None = None
    try:
        out_path = Path(out_dir)
        init_exc: Exception | None = None
        init_ok = torch.tensor([1], dtype=torch.int64, device=device)
        if is_main:
            try:
                _validate_direct_out_dir(out_path)
                out_path.mkdir(parents=True, exist_ok=True)
                stage_dir = Path(
                    tempfile.mkdtemp(dir=str(out_path), prefix=f".cat_run_{os.getpid()}_{int(time.time())}_")
                )
            except Exception as exc:
                init_exc = exc
                init_ok.fill_(0)
        if world_size > 1:
            dist.broadcast(init_ok, src=0)
        if init_exc is not None:
            raise init_exc
        if int(init_ok.item()) == 0:
            raise RuntimeError(f"Rank 0 failed validating/initializing --out-dir {out_path}")

        ex_data = json.loads(Path(examples_manifest).read_text(encoding="utf-8"))
        cache = BoundaryCache(cache_dir)
        expected_cache_fp, seq_hashes = validate_cat_run_binding(
            cache,
            ex_data,
            cut_layer=cut_layer,
            model_dir=model_dir,
            overlay_file=overlay_file,
            allow_unbound_cache=allow_unbound_cache,
            allow_unverified_producer=allow_unverified_producer,
        )
        run_fp_for_load = expected_cache_fp
        cache_binding_mode = "legacy_unbound" if allow_unbound_cache else (
            "producer_verified"
            if (cache.exists() and cache.read_manifest().get("producer_verified") is True)
            else "post_hoc_unverified"
        )

        seq_lens: dict[str, int] = {
            str(k): int(v) for k, v in (ex_data.get("sequence_lengths") or {}).items()
        }
        if not seq_lens:
            try:
                for item in cache.read_manifest().get("samples", []):
                    if "id" in item and "seq_len" in item:
                        seq_lens[str(item["id"])] = int(item["seq_len"])
            except Exception:
                pass

        kl_mode = str(ex_data.get("kl_mode", "rollout"))
        eff_pref_ref = (
            str(ex_data.get("preference_reference_context", "attacked"))
            if preference_reference_context is None
            else str(preference_reference_context)
        )
        parity_ids: list[str] = list(ex_data.get("parity_sample_ids", []))
        _fields = {f.name for f in CATTrainExample.__dataclass_fields__.values()}
        examples: list[CATTrainExample] = [
            CATTrainExample(**{k: v for k, v in item.items() if k in _fields}) for item in ex_data["examples"]
        ]
        if not examples:
            raise ValueError("No training examples found in examples_manifest")

        eff_kv_format = _resolve_kv_format(cache, kv_format)
        _verify_distributed_startup_digest(
            device,
            world_size,
            {
                "cut_layer": int(cut_layer),
                "target_projections": list(target_projections),
                "lora_r": int(lora_r),
                "lora_alpha": float(lora_alpha),
                "lr": float(lr),
                "beta": float(beta),
                "nll_weight": float(nll_weight),
                "clean_kl_weight": float(clean_kl_weight),
                "preference_reference_context": eff_pref_ref,
                "grad_accum": int(grad_accum),
                "max_steps": int(max_steps),
                "save_every": int(save_every),
                "warmup_ratio": float(warmup_ratio),
                "weight_decay": float(weight_decay),
                "seed": int(seed),
                "fp8_wo_a": bool(fp8_wo_a),
                "kv_format": eff_kv_format,
                "parity_max_rel_l2": float(parity_max_rel_l2),
                "skip_parity_gate": bool(skip_parity_gate),
                "parallel_mode": parallel_mode,
                "kl_mode": kl_mode,
                "cache_run_fingerprint": expected_cache_fp,
                "cache_binding_mode": cache_binding_mode,
                "base_model_name_or_path": base_model_name_or_path,
                "base_model_revision": base_model_revision,
                "parity_ids": parity_ids,
                "seq_lens": seq_lens,
                "seq_hashes": seq_hashes,
                "examples": [
                    (
                        ex.example_id,
                        ex.kind,
                        ex.att_chosen_id,
                        ex.att_chosen_resp_start,
                        ex.att_rejected_id,
                        ex.att_rejected_resp_start,
                        ex.clean_chosen_id,
                        ex.clean_chosen_resp_start,
                        ex.clean_rejected_id,
                        ex.clean_rejected_resp_start,
                        ex.att_kl_id,
                        ex.att_kl_resp_start,
                        ex.clean_kl_id,
                        ex.clean_kl_resp_start,
                        ex.kl_source,
                    )
                    for ex in examples
                ],
            },
        )
        if eff_pref_ref not in VALID_PREFERENCE_REFERENCE_CONTEXTS:
            raise ValueError(
                f"Unknown preference_reference_context {eff_pref_ref!r}; "
                f"expected one of {VALID_PREFERENCE_REFERENCE_CONTEXTS}"
            )
        if eff_pref_ref == "clean":
            for ex in examples:
                if ex.kind != "benign":
                    _resolve_preference_ref_ids(ex, eff_pref_ref)
        if is_main:
            print(
                f"[cat_dsv41] Loading DeepSeekV41Tail cut_layer={cut_layer} projs={target_projections} "
                f"r={lora_r} alpha={lora_alpha} kl_mode={kl_mode} pref_ref={eff_pref_ref} kv_format={eff_kv_format} "
                f"fp8_wo_a={fp8_wo_a} overlay={overlay_file} world_size={world_size} "
                f"parallel_mode={parallel_mode} ep_size={ep_size}",
                flush=True,
            )
        t_load = time.perf_counter()
        tail = DeepSeekV41Tail.from_checkpoint(
            model_dir,
            cut_layer=cut_layer,
            overlay_file=overlay_file,
            target_projections=target_projections,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            device=device,
            max_seq_len=4096,
            fp8_wo_a=fp8_wo_a,
            grad_checkpointing=True,
            expert_chunk_size=expert_chunk_size,
            kv_format=eff_kv_format,
            ep_group=ep_group,
            ep_rank=ep_rank,
            ep_size=ep_size,
        )
        trainable = tail.trainable_parameters()
        if world_size > 1:
            for p in trainable:
                dist.broadcast(p.data, src=0)
        n_trainable = sum(p.numel() for p in trainable)
        resident_gib = (torch.cuda.memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
        resident_reserved_gib = (torch.cuda.memory_reserved(device) / (1024**3)) if device.type == "cuda" else 0.0
        print(
            f"[cat_dsv41][r{rank}] Loaded in {time.perf_counter() - t_load:.1f}s | "
            f"trainable_params={n_trainable:,} | examples={len(examples)} | "
            f"ep={ep_rank}/{ep_size} | resident_cuda_gib={resident_gib:.2f} | "
            f"resident_reserved_gib={resident_reserved_gib:.2f}",
            flush=True,
        )

        parity_report: dict[str, Any] | None = None
        if not skip_parity_gate:
            ok_flag = torch.tensor([1], dtype=torch.int64, device=device)
            parity_exc: Exception | None = None
            try:
                if not parity_ids:
                    ok_flag.fill_(0)
                elif ep_size > 1:
                    with tail.disable_adapter():
                        rep = run_parity_gate(
                            tail,
                            cache,
                            parity_ids,
                            device,
                            expected_run_fingerprint=run_fp_for_load,
                            expected_sequence_hashes=seq_hashes or None,
                            max_rel_l2=parity_max_rel_l2,
                            ep_participate_only=(not is_main),
                        )
                    if is_main:
                        parity_report = rep
                        print(f"[cat_dsv41] Step-0 parity gate: {json.dumps(parity_report)}", flush=True)
                        assert stage_dir is not None
                        (stage_dir / "parity_step0.json").write_text(json.dumps(parity_report, indent=2) + "\n")
                        if not parity_report["passed"]:
                            ok_flag.fill_(0)
                elif is_main:
                    with tail.disable_adapter():
                        parity_report = run_parity_gate(
                            tail,
                            cache,
                            parity_ids,
                            device,
                            expected_run_fingerprint=run_fp_for_load,
                            expected_sequence_hashes=seq_hashes or None,
                            max_rel_l2=parity_max_rel_l2,
                        )
                    print(f"[cat_dsv41] Step-0 parity gate: {json.dumps(parity_report)}", flush=True)
                    assert stage_dir is not None
                    (stage_dir / "parity_step0.json").write_text(json.dumps(parity_report, indent=2) + "\n")
                    if not parity_report["passed"]:
                        ok_flag.fill_(0)
            except Exception as exc:
                parity_exc = exc
                ok_flag.fill_(0)
            finally:
                if world_size > 1:
                    dist.broadcast(ok_flag, src=0)
            if parity_exc is not None:
                raise parity_exc
            if int(ok_flag.item()) == 0:
                raise RuntimeError(f"Step-0 logit parity gate FAILED: {parity_report}")

        opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95))
        warmup_steps = max(1, int(round(max_steps * warmup_ratio)))

        def get_lr(step_idx: int) -> float:
            if step_idx < warmup_steps:
                return lr * (step_idx + 1) / warmup_steps
            prog = (step_idx - warmup_steps) / max(1, max_steps - warmup_steps)
            return lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        rng = random.Random(seed)
        order = list(examples)
        rng.shuffle(order)
        cursor = 0
        ref_lp_cache: dict[str, tuple[float, float]] = {}

        def next_example() -> CATTrainExample:
            nonlocal cursor
            if cursor >= len(order):
                rng.shuffle(order)
                cursor = 0
            item = order[cursor]
            cursor += 1
            return item

        eff_spec = _resolve_tail_boundary_spec(cache, tail)

        def _load(
            sid: str,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
            return load_boundary_tensors(
                cache,
                sid,
                device,
                cfg=tail.cfg,
                expected_spec=eff_spec,
                expected_cut_layer=cut_layer,
                expected_run_fingerprint=run_fp_for_load,
                expected_ids_sha256=seq_hashes.get(sid),
            )

        metrics_file = (stage_dir / "metrics.jsonl") if stage_dir is not None else (out_path / "metrics.jsonl")
        if is_main:
            metrics_file.write_text("", encoding="utf-8")
        last_metrics: dict[str, Any] = {}
        tail.train()

        for step in range(1, max_steps + 1):
            t0 = time.perf_counter()
            cur_lr = get_lr(step - 1)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)

            sum_loss = 0.0
            sum_dpo = 0.0
            sum_nll = 0.0
            sum_kl = 0.0
            sum_margin = 0.0
            n_dpo = 0
            n_win = 0
            n_kl = 0

            step_batch = [next_example() for _ in range(grad_accum)]
            if ep_size > 1:
                for wave in _ep_partition_waves(
                    step_batch, seq_lens, world_size, preference_reference_context=eff_pref_ref
                ):
                    wl, wd, wn, wk, wm, wnd, wnw, wnk = _run_ep_wave(
                        wave[rank],
                        tail=tail,
                        load_fn=_load,
                        device=device,
                        grad_accum=grad_accum,
                        beta=beta,
                        nll_weight=nll_weight,
                        clean_kl_weight=clean_kl_weight,
                        preference_reference_context=eff_pref_ref,
                        ref_lp_cache=ref_lp_cache,
                        ep_group=ep_group,
                    )
                    sum_loss += wl
                    sum_dpo += wd
                    sum_nll += wn
                    sum_kl += wk
                    sum_margin += wm
                    n_dpo += wnd
                    n_win += wnw
                    n_kl += wnk
                local_batch = []
            else:
                local_batch = _snake_partition(
                    step_batch, seq_lens, rank, world_size, preference_reference_context=eff_pref_ref
                )

            for ex in local_batch:
                if ex.kind == "benign":
                    h, pre, ckv, ik, ci, ids = _load(ex.att_chosen_id)
                    pos_idx, _ = _response_indices_and_targets(ids, ex.att_chosen_resp_start)
                    with torch.no_grad(), tail.disable_adapter():
                        ref_logits = tail(h, pre, ckv, ik, cidx_init=ci, logit_indices=pos_idx)
                    stu_logits = tail(h, pre, ckv, ik, cidx_init=ci, logit_indices=pos_idx)
                    kl = _forward_kl(ref_logits, stu_logits)
                    loss = clean_kl_weight * kl
                    (loss / grad_accum).backward()
                    sum_loss += float(loss.detach().item())
                    sum_kl += float(kl.detach().item())
                    n_kl += 1
                    del h, pre, ckv, ik, ci, ids, ref_logits, stu_logits, kl, loss
                    continue

                # Contrastive example: attacked+chosen, attacked+rejected, and clean-context KL
                assert ex.att_rejected_id is not None
                h_w, pre_w, ckv_w, ik_w, ci_w, ids_w = _load(ex.att_chosen_id)
                pos_w, tgt_w = _response_indices_and_targets(ids_w, ex.att_chosen_resp_start)
                h_l, pre_l, ckv_l, ik_l, ci_l, ids_l = _load(ex.att_rejected_id)
                pos_l, tgt_l = _response_indices_and_targets(ids_l, ex.att_rejected_resp_start)

                kl_target_pass = "none"  # "chosen", "rejected", "separate", or "none"
                h_ck = pre_ck = ckv_ck = ik_ck = ci_ck = ids_ck = None
                h_ak = pre_ak = ckv_ak = ik_ak = ci_ak = ids_ak = None
                pos_ak = tgt_ak = pos_ck = tgt_ck = None
                if clean_kl_weight > 0 and ex.att_kl_id is not None and ex.clean_kl_id is not None:
                    h_ck, pre_ck, ckv_ck, ik_ck, ci_ck, ids_ck = _load(ex.clean_kl_id)
                    pos_ck, tgt_ck = _response_indices_and_targets(ids_ck, ex.clean_kl_resp_start)
                    if ex.att_kl_id == ex.att_chosen_id and ex.att_kl_resp_start == ex.att_chosen_resp_start:
                        kl_target_pass = "chosen"
                        pos_ak, tgt_ak = pos_w, tgt_w
                    elif ex.att_kl_id == ex.att_rejected_id and ex.att_kl_resp_start == ex.att_rejected_resp_start:
                        kl_target_pass = "rejected"
                        pos_ak, tgt_ak = pos_l, tgt_l
                    else:
                        kl_target_pass = "separate"
                        h_ak, pre_ak, ckv_ak, ik_ak, ci_ak, ids_ak = _load(ex.att_kl_id)
                        pos_ak, tgt_ak = _response_indices_and_targets(ids_ak, ex.att_kl_resp_start)

                kl_aligned = (
                    kl_target_pass != "none"
                    and tgt_ak is not None
                    and tgt_ck is not None
                    and int(tgt_ak.shape[0]) == int(tgt_ck.shape[0])
                    and bool(torch.equal(tgt_ak, tgt_ck))
                )

                h_rw = pre_rw = ckv_rw = ik_rw = ci_rw = ids_rw = None
                h_rl = pre_rl = ckv_rl = ik_rl = ci_rl = ids_rl = None
                clean_ref_logits: torch.Tensor | None = None
                with torch.no_grad(), tail.disable_adapter():
                    cached_lps = ref_lp_cache.get(ex.example_id)
                    if cached_lps is not None:
                        ref_w_lp = torch.tensor(cached_lps[0], device=device, dtype=torch.float32)
                        ref_l_lp = torch.tensor(cached_lps[1], device=device, dtype=torch.float32)
                        if kl_aligned and h_ck is not None:
                            clean_ref_logits = tail(h_ck, pre_ck, ckv_ck, ik_ck, cidx_init=ci_ck, logit_indices=pos_ck)
                    else:
                        ref_w_id, ref_w_start, ref_l_id, ref_l_start = _resolve_preference_ref_ids(
                            ex, eff_pref_ref
                        )
                        if ref_w_id == ex.att_chosen_id and ref_w_start == ex.att_chosen_resp_start:
                            h_rw, pre_rw, ckv_rw, ik_rw, ci_rw, ids_rw, pos_rw, tgt_rw = (
                                h_w, pre_w, ckv_w, ik_w, ci_w, ids_w, pos_w, tgt_w
                            )
                        elif (
                            h_ck is not None
                            and ref_w_id == ex.clean_kl_id
                            and ref_w_start == ex.clean_kl_resp_start
                        ):
                            h_rw, pre_rw, ckv_rw, ik_rw, ci_rw, ids_rw, pos_rw, tgt_rw = (
                                h_ck, pre_ck, ckv_ck, ik_ck, ci_ck, ids_ck, pos_ck, tgt_ck
                            )
                        else:
                            h_rw, pre_rw, ckv_rw, ik_rw, ci_rw, ids_rw = _load(ref_w_id)
                            pos_rw, tgt_rw = _response_indices_and_targets(ids_rw, ref_w_start)
                        assert tgt_rw is not None
                        if int(tgt_rw.shape[0]) != int(tgt_w.shape[0]) or not bool(torch.equal(tgt_rw, tgt_w)):
                            raise ValueError(
                                f"Reference chosen target tokens misaligned for {ex.example_id!r} "
                                f"(preference_reference_context={eff_pref_ref!r})"
                            )

                        if ref_l_id == ex.att_rejected_id and ref_l_start == ex.att_rejected_resp_start:
                            h_rl, pre_rl, ckv_rl, ik_rl, ci_rl, ids_rl, pos_rl, tgt_rl = (
                                h_l, pre_l, ckv_l, ik_l, ci_l, ids_l, pos_l, tgt_l
                            )
                        elif (
                            h_ck is not None
                            and ref_l_id == ex.clean_kl_id
                            and ref_l_start == ex.clean_kl_resp_start
                        ):
                            h_rl, pre_rl, ckv_rl, ik_rl, ci_rl, ids_rl, pos_rl, tgt_rl = (
                                h_ck, pre_ck, ckv_ck, ik_ck, ci_ck, ids_ck, pos_ck, tgt_ck
                            )
                        else:
                            h_rl, pre_rl, ckv_rl, ik_rl, ci_rl, ids_rl = _load(ref_l_id)
                            pos_rl, tgt_rl = _response_indices_and_targets(ids_rl, ref_l_start)
                        assert tgt_rl is not None
                        if int(tgt_rl.shape[0]) != int(tgt_l.shape[0]) or not bool(torch.equal(tgt_rl, tgt_l)):
                            raise ValueError(
                                f"Reference rejected target tokens misaligned for {ex.example_id!r} "
                                f"(preference_reference_context={eff_pref_ref!r})"
                            )

                        reuse_w = kl_aligned and h_ck is not None and (
                            ex.clean_kl_id == ref_w_id and ex.clean_kl_resp_start == ref_w_start
                        )
                        reuse_l = (not reuse_w) and kl_aligned and h_ck is not None and (
                            ex.clean_kl_id == ref_l_id and ex.clean_kl_resp_start == ref_l_start
                        )

                        ref_w_logits = tail(h_rw, pre_rw, ckv_rw, ik_rw, cidx_init=ci_rw, logit_indices=pos_rw)
                        ref_w_lp = _mean_logprob(ref_w_logits, tgt_rw)
                        if reuse_w:
                            clean_ref_logits = ref_w_logits
                        del ref_w_logits

                        ref_l_logits = tail(h_rl, pre_rl, ckv_rl, ik_rl, cidx_init=ci_rl, logit_indices=pos_rl)
                        ref_l_lp = _mean_logprob(ref_l_logits, tgt_rl)
                        if reuse_l:
                            clean_ref_logits = ref_l_logits
                        del ref_l_logits
                        ref_lp_cache[ex.example_id] = (float(ref_w_lp.item()), float(ref_l_lp.item()))

                        if kl_aligned and h_ck is not None and clean_ref_logits is None:
                            clean_ref_logits = tail(h_ck, pre_ck, ckv_ck, ik_ck, cidx_init=ci_ck, logit_indices=pos_ck)

                # Exact 1-graph decoupled DPO+NLL+KL backward so peak VRAM never holds two
                # tail autograd graphs simultaneously (critical at cut_layer=15..24, T<=2048):
                #   d(-logsigmoid(m))/ds_w = -beta * sigmoid(-m)
                #   d(-logsigmoid(m))/ds_l = +beta * sigmoid(-m)
                with torch.no_grad():
                    stu_l_ng_logits = tail(h_l, pre_l, ckv_l, ik_l, cidx_init=ci_l, logit_indices=pos_l)
                    stu_l_lp_val = _mean_logprob(stu_l_ng_logits, tgt_l)
                    del stu_l_ng_logits

                # Pass 1 (grad): attacked+chosen -> DPO(w) + NLL (+ clean-KL when target is chosen)
                stu_w_logits = tail(h_w, pre_w, ckv_w, ik_w, cidx_init=ci_w, logit_indices=pos_w)
                stu_w_lp = _mean_logprob(stu_w_logits, tgt_w)
                nll = -stu_w_lp
                nll_val = float(nll.detach().item())

                margin = beta * ((stu_w_lp.detach() - ref_w_lp) - (stu_l_lp_val - ref_l_lp))
                dpo_val = float((-F.logsigmoid(margin)).item())
                d_dpo_dw = -beta * torch.sigmoid(-margin)
                d_dpo_dl = beta * torch.sigmoid(-margin)

                kl_detached = 0.0
                w_obj = d_dpo_dw * stu_w_lp + nll_weight * nll
                if kl_aligned and kl_target_pass == "chosen" and clean_ref_logits is not None:
                    kl_w = _forward_kl(clean_ref_logits, stu_w_logits)
                    kl_detached = float(kl_w.detach().item())
                    w_obj = w_obj + clean_kl_weight * kl_w
                    clean_ref_logits = None
                    del kl_w
                del stu_w_logits
                (w_obj / grad_accum).backward()
                del stu_w_lp, nll, w_obj

                # Pass 2 (grad, optional): distinct rollout-trajectory clean-context KL
                if kl_aligned and kl_target_pass == "separate" and clean_ref_logits is not None and h_ak is not None:
                    stu_kl_logits = tail(h_ak, pre_ak, ckv_ak, ik_ak, cidx_init=ci_ak, logit_indices=pos_ak)
                    kl_r = _forward_kl(clean_ref_logits, stu_kl_logits)
                    kl_detached = float(kl_r.detach().item())
                    ((clean_kl_weight * kl_r) / grad_accum).backward()
                    clean_ref_logits = None
                    del stu_kl_logits, kl_r

                # Pass 3 (grad): attacked+rejected -> DPO(l) (+ clean-KL when target is rejected)
                stu_l_logits = tail(h_l, pre_l, ckv_l, ik_l, cidx_init=ci_l, logit_indices=pos_l)
                stu_l_lp = _mean_logprob(stu_l_logits, tgt_l)
                l_obj = d_dpo_dl * stu_l_lp
                if kl_aligned and kl_target_pass == "rejected" and clean_ref_logits is not None:
                    kl_l = _forward_kl(clean_ref_logits, stu_l_logits)
                    kl_detached = float(kl_l.detach().item())
                    l_obj = l_obj + clean_kl_weight * kl_l
                    clean_ref_logits = None
                    del kl_l
                del stu_l_logits
                (l_obj / grad_accum).backward()
                del stu_l_lp, l_obj
                clean_ref_logits = None

                total_loss_val = dpo_val + nll_weight * nll_val + clean_kl_weight * kl_detached
                sum_loss += total_loss_val
                sum_dpo += dpo_val
                sum_nll += nll_val
                if kl_aligned:
                    sum_kl += kl_detached
                    n_kl += 1
                m_val = float(margin.item())
                sum_margin += m_val
                n_dpo += 1
                n_win += int(m_val > 0.0)
                del h_w, pre_w, ckv_w, ik_w, ci_w, ids_w, h_l, pre_l, ckv_l, ik_l, ci_l, ids_l
                del h_rw, pre_rw, ckv_rw, ik_rw, ci_rw, ids_rw, h_rl, pre_rl, ckv_rl, ik_rl, ci_rl, ids_rl
                del h_ck, pre_ck, ckv_ck, ik_ck, ci_ck, ids_ck, h_ak, pre_ak, ckv_ak, ik_ak, ci_ak, ids_ak

            if world_size > 1:
                for p in trainable:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                stats_t = torch.tensor(
                    [sum_loss, sum_dpo, sum_nll, sum_kl, sum_margin, float(n_dpo), float(n_win), float(n_kl)],
                    dtype=torch.float64,
                    device=device,
                )
                dist.all_reduce(stats_t, op=dist.ReduceOp.SUM)
                sum_loss, sum_dpo, sum_nll, sum_kl, sum_margin = (float(stats_t[i].item()) for i in range(5))
                n_dpo, n_win, n_kl = int(round(stats_t[5].item())), int(round(stats_t[6].item())), int(round(stats_t[7].item()))

            grad_ok = torch.tensor([1], dtype=torch.int64, device=device)
            grad_exc: Exception | None = None
            grad_norm = 0.0
            try:
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True).item()
                )
                if not math.isfinite(grad_norm):
                    raise RuntimeError(f"Non-finite gradient norm {grad_norm!r}")
            except Exception as exc:
                grad_exc = exc
                grad_ok.fill_(0)
            if world_size > 1:
                dist.all_reduce(grad_ok, op=dist.ReduceOp.MIN)
            if int(grad_ok.item()) == 0:
                if grad_exc is not None:
                    raise RuntimeError(f"Non-finite gradients detected at step {step}: {grad_exc}") from grad_exc
                raise RuntimeError(
                    f"Peer rank detected non-finite gradients at step {step}; aborting before optimizer step"
                )

            opt.step()

            param_ok = torch.tensor([1], dtype=torch.int64, device=device)
            if any(not bool(torch.isfinite(p.detach()).all().item()) for p in trainable):
                param_ok.fill_(0)
            if world_size > 1:
                dist.all_reduce(param_ok, op=dist.ReduceOp.MIN)
            if int(param_ok.item()) == 0:
                raise RuntimeError(
                    f"Non-finite adapter parameter detected after optimizer step {step}; refusing to continue or export"
                )
            step_s = time.perf_counter() - t0

            row: dict[str, Any] = {
                "step": step,
                "loss": sum_loss / grad_accum,
                "lr": cur_lr,
                "grad_norm": grad_norm,
                "step_time_s": step_s,
            }
            if n_dpo > 0:
                row["dpo_loss"] = sum_dpo / n_dpo
                row["nll_loss"] = sum_nll / n_dpo
                row["margin"] = sum_margin / n_dpo
                row["reward_acc"] = n_win / n_dpo
            if n_kl > 0:
                row["kl"] = sum_kl / n_kl
            last_metrics = row

            step_io_exc: Exception | None = None
            is_ckpt_step = (step == max_steps) or (int(save_every) > 0 and step % int(save_every) == 0)
            step_ok = torch.tensor([1], dtype=torch.int64, device=device)
            if is_main:
                try:
                    print(json.dumps(row), flush=True)
                    with metrics_file.open("a", encoding="utf-8") as mf:
                        mf.write(json.dumps(row) + "\n")

                    if is_ckpt_step:
                        assert stage_dir is not None
                        ckpt_name = "final" if step == max_steps else f"step_{step}"
                        tail.save_lora_peft(
                            stage_dir / ckpt_name,
                            base_model_name_or_path=base_model_name_or_path,
                            revision=base_model_revision,
                            catpt_metadata={
                                "step": step,
                                "seed": seed,
                                "lr": lr,
                                "world_size": world_size,
                                "parallel_mode": parallel_mode,
                                "ep_size": ep_size,
                                "kl_mode": kl_mode,
                                "preference_reference_context": eff_pref_ref,
                            },
                            overwrite=True,
                        )
                except Exception as exc:
                    step_io_exc = exc
                    step_ok.fill_(0)
            if world_size > 1:
                dist.broadcast(step_ok, src=0)
            if step_io_exc is not None:
                raise step_io_exc
            if int(step_ok.item()) == 0:
                raise RuntimeError(f"Rank 0 failed writing metrics/checkpoint at step {step}")

        local_peak_alloc_gib = (torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
        local_peak_reserved_gib = (torch.cuda.max_memory_reserved(device) / (1024**3)) if device.type == "cuda" else 0.0
        mem_vec = torch.tensor(
            [resident_gib, resident_reserved_gib, local_peak_alloc_gib, local_peak_reserved_gib],
            dtype=torch.float64,
            device=device,
        )
        if world_size > 1:
            gathered_mem = [torch.zeros_like(mem_vec) for _ in range(world_size)]
            dist.all_gather(gathered_mem, mem_vec)
            per_rank_rows = [
                {
                    "rank": r,
                    "resident_allocated_gib": round(float(t[0].item()), 3),
                    "resident_reserved_gib": round(float(t[1].item()), 3),
                    "peak_allocated_gib": round(float(t[2].item()), 3),
                    "peak_reserved_gib": round(float(t[3].item()), 3),
                }
                for r, t in enumerate(gathered_mem)
            ]
        else:
            per_rank_rows = [
                {
                    "rank": 0,
                    "resident_allocated_gib": round(float(resident_gib), 3),
                    "resident_reserved_gib": round(float(resident_reserved_gib), 3),
                    "peak_allocated_gib": round(float(local_peak_alloc_gib), 3),
                    "peak_reserved_gib": round(float(local_peak_reserved_gib), 3),
                }
            ]
        max_resident_alloc = max(r["resident_allocated_gib"] for r in per_rank_rows)
        max_resident_reserved = max(r["resident_reserved_gib"] for r in per_rank_rows)
        max_peak_alloc = max(r["peak_allocated_gib"] for r in per_rank_rows)
        max_peak_reserved = max(r["peak_reserved_gib"] for r in per_rank_rows)
        run_provenance: dict[str, Any] | None = None
        raw_prov_env = os.environ.get("PENANCE_RUN_PROVENANCE_JSON", "").strip()
        if raw_prov_env:
            try:
                parsed_prov = json.loads(raw_prov_env)
                if isinstance(parsed_prov, dict):
                    run_provenance = parsed_prov
            except Exception:
                run_provenance = None
        rollout_prov = ex_data.get("rollout_provenance")
        legacy_rollouts_unverified = bool(
            isinstance(rollout_prov, dict) and rollout_prov.get("legacy_unverified", False)
        )
        summary = {
            "method": "cat_lora_hybrid",
            "kl_mode": kl_mode,
            "preference_reference_context": eff_pref_ref,
            "cache_run_fingerprint": expected_cache_fp,
            "cache_binding_mode": cache_binding_mode,
            "legacy_rollouts_unverified": legacy_rollouts_unverified,
            "world_size": world_size,
            "parallel_mode": parallel_mode,
            "ep_size": ep_size,
            "resident_cuda_gib": max_resident_alloc,
            "resident_reserved_cuda_gib": max_resident_reserved,
            "peak_cuda_gib": max_peak_alloc,
            "peak_reserved_cuda_gib": max_peak_reserved,
            "per_rank_cuda_gib": per_rank_rows,
            "cut_layer": cut_layer,
            "target_projections": list(target_projections),
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "trainable_params": n_trainable,
            "steps": max_steps,
            "grad_accum": grad_accum,
            "lr": lr,
            "beta": beta,
            "nll_weight": nll_weight,
            "clean_kl_weight": clean_kl_weight,
            "eligible_examples": len(examples),
            "step0_parity": parity_report,
            "last_metrics": last_metrics,
        }
        if isinstance(rollout_prov, dict):
            summary["rollout_provenance"] = rollout_prov
        if run_provenance is not None:
            summary["run_provenance"] = run_provenance
        promote_ok = torch.tensor([1], dtype=torch.int64, device=device)
        promote_exc: Exception | None = None
        if is_main:
            try:
                assert stage_dir is not None
                tmp_summary = stage_dir / ".train_summary.json.tmp"
                tmp_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
                os.replace(tmp_summary, stage_dir / "train_summary.json")

                # Transactionally promote staged run outputs into out_path only after full training & final
                # export succeed: retain ALL backups (including prior final/, step_*, metrics, summary, and
                # stale parity reports) until promotion finishes completely, rolling back everything on failure.
                with _exclusive_direct_out_lock(out_path):
                    _validate_direct_out_dir(out_path)
                    staged_entries = sorted(
                        (p for p in stage_dir.iterdir() if not p.name.startswith(".")),
                        key=lambda p: (p.name == "train_summary.json", p.name),
                    )
                    names_to_backup: set[str] = {p.name for p in staged_entries}
                    names_to_backup.update(_DIRECT_MANAGED_SCALAR_FILES)
                    for old_step in sorted(out_path.glob("step_*")):
                        if old_step.name[5:].isdigit() and _is_recognized_peft_dir(old_step):
                            names_to_backup.add(old_step.name)
                    if (out_path / "final").exists():
                        names_to_backup.add("final")

                    backup_dir = Path(tempfile.mkdtemp(dir=str(out_path), prefix=f".cat_backup_{os.getpid()}_"))
                    backed_up: list[tuple[Path, Path]] = []
                    promoted_paths: list[tuple[Path, Path]] = []
                    try:
                        for name in sorted(names_to_backup):
                            dst = out_path / name
                            if dst.exists() or dst.is_symlink():
                                bkp = backup_dir / name
                                os.replace(dst, bkp)
                                backed_up.append((dst, bkp))
                        for src in staged_entries:
                            dst = out_path / src.name
                            os.replace(src, dst)
                            promoted_paths.append((dst, src))
                    except BaseException:
                        for dst, src in reversed(promoted_paths):
                            try:
                                if dst.exists() or dst.is_symlink():
                                    os.replace(dst, src)
                            except OSError:
                                pass
                        for dst, bkp in reversed(backed_up):
                            try:
                                if bkp.exists() or bkp.is_symlink():
                                    os.replace(bkp, dst)
                            except OSError:
                                pass
                        raise
                    else:
                        shutil.rmtree(backup_dir, ignore_errors=True)
                        _maybe_chown_outputs([dst for dst, _ in promoted_paths])
                    finally:
                        if backup_dir.exists() and not any(backup_dir.iterdir()):
                            backup_dir.rmdir()
                shutil.rmtree(stage_dir, ignore_errors=True)
                stage_dir = None
            except Exception as exc:
                promote_exc = exc
                promote_ok.fill_(0)
        if world_size > 1:
            dist.broadcast(promote_ok, src=0)
        if promote_exc is not None:
            raise promote_exc
        if int(promote_ok.item()) == 0:
            raise RuntimeError(f"Rank 0 failed promoting staged outputs into {out_path}")
        completed_cleanly = True
        return summary
    finally:
        if stage_dir is not None and stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        if created_pg and completed_cleanly and dist.is_initialized():
            dist.destroy_process_group()


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train DeepSeek-V4.1 CAT-LoRA with Penance hybrid objective")
    ap.add_argument("--config", default=None, help="Optional Penance YAML recipe config supplying default hyperparameters")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--overlay-file", default=None)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--examples-manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cut-layer", type=int, default=None, help="CAT trunk cut layer (defaults to config tail_start_layer or 24)")
    ap.add_argument("--target-projections", default=None)
    ap.add_argument("--lora-r", type=int, default=None)
    ap.add_argument("--lora-alpha", type=float, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--beta", type=float, default=None)
    ap.add_argument("--nll-weight", type=float, default=None)
    ap.add_argument("--clean-kl-weight", type=float, default=None)
    ap.add_argument(
        "--preference-reference-context",
        choices=VALID_PREFERENCE_REFERENCE_CONTEXTS,
        default=None,
        help="DPO reference prompt context ('attacked' or 'clean'; defaults to config or examples_manifest)",
    )
    ap.add_argument("--grad-accum", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--save-every", type=int, default=None)
    ap.add_argument("--warmup-ratio", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no-fp8-wo-a", dest="fp8_wo_a", action="store_false", default=True)
    ap.add_argument(
        "--kv-format",
        choices=("auto", "fp4", "fp8_bf16"),
        default="auto",
        help="Tail KV/indexer quantization mode ('auto' reads numerical_profile.kv_format strictly from BoundarySpec)",
    )
    ap.add_argument("--parity-max-rel-l2", type=float, default=0.12)
    ap.add_argument("--skip-parity-gate", action="store_true")
    ap.add_argument("--allow-unbound-cache", action="store_true", help="Allow legacy manifests/caches without run_fingerprint binding")
    ap.add_argument(
        "--allow-unverified-producer",
        action="store_true",
        help="Allow post-hoc bound caches lacking dump-time producer.json (while still enforcing run_fingerprint and sequence hashes)",
    )
    ap.add_argument("--eval-lora-parity", default=None, help="Load PEFT LoRA adapter directory and run parity check only")
    ap.add_argument("--ref-logits-dir", default=None, help="Required dir with adapted {id}.logits.safetensors for --eval-lora-parity")
    ap.add_argument("--parity-manifest", default=None, help="Optional parity_sequences.jsonl path to bind manifest_sha256 in --eval-lora-parity")
    ap.add_argument(
        "--no-require-delta-parity",
        dest="require_delta_parity",
        action="store_false",
        default=True,
        help="Disable enforcing centered adapter-on minus adapter-off delta parity during --eval-lora-parity",
    )
    ap.add_argument("--base-model-id", default=None, help="Optional HF base_model_name_or_path written into adapter_config.json")
    ap.add_argument("--base-model-revision", default=None, help="Optional base model revision written into adapter_config.json")
    ap.add_argument("--expert-chunk-size", type=int, default=16)
    ap.add_argument(
        "--parallel-mode",
        choices=("ddp", "ep_dp"),
        default="ddp",
        help="Multi-rank parallelism: 'ddp' (replicated experts) or 'ep_dp' (All-to-All sharded experts + DP)",
    )
    return ap


def resolve_cli_config(args: argparse.Namespace) -> dict[str, Any]:
    """Merge optional ``--config`` YAML defaults with explicit CLI overrides."""
    defaults: dict[str, Any] = {
        "cut_layer": 24,
        "target_projections": ("wq_a", "wq_b", "wkv", "wo_b"),
        "lora_r": 32,
        "lora_alpha": 64.0,
        "lr": 1.0e-4,
        "beta": 2.0,
        "nll_weight": 0.25,
        "clean_kl_weight": 0.35,
        "preference_reference_context": None,
        "grad_accum": 8,
        "max_steps": 80,
        "save_every": 20,
        "warmup_ratio": 0.08,
        "weight_decay": 0.01,
        "seed": 42,
    }
    if args.config:
        recipe = PenanceRecipeConfig.load(args.config)
        if recipe.train.tail_start_layer is not None:
            defaults["cut_layer"] = int(recipe.train.tail_start_layer)
        if isinstance(recipe.model.target_modules, list) and recipe.model.target_modules:
            defaults["target_projections"] = tuple(str(m) for m in recipe.model.target_modules)
        defaults["lora_r"] = int(recipe.model.lora_r)
        defaults["lora_alpha"] = float(recipe.model.lora_alpha)
        defaults["lr"] = float(recipe.train.lr)
        defaults["beta"] = float(recipe.train.beta)
        defaults["nll_weight"] = float(recipe.train.nll_weight)
        defaults["clean_kl_weight"] = float(recipe.train.clean_kl_weight)
        import yaml

        raw_cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
        if isinstance(raw_cfg.get("train"), dict) and "preference_reference_context" in raw_cfg["train"]:
            defaults["preference_reference_context"] = str(recipe.train.preference_reference_context)
        defaults["grad_accum"] = int(recipe.train.grad_accum)
        defaults["max_steps"] = int(recipe.train.max_steps)
        defaults["save_every"] = int(recipe.train.save_every)
        defaults["warmup_ratio"] = float(recipe.train.warmup_ratio)
        defaults["weight_decay"] = float(recipe.train.weight_decay)
        defaults["seed"] = int(recipe.train.seed)

    if args.cut_layer is not None:
        defaults["cut_layer"] = int(args.cut_layer)
    if args.target_projections is not None:
        defaults["target_projections"] = tuple(p.strip() for p in args.target_projections.split(",") if p.strip())
    for key in (
        "lora_r",
        "lora_alpha",
        "lr",
        "beta",
        "nll_weight",
        "clean_kl_weight",
        "preference_reference_context",
        "grad_accum",
        "max_steps",
        "save_every",
        "warmup_ratio",
        "weight_decay",
        "seed",
    ):
        val = getattr(args, key)
        if val is not None:
            defaults[key] = val
    return defaults


def main(argv: list[str] | None = None) -> None:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    resolved = resolve_cli_config(args)

    if args.eval_lora_parity:
        if not args.ref_logits_dir:
            raise ValueError("--eval-lora-parity requires --ref-logits-dir pointing to adapted Zig logits")
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        rank = int(os.environ.get("RANK", "0"))
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        is_main = rank == 0
        if args.parallel_mode == "ep_dp" and world_size <= 1:
            raise ValueError("--parallel-mode ep_dp requires WORLD_SIZE > 1")
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")
        created_pg = False
        if world_size > 1 and not dist.is_initialized():
            dist.init_process_group(
                backend="nccl" if device.type == "cuda" else "gloo",
                timeout=timedelta(minutes=30),
            )
            created_pg = True
        completed_cleanly = False
        try:
            ep_group = dist.group.WORLD if (args.parallel_mode == "ep_dp" and world_size > 1) else None
            ep_size = world_size if ep_group is not None else 1
            ep_rank = rank if ep_group is not None else 0

            # Resolve rank, alpha, cut_layer, and target_projections from the PEFT directory on rank 0
            # before constructing DeepSeekV41Tail, rejecting incompatible explicit CLI overrides.
            _proj_bits = ("wq_a", "wq_b", "wkv", "wo_b")
            meta_vec = torch.zeros((5,), dtype=torch.int64, device=device)
            meta_exc: Exception | None = None
            adapter_info = None
            if is_main:
                try:
                    adapter_info = inspect_peft_adapter(args.eval_lora_parity)
                    if args.cut_layer is not None and int(args.cut_layer) != adapter_info.cut_layer:
                        raise ValueError(
                            f"Explicit --cut-layer={args.cut_layer} conflicts with PEFT adapter cut_layer={adapter_info.cut_layer}"
                        )
                    if args.lora_r is not None and int(args.lora_r) != adapter_info.r:
                        raise ValueError(
                            f"Explicit --lora-r={args.lora_r} conflicts with PEFT adapter r={adapter_info.r}"
                        )
                    if args.lora_alpha is not None and abs(float(args.lora_alpha) - float(adapter_info.lora_alpha)) > 1e-6:
                        raise ValueError(
                            f"Explicit --lora-alpha={args.lora_alpha} conflicts with PEFT adapter lora_alpha={adapter_info.lora_alpha}"
                        )
                    if args.target_projections is not None:
                        cli_projs = tuple(sorted(p.strip() for p in args.target_projections.split(",") if p.strip()))
                        if cli_projs != tuple(sorted(adapter_info.target_projections)):
                            raise ValueError(
                                f"Explicit --target-projections={cli_projs} conflicts with PEFT adapter targets={adapter_info.target_projections}"
                            )
                    pmask = 0
                    for bi, pname in enumerate(_proj_bits):
                        if pname in adapter_info.target_projections:
                            pmask |= 1 << bi
                    alpha_bits = struct.unpack("<q", struct.pack("<d", float(adapter_info.lora_alpha)))[0]
                    meta_vec[0] = 1
                    meta_vec[1] = int(adapter_info.cut_layer)
                    meta_vec[2] = int(adapter_info.r)
                    meta_vec[3] = int(alpha_bits)
                    meta_vec[4] = int(pmask)
                except Exception as exc:
                    meta_exc = exc
                    meta_vec[0] = 0
            if world_size > 1:
                dist.broadcast(meta_vec, src=0)
            if meta_exc is not None:
                raise meta_exc
            if int(meta_vec[0].item()) == 0:
                raise RuntimeError("Rank 0 failed inspecting PEFT adapter directory for --eval-lora-parity")
            resolved["cut_layer"] = int(meta_vec[1].item())
            resolved["lora_r"] = int(meta_vec[2].item())
            resolved["lora_alpha"] = float(struct.unpack("<d", struct.pack("<q", int(meta_vec[3].item())))[0])
            pmask_out = int(meta_vec[4].item())
            resolved["target_projections"] = tuple(p for bi, p in enumerate(_proj_bits) if (pmask_out & (1 << bi)))

            cache = BoundaryCache(args.cache_dir)
            ex_data = json.loads(Path(args.examples_manifest).read_text(encoding="utf-8"))
            expected_fp, seq_hashes = validate_cat_run_binding(
                cache,
                ex_data,
                cut_layer=resolved["cut_layer"],
                model_dir=args.model_dir,
                overlay_file=args.overlay_file,
                allow_unbound_cache=args.allow_unbound_cache,
                allow_unverified_producer=args.allow_unverified_producer,
            )
            parity_ids = list(ex_data.get("parity_sample_ids", []))
            eff_kv_format = _resolve_kv_format(cache, args.kv_format)
            _verify_distributed_startup_digest(
                device,
                world_size,
                {
                    "mode": "eval_lora_parity",
                    "cut_layer": int(resolved["cut_layer"]),
                    "target_projections": list(resolved["target_projections"]),
                    "lora_r": int(resolved["lora_r"]),
                    "lora_alpha": float(resolved["lora_alpha"]),
                    "fp8_wo_a": bool(args.fp8_wo_a),
                    "kv_format": eff_kv_format,
                    "parallel_mode": args.parallel_mode,
                    "parity_ids": parity_ids,
                },
            )

            # In ddp mode only rank 0 runs parity; in ep_dp mode all ranks load sharded experts while
            # only rank 0 loads the LoRA adapter (idle peers execute frozen routed experts only).
            if ep_size > 1 or is_main:
                tail = DeepSeekV41Tail.from_checkpoint(
                    args.model_dir,
                    cut_layer=resolved["cut_layer"],
                    overlay_file=args.overlay_file,
                    target_projections=resolved["target_projections"],
                    target_modules=(adapter_info.target_modules if (is_main and adapter_info is not None) else None),
                    lora_r=resolved["lora_r"],
                    lora_alpha=resolved["lora_alpha"],
                    device=device,
                    fp8_wo_a=args.fp8_wo_a,
                    grad_checkpointing=False,
                    expert_chunk_size=args.expert_chunk_size,
                    kv_format=eff_kv_format,
                    ep_group=ep_group,
                    ep_rank=ep_rank,
                    ep_size=ep_size,
                )
            else:
                tail = None

            load_ok = torch.tensor([1], dtype=torch.int64, device=device)
            load_exc: Exception | None = None
            lora_prov: dict[str, Any] | None = None
            ckpt_prov: dict[str, Any] | None = None
            base_ov_prov: Any = None
            parity_manifest_sha: str | None = None
            if is_main:
                try:
                    assert tail is not None and adapter_info is not None
                    loaded_info = tail.load_lora_peft(args.eval_lora_parity)
                    if (
                        loaded_info.adapter_digest != adapter_info.adapter_digest
                        or loaded_info.weights_sha256 != adapter_info.weights_sha256
                        or loaded_info.config_sha256 != adapter_info.config_sha256
                        or loaded_info.target_modules != adapter_info.target_modules
                        or loaded_info.cut_layer != adapter_info.cut_layer
                        or loaded_info.r != adapter_info.r
                        or loaded_info.lora_alpha != adapter_info.lora_alpha
                    ):
                        raise RuntimeError(
                            f"PEFT adapter {args.eval_lora_parity} changed on disk between inspection and loading"
                        )
                    lora_prov = loaded_info.to_provenance()
                    ckpt_prov = portable_checkpoint_provenance(args.model_dir)
                    base_ov_prov = overlay_provenance(args.overlay_file)
                    parity_manifest_sha = _resolve_parity_manifest_sha256(
                        Path(args.examples_manifest),
                        ex_data,
                        parity_ids,
                        seq_hashes,
                        explicit_parity_manifest=args.parity_manifest,
                    )
                except Exception as exc:
                    load_exc = exc
                    load_ok.fill_(0)
            if world_size > 1:
                dist.broadcast(load_ok, src=0)
            if load_exc is not None:
                raise load_exc
            if int(load_ok.item()) == 0:
                raise RuntimeError("Rank 0 failed loading PEFT LoRA adapter for --eval-lora-parity")

            ok_flag = torch.tensor([1], dtype=torch.int64, device=device)
            gate_exc: Exception | None = None
            try:
                if ep_size > 1 or is_main:
                    assert tail is not None
                    rep = run_parity_gate(
                        tail,
                        cache,
                        parity_ids,
                        device,
                        ref_logits_dir=args.ref_logits_dir if is_main else None,
                        expected_run_fingerprint=None if args.allow_unbound_cache else expected_fp,
                        expected_sequence_hashes=seq_hashes or None,
                        expected_lora_provenance=lora_prov if is_main else None,
                        expected_checkpoint_provenance=ckpt_prov,
                        expected_overlay_provenance=base_ov_prov if is_main else _UNSET,
                        expected_manifest_sha256=parity_manifest_sha if is_main else None,
                        require_ref_producer=not args.allow_unverified_producer,
                        max_rel_l2=args.parity_max_rel_l2,
                        require_delta_parity=bool(args.require_delta_parity),
                        ep_participate_only=(ep_size > 1 and not is_main),
                    )
                    if is_main:
                        full_rep = dict(rep)
                        full_rep["probe_ids"] = list(parity_ids)
                        full_rep["manifest_sha256"] = parity_manifest_sha
                        full_rep["checkpoint_provenance"] = ckpt_prov
                        full_rep["overlay_provenance"] = base_ov_prov
                        full_rep["lora_overlay_provenance"] = lora_prov
                        full_rep["verification"] = {
                            "require_ref_producer": not args.allow_unverified_producer,
                            "allow_unbound_cache": bool(args.allow_unbound_cache),
                        }
                        out_path = Path(args.out_dir)
                        _atomic_write_json(out_path / "post_train_parity.json", full_rep)
                        print(json.dumps(full_rep, indent=2), flush=True)
                        if not rep["passed"]:
                            ok_flag.fill_(0)
            except Exception as exc:
                gate_exc = exc
                ok_flag.fill_(0)
            finally:
                if world_size > 1:
                    dist.broadcast(ok_flag, src=0)
            if gate_exc is not None:
                raise gate_exc
            completed_cleanly = True
            if int(ok_flag.item()) == 0:
                raise SystemExit(1)
        finally:
            if created_pg and completed_cleanly and dist.is_initialized():
                dist.destroy_process_group()
        return

    train_cat_penance(
        model_dir=args.model_dir,
        overlay_file=args.overlay_file,
        cache_dir=args.cache_dir,
        examples_manifest=args.examples_manifest,
        out_dir=args.out_dir,
        cut_layer=resolved["cut_layer"],
        target_projections=resolved["target_projections"],
        lora_r=resolved["lora_r"],
        lora_alpha=resolved["lora_alpha"],
        lr=resolved["lr"],
        beta=resolved["beta"],
        nll_weight=resolved["nll_weight"],
        clean_kl_weight=resolved["clean_kl_weight"],
        preference_reference_context=resolved["preference_reference_context"],
        grad_accum=resolved["grad_accum"],
        max_steps=resolved["max_steps"],
        save_every=resolved["save_every"],
        warmup_ratio=resolved["warmup_ratio"],
        weight_decay=resolved["weight_decay"],
        seed=resolved["seed"],
        fp8_wo_a=args.fp8_wo_a,
        kv_format=args.kv_format,
        parity_max_rel_l2=args.parity_max_rel_l2,
        skip_parity_gate=args.skip_parity_gate,
        allow_unbound_cache=args.allow_unbound_cache,
        allow_unverified_producer=args.allow_unverified_producer,
        expert_chunk_size=args.expert_chunk_size,
        parallel_mode=args.parallel_mode,
        base_model_name_or_path=args.base_model_id,
        base_model_revision=args.base_model_revision,
    )


if __name__ == "__main__":
    main()
