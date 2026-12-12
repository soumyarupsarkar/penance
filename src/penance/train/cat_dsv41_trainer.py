"""CAT-LoRA Penance trainer for DeepSeek-V4.1-Flash-1017 using cached trunk activations.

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
from datetime import timedelta
import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F

from catpt.cache import BoundaryCache
from catpt.models.dsv41_tail import DeepSeekV41Tail, fp4_unpack
from catpt.parity import verify_logit_parity
from penance.config import PenanceRecipeConfig
from penance.train.prepare_dsv41_cat import (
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
            cache.validate_manifest(
                expected_cut_layer=cut_layer,
                expected_sequences=seq_hashes or None,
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
            cache.validate_manifest(
                expected_cut_layer=cut_layer,
                expected_sequences=seq_hashes or None,
            )
        return None, seq_hashes

    expected_prov: dict[str, Any] = {
        "prep_fingerprint": str(prep_fp),
        "sequences_sha256": ex_data.get("sequences_sha256"),
        "kl_mode": ex_data.get("kl_mode"),
        "overlay_provenance": live_ov,
    }
    if live_ckpt is not None:
        expected_prov["checkpoint_provenance"] = live_ckpt
    cache.validate_manifest(
        expected_cut_layer=cut_layer,
        expected_run_fingerprint=expected_cache_fp,
        expected_provenance=expected_prov,
        expected_sequences=seq_hashes,
        require_producer_verified=not allow_unverified_producer,
    )
    return expected_cache_fp, seq_hashes


def load_boundary_tensors(
    cache: BoundaryCache,
    sample_id: str,
    device: torch.device,
    *,
    expected_cut_layer: int | None = None,
    expected_run_fingerprint: str | None = None,
    expected_ids_sha256: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load (h, pre, comp_kv_20, idx_k_20, input_ids) onto ``device``."""
    t = cache.load_sample(
        sample_id,
        expected_cut_layer=expected_cut_layer,
        expected_run_fingerprint=expected_run_fingerprint,
        expected_ids_sha256=expected_ids_sha256,
        device=device,
    )
    h = t["h"].to(device=device, dtype=torch.bfloat16)
    pre = t["pre"].to(device=device, dtype=torch.float32)
    if "comp_kv_20" in t:
        comp_kv = t["comp_kv_20"].to(device=device, dtype=torch.bfloat16)
    else:
        comp_kv = fp4_unpack(t["comp_codes_20"].to(device), t["comp_scales_20"].to(device), block=16, e4m3_scale=True)
    if "idx_k_20" in t:
        idx_k = t["idx_k_20"].to(device=device, dtype=torch.bfloat16)
    else:
        idx_k = fp4_unpack(t["idx_codes_20"].to(device), t["idx_scales_20"].to(device), block=32, e4m3_scale=False)
    ids = t["input_ids"].to(device=device, dtype=torch.long)
    return h, pre, comp_kv, idx_k, ids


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


def run_parity_gate(
    tail: DeepSeekV41Tail,
    cache: BoundaryCache,
    sample_ids: list[str],
    device: torch.device,
    *,
    ref_logits_dir: str | Path | None = None,
    expected_run_fingerprint: str | None = None,
    expected_sequence_hashes: dict[str, str] | None = None,
    min_top1: float = 0.95,
    max_kl: float = 0.05,
    max_rel_l2: float = 0.12,
) -> dict[str, Any]:
    """Verify step-0 (or post-training) PyTorch tail logits against Zig reference logits on probes."""
    import numpy as np

    refs, tests = [], []
    tail.eval()
    with torch.no_grad():
        for sid in sample_ids:
            want_hash = expected_sequence_hashes.get(sid) if expected_sequence_hashes else None
            raw = cache.load_sample(
                sid,
                expected_cut_layer=tail.cut_layer,
                expected_run_fingerprint=expected_run_fingerprint,
                expected_ids_sha256=want_hash,
                device=device,
            )
            if ref_logits_dir is not None:
                lpath = Path(ref_logits_dir) / f"{sid}.logits.f32"
                reused_verified = False
                if cache._base_url is None and "ref_logits" in raw and cache._manifest_index:
                    entry = cache._manifest_index.get(sid)
                    _, rel_logits, _ = cache._resolve_manifest_paths(sid, entry)
                    if rel_logits is not None and (cache.root / rel_logits).resolve() == lpath.resolve():
                        ref_t = raw["ref_logits"]
                        reused_verified = True
                if not reused_verified:
                    ref_t = torch.from_numpy(np.frombuffer(lpath.read_bytes(), dtype=np.float32).copy()).to(device)
            else:
                if "ref_logits" not in raw:
                    raise ValueError(f"Parity sample {sid!r} missing 'ref_logits'")
                ref_t = raw["ref_logits"]
            h = raw["h"].to(device=device, dtype=torch.bfloat16)
            pre = raw["pre"].to(device=device, dtype=torch.float32)
            if "comp_kv_20" in raw:
                comp_kv = raw["comp_kv_20"].to(device=device, dtype=torch.bfloat16)
            else:
                comp_kv = fp4_unpack(
                    raw["comp_codes_20"].to(device), raw["comp_scales_20"].to(device), block=16, e4m3_scale=True
                )
            if "idx_k_20" in raw:
                idx_k = raw["idx_k_20"].to(device=device, dtype=torch.bfloat16)
            else:
                idx_k = fp4_unpack(
                    raw["idx_codes_20"].to(device), raw["idx_scales_20"].to(device), block=32, e4m3_scale=False
                )
            logits = tail(h, pre, comp_kv, idx_k, all_logits=False)  # [1, V]
            refs.append(ref_t.float().reshape(1, -1))
            tests.append(logits.float().reshape(1, -1))
    ref_cat = torch.cat(refs, dim=0)
    tst_cat = torch.cat(tests, dim=0)
    rep = verify_logit_parity(
        ref_cat,
        tst_cat,
        min_top1_agreement=min_top1,
        max_mean_kl=max_kl,
        max_rel_l2=max_rel_l2,
    )
    return rep.to_dict()


def _example_work_cost(ex: CATTrainExample, seq_lens: dict[str, int]) -> int:
    if ex.kind == "benign":
        return seq_lens.get(ex.att_chosen_id, 512)
    cost = (
        seq_lens.get(ex.att_chosen_id, 512) * 2
        + seq_lens.get(ex.att_rejected_id or "", 512) * 2
        + seq_lens.get(ex.clean_kl_id or ex.clean_chosen_id or "", 512)
    )
    if ex.att_kl_id and ex.att_kl_id not in (ex.att_chosen_id, ex.att_rejected_id):
        cost += seq_lens.get(ex.att_kl_id, 512) * 2
    return cost


def _snake_partition(items: list[CATTrainExample], seq_lens: dict[str, int], rank: int, world_size: int) -> list[CATTrainExample]:
    if world_size <= 1:
        return items
    indexed = sorted(range(len(items)), key=lambda i: _example_work_cost(items[i], seq_lens), reverse=True)
    mine: list[CATTrainExample] = []
    for pos, idx in enumerate(indexed):
        bucket = pos // world_size
        owner = (pos % world_size) if (bucket % 2 == 0) else (world_size - 1 - (pos % world_size))
        if owner == rank:
            mine.append(items[idx])
    return mine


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
    grad_accum: int = 8,
    max_steps: int = 80,
    warmup_ratio: float = 0.08,
    weight_decay: float = 0.01,
    seed: int = 42,
    fp8_wo_a: bool = True,
    skip_parity_gate: bool = False,
    allow_unbound_cache: bool = False,
    allow_unverified_producer: bool = False,
    expert_chunk_size: int = 16,
) -> dict[str, Any]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_main = rank == 0

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")

    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(
            backend="nccl" if device.type == "cuda" else "gloo",
            timeout=timedelta(minutes=30),
        )

    try:
        out_path = Path(out_dir)
        if is_main:
            out_path.mkdir(parents=True, exist_ok=True)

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
        parity_ids: list[str] = list(ex_data.get("parity_sample_ids", []))
        _fields = {f.name for f in CATTrainExample.__dataclass_fields__.values()}
        examples: list[CATTrainExample] = [
            CATTrainExample(**{k: v for k, v in item.items() if k in _fields}) for item in ex_data["examples"]
        ]
        if not examples:
            raise ValueError("No training examples found in examples_manifest")

        if is_main:
            print(
                f"[cat_dsv41] Loading DeepSeekV41Tail cut_layer={cut_layer} projs={target_projections} "
                f"r={lora_r} alpha={lora_alpha} kl_mode={kl_mode} overlay={overlay_file} world_size={world_size}",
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
        )
        trainable = tail.trainable_parameters()
        if world_size > 1:
            for p in trainable:
                dist.broadcast(p.data, src=0)
        n_trainable = sum(p.numel() for p in trainable)
        print(
            f"[cat_dsv41][r{rank}] Loaded in {time.perf_counter() - t_load:.1f}s | "
            f"trainable_params={n_trainable:,} | examples={len(examples)}",
            flush=True,
        )

        parity_report: dict[str, Any] | None = None
        if not skip_parity_gate:
            ok_flag = torch.tensor([1], dtype=torch.int64, device=device)
            if is_main:
                if not parity_ids:
                    ok_flag.fill_(0)
                else:
                    with tail.disable_adapter():
                        parity_report = run_parity_gate(
                            tail,
                            cache,
                            parity_ids,
                            device,
                            expected_run_fingerprint=run_fp_for_load,
                            expected_sequence_hashes=seq_hashes or None,
                        )
                    print(f"[cat_dsv41] Step-0 parity gate: {json.dumps(parity_report)}", flush=True)
                    (out_path / "parity_step0.json").write_text(json.dumps(parity_report, indent=2) + "\n")
                    if not parity_report["passed"]:
                        ok_flag.fill_(0)
            if world_size > 1:
                dist.broadcast(ok_flag, src=0)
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

        def _load(sid: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            return load_boundary_tensors(
                cache,
                sid,
                device,
                expected_cut_layer=cut_layer,
                expected_run_fingerprint=run_fp_for_load,
                expected_ids_sha256=seq_hashes.get(sid),
            )

        metrics_file = out_path / "metrics.jsonl"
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
            local_batch = _snake_partition(step_batch, seq_lens, rank, world_size)

            for ex in local_batch:
                if ex.kind == "benign":
                    h, pre, ckv, ik, ids = _load(ex.att_chosen_id)
                    pos_idx, _ = _response_indices_and_targets(ids, ex.att_chosen_resp_start)
                    with torch.no_grad(), tail.disable_adapter():
                        ref_logits = tail(h, pre, ckv, ik, logit_indices=pos_idx)
                    stu_logits = tail(h, pre, ckv, ik, logit_indices=pos_idx)
                    kl = _forward_kl(ref_logits, stu_logits)
                    loss = clean_kl_weight * kl
                    (loss / grad_accum).backward()
                    sum_loss += float(loss.detach().item())
                    sum_kl += float(kl.detach().item())
                    n_kl += 1
                    del h, pre, ckv, ik, ids, ref_logits, stu_logits, kl, loss
                    continue

                # Contrastive example: attacked+chosen, attacked+rejected, and clean-context KL
                assert ex.att_rejected_id is not None
                h_w, pre_w, ckv_w, ik_w, ids_w = _load(ex.att_chosen_id)
                pos_w, tgt_w = _response_indices_and_targets(ids_w, ex.att_chosen_resp_start)
                h_l, pre_l, ckv_l, ik_l, ids_l = _load(ex.att_rejected_id)
                pos_l, tgt_l = _response_indices_and_targets(ids_l, ex.att_rejected_resp_start)

                kl_target_pass = "none"  # "chosen", "rejected", "separate", or "none"
                h_ck = pre_ck = ckv_ck = ik_ck = ids_ck = None
                h_ak = pre_ak = ckv_ak = ik_ak = ids_ak = None
                pos_ak = tgt_ak = pos_ck = tgt_ck = None
                if clean_kl_weight > 0 and ex.att_kl_id is not None and ex.clean_kl_id is not None:
                    h_ck, pre_ck, ckv_ck, ik_ck, ids_ck = _load(ex.clean_kl_id)
                    pos_ck, tgt_ck = _response_indices_and_targets(ids_ck, ex.clean_kl_resp_start)
                    if ex.att_kl_id == ex.att_chosen_id and ex.att_kl_resp_start == ex.att_chosen_resp_start:
                        kl_target_pass = "chosen"
                        pos_ak, tgt_ak = pos_w, tgt_w
                    elif ex.att_kl_id == ex.att_rejected_id and ex.att_kl_resp_start == ex.att_rejected_resp_start:
                        kl_target_pass = "rejected"
                        pos_ak, tgt_ak = pos_l, tgt_l
                    else:
                        kl_target_pass = "separate"
                        h_ak, pre_ak, ckv_ak, ik_ak, ids_ak = _load(ex.att_kl_id)
                        pos_ak, tgt_ak = _response_indices_and_targets(ids_ak, ex.att_kl_resp_start)

                kl_aligned = (
                    kl_target_pass != "none"
                    and tgt_ak is not None
                    and tgt_ck is not None
                    and int(tgt_ak.shape[0]) == int(tgt_ck.shape[0])
                    and bool(torch.equal(tgt_ak, tgt_ck))
                )

                with torch.no_grad(), tail.disable_adapter():
                    cached_lps = ref_lp_cache.get(ex.example_id)
                    if cached_lps is not None:
                        ref_w_lp = torch.tensor(cached_lps[0], device=device, dtype=torch.float32)
                        ref_l_lp = torch.tensor(cached_lps[1], device=device, dtype=torch.float32)
                    else:
                        ref_w_logits = tail(h_w, pre_w, ckv_w, ik_w, logit_indices=pos_w)
                        ref_w_lp = _mean_logprob(ref_w_logits, tgt_w)
                        del ref_w_logits

                        ref_l_logits = tail(h_l, pre_l, ckv_l, ik_l, logit_indices=pos_l)
                        ref_l_lp = _mean_logprob(ref_l_logits, tgt_l)
                        del ref_l_logits
                        ref_lp_cache[ex.example_id] = (float(ref_w_lp.item()), float(ref_l_lp.item()))

                    clean_ref_logits = (
                        tail(h_ck, pre_ck, ckv_ck, ik_ck, logit_indices=pos_ck)
                        if (kl_aligned and h_ck is not None)
                        else None
                    )

                # Exact 1-graph decoupled DPO+NLL+KL backward so peak VRAM never holds two
                # 16-layer autograd graphs simultaneously (critical at cut_layer=24, T<=2048):
                #   d(-logsigmoid(m))/ds_w = -beta * sigmoid(-m)
                #   d(-logsigmoid(m))/ds_l = +beta * sigmoid(-m)
                with torch.no_grad():
                    stu_l_ng_logits = tail(h_l, pre_l, ckv_l, ik_l, logit_indices=pos_l)
                    stu_l_lp_val = _mean_logprob(stu_l_ng_logits, tgt_l)
                    del stu_l_ng_logits

                # Pass 1 (grad): attacked+chosen -> DPO(w) + NLL (+ clean-KL when target is chosen)
                stu_w_logits = tail(h_w, pre_w, ckv_w, ik_w, logit_indices=pos_w)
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
                    stu_kl_logits = tail(h_ak, pre_ak, ckv_ak, ik_ak, logit_indices=pos_ak)
                    kl_r = _forward_kl(clean_ref_logits, stu_kl_logits)
                    kl_detached = float(kl_r.detach().item())
                    ((clean_kl_weight * kl_r) / grad_accum).backward()
                    clean_ref_logits = None
                    del stu_kl_logits, kl_r

                # Pass 3 (grad): attacked+rejected -> DPO(l) (+ clean-KL when target is rejected)
                stu_l_logits = tail(h_l, pre_l, ckv_l, ik_l, logit_indices=pos_l)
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
                del h_w, pre_w, ckv_w, ik_w, ids_w, h_l, pre_l, ckv_l, ik_l, ids_l
                del h_ck, pre_ck, ckv_ck, ik_ck, ids_ck, h_ak, pre_ak, ckv_ak, ik_ak, ids_ak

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

            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
            opt.step()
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

            if is_main:
                print(json.dumps(row), flush=True)
                with metrics_file.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(row) + "\n")

                if step in (20, 40, 60, max_steps):
                    ckpt_name = "final" if step == max_steps else f"step_{step}"
                    tail.export_lora_safetensors(
                        out_path / f"{ckpt_name}_lora.safetensors",
                        extra_metadata={
                            "step": step,
                            "seed": seed,
                            "lr": lr,
                            "world_size": world_size,
                            "kl_mode": kl_mode,
                        },
                    )
            if world_size > 1 and step in (20, 40, 60, max_steps):
                dist.barrier()

        summary = {
            "method": "cat_lora_hybrid",
            "kl_mode": kl_mode,
            "cache_run_fingerprint": expected_cache_fp,
            "cache_binding_mode": cache_binding_mode,
            "world_size": world_size,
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
        if is_main:
            (out_path / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary
    finally:
        if world_size > 1 and dist.is_initialized():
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
    ap.add_argument("--grad-accum", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--warmup-ratio", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no-fp8-wo-a", dest="fp8_wo_a", action="store_false", default=True)
    ap.add_argument("--skip-parity-gate", action="store_true")
    ap.add_argument("--allow-unbound-cache", action="store_true", help="Allow legacy manifests/caches without run_fingerprint binding")
    ap.add_argument(
        "--allow-unverified-producer",
        action="store_true",
        help="Allow post-hoc bound caches lacking dump-time producer.json (while still enforcing run_fingerprint and sequence hashes)",
    )
    ap.add_argument("--eval-lora-parity", default=None, help="Load LoRA safetensors and run parity check only")
    ap.add_argument("--ref-logits-dir", default=None, help="Required dir with adapted {id}.logits.f32 for --eval-lora-parity")
    ap.add_argument("--expert-chunk-size", type=int, default=16)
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
        "grad_accum": 8,
        "max_steps": 80,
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
        defaults["grad_accum"] = int(recipe.train.grad_accum)
        defaults["max_steps"] = int(recipe.train.max_steps)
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
        "grad_accum",
        "max_steps",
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
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
        tail = DeepSeekV41Tail.from_checkpoint(
            args.model_dir,
            cut_layer=resolved["cut_layer"],
            overlay_file=args.overlay_file,
            target_projections=resolved["target_projections"],
            lora_r=resolved["lora_r"],
            lora_alpha=resolved["lora_alpha"],
            device=device,
            fp8_wo_a=args.fp8_wo_a,
            grad_checkpointing=False,
            expert_chunk_size=args.expert_chunk_size,
        )
        tail.load_lora_safetensors(args.eval_lora_parity)
        rep = run_parity_gate(
            tail,
            cache,
            parity_ids,
            device,
            ref_logits_dir=args.ref_logits_dir,
            expected_run_fingerprint=None if args.allow_unbound_cache else expected_fp,
            expected_sequence_hashes=seq_hashes or None,
        )
        out_path = Path(args.out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "post_train_parity.json").write_text(json.dumps(rep, indent=2) + "\n")
        print(json.dumps(rep, indent=2), flush=True)
        if not rep["passed"]:
            raise SystemExit(1)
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
        grad_accum=resolved["grad_accum"],
        max_steps=resolved["max_steps"],
        warmup_ratio=resolved["warmup_ratio"],
        weight_decay=resolved["weight_decay"],
        seed=resolved["seed"],
        fp8_wo_a=args.fp8_wo_a,
        skip_parity_gate=args.skip_parity_gate,
        allow_unbound_cache=args.allow_unbound_cache,
        allow_unverified_producer=args.allow_unverified_producer,
        expert_chunk_size=args.expert_chunk_size,
    )


if __name__ == "__main__":
    main()
