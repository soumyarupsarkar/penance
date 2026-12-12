"""CAT-LoRA Penance trainer for DeepSeek-V4.1-Flash-1017 using cached trunk activations.

Runs Penance's exact offline self-teacher ``hybrid`` objective (length-normalized
DPO + chosen-token NLL + clean-context forward KL + benign KL anchors) on top of
``catpt.models.dsv41_tail.DeepSeekV41Tail`` and ``catpt.BoundaryCache``, using
``tail.disable_adapter()`` for zero-copy frozen reference passes.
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
    # Optional explicit clean-KL trajectory (attacked_rollout / clean_rollout on harvested failures)
    att_kl_id: str | None = None
    att_kl_resp_start: int = 0
    clean_kl_id: str | None = None
    clean_kl_resp_start: int = 0


def load_boundary_tensors(
    cache: BoundaryCache, sample_id: str, device: torch.device, *, expected_cut_layer: int | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load (h, pre, comp_kv_20, idx_k_20, input_ids) onto ``device``."""
    t = cache.load_sample(sample_id, expected_cut_layer=expected_cut_layer, device=device)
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
    min_top1: float = 0.95,
    max_kl: float = 0.05,
    max_rel_l2: float = 0.12,
) -> dict[str, Any]:
    """Verify step-0 (or post-training) PyTorch tail logits against Zig reference logits."""
    import numpy as np

    refs, tests = [], []
    tail.eval()
    with torch.no_grad():
        for sid in sample_ids:
            raw = cache.load_sample(sid, expected_cut_layer=tail.cut_layer, device=device)
            if ref_logits_dir is not None:
                lpath = Path(ref_logits_dir) / f"{sid}.logits.f32"
                ref_t = torch.from_numpy(np.frombuffer(lpath.read_bytes(), dtype=np.float32).copy()).to(device)
            else:
                if "ref_logits" not in raw:
                    raise ValueError(f"Parity sample {sid!r} missing 'ref_logits'")
                ref_t = raw["ref_logits"]
            h, pre, comp_kv, idx_k, _ = load_boundary_tensors(cache, sid, device, expected_cut_layer=tail.cut_layer)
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
        + seq_lens.get(ex.clean_chosen_id or "", 512)
    )
    if ex.att_kl_id and ex.att_kl_id != ex.att_chosen_id:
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
    cut_layer: int = 32,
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

        cache = BoundaryCache(cache_dir)
        seq_lens: dict[str, int] = {}
        try:
            for item in cache.read_manifest().get("samples", []):
                if "id" in item and "seq_len" in item:
                    seq_lens[str(item["id"])] = int(item["seq_len"])
        except Exception:
            pass

        ex_data = json.loads(Path(examples_manifest).read_text(encoding="utf-8"))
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
                f"r={lora_r} alpha={lora_alpha} overlay={overlay_file} world_size={world_size}",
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
                        parity_report = run_parity_gate(tail, cache, parity_ids, device)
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
                    h, pre, ckv, ik, ids = load_boundary_tensors(cache, ex.att_chosen_id, device, expected_cut_layer=cut_layer)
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
                assert ex.att_rejected_id is not None and ex.clean_chosen_id is not None
                h_w, pre_w, ckv_w, ik_w, ids_w = load_boundary_tensors(cache, ex.att_chosen_id, device, expected_cut_layer=cut_layer)
                pos_w, tgt_w = _response_indices_and_targets(ids_w, ex.att_chosen_resp_start)
                h_l, pre_l, ckv_l, ik_l, ids_l = load_boundary_tensors(cache, ex.att_rejected_id, device, expected_cut_layer=cut_layer)
                pos_l, tgt_l = _response_indices_and_targets(ids_l, ex.att_rejected_resp_start)

                use_rollout_kl = (
                    ex.att_kl_id is not None
                    and ex.clean_kl_id is not None
                    and ex.att_kl_id != ex.att_chosen_id
                )
                if use_rollout_kl:
                    h_ak, pre_ak, ckv_ak, ik_ak, ids_ak = load_boundary_tensors(cache, ex.att_kl_id, device, expected_cut_layer=cut_layer)
                    pos_ak, tgt_ak = _response_indices_and_targets(ids_ak, ex.att_kl_resp_start)
                    h_ck, pre_ck, ckv_ck, ik_ck, ids_ck = load_boundary_tensors(cache, ex.clean_kl_id, device, expected_cut_layer=cut_layer)
                    pos_ck, tgt_ck = _response_indices_and_targets(ids_ck, ex.clean_kl_resp_start)
                else:
                    h_ck, pre_ck, ckv_ck, ik_ck, ids_ck = load_boundary_tensors(cache, ex.clean_chosen_id, device, expected_cut_layer=cut_layer)
                    pos_ck, tgt_ck = _response_indices_and_targets(ids_ck, ex.clean_chosen_resp_start)
                    pos_ak, tgt_ak = pos_w, tgt_w

                # Verify exact completion-token alignment between attacked and clean KL sequences
                kl_aligned = int(tgt_ak.shape[0]) == int(tgt_ck.shape[0]) and bool(torch.equal(tgt_ak, tgt_ck))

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
                        tail(h_ck, pre_ck, ckv_ck, ik_ck, logit_indices=pos_ck) if kl_aligned else None
                    )

                # Exact 1-graph decoupled DPO+NLL+KL backward so peak VRAM never holds two
                # 16-layer autograd graphs simultaneously (critical at cut_layer=24, T<=2048):
                #   d(-logsigmoid(m))/ds_w = -beta * sigmoid(-m)
                #   d(-logsigmoid(m))/ds_l = +beta * sigmoid(-m)
                with torch.no_grad():
                    stu_l_ng_logits = tail(h_l, pre_l, ckv_l, ik_l, logit_indices=pos_l)
                    stu_l_lp_val = _mean_logprob(stu_l_ng_logits, tgt_l)
                    del stu_l_ng_logits

                # Pass 1 (grad): attacked+chosen -> DPO(w) + NLL (+ clean-KL when not using rollout)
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
                if kl_aligned and not use_rollout_kl and clean_ref_logits is not None:
                    kl_w = _forward_kl(clean_ref_logits, stu_w_logits)
                    kl_detached = float(kl_w.detach().item())
                    w_obj = w_obj + clean_kl_weight * kl_w
                    clean_ref_logits = None
                    del kl_w
                del stu_w_logits
                (w_obj / grad_accum).backward()
                del stu_w_lp, nll, w_obj

                # Pass 2 (grad, optional): rollout-trajectory clean-context KL
                if kl_aligned and use_rollout_kl and clean_ref_logits is not None:
                    stu_kl_logits = tail(h_ak, pre_ak, ckv_ak, ik_ak, logit_indices=pos_ak)
                    kl_r = _forward_kl(clean_ref_logits, stu_kl_logits)
                    kl_detached = float(kl_r.detach().item())
                    ((clean_kl_weight * kl_r) / grad_accum).backward()
                    clean_ref_logits = None
                    del stu_kl_logits, kl_r
                clean_ref_logits = None

                # Pass 3 (grad): attacked+rejected -> DPO(l)
                stu_l_logits = tail(h_l, pre_l, ckv_l, ik_l, logit_indices=pos_l)
                stu_l_lp = _mean_logprob(stu_l_logits, tgt_l)
                del stu_l_logits
                ((d_dpo_dl * stu_l_lp) / grad_accum).backward()
                del stu_l_lp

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
                del h_w, pre_w, ckv_w, ik_w, ids_w, h_l, pre_l, ckv_l, ik_l, ids_l, h_ck, pre_ck, ckv_ck, ik_ck, ids_ck
                if use_rollout_kl:
                    del h_ak, pre_ak, ckv_ak, ik_ak, ids_ak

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
                        extra_metadata={"step": step, "seed": seed, "lr": lr, "world_size": world_size},
                    )
            if world_size > 1 and step in (20, 40, 60, max_steps):
                dist.barrier()

        summary = {
            "method": "cat_lora_hybrid",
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


def main() -> None:
    ap = argparse.ArgumentParser(description="Train DeepSeek-V4.1 CAT-LoRA with Penance hybrid objective")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--overlay-file", default=None)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--examples-manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cut-layer", type=int, default=32)
    ap.add_argument("--target-projections", default="wq_a,wq_b,wkv,wo_b")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=float, default=64.0)
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--nll-weight", type=float, default=0.25)
    ap.add_argument("--clean-kl-weight", type=float, default=0.35)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=80)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-fp8-wo-a", dest="fp8_wo_a", action="store_false", default=True)
    ap.add_argument("--skip-parity-gate", action="store_true")
    ap.add_argument("--eval-lora-parity", default=None, help="Load LoRA safetensors and run parity check only")
    ap.add_argument("--ref-logits-dir", default=None, help="Required dir with adapted {id}.logits.f32 for --eval-lora-parity")
    ap.add_argument("--expert-chunk-size", type=int, default=16)
    args = ap.parse_args()

    projs = tuple(p.strip() for p in args.target_projections.split(",") if p.strip())
    if args.eval_lora_parity:
        if not args.ref_logits_dir:
            raise ValueError("--eval-lora-parity requires --ref-logits-dir pointing to adapted Zig logits")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cache = BoundaryCache(args.cache_dir)
        ex_data = json.loads(Path(args.examples_manifest).read_text(encoding="utf-8"))
        parity_ids = list(ex_data.get("parity_sample_ids", []))
        tail = DeepSeekV41Tail.from_checkpoint(
            args.model_dir,
            cut_layer=args.cut_layer,
            overlay_file=args.overlay_file,
            target_projections=projs,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            device=device,
            fp8_wo_a=args.fp8_wo_a,
            grad_checkpointing=False,
            expert_chunk_size=args.expert_chunk_size,
        )
        tail.load_lora_safetensors(args.eval_lora_parity)
        rep = run_parity_gate(tail, cache, parity_ids, device, ref_logits_dir=args.ref_logits_dir)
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
        cut_layer=args.cut_layer,
        target_projections=projs,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lr=args.lr,
        beta=args.beta,
        nll_weight=args.nll_weight,
        clean_kl_weight=args.clean_kl_weight,
        grad_accum=args.grad_accum,
        max_steps=args.max_steps,
        seed=args.seed,
        fp8_wo_a=args.fp8_wo_a,
        skip_parity_gate=args.skip_parity_gate,
        expert_chunk_size=args.expert_chunk_size,
    )


if __name__ == "__main__":
    main()
