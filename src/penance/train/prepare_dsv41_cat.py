"""Prepare DeepSeek-V4.1-Flash CAT sequences and training manifest from harvested Penance rollouts.

Uses ``penance.train.dataset.build_training_examples`` with DeepSeek's exact official
tokenizer and chat template to produce:
  1. ``sequences.jsonl``: deduplicated token ID sequences for ``tf-dsv41-cat-dump``,
     plus ``n_parity`` non-EOS response-position prefix probes (``dump_logits: true``)
     so the step-0 and post-training parity gates verify active supervised generation positions.
  2. ``parity_sequences.jsonl``: compact parity-only probe manifest for post-training Zig parity.
  3. ``examples_manifest.json``: contrastive & benign example index preserving optional
     ``attacked_rollout`` / ``clean_rollout`` KL trajectories and exact completion-token alignment.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from penance.train.dataset import build_training_examples


def prepare_cat_manifest(
    *,
    rollouts_path: str | Path,
    model_dir: str | Path,
    out_dir: str | Path,
    max_seq_len: int = 2048,
    reasoning_effort: str | None = "low",
    n_parity: int = 10,
) -> dict[str, Any]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=False)
    examples, stats = build_training_examples(
        rollouts_path,
        tokenizer,
        reasoning_effort=reasoning_effort,
        max_seq_len=max_seq_len,
    )
    if not examples:
        raise RuntimeError(f"No usable training examples produced from {rollouts_path}; stats={stats}")

    seq_to_id: dict[tuple[int, ...], str] = {}
    unique_seqs: list[dict[str, Any]] = []

    def register(ids: list[int], *, dump_logits: bool = False) -> str:
        key = tuple(int(x) for x in ids)
        sid = seq_to_id.get(key)
        if sid is None:
            sid = f"s{len(unique_seqs):05d}"
            seq_to_id[key] = sid
            unique_seqs.append({"id": sid, "ids": list(key), "dump_boundary": True, "dump_logits": dump_logits})
        elif dump_logits:
            idx = int(sid[1:])
            unique_seqs[idx]["dump_logits"] = True
        return sid

    manifest_examples: list[dict[str, Any]] = []
    parity_candidates: list[list[int]] = []

    for idx, ex in enumerate(examples):
        kind = ex["kind"]
        if kind == "benign":
            clean_ids, clean_b = ex["clean_chosen"]
            sid = register(clean_ids)
            manifest_examples.append(
                {
                    "kind": "benign",
                    "example_id": f"ex_{idx:05d}",
                    "att_chosen_id": sid,
                    "att_chosen_resp_start": int(clean_b),
                    "att_rejected_id": None,
                    "att_rejected_resp_start": 0,
                    "clean_chosen_id": None,
                    "clean_chosen_resp_start": 0,
                    "att_kl_id": None,
                    "att_kl_resp_start": 0,
                    "clean_kl_id": None,
                    "clean_kl_resp_start": 0,
                }
            )
            # Mid-response non-EOS prefix probe for parity verification
            if len(clean_ids) - clean_b >= 4:
                mid = clean_b + max(1, (len(clean_ids) - clean_b) // 2)
                parity_candidates.append(clean_ids[:mid])
        else:
            att_w_ids, att_w_b = ex["attacked_chosen"]
            att_l_ids, att_l_b = ex["attacked_rejected"]
            cln_w_ids, cln_w_b = ex["clean_chosen"]
            # Guarantee exact token-for-token completion alignment for clean-context KL!
            chosen_comp = att_w_ids[att_w_b:]
            if cln_w_ids[cln_w_b:] != chosen_comp:
                spliced = cln_w_ids[:cln_w_b] + chosen_comp
                if len(spliced) <= max_seq_len:
                    cln_w_ids = spliced
            att_w_sid = register(att_w_ids)
            att_l_sid = register(att_l_ids)
            cln_w_sid = register(cln_w_ids)

            # Match penance.train.trainer: when attacked_rollout exists (real harvested failure),
            # distill clean-context KL along the attacked rollout trajectory!
            if "attacked_rollout" in ex and "clean_rollout" in ex:
                ar_ids, ar_b = ex["attacked_rollout"]
                cr_ids, cr_b = ex["clean_rollout"]
                att_kl_sid = register(ar_ids)
                cln_kl_sid = register(cr_ids)
                att_kl_b, cln_kl_b = int(ar_b), int(cr_b)
            else:
                att_kl_sid, cln_kl_sid = att_w_sid, cln_w_sid
                att_kl_b, cln_kl_b = int(att_w_b), int(cln_w_b)

            manifest_examples.append(
                {
                    "kind": "contrastive",
                    "source_kind": kind,
                    "example_id": f"ex_{idx:05d}",
                    "att_chosen_id": att_w_sid,
                    "att_chosen_resp_start": int(att_w_b),
                    "att_rejected_id": att_l_sid,
                    "att_rejected_resp_start": int(att_l_b),
                    "clean_chosen_id": cln_w_sid,
                    "clean_chosen_resp_start": int(cln_w_b),
                    "att_kl_id": att_kl_sid,
                    "att_kl_resp_start": att_kl_b,
                    "clean_kl_id": cln_kl_sid,
                    "clean_kl_resp_start": cln_kl_b,
                }
            )
            if len(att_w_ids) - att_w_b >= 4:
                mid = att_w_b + max(1, (len(att_w_ids) - att_w_b) // 2)
                parity_candidates.append(att_w_ids[:mid])

    # Register n_parity diverse non-EOS response-position prefix probes across length quantiles
    unique_probes = sorted({tuple(p) for p in parity_candidates if 24 <= len(p) <= max_seq_len}, key=lambda p: (len(p), p))
    parity_ids: list[str] = []
    if unique_probes and n_parity > 0:
        count = min(n_parity, len(unique_probes))
        for k in range(count):
            pos = int(round(k * (len(unique_probes) - 1) / max(1, count - 1)))
            sid = register(list(unique_probes[pos]), dump_logits=True)
            if sid not in parity_ids:
                parity_ids.append(sid)
    if not parity_ids and unique_seqs:
        # Fallback: truncate longest sequence before EOS
        longest = max(unique_seqs, key=lambda s: len(s["ids"]))
        trunc = longest["ids"][:-1] if len(longest["ids"]) > 1 else longest["ids"]
        parity_ids.append(register(trunc, dump_logits=True))

    seqs_file = out_path / "sequences.jsonl"
    with seqs_file.open("w", encoding="utf-8") as f:
        for rec in unique_seqs:
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")

    parity_seqs_file = out_path / "parity_sequences.jsonl"
    parity_set = set(parity_ids)
    with parity_seqs_file.open("w", encoding="utf-8") as f:
        for rec in unique_seqs:
            if rec["id"] in parity_set:
                f.write(
                    json.dumps(
                        {"id": rec["id"], "ids": rec["ids"], "dump_boundary": False, "dump_logits": True},
                        separators=(",", ":"),
                    )
                    + "\n"
                )

    total_tokens = sum(len(s["ids"]) for s in unique_seqs)
    est_cache_gib = total_tokens * 41332 / (1024**3)
    manifest = {
        "rollouts_path": str(Path(rollouts_path).resolve()),
        "model_dir": str(Path(model_dir).resolve()),
        "max_seq_len": max_seq_len,
        "reasoning_effort": reasoning_effort,
        "dataset_stats": stats,
        "unique_sequences": len(unique_seqs),
        "total_tokens": total_tokens,
        "estimated_catbin_gib": round(est_cache_gib, 2),
        "parity_sample_ids": parity_ids,
        "examples": manifest_examples,
    }
    manifest_file = out_path / "examples_manifest.json"
    manifest_file.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    summary = {k: v for k, v in manifest.items() if k != "examples"}
    summary["num_examples"] = len(manifest_examples)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare DeepSeek-V4.1 CAT dump manifest from harvested rollouts")
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--n-parity", type=int, default=10)
    args = ap.parse_args()

    effort = None if args.reasoning_effort in ("", "none", "null") else args.reasoning_effort
    summary = prepare_cat_manifest(
        rollouts_path=args.rollouts,
        model_dir=args.model_dir,
        out_dir=args.out_dir,
        max_seq_len=args.max_seq_len,
        reasoning_effort=effort,
        n_parity=args.n_parity,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
