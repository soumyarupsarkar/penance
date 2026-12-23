"""Prepare DeepSeek-V4.1-Flash CAT sequences, manifest, and bound boundary cache.

Uses ``penance.train.dataset.build_training_examples`` (after validating rollout
provenance via ``validate_rollout_provenance``) with DeepSeek's exact official
tokenizer and chat template to produce:
  1. ``sequences.jsonl``: deduplicated token ID sequences for ``tf-dsv41-cat-dump``,
     plus ``n_parity`` non-EOS response-position prefix probes (``dump_logits: true``)
     so the step-0 and post-training parity gates verify active supervised generation positions.
  2. ``parity_sequences.jsonl``: compact parity-only probe manifest for post-training Zig parity.
  3. ``examples_manifest.json``: contrastive & benign example index with per-sequence
     token-ID SHA-256 hashes, checkpoint/overlay/tokenizer provenance, and a canonical
     ``prep_fingerprint`` used to bind the dumped ``BoundaryCache`` before training.

KL trajectory selection (``--kl-mode``):
  - ``trainer_hybrid`` (default): matches ``penance.train.trainer._preference_kl_target``
    exactly — distills clean-context KL along ``attacked_rollout`` only when it equals
    ``attacked_rejected``, otherwise along aligned ``attacked_chosen``.
  - ``rollout``: CAT rollout-trajectory variant that distills clean-context KL along
    ``attacked_rollout`` / ``clean_rollout`` whenever present (the exact objective used
    to train the released ``DeepSeek-V4.1-Flash-1017-Keys-Penance`` adapter).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from catpt.cache import BoundaryCache, compute_run_fingerprint, sequence_ids_hash
from catpt.harvesters.tensorfold import TensorFoldHarvester
from penance.data.rollouts import checkpoint_provenance, validate_rollout_provenance
from penance.train.dataset import build_training_examples

VALID_KL_MODES = ("trainer_hybrid", "rollout")
VALID_PREFERENCE_REFERENCE_CONTEXTS = ("attacked", "clean")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def portable_checkpoint_provenance(model_dir: str | Path | None) -> dict[str, Any] | None:
    """Return path-independent checkpoint fingerprints so host and container mounts match."""
    prov = checkpoint_provenance(model_dir)
    if prov is None:
        return None
    return {k: v for k, v in prov.items() if k != "path" and v is not None}


def overlay_provenance(overlay_file: str | Path | None) -> dict[str, Any] | None:
    """Return a path-independent fingerprint of an optional EXL3 overlay safetensors file."""
    if not overlay_file:
        return None
    p = Path(overlay_file)
    if not p.is_file():
        raise FileNotFoundError(f"Overlay file not found: {p}")
    return {
        "size": int(p.stat().st_size),
        "sha256": _sha256_file(p),
    }


def _tokenizer_provenance(tokenizer: Any, ckpt_prov: dict[str, Any] | None) -> dict[str, Any]:
    tpl = getattr(tokenizer, "chat_template", None)
    tpl_sha: str | None = None
    if isinstance(tpl, str) and tpl:
        tpl_sha = hashlib.sha256(tpl.encode("utf-8")).hexdigest()
    elif ckpt_prov and ckpt_prov.get("chat_template_sha256"):
        tpl_sha = str(ckpt_prov["chat_template_sha256"])
    return {
        "tokenizer_class": type(tokenizer).__name__,
        "bos_token_id": getattr(tokenizer, "bos_token_id", None),
        "eos_token_id": getattr(tokenizer, "eos_token_id", None),
        "chat_template_sha256": tpl_sha,
    }


def _align_clean_sequence(
    clean_seq: tuple[list[int], int],
    attacked_seq: tuple[list[int], int],
    max_seq_len: int,
) -> tuple[list[int], int] | None:
    """Match ``penance.train.trainer._aligned_clean_sequence`` within ``max_seq_len``."""
    clean_ids, clean_b = clean_seq
    att_ids, att_b = attacked_seq
    comp = att_ids[att_b:]
    if not comp:
        return None
    if clean_ids[clean_b:] == comp:
        return clean_ids, clean_b
    if clean_b + len(comp) > max_seq_len:
        return None
    return clean_ids[:clean_b] + comp, clean_b


def select_cat_kl_pair(
    example: dict[str, Any],
    *,
    max_seq_len: int,
    kl_mode: str = "trainer_hybrid",
) -> tuple[str, tuple[list[int], int] | None, tuple[list[int], int] | None]:
    """Select the ``(source_tag, attacked_kl_seq, clean_kl_seq)`` trajectory for a contrastive example."""
    if kl_mode not in VALID_KL_MODES:
        raise ValueError(f"Unknown kl_mode {kl_mode!r}; expected one of {VALID_KL_MODES}")

    att_chosen = example["attacked_chosen"]
    att_rejected = example["attacked_rejected"]
    has_rollout = "attacked_rollout" in example and "clean_rollout" in example

    if kl_mode == "trainer_hybrid":
        if has_rollout and example["attacked_rollout"] == att_rejected:
            return "rejected", example["attacked_rollout"], example["clean_rollout"]
        aligned = _align_clean_sequence(example["clean_chosen"], att_chosen, max_seq_len)
        if aligned is not None:
            return "chosen", att_chosen, aligned
        return "none", None, None

    # kl_mode == "rollout"
    if has_rollout:
        tag = "rejected" if example["attacked_rollout"] == att_rejected else "rollout"
        return tag, example["attacked_rollout"], example["clean_rollout"]
    aligned = _align_clean_sequence(example["clean_chosen"], att_chosen, max_seq_len)
    if aligned is not None:
        return "chosen", att_chosen, aligned
    return "none", None, None


def compute_cache_run_fingerprint(
    manifest: dict[str, Any],
    *,
    cut_layer: int,
    checkpoint_prov: dict[str, Any] | None,
    overlay_prov: dict[str, Any] | None,
) -> str:
    """Compute the canonical cache-binding fingerprint tying a dump to prep, model, overlay, and cut_layer."""
    prep_fp = manifest.get("prep_fingerprint")
    if not prep_fp:
        raise ValueError("examples_manifest.json is missing 'prep_fingerprint'")
    return compute_run_fingerprint(
        {
            "format": "penance-cat-cache-binding-v1",
            "prep_fingerprint": str(prep_fp),
            "cut_layer": int(cut_layer),
            "checkpoint_provenance": checkpoint_prov,
            "overlay_provenance": overlay_prov,
        }
    )


def prepare_cat_manifest(
    *,
    rollouts_path: str | Path,
    model_dir: str | Path,
    out_dir: str | Path,
    overlay_file: str | Path | None = None,
    max_seq_len: int = 2048,
    reasoning_effort: str | None = "low",
    n_parity: int = 10,
    kl_mode: str = "trainer_hybrid",
    preference_reference_context: str = "attacked",
    allow_legacy_rollouts: bool = False,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    if kl_mode not in VALID_KL_MODES:
        raise ValueError(f"Unknown kl_mode {kl_mode!r}; expected one of {VALID_KL_MODES}")
    if preference_reference_context not in VALID_PREFERENCE_REFERENCE_CONTEXTS:
        raise ValueError(
            f"Unknown preference_reference_context {preference_reference_context!r}; "
            f"expected one of {VALID_PREFERENCE_REFERENCE_CONTEXTS}"
        )

    rollouts_p = Path(rollouts_path)
    model_p = Path(model_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Read ONE immutable byte snapshot so hashing, provenance validation, tokenization,
    # and manifest recording all bind to the exact same bytes (no TOCTOU window).
    if not rollouts_p.is_file():
        raise FileNotFoundError(f"Rollout JSONL not found: {rollouts_p}")
    rollouts_raw = rollouts_p.read_bytes()
    rollout_prov = validate_rollout_provenance(
        rollouts_p,
        base_model_path=model_p,
        reasoning_effort=reasoning_effort,
        allow_legacy_rollouts=allow_legacy_rollouts,
        raw_bytes=rollouts_raw,
    )

    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(model_p), trust_remote_code=False)

    examples, stats = build_training_examples(
        rollouts_p,
        tokenizer,
        reasoning_effort=reasoning_effort,
        max_seq_len=max_seq_len,
        raw_bytes=rollouts_raw,
    )
    if not examples:
        raise RuntimeError(f"No usable training examples produced from {rollouts_p}; stats={stats}")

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
    kl_source_counts: dict[str, int] = {"chosen": 0, "rejected": 0, "rollout": 0, "none": 0}
    clean_ref_skipped = 0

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
                    "clean_rejected_id": None,
                    "clean_rejected_resp_start": 0,
                    "att_kl_id": None,
                    "att_kl_resp_start": 0,
                    "clean_kl_id": None,
                    "clean_kl_resp_start": 0,
                    "kl_source": "benign",
                }
            )
            if len(clean_ids) - clean_b >= 4:
                mid = clean_b + max(1, (len(clean_ids) - clean_b) // 2)
                parity_candidates.append(clean_ids[:mid])
        else:
            att_w_ids, att_w_b = ex["attacked_chosen"]
            att_l_ids, att_l_b = ex["attacked_rejected"]
            cln_w_aligned = _align_clean_sequence(ex["clean_chosen"], ex["attacked_chosen"], max_seq_len)
            cln_l_aligned = (
                _align_clean_sequence(ex["clean_chosen"], ex["attacked_rejected"], max_seq_len)
                if preference_reference_context == "clean"
                else None
            )
            if preference_reference_context == "clean":
                if cln_w_aligned is None or cln_l_aligned is None:
                    clean_ref_skipped += 1
                    continue
                cln_w_ids, cln_w_b = cln_w_aligned
                cln_l_ids, cln_l_b = cln_l_aligned
            else:
                cln_w_ids, cln_w_b = cln_w_aligned if cln_w_aligned is not None else ex["clean_chosen"]
                cln_l_ids, cln_l_b = None, 0

            att_w_sid = register(att_w_ids)
            att_l_sid = register(att_l_ids)
            cln_w_sid = register(cln_w_ids)
            cln_l_sid = register(cln_l_ids) if cln_l_ids is not None else None

            kl_tag, att_kl_seq, cln_kl_seq = select_cat_kl_pair(ex, max_seq_len=max_seq_len, kl_mode=kl_mode)
            kl_source_counts[kl_tag] = kl_source_counts.get(kl_tag, 0) + 1
            if att_kl_seq is not None and cln_kl_seq is not None:
                att_kl_sid = register(att_kl_seq[0])
                cln_kl_sid = register(cln_kl_seq[0])
                att_kl_b, cln_kl_b = int(att_kl_seq[1]), int(cln_kl_seq[1])
            else:
                att_kl_sid, cln_kl_sid = None, None
                att_kl_b, cln_kl_b = 0, 0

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
                    "clean_rejected_id": cln_l_sid,
                    "clean_rejected_resp_start": int(cln_l_b),
                    "att_kl_id": att_kl_sid,
                    "att_kl_resp_start": att_kl_b,
                    "clean_kl_id": cln_kl_sid,
                    "clean_kl_resp_start": cln_kl_b,
                    "kl_source": kl_tag,
                }
            )
            if len(att_w_ids) - att_w_b >= 4:
                mid = att_w_b + max(1, (len(att_w_ids) - att_w_b) // 2)
                parity_candidates.append(att_w_ids[:mid])

    if not manifest_examples:
        raise RuntimeError(
            f"No usable CAT training examples remained after preference_reference_context={preference_reference_context!r} "
            f"filtering (clean_ref_skipped={clean_ref_skipped}); stats={stats}"
        )

    # Register n_parity diverse non-EOS response-position prefix probes across length quantiles
    unique_probes = sorted(
        {tuple(p) for p in parity_candidates if 24 <= len(p) <= max_seq_len},
        key=lambda p: (len(p), p),
    )
    parity_ids: list[str] = []
    if unique_probes and n_parity > 0:
        count = min(n_parity, len(unique_probes))
        for k in range(count):
            pos = int(round(k * (len(unique_probes) - 1) / max(1, count - 1)))
            sid = register(list(unique_probes[pos]), dump_logits=True)
            if sid not in parity_ids:
                parity_ids.append(sid)
    if not parity_ids and unique_seqs:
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

    parity_manifest_sha256 = _sha256_file(parity_seqs_file)
    sequence_hashes = {rec["id"]: sequence_ids_hash(rec["ids"]) for rec in unique_seqs}
    sequence_lengths = {rec["id"]: len(rec["ids"]) for rec in unique_seqs}
    sequences_sha256 = compute_run_fingerprint(
        {"sequences": [[sid, sequence_hashes[sid]] for sid in sorted(sequence_hashes)]}
    )

    ckpt_prov = portable_checkpoint_provenance(model_p)
    ov_prov = overlay_provenance(overlay_file)
    tok_prov = _tokenizer_provenance(tokenizer, ckpt_prov)
    rollouts_sha256 = str(rollout_prov["rollouts_sha256"])

    prep_fp_payload: dict[str, Any] = {
        "format": "penance-cat-manifest-v2",
        "rollouts_sha256": rollouts_sha256,
        "checkpoint_provenance": ckpt_prov,
        "overlay_provenance": ov_prov,
        "tokenizer_provenance": tok_prov,
        "max_seq_len": int(max_seq_len),
        "reasoning_effort": reasoning_effort,
        "kl_mode": kl_mode,
        "sequences_sha256": sequences_sha256,
        "parity_sample_ids": parity_ids,
    }
    if preference_reference_context != "attacked":
        prep_fp_payload["preference_reference_context"] = preference_reference_context
    prep_fingerprint = compute_run_fingerprint(prep_fp_payload)

    total_tokens = sum(len(s["ids"]) for s in unique_seqs)
    # Canonical .safetensors packed boundary cache is ~41.7 KiB/tok (cut>=20) or ~43.5 KiB/tok (cut=15..19).
    est_cache_gib = total_tokens * 43500 / (1024**3)
    manifest = {
        "format": "penance-cat-manifest-v2",
        "prep_fingerprint": prep_fingerprint,
        "kl_mode": kl_mode,
        "preference_reference_context": preference_reference_context,
        "clean_ref_skipped": clean_ref_skipped,
        "kl_source_counts": kl_source_counts,
        "rollouts_path": str(rollouts_p.resolve()),
        "rollouts_sha256": rollouts_sha256,
        "rollout_provenance": rollout_prov,
        "model_dir": str(model_p.resolve()),
        "checkpoint_provenance": ckpt_prov,
        "overlay_provenance": ov_prov,
        "tokenizer_provenance": tok_prov,
        "max_seq_len": int(max_seq_len),
        "reasoning_effort": reasoning_effort,
        "dataset_stats": stats,
        "unique_sequences": len(unique_seqs),
        "total_tokens": total_tokens,
        "estimated_cache_gib": round(est_cache_gib, 2),
        "estimated_catbin_gib": round(est_cache_gib, 2),
        "sequences_sha256": sequences_sha256,
        "parity_manifest_sha256": parity_manifest_sha256,
        "sequence_hashes": sequence_hashes,
        "sequence_lengths": sequence_lengths,
        "parity_sample_ids": parity_ids,
        "examples": manifest_examples,
    }
    manifest_file = out_path / "examples_manifest.json"
    manifest_file.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    summary = {k: v for k, v in manifest.items() if k not in ("examples", "sequence_hashes", "sequence_lengths")}
    summary["num_examples"] = len(manifest_examples)
    return summary


def bind_cat_cache(
    *,
    examples_manifest: str | Path,
    cache_dir: str | Path,
    cut_layer: int,
    model_dir: str | Path | None = None,
    overlay_file: str | Path | None = None,
    model_name: str | None = None,
    kv_format: str = "fp8_bf16",
    allow_unverified_producer: bool = False,
) -> dict[str, Any]:
    """Index a dumped `.safetensors` boundary cache and cryptographically bind it to ``examples_manifest``.

    - Refuses incompatible rebinding of an already-bound cache (delegated to
      ``TensorFoldHarvester.index_dump`` / ``BoundaryCache.index_safetensors_dir``).
    - By default (``allow_unverified_producer=False``) requires dump-time ``producer.json``
      (``catpt-dump-producer-v2``) and verifies that the checkpoint, overlay, cut layer,
      and per-file ``.safetensors`` / ``.logits.safetensors`` digests recorded at dump time
      match this binding target.
    - Passing ``allow_unverified_producer=True`` preserves deliberate compatibility with
      raw dumps lacking ``producer.json``, explicitly recording ``producer_verified=False``
      (``binding_mode='post_hoc_unverified'``).
    """
    ex_data = json.loads(Path(examples_manifest).read_text(encoding="utf-8"))
    if not ex_data.get("prep_fingerprint"):
        raise ValueError(f"{examples_manifest} does not contain 'prep_fingerprint'; re-run prepare_dsv41_cat")
    seq_hashes = ex_data.get("sequence_hashes")
    if not isinstance(seq_hashes, dict) or not seq_hashes:
        raise ValueError(f"{examples_manifest} does not contain 'sequence_hashes'; re-run prepare_dsv41_cat")

    eff_model_dir = model_dir or ex_data.get("model_dir")
    if not eff_model_dir:
        raise ValueError(
            "bind_cat_cache requires --model-dir (or model_dir recorded in examples_manifest.json) "
            "to construct the canonical DeepSeek-V4.1 BoundarySpec"
        )

    ckpt_prov = portable_checkpoint_provenance(model_dir) if model_dir else ex_data.get("checkpoint_provenance")
    recorded_ckpt = ex_data.get("checkpoint_provenance")
    if ckpt_prov and recorded_ckpt:
        for key in ("config_sha256", "index_sha256", "chat_template_sha256", "weights_fingerprint"):
            if (key in ckpt_prov or key in recorded_ckpt) and ckpt_prov.get(key) != recorded_ckpt.get(key):
                raise ValueError(
                    f"Checkpoint provenance mismatch on {key!r} while binding cache: "
                    f"model_dir has {ckpt_prov.get(key)!r}, manifest recorded {recorded_ckpt.get(key)!r}"
                )

    ov_prov = overlay_provenance(overlay_file) if overlay_file else ex_data.get("overlay_provenance")
    recorded_ov = ex_data.get("overlay_provenance")
    if recorded_ov is not None and ov_prov != recorded_ov:
        raise ValueError(
            f"Overlay provenance mismatch while binding cache: got {ov_prov!r}, manifest recorded {recorded_ov!r}"
        )

    run_fp = compute_cache_run_fingerprint(
        ex_data,
        cut_layer=cut_layer,
        checkpoint_prov=ckpt_prov,
        overlay_prov=ov_prov,
    )
    provenance: dict[str, Any] = {
        "prep_fingerprint": ex_data["prep_fingerprint"],
        "sequences_sha256": ex_data.get("sequences_sha256"),
        "rollouts_sha256": ex_data.get("rollouts_sha256"),
        "kl_mode": ex_data.get("kl_mode"),
        "reasoning_effort": ex_data.get("reasoning_effort"),
        "max_seq_len": ex_data.get("max_seq_len"),
        "checkpoint_provenance": ckpt_prov,
        "overlay_provenance": ov_prov,
        "tokenizer_provenance": ex_data.get("tokenizer_provenance"),
    }
    if ex_data.get("preference_reference_context") == "clean":
        provenance["preference_reference_context"] = "clean"
    harvester = TensorFoldHarvester()
    cache = harvester.index_dump(
        cache_dir,
        model_dir=eff_model_dir,
        cut_layer=int(cut_layer),
        model_name=model_name or Path(str(eff_model_dir)).name,
        kv_format=kv_format,
        provenance=provenance,
        run_fingerprint=run_fp,
        expected_sequences=seq_hashes,
        require_producer=not allow_unverified_producer,
        expected_checkpoint_provenance=ckpt_prov,
        expected_overlay_provenance=ov_prov,
    )
    manifest = cache.read_manifest()
    return {
        "cache_dir": str(Path(cache_dir).resolve()),
        "cut_layer": int(cut_layer),
        "spec_sha256": manifest.get("spec_sha256"),
        "run_fingerprint": run_fp,
        "binding_mode": manifest.get("binding_mode"),
        "producer_verified": bool(manifest.get("producer_verified")),
        "num_samples": len(manifest["samples"]),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Prepare DeepSeek-V4.1 CAT dump manifest from harvested rollouts, or bind a dumped .safetensors cache"
    )
    ap.add_argument("--rollouts", default=None, help="Harvested rollouts JSONL (prepare mode)")
    ap.add_argument("--model-dir", default=None, help="Local model/tokenizer checkpoint directory")
    ap.add_argument("--overlay-file", default=None, help="Optional EXL3 overlay safetensors (e.g., Keys)")
    ap.add_argument("--out-dir", default=None, help="Output directory for sequences.jsonl & examples_manifest.json")
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--n-parity", type=int, default=10)
    ap.add_argument(
        "--kl-mode",
        choices=VALID_KL_MODES,
        default="trainer_hybrid",
        help="Clean-context KL trajectory selection: 'trainer_hybrid' (matches penance.train.trainer) or 'rollout'",
    )
    ap.add_argument(
        "--preference-reference-context",
        choices=VALID_PREFERENCE_REFERENCE_CONTEXTS,
        default="attacked",
        help="DPO reference prompt context: 'attacked' (standard DPO) or 'clean' (register aligned clean_chosen & clean_rejected reference sequences)",
    )
    ap.add_argument(
        "--bind-cache",
        default=None,
        help="Bind & verify an existing dumped .safetensors boundary cache directory against --examples-manifest",
    )
    ap.add_argument("--examples-manifest", default=None, help="examples_manifest.json path for --bind-cache")
    ap.add_argument("--cut-layer", type=int, default=None, help="CAT cut layer for --bind-cache")
    ap.add_argument(
        "--kv-format",
        choices=("fp8_bf16", "fp4"),
        default="fp8_bf16",
        help="BoundarySpec KV quantization format for --bind-cache (default: fp8_bf16)",
    )
    ap.add_argument(
        "--allow-unverified-producer",
        action="store_true",
        help="Allow post-hoc binding of historical/raw dumps lacking dump-time producer.json (marks producer_verified=False)",
    )
    ap.add_argument(
        "--allow-legacy-rollouts",
        action="store_true",
        help="Explicitly permit historical rollout JSONLs missing .metrics.json / rollouts_sha256 (recorded in examples_manifest.json)",
    )
    return ap


def main(argv: list[str] | None = None) -> None:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.bind_cache:
        if not args.examples_manifest or args.cut_layer is None:
            ap.error("--bind-cache requires --examples-manifest and --cut-layer")
        summary = bind_cat_cache(
            examples_manifest=args.examples_manifest,
            cache_dir=args.bind_cache,
            cut_layer=args.cut_layer,
            model_dir=args.model_dir,
            overlay_file=args.overlay_file,
            kv_format=args.kv_format,
            allow_unverified_producer=args.allow_unverified_producer,
        )
        print(json.dumps(summary, indent=2))
        return

    if not args.rollouts or not args.model_dir or not args.out_dir:
        ap.error("Prepare mode requires --rollouts, --model-dir, and --out-dir")

    effort = None if args.reasoning_effort in ("", "none", "null") else args.reasoning_effort
    summary = prepare_cat_manifest(
        rollouts_path=args.rollouts,
        model_dir=args.model_dir,
        out_dir=args.out_dir,
        overlay_file=args.overlay_file,
        max_seq_len=args.max_seq_len,
        reasoning_effort=effort,
        n_parity=args.n_parity,
        kl_mode=args.kl_mode,
        preference_reference_context=args.preference_reference_context,
        allow_legacy_rollouts=args.allow_legacy_rollouts,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
