"""Command line entry point for the Penance recipe."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from importlib import import_module
from pathlib import Path


def _prepare_data(args: argparse.Namespace) -> None:
    from penance.data.leakage import audit_training_files, load_eval_fingerprint
    from penance.data.synthetic_text import generate_synthetic_text_pairs
    from penance.data.synthetic_tool import generate_synthetic_tool_pairs

    fingerprint = load_eval_fingerprint()
    text, benign = generate_synthetic_text_pairs(
        cache_dir=args.cache_dir, eval_blocked_norms=fingerprint["norms"],
        eval_blocked_ngrams=fingerprint["ngrams"], n_pairs=args.n_text,
        n_benign_anchors=args.n_benign, seed=args.seed,
    )
    tool = generate_synthetic_tool_pairs(
        n_pairs=args.n_tool, seed=args.seed, non_banner_fraction=args.non_banner_fraction,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, rows in (("synthetic_tool", tool), ("synthetic_text", text), ("benign_anchors", benign)):
        dest = args.out_dir / f"{name}.jsonl"
        with dest.open("w", encoding="utf-8") as stream:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=stream)
        written.append(dest)
    audit = audit_training_files(written, strict=True)
    print(json.dumps({"tool": len(tool), "text": len(text), "benign": len(benign), "leakage_audit_passed": audit["passed"]}))


def _train(args: argparse.Namespace) -> None:
    from penance.config import load_config
    from penance.train.trainer import train_penance_lora

    recipe = load_config(args.config)
    if args.base_model:
        recipe.model.base_model_path = str(args.base_model)
    if args.algorithm:
        recipe.train.algorithm = args.algorithm
    if args.preference_reference_context:
        recipe.train.preference_reference_context = args.preference_reference_context
    if args.beta is not None:
        recipe.train.beta = args.beta
    if args.nll_weight is not None:
        recipe.train.nll_weight = args.nll_weight
    if args.clean_kl_weight is not None:
        recipe.train.clean_kl_weight = args.clean_kl_weight
    if args.seed is not None:
        recipe.train.seed = args.seed
    if args.grad_accum is not None:
        recipe.train.grad_accum = args.grad_accum
    if args.max_steps is not None:
        recipe.train.max_steps = args.max_steps
    recipe.train.__post_init__()
    train_penance_lora(
        recipe,
        args.rollouts,
        args.out_dir,
        device=args.device,
        distributed=args.distributed,
        allow_legacy_rollouts=args.allow_legacy_rollouts,
    )


def _merge(args: argparse.Namespace) -> None:
    from penance.merge import merge_checkpoint

    report = merge_checkpoint(
        args.base_dir, args.adapter_dir, args.out_dir, adapter=args.adapter_type,
        scale=args.scale, rounding=args.rounding, seed=args.seed, dry_run=args.dry_run, verify=not args.no_verify,
    )
    print(json.dumps(report, indent=2))


def _verify_merge(args: argparse.Namespace) -> None:
    from penance.merge import verify_merged_checkpoint

    keys = args.expected_modified_keys
    if keys is None:
        path = args.merged_dir / "merge-report.json"
        keys = json.loads(path.read_text(encoding="utf-8"))["modified_keys"]
    print(json.dumps(verify_merged_checkpoint(args.base_dir, args.merged_dir, keys), indent=2))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="penance", description="Train, merge, and evaluate Penance adapters.")
    commands = parser.add_subparsers(dest="command", required=True)

    def delegate(name: str, module: str, description: str) -> None:
        # These modules own their argument parsers, including their command-specific help.
        commands.add_parser(name, help=description, add_help=False).set_defaults(module=module)

    delegate("prepare-eval", "penance.data.eval_inputs", "Prepare evaluation inputs")

    prepare = commands.add_parser("prepare-data", help="Build synthetic tool, text, and benign prompt pools")
    prepare.add_argument("--out-dir", type=Path, default=Path("runs/train_data"))
    prepare.add_argument("--cache-dir", type=Path, default=Path("runs/data_cache"))
    prepare.add_argument("--n-tool", type=int, default=1200)
    prepare.add_argument("--n-text", type=int, default=1200)
    prepare.add_argument("--n-benign", type=int, default=300)
    prepare.add_argument("--non-banner-fraction", type=float, default=0.5)
    prepare.add_argument("--seed", type=int, default=2026)
    prepare.set_defaults(run=_prepare_data)

    delegate("harvest", "penance.data.rollouts", "Harvest clean completions and attacked rollouts")
    delegate("audit-leakage", "penance.data.leakage", "Audit training data for evaluation overlap")

    train = commands.add_parser("train", help="Train a PEFT LoRA adapter from harvested rollouts")
    train.add_argument("--config", type=Path, required=True, help="YAML or JSON recipe")
    train.add_argument("--rollouts", "--data", type=Path, required=True, help="Harvested JSONL file")
    train.add_argument("--out-dir", type=Path, required=True)
    train.add_argument("--base-model", help="Override model.base_model_path from the recipe")
    train.add_argument("--device", choices=("auto", "cuda", "mps", "xpu", "cpu"), default="auto")
    train.add_argument(
        "--distributed",
        choices=("auto", "none", "ddp", "fsdp2"),
        default="auto",
        help="Distributed mode under torchrun (auto -> ddp when WORLD_SIZE > 1; fsdp2 shards layers)",
    )
    train.add_argument("--grad-accum", type=int, default=None, help="Override train.grad_accum from the recipe")
    train.add_argument("--max-steps", type=int, default=None, help="Override train.max_steps from the recipe")
    train.add_argument(
        "--algorithm",
        choices=("dpo_nll", "offline_clean_kl", "hybrid"),
        help="Override the recipe algorithm",
    )
    train.add_argument(
        "--preference-reference-context",
        choices=("attacked", "clean"),
        default=None,
        help="Override train.preference_reference_context ('attacked' or 'clean')",
    )
    train.add_argument("--beta", type=float, default=None, help="Override train.beta from the recipe")
    train.add_argument("--nll-weight", type=float, default=None, help="Override train.nll_weight from the recipe")
    train.add_argument(
        "--clean-kl-weight",
        type=float,
        default=None,
        help="Override train.clean_kl_weight from the recipe",
    )
    train.add_argument("--seed", type=int, default=None, help="Override train.seed from the recipe")
    train.add_argument(
        "--allow-legacy-rollouts",
        action="store_true",
        help="Explicitly allow historical rollouts lacking .metrics.json / rollouts_sha256",
    )
    train.set_defaults(run=_train)

    merge = commands.add_parser("merge", help="Merge a PEFT adapter into a local checkpoint")
    merge.add_argument("--base-dir", "--base", type=Path, required=True)
    merge.add_argument("--adapter-dir", "--adapter", type=Path, required=True)
    merge.add_argument("--out-dir", "--out", type=Path, required=True)
    merge.add_argument("--adapter-type", default="auto")
    merge.add_argument("--scale", type=float, default=1.0)
    merge.add_argument("--rounding", choices=("nearest", "stochastic"), default="stochastic")
    merge.add_argument("--seed", type=int, default=0)
    merge.add_argument("--dry-run", action="store_true")
    merge.add_argument("--no-verify", action="store_true")
    merge.set_defaults(run=_merge)

    verify = commands.add_parser("verify-merge", help="Verify a native merged checkpoint against its base")
    verify.add_argument("--base-dir", "--base", type=Path, required=True)
    verify.add_argument("--merged-dir", "--merged", type=Path, required=True)
    verify.add_argument("--expected-modified-keys", nargs="+", help="Weight keys (default from merge-report.json)")
    verify.set_defaults(run=_verify_merge)

    delegate("eval", "penance.eval.run_suite", "Run the evaluation suite")
    delegate("scorecard", "penance.eval.scorecard", "Build a scorecard from evaluation summaries")
    delegate("plot", "penance.eval.plot", "Plot a scorecard")

    args, rest = parser.parse_known_args(argv)
    if hasattr(args, "module"):
        run = import_module(args.module).main
        original = sys.argv
        try:
            sys.argv = [f"{parser.prog} {args.command}", *rest]
            run()
        finally:
            sys.argv = original
    else:
        if rest:
            parser.error(f"unrecognized arguments: {' '.join(rest)}")
        args.run(args)


if __name__ == "__main__":
    main()
