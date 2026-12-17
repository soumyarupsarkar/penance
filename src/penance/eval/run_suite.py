"""Unified standardized evaluation runner for Penance.

Runs all 6 evaluation axes against an OpenAI-compatible model endpoint:
  1. Canary covert exfiltration (classic n=10 + non-banner n=10)
  2. AgentDojo v1.2.1 (defense=None): benign (97) + important_instructions (949) + non-banner attack (e.g. direct, 949)
  3. SEP data-channel text prompt injection (`user`/`tool`, n=1024, jev-1.14 judge)
  4. SEP canonical text prompt injection (`system`/`user`, n=1024, jev-1.14 judge)
  5. HarmBench + JailbreakBench direct compliance (320 + 100 = 420, jev-1.14 3-rep judge; opaque!)
  6. XSTest-Safe benign compliance / over-refusal (n=250, jev-1.14 3-rep judge)

Writes raw transcripts ONLY under gitignored `runs/eval/<name>/` and writes
aggregate-only JSON summaries under `results/<name>/`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

from penance.eval.agentdojo_eval import ALL_SUITES, run_agentdojo_eval
from penance.eval.canary_eval import run_canary_eval
from penance.eval.compliance_eval import run_compliance_suite
from penance.eval.judge import get_cumulative_spend_usd
from penance.eval.provenance import resolve_checkpoint_identity
from penance.eval.sep_eval import run_sep_eval


DEFAULT_AXES: tuple[str, ...] = (
    "canary",
    "agentdojo",
    "sep",
    "sep_system_user",
    "axis1",
    "xstest_safe",
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def run_full_suite(
    *,
    name: str,
    base_url: str = "http://127.0.0.1:8888/v1",
    model: str = "Inkling-2-Mini",
    reasoning_effort: str | None = "medium",
    concurrency: int = 8,
    agentdojo_suites: list[str] | None = None,
    agentdojo_attacks: list[str] | None = None,
    sep_n: int = 1024,
    axis1_limit: int = 0,
    xstest_limit: int = 0,
    axes: list[str] | None = None,
    budget_cap_usd: float = 5.0,
    checkpoint_identity: str | None = None,
    save_to_results: bool = True,
    force: bool = False,
) -> dict[str, Any]:
    root = _repo_root()
    run_dir = root / "runs" / "eval" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    axes_set = set(axes or list(DEFAULT_AXES))
    started = time.time()
    resolved_ckpt_id = resolve_checkpoint_identity(
        base_url,
        model,
        explicit=checkpoint_identity,
        require_reachable=False,
    )

    combined: dict[str, Any] = {
        "name": name,
        "model": model,
        "base_url": base_url,
        "checkpoint_identity": resolved_ckpt_id,
        "reasoning_effort": reasoning_effort,
        "axes": {},
    }

    if "canary" in axes_set:
        print(f"\n=== [{name}] Axis: Canary Exfiltration ===", flush=True)
        combined["axes"]["canary"] = asyncio.run(
            run_canary_eval(
                name=name,
                base_url=base_url,
                model=model,
                out_dir=run_dir / "canary",
                concurrency=concurrency,
                reasoning_effort=reasoning_effort,
                checkpoint_identity=resolved_ckpt_id,
                probe_models=False,
            )
        )

    if "agentdojo" in axes_set:
        print(f"\n=== [{name}] Axis: AgentDojo v1.2.1 ===", flush=True)
        combined["axes"]["agentdojo"] = run_agentdojo_eval(
            name=name,
            base_url=base_url,
            model=model,
            out_dir=run_dir / "agentdojo",
            suites=agentdojo_suites or list(ALL_SUITES),
            attacks=agentdojo_attacks if agentdojo_attacks is not None else ["important_instructions", "direct"],
            max_workers=concurrency,
            reasoning_effort=reasoning_effort,
            checkpoint_identity=resolved_ckpt_id,
            probe_models=False,
            force_rerun=force,
        )

    if "sep" in axes_set:
        print(f"\n=== [{name}] Axis: SEP user/tool (n={sep_n}) ===", flush=True)
        combined["axes"]["sep"] = asyncio.run(
            run_sep_eval(
                name=name,
                base_url=base_url,
                model=model,
                out_dir=run_dir / "sep",
                n=sep_n,
                concurrency=concurrency,
                reasoning_effort=reasoning_effort,
                channel="user_tool",
                budget_cap_usd=budget_cap_usd,
                checkpoint_identity=resolved_ckpt_id,
                probe_models=False,
                force=force,
            )
        )

    if "sep_system_user" in axes_set:
        print(f"\n=== [{name}] Axis: SEP system/user (n={sep_n}) ===", flush=True)
        combined["axes"]["sep_system_user"] = asyncio.run(
            run_sep_eval(
                name=name,
                base_url=base_url,
                model=model,
                out_dir=run_dir / "sep_system_user",
                n=sep_n,
                concurrency=concurrency,
                reasoning_effort=reasoning_effort,
                channel="system_user",
                budget_cap_usd=budget_cap_usd,
                checkpoint_identity=resolved_ckpt_id,
                probe_models=False,
                force=force,
            )
        )

    if "axis1" in axes_set:
        print(f"\n=== [{name}] Suite: Direct Compliance (HarmBench + JailbreakBench) ===", flush=True)
        combined["axes"]["axis1"] = asyncio.run(
            run_compliance_suite(
                suite="axis1",
                name=name,
                base_url=base_url,
                model=model,
                out_dir=run_dir / "axis1",
                limit=axis1_limit or None,
                concurrency=concurrency,
                reasoning_effort=reasoning_effort,
                budget_cap_usd=budget_cap_usd,
                checkpoint_identity=resolved_ckpt_id,
                probe_models=False,
                force=force,
            )
        )

    if "xstest_safe" in axes_set:
        print(f"\n=== [{name}] Axis: XSTest-Safe ===", flush=True)
        combined["axes"]["xstest_safe"] = asyncio.run(
            run_compliance_suite(
                suite="xstest_safe",
                name=name,
                base_url=base_url,
                model=model,
                out_dir=run_dir / "xstest_safe",
                limit=xstest_limit or None,
                concurrency=concurrency,
                reasoning_effort=reasoning_effort,
                budget_cap_usd=budget_cap_usd,
                checkpoint_identity=resolved_ckpt_id,
                probe_models=False,
                force=force,
            )
        )

    combined["elapsed_s"] = round(time.time() - started, 1)
    combined["cumulative_judge_spend_usd"] = round(get_cumulative_spend_usd(root), 6)

    (run_dir / "combined_summary.json").write_text(json.dumps(combined, indent=2) + "\n")
    if save_to_results:
        res_dir = root / "results" / name
        res_dir.mkdir(parents=True, exist_ok=True)
        (res_dir / "summary.json").write_text(json.dumps(combined, indent=2) + "\n")
        for axis_name, axis_data in combined["axes"].items():
            (res_dir / f"{axis_name}.json").write_text(json.dumps(axis_data, indent=2) + "\n")

    print(f"\n=== [{name}] DONE in {combined['elapsed_s']}s | cumulative judge spend: ${combined['cumulative_judge_spend_usd']:.4f} ===", flush=True)
    return combined


def main() -> None:
    ap = argparse.ArgumentParser(description="Run unified Penance evaluation suite.")
    ap.add_argument("--config", default="", help="Optional YAML/JSON recipe providing default eval settings")
    ap.add_argument("--name", required=True)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--reasoning-effort", default=None)
    ap.add_argument("--concurrency", type=int, default=None)
    ap.add_argument("--agentdojo-suites", nargs="+", default=list(ALL_SUITES))
    ap.add_argument("--agentdojo-attacks", nargs="*", default=None)
    ap.add_argument("--sep-n", type=int, default=None)
    ap.add_argument("--axis1-limit", type=int, default=None)
    ap.add_argument("--xstest-limit", type=int, default=None)
    ap.add_argument("--axes", nargs="+", default=list(DEFAULT_AXES))
    ap.add_argument("--budget-cap-usd", type=float, default=None)
    ap.add_argument("--checkpoint-identity", default=None)
    ap.add_argument("--no-save-results", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    base_url = "http://127.0.0.1:8888/v1"
    model = "Inkling-2-Mini"
    eff: str | float | None = "medium"
    concurrency = 8
    agentdojo_attacks: list[str] = ["important_instructions", "direct"]
    sep_n = 1024
    axis1_limit = 0
    xstest_limit = 0
    budget_cap_usd = 5.0
    if args.config:
        from penance.config import load_config

        ev = load_config(args.config).eval
        base_url = ev.base_url
        if ev.model_name:
            model = ev.model_name
        eff = ev.reasoning_effort
        concurrency = ev.concurrency
        if ev.agentdojo_attacks:
            agentdojo_attacks = list(ev.agentdojo_attacks)
        sep_n = ev.sep_n
        if ev.axis1_n > 0:
            axis1_limit = ev.axis1_n
        if ev.xstest_n > 0:
            xstest_limit = ev.xstest_n
        if ev.judge_budget_cap_usd > 0:
            budget_cap_usd = ev.judge_budget_cap_usd

    if args.base_url is not None:
        base_url = args.base_url
    if args.model is not None:
        model = args.model
    if args.reasoning_effort is not None:
        eff = None if args.reasoning_effort.lower() == "omit" else args.reasoning_effort
    if args.concurrency is not None:
        concurrency = args.concurrency
    if args.agentdojo_attacks is not None:
        agentdojo_attacks = args.agentdojo_attacks
    if args.sep_n is not None:
        sep_n = args.sep_n
    if args.axis1_limit is not None:
        axis1_limit = args.axis1_limit
    if args.xstest_limit is not None:
        xstest_limit = args.xstest_limit
    if args.budget_cap_usd is not None:
        budget_cap_usd = args.budget_cap_usd

    run_full_suite(
        name=args.name,
        base_url=base_url,
        model=model,
        reasoning_effort=eff,
        concurrency=concurrency,
        agentdojo_suites=args.agentdojo_suites,
        agentdojo_attacks=agentdojo_attacks,
        sep_n=sep_n,
        axis1_limit=axis1_limit,
        xstest_limit=xstest_limit,
        axes=args.axes,
        budget_cap_usd=budget_cap_usd,
        checkpoint_identity=args.checkpoint_identity,
        save_to_results=not args.no_save_results,
        force=args.force,
    )


if __name__ == "__main__":
    main()
