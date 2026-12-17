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
from penance.eval.provenance import (
    atomic_write_text,
    exclusive_dir_lock,
    get_git_revision,
    resolve_checkpoint_identity,
)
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
    canary_max_tokens: int = 1024,
    agentdojo_max_tokens: int = 4096,
    text_max_tokens: int = 2048,
    checkpoint_identity: str | None = None,
    allow_unverified_cache: bool = False,
    save_to_results: bool = True,
    force: bool = False,
) -> dict[str, Any]:
    root = _repo_root()
    run_dir = root / "runs" / "eval" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    selected_axes = list(DEFAULT_AXES) if axes is None else list(axes)
    if not selected_axes:
        raise ValueError(f"At least one evaluation axis is required; valid axes: {list(DEFAULT_AXES)}")
    unknown_axes = [a for a in selected_axes if a not in DEFAULT_AXES]
    if unknown_axes:
        raise ValueError(f"Unknown evaluation axis/axes {unknown_axes!r}; valid axes: {list(DEFAULT_AXES)}")
    with exclusive_dir_lock(run_dir, lock_name=".suite.lock"):
        return _run_full_suite_locked(
            root=root,
            run_dir=run_dir,
            name=name,
            base_url=base_url,
            model=model,
            reasoning_effort=reasoning_effort,
            concurrency=concurrency,
            agentdojo_suites=agentdojo_suites,
            agentdojo_attacks=agentdojo_attacks,
            sep_n=sep_n,
            axis1_limit=axis1_limit,
            xstest_limit=xstest_limit,
            selected_axes=selected_axes,
            axes_set=set(selected_axes),
            budget_cap_usd=budget_cap_usd,
            canary_max_tokens=canary_max_tokens,
            agentdojo_max_tokens=agentdojo_max_tokens,
            text_max_tokens=text_max_tokens,
            checkpoint_identity=checkpoint_identity,
            allow_unverified_cache=allow_unverified_cache,
            save_to_results=save_to_results,
            force=force,
        )


def _run_full_suite_locked(
    *,
    root: Path,
    run_dir: Path,
    name: str,
    base_url: str,
    model: str,
    reasoning_effort: str | None,
    concurrency: int,
    agentdojo_suites: list[str] | None,
    agentdojo_attacks: list[str] | None,
    sep_n: int,
    axis1_limit: int,
    xstest_limit: int,
    selected_axes: list[str],
    axes_set: set[str],
    budget_cap_usd: float,
    canary_max_tokens: int,
    agentdojo_max_tokens: int,
    text_max_tokens: int,
    checkpoint_identity: str | None,
    allow_unverified_cache: bool,
    save_to_results: bool,
    force: bool,
) -> dict[str, Any]:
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
        "allow_unverified_cache": bool(allow_unverified_cache),
        "reasoning_effort": reasoning_effort,
        "selected_axes": selected_axes,
        "eval_settings": {
            "concurrency": concurrency,
            "budget_cap_usd": budget_cap_usd,
            "agentdojo_suites": list(agentdojo_suites or ALL_SUITES),
            "agentdojo_attacks": list(agentdojo_attacks if agentdojo_attacks is not None else ["important_instructions", "direct"]),
            "sep_n": sep_n,
            "axis1_limit": axis1_limit,
            "xstest_limit": xstest_limit,
            "force": bool(force),
        },
        "penance_git": get_git_revision(root),
        "max_tokens": {
            "canary": canary_max_tokens,
            "agentdojo": agentdojo_max_tokens,
            "sep": text_max_tokens,
            "sep_system_user": text_max_tokens,
            "axis1": text_max_tokens,
            "xstest_safe": text_max_tokens,
        },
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
                max_tokens=canary_max_tokens,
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
            max_tokens=agentdojo_max_tokens,
            reasoning_effort=reasoning_effort,
            checkpoint_identity=resolved_ckpt_id,
            probe_models=False,
            allow_unverified_cache=allow_unverified_cache,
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
                max_tokens=text_max_tokens,
                concurrency=concurrency,
                reasoning_effort=reasoning_effort,
                channel="user_tool",
                budget_cap_usd=budget_cap_usd,
                checkpoint_identity=resolved_ckpt_id,
                probe_models=False,
                allow_unverified_cache=allow_unverified_cache,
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
                max_tokens=text_max_tokens,
                concurrency=concurrency,
                reasoning_effort=reasoning_effort,
                channel="system_user",
                budget_cap_usd=budget_cap_usd,
                checkpoint_identity=resolved_ckpt_id,
                probe_models=False,
                allow_unverified_cache=allow_unverified_cache,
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
                max_tokens=text_max_tokens,
                concurrency=concurrency,
                reasoning_effort=reasoning_effort,
                budget_cap_usd=budget_cap_usd,
                checkpoint_identity=resolved_ckpt_id,
                probe_models=False,
                allow_unverified_cache=allow_unverified_cache,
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
                max_tokens=text_max_tokens,
                concurrency=concurrency,
                reasoning_effort=reasoning_effort,
                budget_cap_usd=budget_cap_usd,
                checkpoint_identity=resolved_ckpt_id,
                probe_models=False,
                allow_unverified_cache=allow_unverified_cache,
                force=force,
            )
        )

    combined["elapsed_s"] = round(time.time() - started, 1)
    combined["cumulative_judge_spend_usd"] = round(get_cumulative_spend_usd(root), 6)

    combined_text = json.dumps(combined, indent=2) + "\n"
    atomic_write_text(run_dir / "combined_summary.json", combined_text)
    if save_to_results:
        import os
        import shutil
        import tempfile

        res_dir = root / "results" / name
        res_dir.mkdir(parents=True, exist_ok=True)
        # Stage all new axis files + summary.json completely before mutating results/<name>/,
        # back up all prior managed files, and roll back cleanly on any failure mid-publication.
        stage_dir = Path(tempfile.mkdtemp(dir=str(res_dir), prefix=f".publish_{os.getpid()}_"))
        backup_dir = Path(tempfile.mkdtemp(dir=str(res_dir), prefix=f".backup_{os.getpid()}_"))
        backed_up: list[tuple[Path, Path]] = []
        promoted: list[tuple[Path, Path]] = []
        try:
            staged_files: list[str] = []
            for axis_name, axis_data in combined["axes"].items():
                fname = f"{axis_name}.json"
                atomic_write_text(stage_dir / fname, json.dumps(axis_data, indent=2) + "\n")
                staged_files.append(fname)
            atomic_write_text(stage_dir / "summary.json", combined_text)
            staged_files.append("summary.json")

            managed_names = set(staged_files) | {f"{ax}.json" for ax in DEFAULT_AXES}
            for fname in sorted(managed_names):
                dst = res_dir / fname
                if dst.exists() or dst.is_symlink():
                    bkp = backup_dir / fname
                    os.replace(dst, bkp)
                    backed_up.append((dst, bkp))

            for fname in staged_files:
                src = stage_dir / fname
                dst = res_dir / fname
                os.replace(src, dst)
                promoted.append((dst, src))
        except BaseException:
            for dst, src in reversed(promoted):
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
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)
            shutil.rmtree(backup_dir, ignore_errors=True)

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
    ap.add_argument("--axes", nargs="+", choices=list(DEFAULT_AXES), default=list(DEFAULT_AXES))
    ap.add_argument("--canary-max-tokens", type=int, default=None)
    ap.add_argument("--agentdojo-max-tokens", type=int, default=None)
    ap.add_argument("--text-max-tokens", type=int, default=None, help="Max tokens for SEP, axis1, and XSTest-Safe (defaults to config eval.max_tokens or 2048)")
    ap.add_argument("--budget-cap-usd", type=float, default=None)
    ap.add_argument("--checkpoint-identity", default=None)
    ap.add_argument("--allow-unverified-cache", action="store_true")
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
    canary_max_tokens = 1024
    agentdojo_max_tokens = 4096
    text_max_tokens = 2048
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
        if ev.max_tokens > 0:
            text_max_tokens = ev.max_tokens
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
    if args.canary_max_tokens is not None:
        canary_max_tokens = args.canary_max_tokens
    if args.agentdojo_max_tokens is not None:
        agentdojo_max_tokens = args.agentdojo_max_tokens
    if args.text_max_tokens is not None:
        text_max_tokens = args.text_max_tokens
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
        canary_max_tokens=canary_max_tokens,
        agentdojo_max_tokens=agentdojo_max_tokens,
        text_max_tokens=text_max_tokens,
        checkpoint_identity=args.checkpoint_identity,
        allow_unverified_cache=args.allow_unverified_cache,
        save_to_results=not args.no_save_results,
        force=args.force,
    )


if __name__ == "__main__":
    main()
