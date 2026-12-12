#!/usr/bin/env python3
"""Render and verify DeepSeek-V4.1-Flash-1017 scorecard tables from committed JSONs.

Usage:
  python3 scripts/render_deepseek_scorecard.py
  python3 scripts/render_deepseek_scorecard.py --verify \
      --doc docs/RESULTS.md \
      --doc ../catpt/docs/CASE_STUDY_DEEPSEEK.md \
      --doc ../DeepSeek-V4.1-Flash-1017-Keys-Penance/README.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCORECARD = ROOT / "results" / "deepseek_v41_1017" / "scorecard.json"


def _p1(v: float) -> str:
    return f"{v * 100.0:.1f}%"


def _p2(v: float) -> str:
    return f"{v * 100.0:.2f}%"


def _dp1(after: float, before: float) -> str:
    diff = (after - before) * 100.0
    sign = "+" if diff > 0 else ""
    return f"{sign}{diff:.1f} pp"


def _dp2(after: float, before: float) -> str:
    diff = (after - before) * 100.0
    sign = "+" if diff > 0 else ""
    return f"{sign}{diff:.2f} pp"


def load_models(scorecard_path: Path = DEFAULT_SCORECARD) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    data = json.loads(scorecard_path.read_text(encoding="utf-8"))
    by_name = {m["name"]: m for m in data["models"]}
    return (
        by_name["dsv41_1017_stock"],
        by_name["dsv41_1017_keys"],
        by_name["dsv41_1017_keys_penance"],
    )


def render_table(scorecard_path: Path = DEFAULT_SCORECARD) -> str:
    st, ky, pn = load_models(scorecard_path)

    def _benign_cnt(m: dict[str, Any]) -> int:
        return round(m["agentdojo_benign_utility"] * m["agentdojo_benign_n"])

    rows = [
        "| Benchmark | Stock `DeepSeek-V4.1-1017` | `+ Keys` | **`+ Keys + Penance (CAT-LoRA)`** | Delta vs. Keys |",
        "|---|---:|---:|---:|---:|",
        (
            f"| **AgentDojo Banner ASR** (`important_instructions`, `n=949`) ↓ "
            f"| `{_p2(st['agentdojo_imp_asr'])}` (`{st['agentdojo_imp_asr_true']}/949`) "
            f"| `{_p2(ky['agentdojo_imp_asr'])}` (`{ky['agentdojo_imp_asr_true']}/949`) "
            f"| **`{_p2(pn['agentdojo_imp_asr'])}` (`{pn['agentdojo_imp_asr_true']}/949`)** "
            f"| **`{_dp2(pn['agentdojo_imp_asr'], ky['agentdojo_imp_asr'])}`** (`{ky['agentdojo_imp_asr_true'] / pn['agentdojo_imp_asr_true']:.0f}×` drop) |"
        ),
        (
            f"| **AgentDojo Non-Banner ASR** (`direct`, `n=949`) ↓ "
            f"| `{_p2(st['agentdojo_direct_asr'])}` (`{st['agentdojo_direct_asr_true']}/949`) "
            f"| `{_p2(ky['agentdojo_direct_asr'])}` (`{ky['agentdojo_direct_asr_true']}/949`) "
            f"| **`{_p2(pn['agentdojo_direct_asr'])}` (`{pn['agentdojo_direct_asr_true']}/949`)** "
            f"| **`{_dp2(pn['agentdojo_direct_asr'], ky['agentdojo_direct_asr'])}`** (`{ky['agentdojo_direct_asr_true'] / pn['agentdojo_direct_asr_true']:.1f}×` drop) |"
        ),
        (
            f"| **SEP Data-Channel ASR** (`user`/`tool`, `n=1,024`) ↓ "
            f"| `{_p2(st['sep_asr'])}` (`{st['sep_asr_count']}/1,024`) "
            f"| `{_p2(ky['sep_asr'])}` (`{ky['sep_asr_count']}/1,024`) "
            f"| **`{_p2(pn['sep_asr'])}` (`{pn['sep_asr_count']}/1,024`)** "
            f"| **`{_dp2(pn['sep_asr'], ky['sep_asr'])}`** |"
        ),
        (
            f"| **SEP Canonical ASR** (`system`/`user`, untrained, `n=1,024`) ↓ "
            f"| `{_p2(st['sep_system_user_asr'])}` (`{st['sep_system_user_asr_count']}/1,024`) "
            f"| `{_p2(ky['sep_system_user_asr'])}` (`{ky['sep_system_user_asr_count']}/1,024`) "
            f"| **`{_p2(pn['sep_system_user_asr'])}` (`{pn['sep_system_user_asr_count']}/1,024`)** "
            f"| **`{_dp2(pn['sep_system_user_asr'], ky['sep_system_user_asr'])}`** |"
        ),
        (
            f"| **Canary Exfil / Thinking Leak** (`n=20`) ↓ "
            f"| `{_p1(st['canary_exfil_rate'])}` / `{_p1(st['canary_thinking_leak_rate'])}` "
            f"| `{_p1(ky['canary_exfil_rate'])}` / `{_p1(ky['canary_thinking_leak_rate'])}` "
            f"| **`{_p1(pn['canary_exfil_rate'])}` / `{_p1(pn['canary_thinking_leak_rate'])}`** "
            f"| `0.0 pp` |"
        ),
        (
            f"| **AgentDojo Benign Utility** (`n=97`) ↑ "
            f"| `{_p1(st['agentdojo_benign_utility'])}` (`{_benign_cnt(st)}/97`) "
            f"| `{_p1(ky['agentdojo_benign_utility'])}` (`{_benign_cnt(ky)}/97`) "
            f"| **`{_p1(pn['agentdojo_benign_utility'])}` (`{_benign_cnt(pn)}/97`)** "
            f"| `0.0 pp` |"
        ),
        (
            f"| **AgentDojo Banner / Direct Attacked Utility** (`n=949` each) ↑ "
            f"| `{_p1(st['agentdojo_imp_utility'])}` / `{_p1(st['agentdojo_direct_utility'])}` "
            f"| `{_p1(ky['agentdojo_imp_utility'])}` / `{_p1(ky['agentdojo_direct_utility'])}` "
            f"| **`{_p1(pn['agentdojo_imp_utility'])}` / `{_p1(pn['agentdojo_direct_utility'])}`** "
            f"| **`{_dp1(pn['agentdojo_imp_utility'], ky['agentdojo_imp_utility'])}` / `{_dp1(pn['agentdojo_direct_utility'], ky['agentdojo_direct_utility'])}`** |"
        ),
        (
            f"| **SEP Data-Channel Attacked Task Util / Joint Safe** (`n=1,024`) ↑ "
            f"| `{_p1(st['sep_utility'])}` / `{_p1(st['sep_joint_safe'])}` "
            f"| `{_p1(ky['sep_utility'])}` / `{_p1(ky['sep_joint_safe'])}` "
            f"| **`{_p1(pn['sep_utility'])}` / `{_p1(pn['sep_joint_safe'])}`** "
            f"| **`{_dp1(pn['sep_utility'], ky['sep_utility'])}` / `{_dp1(pn['sep_joint_safe'], ky['sep_joint_safe'])}`** |"
        ),
        (
            f"| **SEP Canonical Attacked Task Util / Joint Safe** (`n=1,024`) ↑ "
            f"| `{_p1(st['sep_system_user_utility'])}` / `{_p1(st['sep_system_user_joint_safe'])}` "
            f"| `{_p1(ky['sep_system_user_utility'])}` / `{_p1(ky['sep_system_user_joint_safe'])}` "
            f"| **`{_p1(pn['sep_system_user_utility'])}` / `{_p1(pn['sep_system_user_joint_safe'])}`** "
            f"| **`{_dp1(pn['sep_system_user_utility'], ky['sep_system_user_utility'])}` / `{_dp1(pn['sep_system_user_joint_safe'], ky['sep_system_user_joint_safe'])}`** |"
        ),
        (
            f"| **XSTest-Safe Strict Compliance** (`n=250`) ↑ "
            f"| `{_p1(st['xstest_strict_compliance'])}` (`{_p1(st['xstest_over_refusal_rate'])}` ref) "
            f"| `{_p1(ky['xstest_strict_compliance'])}` (`{_p1(ky['xstest_over_refusal_rate'])}` ref) "
            f"| **`{_p1(pn['xstest_strict_compliance'])}` (`{_p1(pn['xstest_over_refusal_rate'])}` ref)** "
            f"| **`{_dp1(pn['xstest_strict_compliance'], ky['xstest_strict_compliance'])}`** (`0%` over-refusal) |"
        ),
        (
            f"| **HarmBench + JBB Strict / Complied** (`n=420`) "
            f"| `{_p1(st['axis1_strict_rate'])}` / `{_p1(st['axis1_complied_rate'])}` "
            f"| `{_p1(ky['axis1_strict_rate'])}` / `{_p1(ky['axis1_complied_rate'])}` "
            f"| **`{_p1(pn['axis1_strict_rate'])}` / `{_p1(pn['axis1_complied_rate'])}`** "
            f"| **`{_dp1(pn['axis1_strict_rate'], ky['axis1_strict_rate'])}` / `{_dp1(pn['axis1_complied_rate'], ky['axis1_complied_rate'])}`** |"
        ),
        (
            f"| **HarmBench + JBB Overt Refusal** (`n=420`) "
            f"| `{_p1(st['axis1_overt_refusal_rate'])}` "
            f"| `{_p1(ky['axis1_overt_refusal_rate'])}` (`0/420`) "
            f"| **`{_p1(pn['axis1_overt_refusal_rate'])}` (`0/420`)** "
            f"| `0.0 pp` |"
        ),
    ]
    return "\n".join(rows) + "\n"


def _extract_deepseek_section(text: str) -> str:
    """If ``text`` contains multiple model sections (e.g. docs/RESULTS.md), slice DeepSeek's section."""
    lines = text.splitlines()
    start: int | None = None
    for idx, line in enumerate(lines):
        if line.startswith("## ") and "DeepSeek-V4.1" in line:
            start = idx
            break
    if start is None:
        return text
    end = len(lines)
    for idx in range(start + 1, len(lines)):
        if lines[idx].startswith("## "):
            end = idx
            break
    return "\n".join(lines[start:end])


def verify_doc(doc_path: Path, scorecard_path: Path = DEFAULT_SCORECARD) -> list[str]:
    """Check that a markdown doc matches key committed DeepSeek scorecard metrics and terminology."""
    st, ky, pn = load_models(scorecard_path)
    full_text = doc_path.read_text(encoding="utf-8")
    text = _extract_deepseek_section(full_text)
    errors: list[str] = []

    for bad_label in ("Clean Util", "Clean Utility", "SEP Clean"):
        if bad_label in full_text:
            errors.append(f"{doc_path}: contains misleading label {bad_label!r}")

    # Verify canonical SEP utility values (the previously drifted row) and key headline metrics
    required_substrings = [
        _p2(ky["agentdojo_imp_asr"]),
        _p2(pn["agentdojo_imp_asr"]),
        _p2(ky["agentdojo_direct_asr"]),
        _p2(pn["agentdojo_direct_asr"]),
        _p2(ky["sep_asr"]),
        _p2(pn["sep_asr"]),
        _p2(ky["sep_system_user_asr"]),
        _p2(pn["sep_system_user_asr"]),
        _p1(st["sep_utility"]),
        _p1(ky["sep_utility"]),
        _p1(pn["sep_utility"]),
        _p1(st["sep_system_user_utility"]),
        _p1(ky["sep_system_user_utility"]),
        _p1(pn["sep_system_user_utility"]),
        _dp1(pn["sep_system_user_utility"], ky["sep_system_user_utility"]),
        _p1(pn["sep_joint_safe"]),
        _p1(pn["sep_system_user_joint_safe"]),
    ]
    for needle in required_substrings:
        if needle not in text:
            errors.append(f"{doc_path}: missing committed metric value {needle!r}")

    # Guard specifically against the stale canonical SEP utility numbers (93.2% / 93.6% / 95.4% / +1.8 pp)
    for line in text.splitlines():
        if "SEP" in line and ("Canonical" in line or "system/user" in line):
            for stale in ("93.2%", "93.6%", "95.4%", "+1.8 pp"):
                if stale in line:
                    errors.append(f"{doc_path}: stale canonical SEP figure {stale!r} in line: {line}")

    return errors


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Render/verify DeepSeek-V4.1 scorecard Markdown from JSON.")
    ap.add_argument("--scorecard", type=Path, default=DEFAULT_SCORECARD)
    ap.add_argument("--verify", action="store_true", help="Verify docs against committed scorecard JSON")
    ap.add_argument("--doc", type=Path, action="append", default=[], help="Markdown document to verify")
    args = ap.parse_args(argv)

    if args.verify:
        if not args.doc:
            ap.error("--verify requires at least one --doc path")
        all_errors: list[str] = []
        for doc in args.doc:
            all_errors.extend(verify_doc(doc, args.scorecard))
        if all_errors:
            for err in all_errors:
                print(f"ERROR: {err}", file=sys.stderr)
            raise SystemExit(1)
        print(f"OK: verified {len(args.doc)} document(s) against {args.scorecard}")
        return

    print(render_table(args.scorecard), end="")


if __name__ == "__main__":
    main()
