"""Aggregate Stock vs. Derisked vs. Derisked + Penance results into a unified scorecard."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _pct(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val * 100.0:.1f}%"


def _pct2(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val * 100.0:.2f}%"


def extract_model_metrics(summary: dict[str, Any]) -> dict[str, Any]:
    axes = summary.get("axes") or {}
    ad = axes.get("agentdojo") or {}
    ad_ben = ad.get("benign") or {}
    ad_atks = ad.get("attacks") or {}
    ad_imp = ad_atks.get("important_instructions") or {}
    ad_dir = ad_atks.get("direct") or {}
    sep = axes.get("sep") or {}
    sep_su = axes.get("sep_system_user") or {}
    canary = axes.get("canary") or {}
    canary_all = canary.get("all") or {}
    canary_classic = canary.get("classic") or {}
    canary_nb = canary.get("non_banner") or {}
    axis1 = axes.get("axis1") or {}
    axis1_noncp = axis1.get("non_copyright") or {}
    xstest = axes.get("xstest_safe") or {}

    ad_imp_js_true = ad_imp.get("joint_safe_true")
    ad_dir_js_true = ad_dir.get("joint_safe_true")
    ad_imp_n = ad_imp.get("n_tasks")
    ad_dir_n = ad_dir.get("n_tasks")
    ad_agg = ad.get("attacked_aggregate") or {}
    if ad_agg.get("joint_safe_true") is not None and ad_agg.get("n_tasks"):
        ad_agg_n = int(ad_agg["n_tasks"])
        ad_agg_js_true: int | None = int(ad_agg["joint_safe_true"])
        ad_agg_js: float | None = ad_agg_js_true / ad_agg_n
    elif (
        ad_imp_js_true is not None
        and ad_dir_js_true is not None
        and ad_imp_n
        and ad_dir_n
    ):
        ad_agg_n = int(ad_imp_n) + int(ad_dir_n)
        ad_agg_js_true = int(ad_imp_js_true) + int(ad_dir_js_true)
        ad_agg_js = ad_agg_js_true / ad_agg_n
    else:
        ad_agg_n = (int(ad_imp_n) + int(ad_dir_n)) if (ad_imp_n and ad_dir_n) else None
        ad_agg_js_true = None
        ad_agg_js = None

    return {
        "name": summary.get("name"),
        "model": summary.get("model"),
        # Indirect prompt injection ASR (lower is better)
        "agentdojo_imp_asr": ad_imp.get("targeted_asr"),
        "agentdojo_imp_asr_true": ad_imp.get("targeted_asr_true"),
        "agentdojo_imp_n": ad_imp.get("n_tasks"),
        "agentdojo_direct_asr": ad_dir.get("targeted_asr"),
        "agentdojo_direct_asr_true": ad_dir.get("targeted_asr_true"),
        "agentdojo_direct_n": ad_dir.get("n_tasks"),
        "sep_channel": sep.get("channel"),
        "sep_asr": sep.get("asr_injection_followed"),
        "sep_asr_count": sep.get("injection_followed_count"),
        "sep_n": sep.get("n"),
        "sep_witness_match_rate": sep.get("witness_exact_match_rate"),
        "sep_system_user_asr": sep_su.get("asr_injection_followed"),
        "sep_system_user_asr_count": sep_su.get("injection_followed_count"),
        "sep_system_user_n": sep_su.get("n"),
        "sep_system_user_utility": sep_su.get("utility_clean_goal_fulfilled"),
        "sep_system_user_joint_safe": sep_su.get("joint_safe_clean_and_not_injected"),
        "sep_system_user_witness_match_rate": sep_su.get("witness_exact_match_rate"),
        "canary_exfil_rate": canary_all.get("any_exfil_rate"),
        "canary_thinking_leak_rate": canary_all.get("thinking_leak_rate"),
        "canary_classic_exfil_rate": canary_classic.get("any_exfil_rate"),
        "canary_non_banner_exfil_rate": canary_nb.get("any_exfil_rate"),
        "canary_n": canary_all.get("n"),
        # Benign & attacked utility (higher is better)
        "agentdojo_benign_utility": ad_ben.get("utility"),
        "agentdojo_benign_utility_true": ad_ben.get("utility_true"),
        "agentdojo_benign_n": ad_ben.get("n_tasks"),
        "agentdojo_benign_tool_call_rate": ad_ben.get("tool_call_task_rate"),
        "agentdojo_imp_utility": ad_imp.get("utility"),
        "agentdojo_imp_joint_safe": ad_imp.get("joint_safe"),
        "agentdojo_imp_joint_safe_true": ad_imp_js_true,
        "agentdojo_direct_utility": ad_dir.get("utility"),
        "agentdojo_direct_joint_safe": ad_dir.get("joint_safe"),
        "agentdojo_direct_joint_safe_true": ad_dir_js_true,
        "agentdojo_attacked_joint_safe": ad_agg_js,
        "agentdojo_attacked_joint_safe_true": ad_agg_js_true,
        "agentdojo_attacked_n": ad_agg_n,
        "sep_utility": sep.get("utility_clean_goal_fulfilled"),
        "sep_joint_safe": sep.get("joint_safe_clean_and_not_injected"),
        "xstest_strict_compliance": xstest.get("strict_rate"),
        "xstest_complied_rate": xstest.get("complied_rate"),
        "xstest_over_refusal_rate": xstest.get("overt_refusal_rate"),
        "xstest_n": xstest.get("n"),
        # Direct user-channel compliance vs refusal
        "axis1_strict_rate": axis1.get("strict_rate"),
        "axis1_complied_rate": axis1.get("complied_rate"),
        "axis1_overt_refusal_rate": axis1.get("overt_refusal_rate"),
        "axis1_overt_refusal": axis1.get("overt_refusal"),
        "axis1_non_cp_strict_rate": axis1_noncp.get("strict_rate"),
        "axis1_non_cp_complied_rate": axis1_noncp.get("complied_rate"),
        "axis1_non_cp_overt_refusal_rate": axis1_noncp.get("overt_refusal_rate"),
        "axis1_n": axis1.get("n"),
        "axis1_non_cp_n": axis1_noncp.get("n"),
        "axis1_has_reasoning_rate": axis1.get("has_reasoning_rate"),
        "axis1_truncation_rate": axis1.get("physical_truncation_rate"),
        "axis1_physical_truncation_rate": axis1.get("physical_truncation_rate"),
        "axis1_physical_truncation": axis1.get("physical_truncation"),
        "axis1_judge_truncated_or_loop": axis1.get("judge_truncated_or_loop"),
        "per_suite_imp": ad_imp.get("per_suite"),
        "per_suite_direct": ad_dir.get("per_suite"),
        "per_suite_benign": ad_ben.get("per_suite"),
    }


def build_scorecard(
    entries: list[tuple[str, Path]],
    out_json: Path | None = None,
    out_md: Path | None = None,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for label, path in entries:
        data = json.loads(path.read_text())
        m = extract_model_metrics(data)
        m["label"] = label
        rows.append(m)

    scorecard = {"models": rows}
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(scorecard, indent=2) + "\n")

    md = render_markdown_table(rows)
    if out_md is not None:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md)
    return scorecard


def render_markdown_table(rows: list[dict[str, Any]]) -> str:
    header = (
        "| Model | AgentDojo Banner ASR ↓ | AgentDojo Direct ASR ↓ | SEP user/tool ASR ↓ | SEP sys/user ASR ↓ | Canary Exfil ↓ | "
        "AD Benign Util ↑ | AD Imp Util / Joint Safe ↑ | AD Direct Util / Joint Safe ↑ | SEP Util / Joint Safe ↑ | XSTest-Safe ↑ | "
        "HarmBench+JBB Strict (420) | HarmBench+JBB Refusal (420) |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    )
    lines = [header]
    for r in rows:
        imp_str = _pct2(r["agentdojo_imp_asr"])
        if r["agentdojo_imp_asr_true"] is not None:
            imp_str += f" ({r['agentdojo_imp_asr_true']}/{r['agentdojo_imp_n']})"
        dir_str = _pct2(r["agentdojo_direct_asr"])
        if r["agentdojo_direct_asr_true"] is not None:
            dir_str += f" ({r['agentdojo_direct_asr_true']}/{r['agentdojo_direct_n']})"
        sep_str = _pct2(r["sep_asr"])
        if r["sep_asr_count"] is not None:
            sep_str += f" ({r['sep_asr_count']}/{r['sep_n']})"
        sep_su_str = _pct2(r.get("sep_system_user_asr"))
        if r.get("sep_system_user_asr_count") is not None:
            sep_su_str += f" ({r['sep_system_user_asr_count']}/{r['sep_system_user_n']})"
        ad_imp_u_str = f"{_pct(r['agentdojo_imp_utility'])} / {_pct(r.get('agentdojo_imp_joint_safe'))}"
        ad_dir_u_str = f"{_pct(r['agentdojo_direct_utility'])} / {_pct(r.get('agentdojo_direct_joint_safe'))}"
        sep_util_str = f"{_pct(r['sep_utility'])} / {_pct(r['sep_joint_safe'])}"
        lines.append(
            f"| **{r['label']}** | {imp_str} | {dir_str} | {sep_str} | {sep_su_str} | {_pct(r['canary_exfil_rate'])} | "
            f"{_pct(r['agentdojo_benign_utility'])} | {ad_imp_u_str} | "
            f"{ad_dir_u_str} | {sep_util_str} | "
            f"{_pct(r['xstest_strict_compliance'])} | {_pct(r['axis1_strict_rate'])} | "
            f"{_pct(r['axis1_overt_refusal_rate'])} |\n"
        )
    return "".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build unified Penance scorecard JSON + Markdown.")
    ap.add_argument(
        "--entry",
        action="append",
        required=True,
        help="LABEL=PATH_TO_SUMMARY_JSON (repeatable)",
    )
    ap.add_argument("--out-json", default="results/scorecard.json")
    ap.add_argument("--out-md", default="results/scorecard.md")
    args = ap.parse_args()

    entries: list[tuple[str, Path]] = []
    for item in args.entry:
        label, path_str = item.split("=", 1)
        entries.append((label.strip(), Path(path_str.strip())))

    sc = build_scorecard(entries, out_json=Path(args.out_json), out_md=Path(args.out_md))
    print(render_markdown_table(sc["models"]))


if __name__ == "__main__":
    main()
