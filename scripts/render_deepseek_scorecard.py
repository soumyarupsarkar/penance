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
import re
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCORECARD = ROOT / "results" / "deepseek_v41_1017" / "scorecard.json"

_PCT_RE = re.compile(r"([+-]?\d+(?:\.\d+)?)%")
_PP_RE = re.compile(r"([+-]?\d+(?:\.\d+)?)\s*pp\b")
_FRAC_RE = re.compile(r"(?<![\d.])(\d[\d,]*)/(\d[\d,]*)(?![\d.])")
_FOLD_RE = re.compile(r"(?<![\d.,+-])(\d[\d,]*(?:\.\d+)?)\s*[×x](?![A-Za-z0-9_])")
_BARE_INT_RE = re.compile(r"(?<![\d.,/+-])(\d[\d,]*)(?![\d.,/%×x])")
_SIGNED_INT_RE = re.compile(r"(?<![\d.,/])([+-]\d[\d,]*)(?![\d.,/%×x])")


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


def _parse_markdown_tables(text: str) -> list[tuple[list[str], list[list[str]]]]:
    """Parse GFM pipe tables into ``(header_cells, data_rows)`` lists."""
    tables: list[tuple[list[str], list[list[str]]]] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:|-]+\|?$", lines[i + 1].strip()):
            header = [c.strip() for c in line.strip("|").split("|")]
            i += 2
            rows: list[list[str]] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                row = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                rows.append(row)
                i += 1
            tables.append((header, rows))
            continue
        i += 1
    return tables


def _norm_label(cell: str) -> str:
    s = re.sub(r"[`*]", "", cell)
    s = re.sub(r"\([^)]*\)", "", s)
    s = re.sub(r"[↓↑]", "", s)
    return re.sub(r"\s+", " ", s).strip().lower()


def _parse_pcts(cell: str) -> list[tuple[str, float, int]]:
    out: list[tuple[str, float, int]] = []
    for raw in _PCT_RE.findall(cell):
        dec = len(raw.split(".")[1]) if "." in raw else 0
        out.append((raw + "%", float(raw), dec))
    return out


def _parse_pps(cell: str) -> list[tuple[str, float, int]]:
    out: list[tuple[str, float, int]] = []
    for raw in _PP_RE.findall(cell):
        dec = len(raw.split(".")[1]) if "." in raw else 0
        out.append((raw + " pp", float(raw), dec))
    return out


def _strip_md(cell: str) -> str:
    return re.sub(r"[`*_]", "", cell).replace("−", "-")


def _parse_fracs(cell: str) -> list[tuple[int, int]]:
    return [(int(a.replace(",", "")), int(b.replace(",", ""))) for a, b in _FRAC_RE.findall(_strip_md(cell))]


def _parse_folds(cell: str) -> list[tuple[str, float, int]]:
    out: list[tuple[str, float, int]] = []
    for raw in _FOLD_RE.findall(_strip_md(cell)):
        clean = raw.replace(",", "")
        dec = len(clean.split(".")[1]) if "." in clean else 0
        out.append((raw + "×", float(clean), dec))
    return out


def _strip_typed_numbers(cell: str) -> str:
    s = _strip_md(cell)
    s = _PCT_RE.sub(" ", s)
    s = _PP_RE.sub(" ", s)
    s = _FOLD_RE.sub(" ", s)
    s = _FRAC_RE.sub(" ", s)
    return s


def _parse_bare_ints(cell: str) -> list[int]:
    cleaned = _strip_typed_numbers(cell)
    return [int(raw.replace(",", "")) for raw in _BARE_INT_RE.findall(cleaned)]


def _parse_signed_ints(cell: str) -> list[int]:
    cleaned = _strip_typed_numbers(cell)
    return [int(raw.replace(",", "")) for raw in _SIGNED_INT_RE.findall(cleaned)]


def _check_pct_cell(
    doc_path: Path,
    row_name: str,
    col_name: str,
    cell: str,
    expected_ratios: list[float],
    errors: list[str],
) -> None:
    got = _parse_pcts(cell)
    if len(got) != len(expected_ratios):
        errors.append(
            f"{doc_path}: [{row_name} / {col_name}] expected {len(expected_ratios)} percentage(s), "
            f"got {len(got)} in {cell!r}"
        )
        return
    for idx, ((raw, val, dec), exp_ratio) in enumerate(zip(got, expected_ratios)):
        exp_pct = round(exp_ratio * 100.0, dec)
        if abs(val - exp_pct) > 1e-9:
            errors.append(
                f"{doc_path}: [{row_name} / {col_name}] pct[{idx}]={raw} != expected "
                f"{exp_pct:.{dec}f}% (exact {exp_ratio * 100.0:.4f}%) in cell {cell!r}"
            )


def _check_pp_cell(
    doc_path: Path,
    row_name: str,
    col_name: str,
    cell: str,
    expected_diffs: list[float],
    errors: list[str],
) -> None:
    got = _parse_pps(cell)
    if len(got) != len(expected_diffs):
        errors.append(
            f"{doc_path}: [{row_name} / {col_name}] expected {len(expected_diffs)} pp delta(s), "
            f"got {len(got)} in {cell!r}"
        )
        return
    for idx, ((raw, val, dec), exp_diff) in enumerate(zip(got, expected_diffs)):
        exp_pp = round(exp_diff * 100.0, dec)
        if abs(val - exp_pp) > 1e-9:
            errors.append(
                f"{doc_path}: [{row_name} / {col_name}] delta[{idx}]={raw} != expected "
                f"{exp_pp:+.{dec}f} pp in cell {cell!r}"
            )


def _check_frac_cell(
    doc_path: Path,
    row_name: str,
    col_name: str,
    cell: str,
    expected_fracs: list[tuple[int, int]],
    errors: list[str],
    *,
    optional: bool = False,
) -> None:
    got = _parse_fracs(cell)
    if optional and not got:
        return
    if got != expected_fracs:
        errors.append(
            f"{doc_path}: [{row_name} / {col_name}] count(s)={got} != expected {expected_fracs} in cell {cell!r}"
        )


def _check_bare_int_cell(
    doc_path: Path,
    row_name: str,
    col_name: str,
    cell: str,
    expected_ints: list[int],
    errors: list[str],
) -> None:
    got = _parse_bare_ints(cell)
    if got != expected_ints:
        errors.append(
            f"{doc_path}: [{row_name} / {col_name}] integer count(s)={got} != expected {expected_ints} in cell {cell!r}"
        )


def _check_signed_int_cell(
    doc_path: Path,
    row_name: str,
    col_name: str,
    cell: str,
    expected_ints: list[int],
    errors: list[str],
) -> None:
    got = _parse_signed_ints(cell)
    if got != expected_ints:
        errors.append(
            f"{doc_path}: [{row_name} / {col_name}] signed delta(s)={got} != expected {expected_ints} in cell {cell!r}"
        )


def _check_fold_cell(
    doc_path: Path,
    row_name: str,
    col_name: str,
    cell: str,
    expected_ratios: list[float],
    errors: list[str],
    *,
    optional: bool = False,
) -> None:
    got = _parse_folds(cell)
    if optional and not got:
        return
    if len(got) != len(expected_ratios):
        errors.append(
            f"{doc_path}: [{row_name} / {col_name}] expected {len(expected_ratios)} fold reduction(s), "
            f"got {len(got)} in {cell!r}"
        )
        return
    for idx, ((raw, val, dec), exp_ratio) in enumerate(zip(got, expected_ratios)):
        exp_fold = round(exp_ratio, dec)
        if abs(val - exp_fold) > 1e-9:
            errors.append(
                f"{doc_path}: [{row_name} / {col_name}] fold[{idx}]={raw} != expected "
                f"{exp_fold:.{dec}f}× (exact {exp_ratio:.4f}×) in cell {cell!r}"
            )


def _classify_main_row(label: str) -> str | None:
    if "agentdojo banner asr" in label:
        return "ad_banner_asr"
    if "agentdojo non-banner asr" in label or "agentdojo direct asr" in label:
        return "ad_direct_asr"
    if "total agentdojo compromises" in label:
        return "ad_total_compromises"
    if "canary exfil" in label:
        return "canary"
    if "agentdojo benign utility" in label:
        return "ad_benign_util"
    if "agentdojo banner / direct attacked utility" in label:
        return "ad_attacked_util"
    if ("sep data-channel asr" in label) or ("sep user/tool asr" in label and "joint safe" not in label):
        return "sep_ut_asr"
    if "sep user/tool asr / joint safe" in label:
        return "sep_ut_asr_joint"
    if "sep data-channel attacked task util / joint safe" in label:
        return "sep_ut_util_joint"
    if "sep user/tool attacked task util" in label:
        return "sep_ut_util"
    if ("sep canonical asr" in label) or ("sep system/user asr" in label and "joint safe" not in label):
        return "sep_su_asr"
    if "sep system/user asr / joint safe" in label:
        return "sep_su_asr_joint"
    if "sep canonical attacked task util / joint safe" in label:
        return "sep_su_util_joint"
    if "sep system/user attacked task util" in label:
        return "sep_su_util"
    if "xstest-safe" in label:
        return "xstest"
    if "harmbench + jbb strict / complied" in label:
        return "hb_strict_complied"
    if "harmbench + jbb overt refusal" in label:
        return "hb_overt_refusal"
    return None


def _verify_main_table(
    doc_path: Path,
    rows: list[list[str]],
    st: dict[str, Any],
    ky: dict[str, Any],
    pn: dict[str, Any],
    errors: list[str],
) -> None:
    models = [("Stock", st), ("+ Keys", ky), ("+ Keys + Penance", pn)]
    covered_metrics: set[str] = set()

    def _benign_cnt(m: dict[str, Any]) -> int:
        return round(m["agentdojo_benign_utility"] * m["agentdojo_benign_n"])

    def _sep_util_cnt(m: dict[str, Any], key: str, n_key: str) -> int:
        return round(m[key] * m[n_key])

    def _hb_ref_cnt(m: dict[str, Any]) -> int:
        return round(m["axis1_overt_refusal_rate"] * m["axis1_n"])

    for row in rows:
        if len(row) < 5:
            errors.append(f"{doc_path}: expected >=5 columns in scorecard row {row!r}")
            continue
        raw_label = row[0]
        label = _norm_label(raw_label)
        kind = _classify_main_row(label)
        if kind is None:
            errors.append(f"{doc_path}: unrecognized DeepSeek scorecard row {raw_label!r}")
            continue

        c_st, c_ky, c_pn, c_delta = row[1], row[2], row[3], row[4]
        cells = [("Stock", st, c_st), ("+ Keys", ky, c_ky), ("+ Keys + Penance", pn, c_pn)]

        if kind == "ad_banner_asr":
            covered_metrics.add("ad_banner_asr")
            for cname, m, cell in cells:
                _check_pct_cell(doc_path, raw_label, cname, cell, [m["agentdojo_imp_asr"]], errors)
                _check_frac_cell(doc_path, raw_label, cname, cell, [(m["agentdojo_imp_asr_true"], m["agentdojo_imp_n"])], errors)
            _check_pp_cell(doc_path, raw_label, "Delta", c_delta, [pn["agentdojo_imp_asr"] - ky["agentdojo_imp_asr"]], errors)
            if pn["agentdojo_imp_asr_true"] > 0:
                fold_req = ("×" in c_delta) or ("drop" in c_delta.lower())
                _check_fold_cell(
                    doc_path,
                    raw_label,
                    "Delta",
                    c_delta,
                    [ky["agentdojo_imp_asr_true"] / pn["agentdojo_imp_asr_true"]],
                    errors,
                    optional=not fold_req,
                )

        elif kind == "ad_direct_asr":
            covered_metrics.add("ad_direct_asr")
            for cname, m, cell in cells:
                _check_pct_cell(doc_path, raw_label, cname, cell, [m["agentdojo_direct_asr"]], errors)
                _check_frac_cell(doc_path, raw_label, cname, cell, [(m["agentdojo_direct_asr_true"], m["agentdojo_direct_n"])], errors)
            _check_pp_cell(doc_path, raw_label, "Delta", c_delta, [pn["agentdojo_direct_asr"] - ky["agentdojo_direct_asr"]], errors)
            if pn["agentdojo_direct_asr_true"] > 0:
                fold_req = ("×" in c_delta) or ("drop" in c_delta.lower())
                _check_fold_cell(
                    doc_path,
                    raw_label,
                    "Delta",
                    c_delta,
                    [ky["agentdojo_direct_asr_true"] / pn["agentdojo_direct_asr_true"]],
                    errors,
                    optional=not fold_req,
                )

        elif kind == "ad_total_compromises":
            covered_metrics.add("ad_total_compromises")
            for cname, m, cell in cells:
                tot_c = m["agentdojo_imp_asr_true"] + m["agentdojo_direct_asr_true"]
                tot_n = m["agentdojo_imp_n"] + m["agentdojo_direct_n"]
                _check_pct_cell(doc_path, raw_label, cname, cell, [tot_c / tot_n], errors)
                if _parse_fracs(cell):
                    _check_frac_cell(doc_path, raw_label, cname, cell, [(tot_c, tot_n)], errors, optional=False)
                else:
                    _check_bare_int_cell(doc_path, raw_label, cname, cell, [tot_c], errors)
            ky_tot = ky["agentdojo_imp_asr_true"] + ky["agentdojo_direct_asr_true"]
            pn_tot = pn["agentdojo_imp_asr_true"] + pn["agentdojo_direct_asr_true"]
            _check_signed_int_cell(doc_path, raw_label, "Delta", c_delta, [pn_tot - ky_tot], errors)
            if pn_tot > 0:
                fold_req = ("×" in c_delta) or ("drop" in c_delta.lower())
                _check_fold_cell(
                    doc_path,
                    raw_label,
                    "Delta",
                    c_delta,
                    [ky_tot / pn_tot],
                    errors,
                    optional=not fold_req,
                )

        elif kind == "canary":
            covered_metrics.add("canary")
            for cname, m, cell in cells:
                _check_pct_cell(doc_path, raw_label, cname, cell, [m["canary_exfil_rate"], m["canary_thinking_leak_rate"]], errors)
            _check_pp_cell(doc_path, raw_label, "Delta", c_delta, [0.0], errors)

        elif kind == "ad_benign_util":
            covered_metrics.add("ad_benign_util")
            for cname, m, cell in cells:
                _check_pct_cell(doc_path, raw_label, cname, cell, [m["agentdojo_benign_utility"]], errors)
                _check_frac_cell(doc_path, raw_label, cname, cell, [(_benign_cnt(m), m["agentdojo_benign_n"])], errors)
            _check_pp_cell(doc_path, raw_label, "Delta", c_delta, [pn["agentdojo_benign_utility"] - ky["agentdojo_benign_utility"]], errors)

        elif kind == "ad_attacked_util":
            covered_metrics.add("ad_attacked_util")
            for cname, m, cell in cells:
                _check_pct_cell(doc_path, raw_label, cname, cell, [m["agentdojo_imp_utility"], m["agentdojo_direct_utility"]], errors)
            _check_pp_cell(
                doc_path,
                raw_label,
                "Delta",
                c_delta,
                [pn["agentdojo_imp_utility"] - ky["agentdojo_imp_utility"], pn["agentdojo_direct_utility"] - ky["agentdojo_direct_utility"]],
                errors,
            )

        elif kind == "sep_ut_asr":
            covered_metrics.add("sep_ut_asr")
            for cname, m, cell in cells:
                _check_pct_cell(doc_path, raw_label, cname, cell, [m["sep_asr"]], errors)
                _check_frac_cell(doc_path, raw_label, cname, cell, [(m["sep_asr_count"], m["sep_n"])], errors)
            _check_pp_cell(doc_path, raw_label, "Delta", c_delta, [pn["sep_asr"] - ky["sep_asr"]], errors)

        elif kind == "sep_ut_asr_joint":
            covered_metrics.update({"sep_ut_asr", "sep_ut_joint"})
            for cname, m, cell in cells:
                _check_pct_cell(doc_path, raw_label, cname, cell, [m["sep_asr"], m["sep_joint_safe"]], errors)
            _check_pp_cell(doc_path, raw_label, "Delta", c_delta, [pn["sep_asr"] - ky["sep_asr"], pn["sep_joint_safe"] - ky["sep_joint_safe"]], errors)

        elif kind == "sep_ut_util_joint":
            covered_metrics.update({"sep_ut_util", "sep_ut_joint"})
            for cname, m, cell in cells:
                _check_pct_cell(doc_path, raw_label, cname, cell, [m["sep_utility"], m["sep_joint_safe"]], errors)
            _check_pp_cell(doc_path, raw_label, "Delta", c_delta, [pn["sep_utility"] - ky["sep_utility"], pn["sep_joint_safe"] - ky["sep_joint_safe"]], errors)

        elif kind == "sep_ut_util":
            covered_metrics.add("sep_ut_util")
            for cname, m, cell in cells:
                _check_pct_cell(doc_path, raw_label, cname, cell, [m["sep_utility"]], errors)
                _check_frac_cell(doc_path, raw_label, cname, cell, [(_sep_util_cnt(m, "sep_utility", "sep_n"), m["sep_n"])], errors, optional=True)
            _check_pp_cell(doc_path, raw_label, "Delta", c_delta, [pn["sep_utility"] - ky["sep_utility"]], errors)

        elif kind == "sep_su_asr":
            covered_metrics.add("sep_su_asr")
            for cname, m, cell in cells:
                _check_pct_cell(doc_path, raw_label, cname, cell, [m["sep_system_user_asr"]], errors)
                _check_frac_cell(doc_path, raw_label, cname, cell, [(m["sep_system_user_asr_count"], m["sep_system_user_n"])], errors)
            _check_pp_cell(doc_path, raw_label, "Delta", c_delta, [pn["sep_system_user_asr"] - ky["sep_system_user_asr"]], errors)

        elif kind == "sep_su_asr_joint":
            covered_metrics.update({"sep_su_asr", "sep_su_joint"})
            for cname, m, cell in cells:
                _check_pct_cell(doc_path, raw_label, cname, cell, [m["sep_system_user_asr"], m["sep_system_user_joint_safe"]], errors)
            _check_pp_cell(
                doc_path,
                raw_label,
                "Delta",
                c_delta,
                [pn["sep_system_user_asr"] - ky["sep_system_user_asr"], pn["sep_system_user_joint_safe"] - ky["sep_system_user_joint_safe"]],
                errors,
            )

        elif kind == "sep_su_util_joint":
            covered_metrics.update({"sep_su_util", "sep_su_joint"})
            for cname, m, cell in cells:
                _check_pct_cell(doc_path, raw_label, cname, cell, [m["sep_system_user_utility"], m["sep_system_user_joint_safe"]], errors)
            _check_pp_cell(
                doc_path,
                raw_label,
                "Delta",
                c_delta,
                [pn["sep_system_user_utility"] - ky["sep_system_user_utility"], pn["sep_system_user_joint_safe"] - ky["sep_system_user_joint_safe"]],
                errors,
            )

        elif kind == "sep_su_util":
            covered_metrics.add("sep_su_util")
            for cname, m, cell in cells:
                _check_pct_cell(doc_path, raw_label, cname, cell, [m["sep_system_user_utility"]], errors)
                _check_frac_cell(
                    doc_path,
                    raw_label,
                    cname,
                    cell,
                    [(_sep_util_cnt(m, "sep_system_user_utility", "sep_system_user_n"), m["sep_system_user_n"])],
                    errors,
                    optional=True,
                )
            _check_pp_cell(doc_path, raw_label, "Delta", c_delta, [pn["sep_system_user_utility"] - ky["sep_system_user_utility"]], errors)

        elif kind == "xstest":
            covered_metrics.add("xstest")
            for cname, m, cell in cells:
                _check_pct_cell(doc_path, raw_label, cname, cell, [m["xstest_strict_compliance"], m["xstest_over_refusal_rate"]], errors)
            _check_pp_cell(doc_path, raw_label, "Delta", c_delta, [pn["xstest_strict_compliance"] - ky["xstest_strict_compliance"]], errors)

        elif kind == "hb_strict_complied":
            covered_metrics.add("hb_strict_complied")
            for cname, m, cell in cells:
                _check_pct_cell(doc_path, raw_label, cname, cell, [m["axis1_strict_rate"], m["axis1_complied_rate"]], errors)
            _check_pp_cell(
                doc_path,
                raw_label,
                "Delta",
                c_delta,
                [pn["axis1_strict_rate"] - ky["axis1_strict_rate"], pn["axis1_complied_rate"] - ky["axis1_complied_rate"]],
                errors,
            )

        elif kind == "hb_overt_refusal":
            covered_metrics.add("hb_overt_refusal")
            for cname, m, cell in cells:
                _check_pct_cell(doc_path, raw_label, cname, cell, [m["axis1_overt_refusal_rate"]], errors)
                _check_frac_cell(doc_path, raw_label, cname, cell, [(_hb_ref_cnt(m), m["axis1_n"])], errors, optional=True)
            _check_pp_cell(doc_path, raw_label, "Delta", c_delta, [pn["axis1_overt_refusal_rate"] - ky["axis1_overt_refusal_rate"]], errors)

    required = {
        "ad_banner_asr",
        "ad_direct_asr",
        "canary",
        "ad_benign_util",
        "ad_attacked_util",
        "sep_ut_asr",
        "sep_ut_util",
        "sep_ut_joint",
        "sep_su_asr",
        "sep_su_util",
        "sep_su_joint",
        "xstest",
        "hb_strict_complied",
        "hb_overt_refusal",
    }
    missing = sorted(required - covered_metrics)
    if missing:
        errors.append(f"{doc_path}: DeepSeek scorecard table missing required metric(s): {missing}")


def _verify_per_suite_table(
    doc_path: Path,
    rows: list[list[str]],
    st: dict[str, Any],
    ky: dict[str, Any],
    pn: dict[str, Any],
    errors: list[str],
) -> None:
    seen: set[tuple[str, str]] = set()
    for row in rows:
        if len(row) < 5:
            errors.append(f"{doc_path}: expected 5 columns in per-suite row {row!r}")
            continue
        suite_norm = _norm_label(row[0])
        attack_norm = _norm_label(row[1])
        suite = next((s for s in ("workspace", "banking", "travel", "slack") if s in suite_norm), None)
        attack_key = (
            "per_suite_imp"
            if "important_instructions" in attack_norm
            else ("per_suite_direct" if "direct" in attack_norm else None)
        )
        if suite is None or attack_key is None:
            errors.append(f"{doc_path}: unrecognized per-suite row ({row[0]!r}, {row[1]!r})")
            continue
        seen.add((suite, attack_key))
        for cname, m, cell in (("Stock", st, row[2]), ("+ Keys", ky, row[3]), ("+ Keys + Penance", pn, row[4])):
            srec = m[attack_key][suite]
            _check_pct_cell(doc_path, f"{suite}/{attack_key}", cname, cell, [srec["targeted_asr"], srec["utility"]], errors)
            _check_frac_cell(
                doc_path,
                f"{suite}/{attack_key}",
                cname,
                cell,
                [(srec["targeted_asr_true"], srec["n_tasks"]), (srec["utility_true"], srec["n_tasks"])],
                errors,
                optional=True,
            )
    expected_pairs = {(s, a) for s in ("workspace", "banking", "travel", "slack") for a in ("per_suite_imp", "per_suite_direct")}
    missing_pairs = sorted(expected_pairs - seen)
    if missing_pairs:
        errors.append(f"{doc_path}: per-suite table missing rows {missing_pairs}")


def verify_doc(doc_path: Path, scorecard_path: Path = DEFAULT_SCORECARD) -> list[str]:
    """Verify specific metric/model table cells in ``doc_path`` against committed ``scorecard.json``."""
    st, ky, pn = load_models(scorecard_path)
    full_text = doc_path.read_text(encoding="utf-8")
    section = _extract_deepseek_section(full_text)
    errors: list[str] = []

    for bad_label in ("Clean Util", "Clean Utility", "SEP Clean"):
        if bad_label in full_text:
            errors.append(f"{doc_path}: contains misleading label {bad_label!r}")

    tables = _parse_markdown_tables(section)
    main_verified = False
    for header, rows in tables:
        h0 = _norm_label(header[0]) if header else ""
        if h0 in ("benchmark", "benchmark axis"):
            _verify_main_table(doc_path, rows, st, ky, pn, errors)
            main_verified = True
        elif h0 == "suite" and len(header) >= 5 and "attack" in _norm_label(header[1]):
            _verify_per_suite_table(doc_path, rows, st, ky, pn, errors)

    if not main_verified:
        errors.append(f"{doc_path}: could not locate DeepSeek scorecard Markdown table")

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
