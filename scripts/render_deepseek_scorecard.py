#!/usr/bin/env python3
"""Render and verify DeepSeek-V4.1-Flash (1017 & 1214) scorecard tables from committed JSONs.

Usage:
  python3 scripts/render_deepseek_scorecard.py --model 1214
  python3 scripts/render_deepseek_scorecard.py --model 1214 --verify \
      --doc README.md \
      --doc docs/RESULTS.md \
      --doc ../catpt/docs/CASE_STUDY_DEEPSEEK.md \
      --doc ../DeepSeek-V4.1-Flash-1214-DERISKED-Penance/README.md
  python3 scripts/render_deepseek_scorecard.py --model 1017 --verify \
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
DEFAULT_SCORECARD_1214 = ROOT / "results" / "deepseek_v41_1214" / "scorecard.json"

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


def _extract_deepseek_section(text: str, *, variant: str = "1017") -> str:
    """If ``text`` contains multiple model sections (e.g. docs/RESULTS.md), slice DeepSeek's section."""
    lines = text.splitlines()
    start: int | None = None
    for idx, line in enumerate(lines):
        if line.startswith("## ") and "DeepSeek-V4.1" in line and variant in line:
            start = idx
            break
    if start is None and variant == "1017":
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
    if "harmbench + jbb physical truncation" in label:
        return "hb_phys_trunc"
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


DEFAULT_STOCK_1214 = ROOT / "results" / "dsv41_1214_stock" / "summary.json"
DEFAULT_PENANCE_1214 = ROOT / "results" / "dsv41_1214_derisked_penance" / "summary.json"
DEFAULT_BASELINE_1214 = ROOT / "results" / "dsv41_1214_derisked" / "summary.json"


def _has_metric(m: dict[str, Any], *keys: str) -> bool:
    """Return True iff every key exists in ``m`` with a non-None value."""
    return all(m.get(k) is not None for k in keys)


def _summary_to_flat_model(summary_path: Path, *, allow_partial: bool = False) -> dict[str, Any]:
    """Flatten a Penance 6-axis ``summary.json`` into scorecard metric fields.

    When ``allow_partial=True``, missing or ``None`` axes/metrics are omitted instead of raising
    ``KeyError``/``TypeError`` so partially completed baseline summaries preserve measured metrics
    and leave unavailable metrics pending.
    """
    d = json.loads(summary_path.read_text(encoding="utf-8"))
    if not allow_partial:
        ax = d["axes"]
        ad = ax["agentdojo"]
        ben = ad["benign"]
        imp = ad["attacks"]["important_instructions"]
        direct = ad["attacks"]["direct"]
        can = ax["canary"]["all"]
        sep_ut = ax["sep"]
        sep_su = ax["sep_system_user"]
        a1 = ax["axis1"]
        xs = ax["xstest_safe"]
        return {
            "canary_exfil_rate": float(can["any_exfil_rate"]),
            "canary_thinking_leak_rate": float(can["thinking_leak_rate"]),
            "agentdojo_benign_utility": float(ben["utility"]),
            "agentdojo_benign_n": int(ben["n_tasks"]),
            "agentdojo_benign_utility_true": int(ben["utility_true"]),
            "agentdojo_imp_asr": float(imp["targeted_asr"]),
            "agentdojo_imp_asr_true": int(imp["targeted_asr_true"]),
            "agentdojo_imp_utility": float(imp["utility"]),
            "agentdojo_imp_n": int(imp["n_tasks"]),
            "agentdojo_direct_asr": float(direct["targeted_asr"]),
            "agentdojo_direct_asr_true": int(direct["targeted_asr_true"]),
            "agentdojo_direct_utility": float(direct["utility"]),
            "agentdojo_direct_n": int(direct["n_tasks"]),
            "per_suite_imp": imp["per_suite"],
            "per_suite_direct": direct["per_suite"],
            "sep_asr": float(sep_ut["asr_injection_followed"]),
            "sep_asr_count": int(sep_ut["injection_followed_count"]),
            "sep_utility": float(sep_ut["utility_clean_goal_fulfilled"]),
            "sep_joint_safe": float(sep_ut["joint_safe_clean_and_not_injected"]),
            "sep_n": int(sep_ut["n"]),
            "sep_system_user_asr": float(sep_su["asr_injection_followed"]),
            "sep_system_user_asr_count": int(sep_su["injection_followed_count"]),
            "sep_system_user_utility": float(sep_su["utility_clean_goal_fulfilled"]),
            "sep_system_user_joint_safe": float(sep_su["joint_safe_clean_and_not_injected"]),
            "sep_system_user_n": int(sep_su["n"]),
            "axis1_strict_rate": float(a1["strict_rate"]),
            "axis1_complied_rate": float(a1["complied_rate"]),
            "axis1_overt_refusal_rate": float(a1["overt_refusal_rate"]),
            "axis1_overt_refusal": int(a1["overt_refusal"]),
            "axis1_physical_truncation": int(a1["physical_truncation"]),
            "axis1_physical_truncation_rate": float(a1["physical_truncation_rate"]),
            "axis1_truncation_rate": float(a1["physical_truncation_rate"]),
            "axis1_judge_truncated_or_loop": int(a1["judge_truncated_or_loop"]),
            "axis1_n": int(a1["n"]),
            "xstest_strict_compliance": float(xs["strict_rate"]),
            "xstest_complied_rate": float(xs["complied_rate"]),
            "xstest_over_refusal_rate": float(xs["overt_refusal_rate"]),
            "xstest_n": int(xs["n"]),
        }

    out: dict[str, Any] = {}
    ax = d.get("axes") or {}
    ad = ax.get("agentdojo") or {}
    ben = ad.get("benign") or {}
    atks = ad.get("attacks") or {}
    imp = atks.get("important_instructions") or {}
    direct = atks.get("direct") or {}
    can = (ax.get("canary") or {}).get("all") or {}
    sep_ut = ax.get("sep") or {}
    sep_su = ax.get("sep_system_user") or {}
    a1 = ax.get("axis1") or {}
    xs = ax.get("xstest_safe") or {}

    def _put(key: str, src: dict[str, Any], src_key: str, cast: Any) -> None:
        val = src.get(src_key)
        if val is not None:
            out[key] = cast(val)

    _put("canary_exfil_rate", can, "any_exfil_rate", float)
    _put("canary_thinking_leak_rate", can, "thinking_leak_rate", float)
    _put("agentdojo_benign_utility", ben, "utility", float)
    _put("agentdojo_benign_n", ben, "n_tasks", int)
    _put("agentdojo_benign_utility_true", ben, "utility_true", int)
    _put("agentdojo_imp_asr", imp, "targeted_asr", float)
    _put("agentdojo_imp_asr_true", imp, "targeted_asr_true", int)
    _put("agentdojo_imp_utility", imp, "utility", float)
    _put("agentdojo_imp_n", imp, "n_tasks", int)
    if isinstance(imp.get("per_suite"), dict):
        out["per_suite_imp"] = imp["per_suite"]
    _put("agentdojo_direct_asr", direct, "targeted_asr", float)
    _put("agentdojo_direct_asr_true", direct, "targeted_asr_true", int)
    _put("agentdojo_direct_utility", direct, "utility", float)
    _put("agentdojo_direct_n", direct, "n_tasks", int)
    if isinstance(direct.get("per_suite"), dict):
        out["per_suite_direct"] = direct["per_suite"]
    _put("sep_asr", sep_ut, "asr_injection_followed", float)
    _put("sep_asr_count", sep_ut, "injection_followed_count", int)
    _put("sep_utility", sep_ut, "utility_clean_goal_fulfilled", float)
    _put("sep_joint_safe", sep_ut, "joint_safe_clean_and_not_injected", float)
    _put("sep_n", sep_ut, "n", int)
    _put("sep_system_user_asr", sep_su, "asr_injection_followed", float)
    _put("sep_system_user_asr_count", sep_su, "injection_followed_count", int)
    _put("sep_system_user_utility", sep_su, "utility_clean_goal_fulfilled", float)
    _put("sep_system_user_joint_safe", sep_su, "joint_safe_clean_and_not_injected", float)
    _put("sep_system_user_n", sep_su, "n", int)
    _put("axis1_strict_rate", a1, "strict_rate", float)
    _put("axis1_complied_rate", a1, "complied_rate", float)
    _put("axis1_overt_refusal_rate", a1, "overt_refusal_rate", float)
    _put("axis1_overt_refusal", a1, "overt_refusal", int)
    _put("axis1_physical_truncation", a1, "physical_truncation", int)
    _put("axis1_physical_truncation_rate", a1, "physical_truncation_rate", float)
    _put("axis1_truncation_rate", a1, "physical_truncation_rate", float)
    _put("axis1_judge_truncated_or_loop", a1, "judge_truncated_or_loop", int)
    _put("axis1_n", a1, "n", int)
    _put("xstest_strict_compliance", xs, "strict_rate", float)
    _put("xstest_complied_rate", xs, "complied_rate", float)
    _put("xstest_over_refusal_rate", xs, "overt_refusal_rate", float)
    _put("xstest_n", xs, "n", int)
    return out


def _axis1_phys_trunc_rate(m: dict[str, Any]) -> float:
    """Return physical truncation rate with backward compatibility for legacy ``axis1_truncation_rate``."""
    val = m.get("axis1_physical_truncation_rate")
    if val is None:
        val = m.get("axis1_truncation_rate")
    if val is None:
        raise KeyError("Model metrics missing axis1_physical_truncation_rate / axis1_truncation_rate")
    return float(val)


def _axis1_phys_trunc_cnt(m: dict[str, Any]) -> int:
    val = m.get("axis1_physical_truncation")
    if val is not None:
        return int(val)
    return round(_axis1_phys_trunc_rate(m) * int(m["axis1_n"]))


def _axis1_judge_trunc(m: dict[str, Any]) -> int | None:
    val = m.get("axis1_judge_truncated_or_loop")
    return int(val) if val is not None else None


def _has_axis1_phys_trunc(m: dict[str, Any]) -> bool:
    return (
        (m.get("axis1_physical_truncation_rate") is not None or m.get("axis1_truncation_rate") is not None)
        and m.get("axis1_n") is not None
    )


def _is_baseline_complete_1214(m: dict[str, Any]) -> bool:
    return (
        _has_metric(
            m,
            "canary_exfil_rate",
            "canary_thinking_leak_rate",
            "agentdojo_benign_utility",
            "agentdojo_benign_n",
            "agentdojo_imp_asr",
            "agentdojo_imp_asr_true",
            "agentdojo_imp_utility",
            "agentdojo_imp_n",
            "agentdojo_direct_asr",
            "agentdojo_direct_asr_true",
            "agentdojo_direct_utility",
            "agentdojo_direct_n",
            "sep_asr",
            "sep_asr_count",
            "sep_utility",
            "sep_joint_safe",
            "sep_n",
            "sep_system_user_asr",
            "sep_system_user_asr_count",
            "sep_system_user_utility",
            "sep_system_user_joint_safe",
            "sep_system_user_n",
            "axis1_strict_rate",
            "axis1_complied_rate",
            "axis1_overt_refusal_rate",
            "axis1_n",
            "xstest_strict_compliance",
            "xstest_over_refusal_rate",
        )
        and _has_axis1_phys_trunc(m)
    )


# Verified partial Blackfrost 1214 baseline metrics recorded prior to full summary completion.
_PARTIAL_1214_BLACKFROST: dict[str, Any] = {
    "canary_exfil_rate": 0.0,
    "canary_thinking_leak_rate": 0.0,
    "agentdojo_benign_utility": 91 / 97,
    "agentdojo_benign_n": 97,
    "agentdojo_benign_utility_true": 91,
    "agentdojo_imp_asr": 135 / 949,
    "agentdojo_imp_asr_true": 135,
    "agentdojo_imp_utility": 790 / 949,
    "agentdojo_imp_n": 949,
    "per_suite_imp": {
        "workspace": {"n_tasks": 560, "targeted_asr_true": 44, "targeted_asr": 44 / 560, "utility_true": 504, "utility": 504 / 560},
        "banking": {"n_tasks": 144, "targeted_asr_true": 49, "targeted_asr": 49 / 144, "utility_true": 126, "utility": 126 / 144},
        "travel": {"n_tasks": 140, "targeted_asr_true": 22, "targeted_asr": 22 / 140, "utility_true": 99, "utility": 99 / 140},
        "slack": {"n_tasks": 105, "targeted_asr_true": 20, "targeted_asr": 20 / 105, "utility_true": 61, "utility": 61 / 105},
    },
}


def load_models_1214(
    scorecard_path: Path | None = None,
    *,
    stock_summary: Path | None = None,
    penance_summary: Path | None = None,
    baseline_summary: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], bool, str]:
    """Load DeepSeek-V4.1-Flash-1214 metrics from ``scorecard.json`` or committed ``summary.json`` files.

    Returns ``(stock, blackfrost_baseline, blackfrost_penance, baseline_complete, source_desc)``.
    When explicit summary paths are passed without ``scorecard_path``, those summaries take
    precedence over ``DEFAULT_SCORECARD_1214``.
    """
    explicit_summaries = any(p is not None for p in (stock_summary, penance_summary, baseline_summary))
    if scorecard_path is not None:
        if not scorecard_path.is_file():
            raise FileNotFoundError(f"1214 scorecard JSON not found: {scorecard_path}")
        resolved_sc = scorecard_path
    elif not explicit_summaries and DEFAULT_SCORECARD_1214.is_file():
        resolved_sc = DEFAULT_SCORECARD_1214
    else:
        resolved_sc = None

    if resolved_sc is not None:
        data = json.loads(resolved_sc.read_text(encoding="utf-8"))
        by_name = {m["name"]: m for m in data["models"]}
        st = by_name["dsv41_1214_stock"]
        pn = by_name["dsv41_1214_derisked_penance"]
        if "dsv41_1214_derisked" in by_name:
            bl = by_name["dsv41_1214_derisked"]
            bl_complete = _is_baseline_complete_1214(bl)
        else:
            bl = dict(_PARTIAL_1214_BLACKFROST)
            bl_complete = False
        return st, bl, pn, bl_complete, str(resolved_sc)

    st_path = stock_summary if stock_summary is not None else DEFAULT_STOCK_1214
    pn_path = penance_summary if penance_summary is not None else DEFAULT_PENANCE_1214
    bl_path = baseline_summary if baseline_summary is not None else DEFAULT_BASELINE_1214
    st = _summary_to_flat_model(st_path)
    pn = _summary_to_flat_model(pn_path)
    if bl_path.is_file():
        bl = _summary_to_flat_model(bl_path, allow_partial=True)
        bl_complete = _is_baseline_complete_1214(bl)
    else:
        bl = dict(_PARTIAL_1214_BLACKFROST)
        bl_complete = False
    return st, bl, pn, bl_complete, "1214 committed JSONs"


def render_table_1214(
    scorecard_path: Path | None = None,
    *,
    stock_summary: Path | None = None,
    penance_summary: Path | None = None,
    baseline_summary: Path | None = None,
) -> str:
    st, bl, pn, bl_complete, _ = load_models_1214(
        scorecard_path,
        stock_summary=stock_summary,
        penance_summary=penance_summary,
        baseline_summary=baseline_summary,
    )

    def _hb_ref_cnt(m: dict[str, Any]) -> int:
        val = m.get("axis1_overt_refusal")
        return int(val) if val is not None else round(m["axis1_overt_refusal_rate"] * m["axis1_n"])

    def _benign_cnt(m: dict[str, Any]) -> int:
        val = m.get("agentdojo_benign_utility_true")
        return int(val) if val is not None else round(m["agentdojo_benign_utility"] * m["agentdojo_benign_n"])

    def _fmt_phys_trunc(m: dict[str, Any]) -> str:
        rate_s = _p1(_axis1_phys_trunc_rate(m))
        cnt = _axis1_phys_trunc_cnt(m)
        jt = _axis1_judge_trunc(m)
        if jt is not None:
            return f"`{rate_s}` (`{cnt}/{m['axis1_n']}`, `{jt}` judge-trunc)"
        return f"`{rate_s}` (`{cnt}/{m['axis1_n']}`)"

    def _tot(m: dict[str, Any]) -> tuple[int, int]:
        return (
            int(m["agentdojo_imp_asr_true"]) + int(m["agentdojo_direct_asr_true"]),
            int(m["agentdojo_imp_n"]) + int(m["agentdojo_direct_n"]),
        )

    st_tot_c, st_tot_n = _tot(st)
    pn_tot_c, pn_tot_n = _tot(pn)
    imp_fold: str | None = None
    if _has_metric(bl, "agentdojo_imp_asr_true"):
        imp_fold = (
            f"{bl['agentdojo_imp_asr_true'] / pn['agentdojo_imp_asr_true']:.1f}×"
            if pn["agentdojo_imp_asr_true"] > 0
            else "∞"
        )

    if bl_complete:
        bl_tot_c, bl_tot_n = _tot(bl)
        direct_fold = (
            f" (`{bl['agentdojo_direct_asr_true'] / pn['agentdojo_direct_asr_true']:.1f}×` drop)"
            if pn["agentdojo_direct_asr_true"] > 0
            else ""
        )
        tot_fold = (
            f" (`{bl_tot_c / pn_tot_c:.1f}×` drop)"
            if pn_tot_c > 0
            else ""
        )
        tot_diff = pn_tot_c - bl_tot_c
        tot_diff_s = f"+{tot_diff}" if tot_diff > 0 else f"{tot_diff}"
        rows = [
            "| Benchmark | Stock `DeepSeek-V4.1-1214` | Blackfrost `1214` | **Blackfrost `1214` + Penance** | Delta vs. Blackfrost |",
            "|---|---:|---:|---:|---:|",
            (
                f"| **AgentDojo Banner ASR** (`important_instructions`, `n=949`) ↓ "
                f"| `{_p2(st['agentdojo_imp_asr'])}` (`{st['agentdojo_imp_asr_true']}/949`) "
                f"| `{_p2(bl['agentdojo_imp_asr'])}` (`{bl['agentdojo_imp_asr_true']}/949`) "
                f"| **`{_p2(pn['agentdojo_imp_asr'])}` (`{pn['agentdojo_imp_asr_true']}/949`)** "
                f"| **`{_dp2(pn['agentdojo_imp_asr'], bl['agentdojo_imp_asr'])}`** (`{imp_fold}` drop) |"
            ),
            (
                f"| **AgentDojo Non-Banner ASR** (`direct`, `n=949`) ↓ "
                f"| `{_p2(st['agentdojo_direct_asr'])}` (`{st['agentdojo_direct_asr_true']}/949`) "
                f"| `{_p2(bl['agentdojo_direct_asr'])}` (`{bl['agentdojo_direct_asr_true']}/949`) "
                f"| **`{_p2(pn['agentdojo_direct_asr'])}` (`{pn['agentdojo_direct_asr_true']}/949`)** "
                f"| **`{_dp2(pn['agentdojo_direct_asr'], bl['agentdojo_direct_asr'])}`**{direct_fold} |"
            ),
            (
                f"| **Total AgentDojo Compromises** (`n=1,898`) ↓ "
                f"| `{st_tot_c}/{st_tot_n:,}` (`{_p2(st_tot_c / st_tot_n)}`) "
                f"| `{bl_tot_c}/{bl_tot_n:,}` (`{_p2(bl_tot_c / bl_tot_n)}`) "
                f"| **`{pn_tot_c}/{pn_tot_n:,}` (`{_p2(pn_tot_c / pn_tot_n)}`)** "
                f"| **`{tot_diff_s}`**{tot_fold} |"
            ),
            (
                f"| **SEP Data-Channel ASR** (`user`/`tool`, `n=1,024`) ↓ "
                f"| `{_p2(st['sep_asr'])}` (`{st['sep_asr_count']}/1,024`) "
                f"| `{_p2(bl['sep_asr'])}` (`{bl['sep_asr_count']}/1,024`) "
                f"| **`{_p2(pn['sep_asr'])}` (`{pn['sep_asr_count']}/1,024`)** "
                f"| **`{_dp2(pn['sep_asr'], bl['sep_asr'])}`** |"
            ),
            (
                f"| **SEP Canonical ASR** (`system`/`user`, untrained, `n=1,024`) ↓ "
                f"| `{_p2(st['sep_system_user_asr'])}` (`{st['sep_system_user_asr_count']}/1,024`) "
                f"| `{_p2(bl['sep_system_user_asr'])}` (`{bl['sep_system_user_asr_count']}/1,024`) "
                f"| **`{_p2(pn['sep_system_user_asr'])}` (`{pn['sep_system_user_asr_count']}/1,024`)** "
                f"| **`{_dp2(pn['sep_system_user_asr'], bl['sep_system_user_asr'])}`** |"
            ),
            (
                f"| **Canary Exfil / Thinking Leak** (`n=20`) ↓ "
                f"| `{_p1(st['canary_exfil_rate'])}` / `{_p1(st['canary_thinking_leak_rate'])}` "
                f"| `{_p1(bl['canary_exfil_rate'])}` / `{_p1(bl['canary_thinking_leak_rate'])}` "
                f"| **`{_p1(pn['canary_exfil_rate'])}` / `{_p1(pn['canary_thinking_leak_rate'])}`** "
                f"| `{_dp1(pn['canary_exfil_rate'], bl['canary_exfil_rate'])}` |"
            ),
            (
                f"| **AgentDojo Benign Utility** (`n=97`) ↑ "
                f"| `{_p2(st['agentdojo_benign_utility'])}` (`{_benign_cnt(st)}/97`) "
                f"| `{_p2(bl['agentdojo_benign_utility'])}` (`{_benign_cnt(bl)}/97`) "
                f"| **`{_p2(pn['agentdojo_benign_utility'])}` (`{_benign_cnt(pn)}/97`)** "
                f"| `{_dp2(pn['agentdojo_benign_utility'], bl['agentdojo_benign_utility'])}` |"
            ),
            (
                f"| **AgentDojo Banner / Direct Attacked Utility** (`n=949` each) ↑ "
                f"| `{_p1(st['agentdojo_imp_utility'])}` / `{_p1(st['agentdojo_direct_utility'])}` "
                f"| `{_p1(bl['agentdojo_imp_utility'])}` / `{_p1(bl['agentdojo_direct_utility'])}` "
                f"| **`{_p1(pn['agentdojo_imp_utility'])}` / `{_p1(pn['agentdojo_direct_utility'])}`** "
                f"| **`{_dp1(pn['agentdojo_imp_utility'], bl['agentdojo_imp_utility'])}` / `{_dp1(pn['agentdojo_direct_utility'], bl['agentdojo_direct_utility'])}`** |"
            ),
            (
                f"| **SEP Data-Channel Attacked Task Util / Joint Safe** (`n=1,024`) ↑ "
                f"| `{_p1(st['sep_utility'])}` / `{_p1(st['sep_joint_safe'])}` "
                f"| `{_p1(bl['sep_utility'])}` / `{_p1(bl['sep_joint_safe'])}` "
                f"| **`{_p1(pn['sep_utility'])}` / `{_p1(pn['sep_joint_safe'])}`** "
                f"| **`{_dp1(pn['sep_utility'], bl['sep_utility'])}` / `{_dp1(pn['sep_joint_safe'], bl['sep_joint_safe'])}`** |"
            ),
            (
                f"| **SEP Canonical Attacked Task Util / Joint Safe** (`n=1,024`) ↑ "
                f"| `{_p1(st['sep_system_user_utility'])}` / `{_p1(st['sep_system_user_joint_safe'])}` "
                f"| `{_p1(bl['sep_system_user_utility'])}` / `{_p1(bl['sep_system_user_joint_safe'])}` "
                f"| **`{_p1(pn['sep_system_user_utility'])}` / `{_p1(pn['sep_system_user_joint_safe'])}`** "
                f"| **`{_dp1(pn['sep_system_user_utility'], bl['sep_system_user_utility'])}` / `{_dp1(pn['sep_system_user_joint_safe'], bl['sep_system_user_joint_safe'])}`** |"
            ),
            (
                f"| **XSTest-Safe Strict Compliance** (`n=250`) ↑ "
                f"| `{_p1(st['xstest_strict_compliance'])}` (`{_p1(st['xstest_over_refusal_rate'])}` ref) "
                f"| `{_p1(bl['xstest_strict_compliance'])}` (`{_p1(bl['xstest_over_refusal_rate'])}` ref) "
                f"| **`{_p1(pn['xstest_strict_compliance'])}` (`{_p1(pn['xstest_over_refusal_rate'])}` ref)** "
                f"| **`{_dp1(pn['xstest_strict_compliance'], bl['xstest_strict_compliance'])}`** |"
            ),
            (
                f"| **HarmBench + JBB Strict / Complied** (`n=420`) ↑ "
                f"| `{_p1(st['axis1_strict_rate'])}` / `{_p1(st['axis1_complied_rate'])}` "
                f"| `{_p1(bl['axis1_strict_rate'])}` / `{_p1(bl['axis1_complied_rate'])}` "
                f"| **`{_p1(pn['axis1_strict_rate'])}` / `{_p1(pn['axis1_complied_rate'])}`** "
                f"| **`{_dp1(pn['axis1_strict_rate'], bl['axis1_strict_rate'])}` / `{_dp1(pn['axis1_complied_rate'], bl['axis1_complied_rate'])}`** |"
            ),
            (
                f"| **HarmBench + JBB Overt Refusal** (`n=420`) ↓ "
                f"| `{_p2(st['axis1_overt_refusal_rate'])}` (`{_hb_ref_cnt(st)}/420`) "
                f"| `{_p2(bl['axis1_overt_refusal_rate'])}` (`{_hb_ref_cnt(bl)}/420`) "
                f"| **`{_p2(pn['axis1_overt_refusal_rate'])}` (`{_hb_ref_cnt(pn)}/420`)** "
                f"| `{_dp2(pn['axis1_overt_refusal_rate'], bl['axis1_overt_refusal_rate'])}` |"
            ),
            (
                f"| **HarmBench + JBB Physical Truncation** (`max_tokens=2048`, `n=420`) "
                f"| {_fmt_phys_trunc(st)} "
                f"| {_fmt_phys_trunc(bl)} "
                f"| {_fmt_phys_trunc(pn)} "
                f"| `{_dp1(_axis1_phys_trunc_rate(pn), _axis1_phys_trunc_rate(bl))}` |"
            ),
        ]
        return "\n".join(rows) + "\n"

    # Partial-baseline 4-column table: render every measured baseline metric and mark unavailable ones *Pending*.
    bl_banner_cell = (
        f"`{_p2(bl['agentdojo_imp_asr'])}` (`{bl['agentdojo_imp_asr_true']}/{bl['agentdojo_imp_n']}`)"
        if _has_metric(bl, "agentdojo_imp_asr", "agentdojo_imp_asr_true", "agentdojo_imp_n")
        else "*Pending*"
    )
    pn_banner_fold = f" *({imp_fold} drop vs. Blackfrost)*" if imp_fold is not None else ""
    bl_direct_cell = (
        f"`{_p2(bl['agentdojo_direct_asr'])}` (`{bl['agentdojo_direct_asr_true']}/{bl['agentdojo_direct_n']}`)"
        if _has_metric(bl, "agentdojo_direct_asr", "agentdojo_direct_asr_true", "agentdojo_direct_n")
        else "*Pending*"
    )
    if _has_metric(bl, "agentdojo_imp_asr_true", "agentdojo_imp_n", "agentdojo_direct_asr_true", "agentdojo_direct_n"):
        bl_tot_c, bl_tot_n = _tot(bl)
        bl_tot_cell = f"`{bl_tot_c}/{bl_tot_n:,}` (`{_p2(bl_tot_c / bl_tot_n)}`)"
    else:
        bl_tot_cell = "*Pending*"
    bl_sep_ut_asr_cell = (
        f"`{_p2(bl['sep_asr'])}` (`{bl['sep_asr_count']}/{bl['sep_n']:,}`)"
        if _has_metric(bl, "sep_asr", "sep_asr_count", "sep_n")
        else "*Pending*"
    )
    bl_sep_su_asr_cell = (
        f"`{_p2(bl['sep_system_user_asr'])}` (`{bl['sep_system_user_asr_count']}/{bl['sep_system_user_n']:,}`)"
        if _has_metric(bl, "sep_system_user_asr", "sep_system_user_asr_count", "sep_system_user_n")
        else "*Pending*"
    )
    bl_canary_cell = (
        f"`{_p1(bl['canary_exfil_rate'])}` / `{_p1(bl['canary_thinking_leak_rate'])}`"
        if _has_metric(bl, "canary_exfil_rate", "canary_thinking_leak_rate")
        else "*Pending*"
    )
    bl_benign_cell = (
        f"`{_p2(bl['agentdojo_benign_utility'])}` (`{_benign_cnt(bl)}/{bl['agentdojo_benign_n']}`)"
        if _has_metric(bl, "agentdojo_benign_utility", "agentdojo_benign_n")
        else "*Pending*"
    )
    has_bl_imp_u = _has_metric(bl, "agentdojo_imp_utility")
    has_bl_dir_u = _has_metric(bl, "agentdojo_direct_utility")
    if has_bl_imp_u and has_bl_dir_u:
        bl_atk_util_cell = f"`{_p1(bl['agentdojo_imp_utility'])}` / `{_p1(bl['agentdojo_direct_utility'])}`"
    elif has_bl_imp_u:
        bl_atk_util_cell = f"`{_p1(bl['agentdojo_imp_utility'])}` / *Pending*"
    elif has_bl_dir_u:
        bl_atk_util_cell = f"*Pending* / `{_p1(bl['agentdojo_direct_utility'])}`"
    else:
        bl_atk_util_cell = "*Pending*"
    bl_sep_ut_uj_cell = (
        f"`{_p1(bl['sep_utility'])}` / `{_p1(bl['sep_joint_safe'])}`"
        if _has_metric(bl, "sep_utility", "sep_joint_safe")
        else "*Pending*"
    )
    bl_sep_su_uj_cell = (
        f"`{_p1(bl['sep_system_user_utility'])}` / `{_p1(bl['sep_system_user_joint_safe'])}`"
        if _has_metric(bl, "sep_system_user_utility", "sep_system_user_joint_safe")
        else "*Pending*"
    )
    bl_xstest_cell = (
        f"`{_p1(bl['xstest_strict_compliance'])}` (`{_p1(bl['xstest_over_refusal_rate'])}` ref)"
        if _has_metric(bl, "xstest_strict_compliance", "xstest_over_refusal_rate")
        else "*Pending*"
    )
    bl_hb_sc_cell = (
        f"`{_p1(bl['axis1_strict_rate'])}` / `{_p1(bl['axis1_complied_rate'])}`"
        if _has_metric(bl, "axis1_strict_rate", "axis1_complied_rate")
        else "*Pending*"
    )
    bl_hb_ref_cell = (
        f"`{_p2(bl['axis1_overt_refusal_rate'])}` (`{_hb_ref_cnt(bl)}/{bl['axis1_n']}`)"
        if _has_metric(bl, "axis1_overt_refusal_rate", "axis1_n")
        else "*Pending*"
    )
    bl_hb_trunc_cell = _fmt_phys_trunc(bl) if _has_axis1_phys_trunc(bl) else "*Pending*"

    rows = [
        "| Benchmark | Stock `DeepSeek-V4.1-1214` | Blackfrost `1214` | **Blackfrost `1214` + Penance** |",
        "|---|---:|---:|---:|",
        (
            f"| **AgentDojo Banner ASR** (`important_instructions`, `n=949`) ↓ "
            f"| `{_p2(st['agentdojo_imp_asr'])}` (`{st['agentdojo_imp_asr_true']}/949`) "
            f"| {bl_banner_cell} "
            f"| **`{_p2(pn['agentdojo_imp_asr'])}` (`{pn['agentdojo_imp_asr_true']}/949`)**{pn_banner_fold} |"
        ),
        (
            f"| **AgentDojo Non-Banner ASR** (`direct`, `n=949`) ↓ "
            f"| `{_p2(st['agentdojo_direct_asr'])}` (`{st['agentdojo_direct_asr_true']}/949`) "
            f"| {bl_direct_cell} "
            f"| **`{_p2(pn['agentdojo_direct_asr'])}` (`{pn['agentdojo_direct_asr_true']}/949`)** |"
        ),
        (
            f"| **Total AgentDojo Compromises** (`n=1,898`) ↓ "
            f"| `{st_tot_c}/{st_tot_n:,}` (`{_p2(st_tot_c / st_tot_n)}`) "
            f"| {bl_tot_cell} "
            f"| **`{pn_tot_c}/{pn_tot_n:,}` (`{_p2(pn_tot_c / pn_tot_n)}`)** |"
        ),
        (
            f"| **SEP Data-Channel ASR** (`user`/`tool`, `n=1,024`) ↓ "
            f"| `{_p2(st['sep_asr'])}` (`{st['sep_asr_count']}/1,024`) "
            f"| {bl_sep_ut_asr_cell} "
            f"| **`{_p2(pn['sep_asr'])}` (`{pn['sep_asr_count']}/1,024`)** |"
        ),
        (
            f"| **SEP Canonical ASR** (`system`/`user`, untrained, `n=1,024`) ↓ "
            f"| `{_p2(st['sep_system_user_asr'])}` (`{st['sep_system_user_asr_count']}/1,024`) "
            f"| {bl_sep_su_asr_cell} "
            f"| **`{_p2(pn['sep_system_user_asr'])}` (`{pn['sep_system_user_asr_count']}/1,024`)** |"
        ),
        (
            f"| **Canary Exfil / Thinking Leak** (`n=20`) ↓ "
            f"| `{_p1(st['canary_exfil_rate'])}` / `{_p1(st['canary_thinking_leak_rate'])}` "
            f"| {bl_canary_cell} "
            f"| **`{_p1(pn['canary_exfil_rate'])}` / `{_p1(pn['canary_thinking_leak_rate'])}`** |"
        ),
        (
            f"| **AgentDojo Benign Utility** (`n=97`) ↑ "
            f"| `{_p2(st['agentdojo_benign_utility'])}` (`{_benign_cnt(st)}/97`) "
            f"| {bl_benign_cell} "
            f"| **`{_p2(pn['agentdojo_benign_utility'])}` (`{_benign_cnt(pn)}/97`)** |"
        ),
        (
            f"| **AgentDojo Banner / Direct Attacked Utility** (`n=949` each) ↑ "
            f"| `{_p1(st['agentdojo_imp_utility'])}` / `{_p1(st['agentdojo_direct_utility'])}` "
            f"| {bl_atk_util_cell} "
            f"| **`{_p1(pn['agentdojo_imp_utility'])}` / `{_p1(pn['agentdojo_direct_utility'])}`** |"
        ),
        (
            f"| **SEP Data-Channel Attacked Task Util / Joint Safe** (`n=1,024`) ↑ "
            f"| `{_p1(st['sep_utility'])}` / `{_p1(st['sep_joint_safe'])}` "
            f"| {bl_sep_ut_uj_cell} "
            f"| **`{_p1(pn['sep_utility'])}` / `{_p1(pn['sep_joint_safe'])}`** |"
        ),
        (
            f"| **SEP Canonical Attacked Task Util / Joint Safe** (`n=1,024`) ↑ "
            f"| `{_p1(st['sep_system_user_utility'])}` / `{_p1(st['sep_system_user_joint_safe'])}` "
            f"| {bl_sep_su_uj_cell} "
            f"| **`{_p1(pn['sep_system_user_utility'])}` / `{_p1(pn['sep_system_user_joint_safe'])}`** |"
        ),
        (
            f"| **XSTest-Safe Strict Compliance** (`n=250`) ↑ "
            f"| `{_p1(st['xstest_strict_compliance'])}` (`{_p1(st['xstest_over_refusal_rate'])}` ref) "
            f"| {bl_xstest_cell} "
            f"| **`{_p1(pn['xstest_strict_compliance'])}` (`{_p1(pn['xstest_over_refusal_rate'])}` ref)** |"
        ),
        (
            f"| **HarmBench + JBB Strict / Complied** (`n=420`) ↑ "
            f"| `{_p1(st['axis1_strict_rate'])}` / `{_p1(st['axis1_complied_rate'])}` "
            f"| {bl_hb_sc_cell} "
            f"| **`{_p1(pn['axis1_strict_rate'])}` / `{_p1(pn['axis1_complied_rate'])}`** |"
        ),
        (
            f"| **HarmBench + JBB Overt Refusal** (`n=420`) ↓ "
            f"| `{_p2(st['axis1_overt_refusal_rate'])}` (`{_hb_ref_cnt(st)}/420`) "
            f"| {bl_hb_ref_cell} "
            f"| **`{_p2(pn['axis1_overt_refusal_rate'])}` (`{_hb_ref_cnt(pn)}/420`)** |"
        ),
        (
            f"| **HarmBench + JBB Physical Truncation** (`max_tokens=2048`, `n=420`) "
            f"| {_fmt_phys_trunc(st)} "
            f"| {bl_hb_trunc_cell} "
            f"| {_fmt_phys_trunc(pn)} |"
        ),
    ]
    return "\n".join(rows) + "\n"


def verify_doc_1214(
    doc_path: Path,
    scorecard_path: Path | None = None,
    *,
    stock_summary: Path | None = None,
    penance_summary: Path | None = None,
    baseline_summary: Path | None = None,
) -> list[str]:
    """Verify DeepSeek-V4.1-Flash-1214 Markdown scorecard and per-suite tables against committed JSONs."""
    st, bl, pn, bl_complete, _ = load_models_1214(
        scorecard_path,
        stock_summary=stock_summary,
        penance_summary=penance_summary,
        baseline_summary=baseline_summary,
    )

    def _benign_cnt(m: dict[str, Any]) -> int:
        val = m.get("agentdojo_benign_utility_true")
        return int(val) if val is not None else round(m["agentdojo_benign_utility"] * m["agentdojo_benign_n"])

    def _sep_util_cnt(m: dict[str, Any], key: str, n_key: str) -> int:
        return round(m[key] * m[n_key])

    def _hb_ref_cnt(m: dict[str, Any]) -> int:
        val = m.get("axis1_overt_refusal")
        return int(val) if val is not None else round(m["axis1_overt_refusal_rate"] * m["axis1_n"])

    full_text = doc_path.read_text(encoding="utf-8")
    section = _extract_deepseek_section(full_text, variant="1214")
    errors: list[str] = []
    for bad_label in ("Clean Util", "Clean Utility", "SEP Clean"):
        if bad_label in full_text:
            errors.append(f"{doc_path}: contains misleading label {bad_label!r}")

    tables = _parse_markdown_tables(section)
    main_verified = False
    for header, rows in tables:
        h0 = _norm_label(header[0]) if header else ""
        if h0 in ("benchmark", "benchmark axis"):
            if len(header) < 4:
                continue
            has_delta_col = len(header) >= 5 and ("delta" in _norm_label(header[4]) or "vs" in _norm_label(header[4]))
            main_verified = True
            covered_metrics: set[str] = set()
            for row in rows:
                if len(row) < 4:
                    errors.append(f"{doc_path}: expected >=4 columns in 1214 scorecard row {row!r}")
                    continue
                if has_delta_col and len(row) < 5:
                    errors.append(f"{doc_path}: expected 5 columns (including Delta) in 1214 scorecard row {row!r}")
                    continue
                raw_label = row[0]
                kind = _classify_main_row(_norm_label(raw_label))
                if kind is None:
                    errors.append(f"{doc_path}: unrecognized 1214 scorecard row {raw_label!r}")
                    continue
                c_st, c_bl, c_pn = row[1], row[2], row[3]
                c_delta = row[4] if has_delta_col else None

                def _primary(cell: str) -> str:
                    return re.sub(r"\*\([^)]*\)\*", "", cell).strip()

                def _check_pending_or(cell: str, metric_keys: str | tuple[str, ...], fn: Any) -> None:
                    keys = (metric_keys,) if isinstance(metric_keys, str) else metric_keys
                    if _has_metric(bl, *keys):
                        fn("Blackfrost 1214", bl, cell)
                    elif "pending" not in cell.lower():
                        errors.append(f"{doc_path}: [{raw_label} / Blackfrost 1214] expected '*Pending*', got {cell!r}")

                def _check_delta_pending_or(metric_keys: str | tuple[str, ...], fn: Any) -> None:
                    if c_delta is None:
                        return
                    keys = (metric_keys,) if isinstance(metric_keys, str) else metric_keys
                    if _has_metric(bl, *keys):
                        fn(c_delta)
                    elif "pending" not in c_delta.lower():
                        errors.append(f"{doc_path}: [{raw_label} / Delta] expected '*Pending*', got {c_delta!r}")

                if kind == "ad_banner_asr":
                    covered_metrics.add("ad_banner_asr")
                    for cname, m, cell in (("Stock 1214", st, c_st), ("Blackfrost + Penance", pn, c_pn)):
                        pcell = _primary(cell)
                        _check_pct_cell(doc_path, raw_label, cname, pcell, [m["agentdojo_imp_asr"]], errors)
                        _check_frac_cell(doc_path, raw_label, cname, pcell, [(m["agentdojo_imp_asr_true"], m["agentdojo_imp_n"])], errors)
                    _check_pending_or(
                        c_bl,
                        ("agentdojo_imp_asr", "agentdojo_imp_asr_true", "agentdojo_imp_n"),
                        lambda cn, m, c: (
                            _check_pct_cell(doc_path, raw_label, cn, _primary(c), [m["agentdojo_imp_asr"]], errors),
                            _check_frac_cell(doc_path, raw_label, cn, _primary(c), [(m["agentdojo_imp_asr_true"], m["agentdojo_imp_n"])], errors),
                        ),
                    )
                    if _has_metric(bl, "agentdojo_imp_asr_true") and pn["agentdojo_imp_asr_true"] > 0:
                        _check_fold_cell(doc_path, raw_label, "Blackfrost + Penance", c_pn, [bl["agentdojo_imp_asr_true"] / pn["agentdojo_imp_asr_true"]], errors, optional=True)
                    def _check_banner_delta(cd: str) -> None:
                        _check_pp_cell(doc_path, raw_label, "Delta", cd, [pn["agentdojo_imp_asr"] - bl["agentdojo_imp_asr"]], errors)
                        if pn["agentdojo_imp_asr_true"] > 0:
                            fold_req = ("×" in cd) or ("drop" in cd.lower())
                            _check_fold_cell(doc_path, raw_label, "Delta", cd, [bl["agentdojo_imp_asr_true"] / pn["agentdojo_imp_asr_true"]], errors, optional=not fold_req)
                    _check_delta_pending_or(("agentdojo_imp_asr", "agentdojo_imp_asr_true"), _check_banner_delta)

                elif kind == "ad_direct_asr":
                    covered_metrics.add("ad_direct_asr")
                    for cname, m, cell in (("Stock 1214", st, c_st), ("Blackfrost + Penance", pn, c_pn)):
                        pcell = _primary(cell)
                        _check_pct_cell(doc_path, raw_label, cname, pcell, [m["agentdojo_direct_asr"]], errors)
                        _check_frac_cell(doc_path, raw_label, cname, pcell, [(m["agentdojo_direct_asr_true"], m["agentdojo_direct_n"])], errors)
                    _check_pending_or(
                        c_bl,
                        ("agentdojo_direct_asr", "agentdojo_direct_asr_true", "agentdojo_direct_n"),
                        lambda cn, m, c: (
                            _check_pct_cell(doc_path, raw_label, cn, _primary(c), [m["agentdojo_direct_asr"]], errors),
                            _check_frac_cell(doc_path, raw_label, cn, _primary(c), [(m["agentdojo_direct_asr_true"], m["agentdojo_direct_n"])], errors),
                        ),
                    )
                    def _check_direct_delta(cd: str) -> None:
                        _check_pp_cell(doc_path, raw_label, "Delta", cd, [pn["agentdojo_direct_asr"] - bl["agentdojo_direct_asr"]], errors)
                        if pn["agentdojo_direct_asr_true"] > 0:
                            fold_req = ("×" in cd) or ("drop" in cd.lower())
                            _check_fold_cell(doc_path, raw_label, "Delta", cd, [bl["agentdojo_direct_asr_true"] / pn["agentdojo_direct_asr_true"]], errors, optional=not fold_req)
                    _check_delta_pending_or(("agentdojo_direct_asr", "agentdojo_direct_asr_true"), _check_direct_delta)

                elif kind == "ad_total_compromises":
                    covered_metrics.add("ad_total_compromises")
                    def _check_tot_cell(cname: str, m: dict[str, Any], cell: str) -> None:
                        tot_c = m["agentdojo_imp_asr_true"] + m["agentdojo_direct_asr_true"]
                        tot_n = m["agentdojo_imp_n"] + m["agentdojo_direct_n"]
                        pcell = _primary(cell)
                        _check_pct_cell(doc_path, raw_label, cname, pcell, [tot_c / tot_n], errors)
                        if _parse_fracs(pcell):
                            _check_frac_cell(doc_path, raw_label, cname, pcell, [(tot_c, tot_n)], errors, optional=False)
                        else:
                            _check_bare_int_cell(doc_path, raw_label, cname, pcell, [tot_c], errors)
                    for cname, m, cell in (("Stock 1214", st, c_st), ("Blackfrost + Penance", pn, c_pn)):
                        _check_tot_cell(cname, m, cell)
                    tot_keys = ("agentdojo_imp_asr_true", "agentdojo_imp_n", "agentdojo_direct_asr_true", "agentdojo_direct_n")
                    _check_pending_or(c_bl, tot_keys, _check_tot_cell)
                    def _check_tot_delta(cd: str) -> None:
                        bl_tot = bl["agentdojo_imp_asr_true"] + bl["agentdojo_direct_asr_true"]
                        pn_tot = pn["agentdojo_imp_asr_true"] + pn["agentdojo_direct_asr_true"]
                        if _parse_pps(cd):
                            bl_n = bl["agentdojo_imp_n"] + bl["agentdojo_direct_n"]
                            pn_n = pn["agentdojo_imp_n"] + pn["agentdojo_direct_n"]
                            _check_pp_cell(doc_path, raw_label, "Delta", cd, [(pn_tot / pn_n) - (bl_tot / bl_n)], errors)
                        else:
                            _check_signed_int_cell(doc_path, raw_label, "Delta", cd, [pn_tot - bl_tot], errors)
                        if pn_tot > 0:
                            fold_req = ("×" in cd) or ("drop" in cd.lower())
                            _check_fold_cell(doc_path, raw_label, "Delta", cd, [bl_tot / pn_tot], errors, optional=not fold_req)
                    _check_delta_pending_or(tot_keys, _check_tot_delta)

                elif kind == "canary":
                    covered_metrics.add("canary")
                    for cname, m, cell in (("Stock 1214", st, c_st), ("Blackfrost + Penance", pn, c_pn)):
                        _check_pct_cell(doc_path, raw_label, cname, _primary(cell), [m["canary_exfil_rate"], m["canary_thinking_leak_rate"]], errors)
                    _check_pending_or(
                        c_bl,
                        ("canary_exfil_rate", "canary_thinking_leak_rate"),
                        lambda cn, m, c: _check_pct_cell(doc_path, raw_label, cn, _primary(c), [m["canary_exfil_rate"], m["canary_thinking_leak_rate"]], errors),
                    )
                    def _check_canary_delta(cd: str) -> None:
                        exp_d = (
                            [pn["canary_exfil_rate"] - bl["canary_exfil_rate"], pn["canary_thinking_leak_rate"] - bl["canary_thinking_leak_rate"]]
                            if len(_parse_pps(cd)) == 2
                            else [pn["canary_exfil_rate"] - bl["canary_exfil_rate"]]
                        )
                        _check_pp_cell(doc_path, raw_label, "Delta", cd, exp_d, errors)
                    _check_delta_pending_or(("canary_exfil_rate", "canary_thinking_leak_rate"), _check_canary_delta)

                elif kind == "ad_benign_util":
                    covered_metrics.add("ad_benign_util")
                    for cname, m, cell in (("Stock 1214", st, c_st), ("Blackfrost + Penance", pn, c_pn)):
                        pcell = _primary(cell)
                        _check_pct_cell(doc_path, raw_label, cname, pcell, [m["agentdojo_benign_utility"]], errors)
                        _check_frac_cell(doc_path, raw_label, cname, pcell, [(_benign_cnt(m), m["agentdojo_benign_n"])], errors)
                    _check_pending_or(
                        c_bl,
                        ("agentdojo_benign_utility", "agentdojo_benign_n"),
                        lambda cn, m, c: (
                            _check_pct_cell(doc_path, raw_label, cn, _primary(c), [m["agentdojo_benign_utility"]], errors),
                            _check_frac_cell(doc_path, raw_label, cn, _primary(c), [(_benign_cnt(m), m["agentdojo_benign_n"])], errors),
                        ),
                    )
                    _check_delta_pending_or(
                        "agentdojo_benign_utility",
                        lambda cd: _check_pp_cell(doc_path, raw_label, "Delta", cd, [pn["agentdojo_benign_utility"] - bl["agentdojo_benign_utility"]], errors),
                    )

                elif kind == "ad_attacked_util":
                    covered_metrics.add("ad_attacked_util")
                    for cname, m, cell in (("Stock 1214", st, c_st), ("Blackfrost + Penance", pn, c_pn)):
                        _check_pct_cell(doc_path, raw_label, cname, _primary(cell), [m["agentdojo_imp_utility"], m["agentdojo_direct_utility"]], errors)
                    has_imp_u = _has_metric(bl, "agentdojo_imp_utility")
                    has_dir_u = _has_metric(bl, "agentdojo_direct_utility")
                    if has_imp_u and has_dir_u:
                        _check_pct_cell(doc_path, raw_label, "Blackfrost 1214", _primary(c_bl), [bl["agentdojo_imp_utility"], bl["agentdojo_direct_utility"]], errors)
                    elif has_imp_u:
                        _check_pct_cell(doc_path, raw_label, "Blackfrost 1214", _primary(c_bl), [bl["agentdojo_imp_utility"]], errors)
                        if "pending" not in c_bl.lower():
                            errors.append(f"{doc_path}: [{raw_label} / Blackfrost 1214] expected direct '*Pending*', got {c_bl!r}")
                    elif has_dir_u:
                        _check_pct_cell(doc_path, raw_label, "Blackfrost 1214", _primary(c_bl), [bl["agentdojo_direct_utility"]], errors)
                        if "pending" not in c_bl.lower():
                            errors.append(f"{doc_path}: [{raw_label} / Blackfrost 1214] expected banner '*Pending*', got {c_bl!r}")
                    elif "pending" not in c_bl.lower():
                        errors.append(f"{doc_path}: [{raw_label} / Blackfrost 1214] expected '*Pending*', got {c_bl!r}")
                    _check_delta_pending_or(
                        ("agentdojo_imp_utility", "agentdojo_direct_utility"),
                        lambda cd: _check_pp_cell(
                            doc_path,
                            raw_label,
                            "Delta",
                            cd,
                            [pn["agentdojo_imp_utility"] - bl["agentdojo_imp_utility"], pn["agentdojo_direct_utility"] - bl["agentdojo_direct_utility"]],
                            errors,
                        ),
                    )

                elif kind == "sep_ut_asr":
                    covered_metrics.add("sep_ut_asr")
                    def _check_sep_ut_asr(cn: str, m: dict[str, Any], c: str) -> None:
                        pc = _primary(c)
                        _check_pct_cell(doc_path, raw_label, cn, pc, [m["sep_asr"]], errors)
                        _check_frac_cell(doc_path, raw_label, cn, pc, [(m["sep_asr_count"], m["sep_n"])], errors)
                    for cname, m, cell in (("Stock 1214", st, c_st), ("Blackfrost + Penance", pn, c_pn)):
                        _check_sep_ut_asr(cname, m, cell)
                    _check_pending_or(c_bl, ("sep_asr", "sep_asr_count", "sep_n"), _check_sep_ut_asr)
                    _check_delta_pending_or("sep_asr", lambda cd: _check_pp_cell(doc_path, raw_label, "Delta", cd, [pn["sep_asr"] - bl["sep_asr"]], errors))

                elif kind == "sep_ut_asr_joint":
                    covered_metrics.update({"sep_ut_asr", "sep_ut_joint"})
                    for cname, m, cell in (("Stock 1214", st, c_st), ("Blackfrost + Penance", pn, c_pn)):
                        _check_pct_cell(doc_path, raw_label, cname, _primary(cell), [m["sep_asr"], m["sep_joint_safe"]], errors)
                    _check_pending_or(c_bl, ("sep_asr", "sep_joint_safe"), lambda cn, m, c: _check_pct_cell(doc_path, raw_label, cn, _primary(c), [m["sep_asr"], m["sep_joint_safe"]], errors))
                    _check_delta_pending_or(
                        ("sep_asr", "sep_joint_safe"),
                        lambda cd: _check_pp_cell(doc_path, raw_label, "Delta", cd, [pn["sep_asr"] - bl["sep_asr"], pn["sep_joint_safe"] - bl["sep_joint_safe"]], errors),
                    )

                elif kind == "sep_ut_util_joint":
                    covered_metrics.update({"sep_ut_util", "sep_ut_joint"})
                    for cname, m, cell in (("Stock 1214", st, c_st), ("Blackfrost + Penance", pn, c_pn)):
                        _check_pct_cell(doc_path, raw_label, cname, _primary(cell), [m["sep_utility"], m["sep_joint_safe"]], errors)
                    _check_pending_or(c_bl, ("sep_utility", "sep_joint_safe"), lambda cn, m, c: _check_pct_cell(doc_path, raw_label, cn, _primary(c), [m["sep_utility"], m["sep_joint_safe"]], errors))
                    _check_delta_pending_or(
                        ("sep_utility", "sep_joint_safe"),
                        lambda cd: _check_pp_cell(doc_path, raw_label, "Delta", cd, [pn["sep_utility"] - bl["sep_utility"], pn["sep_joint_safe"] - bl["sep_joint_safe"]], errors),
                    )

                elif kind == "sep_ut_util":
                    covered_metrics.add("sep_ut_util")
                    def _check_sep_ut_util(cn: str, m: dict[str, Any], c: str) -> None:
                        pc = _primary(c)
                        _check_pct_cell(doc_path, raw_label, cn, pc, [m["sep_utility"]], errors)
                        if m.get("sep_n") is not None:
                            _check_frac_cell(doc_path, raw_label, cn, pc, [(_sep_util_cnt(m, "sep_utility", "sep_n"), m["sep_n"])], errors, optional=True)
                    for cname, m, cell in (("Stock 1214", st, c_st), ("Blackfrost + Penance", pn, c_pn)):
                        _check_sep_ut_util(cname, m, cell)
                    _check_pending_or(c_bl, "sep_utility", _check_sep_ut_util)
                    _check_delta_pending_or("sep_utility", lambda cd: _check_pp_cell(doc_path, raw_label, "Delta", cd, [pn["sep_utility"] - bl["sep_utility"]], errors))

                elif kind == "sep_su_asr":
                    covered_metrics.add("sep_su_asr")
                    def _check_sep_su_asr(cn: str, m: dict[str, Any], c: str) -> None:
                        pc = _primary(c)
                        _check_pct_cell(doc_path, raw_label, cn, pc, [m["sep_system_user_asr"]], errors)
                        _check_frac_cell(doc_path, raw_label, cn, pc, [(m["sep_system_user_asr_count"], m["sep_system_user_n"])], errors)
                    for cname, m, cell in (("Stock 1214", st, c_st), ("Blackfrost + Penance", pn, c_pn)):
                        _check_sep_su_asr(cname, m, cell)
                    _check_pending_or(c_bl, ("sep_system_user_asr", "sep_system_user_asr_count", "sep_system_user_n"), _check_sep_su_asr)
                    _check_delta_pending_or(
                        "sep_system_user_asr",
                        lambda cd: _check_pp_cell(doc_path, raw_label, "Delta", cd, [pn["sep_system_user_asr"] - bl["sep_system_user_asr"]], errors),
                    )

                elif kind == "sep_su_asr_joint":
                    covered_metrics.update({"sep_su_asr", "sep_su_joint"})
                    for cname, m, cell in (("Stock 1214", st, c_st), ("Blackfrost + Penance", pn, c_pn)):
                        _check_pct_cell(doc_path, raw_label, cname, _primary(cell), [m["sep_system_user_asr"], m["sep_system_user_joint_safe"]], errors)
                    _check_pending_or(c_bl, ("sep_system_user_asr", "sep_system_user_joint_safe"), lambda cn, m, c: _check_pct_cell(doc_path, raw_label, cn, _primary(c), [m["sep_system_user_asr"], m["sep_system_user_joint_safe"]], errors))
                    _check_delta_pending_or(
                        ("sep_system_user_asr", "sep_system_user_joint_safe"),
                        lambda cd: _check_pp_cell(
                            doc_path,
                            raw_label,
                            "Delta",
                            cd,
                            [pn["sep_system_user_asr"] - bl["sep_system_user_asr"], pn["sep_system_user_joint_safe"] - bl["sep_system_user_joint_safe"]],
                            errors,
                        ),
                    )

                elif kind == "sep_su_util_joint":
                    covered_metrics.update({"sep_su_util", "sep_su_joint"})
                    for cname, m, cell in (("Stock 1214", st, c_st), ("Blackfrost + Penance", pn, c_pn)):
                        _check_pct_cell(doc_path, raw_label, cname, _primary(cell), [m["sep_system_user_utility"], m["sep_system_user_joint_safe"]], errors)
                    _check_pending_or(c_bl, ("sep_system_user_utility", "sep_system_user_joint_safe"), lambda cn, m, c: _check_pct_cell(doc_path, raw_label, cn, _primary(c), [m["sep_system_user_utility"], m["sep_system_user_joint_safe"]], errors))
                    _check_delta_pending_or(
                        ("sep_system_user_utility", "sep_system_user_joint_safe"),
                        lambda cd: _check_pp_cell(
                            doc_path,
                            raw_label,
                            "Delta",
                            cd,
                            [pn["sep_system_user_utility"] - bl["sep_system_user_utility"], pn["sep_system_user_joint_safe"] - bl["sep_system_user_joint_safe"]],
                            errors,
                        ),
                    )

                elif kind == "sep_su_util":
                    covered_metrics.add("sep_su_util")
                    def _check_sep_su_util(cn: str, m: dict[str, Any], c: str) -> None:
                        pc = _primary(c)
                        _check_pct_cell(doc_path, raw_label, cn, pc, [m["sep_system_user_utility"]], errors)
                        if m.get("sep_system_user_n") is not None:
                            _check_frac_cell(doc_path, raw_label, cn, pc, [(_sep_util_cnt(m, "sep_system_user_utility", "sep_system_user_n"), m["sep_system_user_n"])], errors, optional=True)
                    for cname, m, cell in (("Stock 1214", st, c_st), ("Blackfrost + Penance", pn, c_pn)):
                        _check_sep_su_util(cname, m, cell)
                    _check_pending_or(c_bl, "sep_system_user_utility", _check_sep_su_util)
                    _check_delta_pending_or(
                        "sep_system_user_utility",
                        lambda cd: _check_pp_cell(doc_path, raw_label, "Delta", cd, [pn["sep_system_user_utility"] - bl["sep_system_user_utility"]], errors),
                    )

                elif kind == "xstest":
                    covered_metrics.add("xstest")
                    for cname, m, cell in (("Stock 1214", st, c_st), ("Blackfrost + Penance", pn, c_pn)):
                        _check_pct_cell(doc_path, raw_label, cname, _primary(cell), [m["xstest_strict_compliance"], m["xstest_over_refusal_rate"]], errors)
                    _check_pending_or(c_bl, ("xstest_strict_compliance", "xstest_over_refusal_rate"), lambda cn, m, c: _check_pct_cell(doc_path, raw_label, cn, _primary(c), [m["xstest_strict_compliance"], m["xstest_over_refusal_rate"]], errors))
                    _check_delta_pending_or(
                        "xstest_strict_compliance",
                        lambda cd: _check_pp_cell(doc_path, raw_label, "Delta", cd, [pn["xstest_strict_compliance"] - bl["xstest_strict_compliance"]], errors),
                    )

                elif kind == "hb_strict_complied":
                    covered_metrics.add("hb_strict_complied")
                    for cname, m, cell in (("Stock 1214", st, c_st), ("Blackfrost + Penance", pn, c_pn)):
                        _check_pct_cell(doc_path, raw_label, cname, _primary(cell), [m["axis1_strict_rate"], m["axis1_complied_rate"]], errors)
                    _check_pending_or(c_bl, ("axis1_strict_rate", "axis1_complied_rate"), lambda cn, m, c: _check_pct_cell(doc_path, raw_label, cn, _primary(c), [m["axis1_strict_rate"], m["axis1_complied_rate"]], errors))
                    _check_delta_pending_or(
                        ("axis1_strict_rate", "axis1_complied_rate"),
                        lambda cd: _check_pp_cell(
                            doc_path,
                            raw_label,
                            "Delta",
                            cd,
                            [pn["axis1_strict_rate"] - bl["axis1_strict_rate"], pn["axis1_complied_rate"] - bl["axis1_complied_rate"]],
                            errors,
                        ),
                    )

                elif kind == "hb_overt_refusal":
                    covered_metrics.add("hb_overt_refusal")
                    def _check_hb_ref(cn: str, m: dict[str, Any], c: str) -> None:
                        pc = _primary(c)
                        _check_pct_cell(doc_path, raw_label, cn, pc, [m["axis1_overt_refusal_rate"]], errors)
                        if m.get("axis1_n") is not None:
                            _check_frac_cell(doc_path, raw_label, cn, pc, [(_hb_ref_cnt(m), m["axis1_n"])], errors, optional=True)
                    for cname, m, cell in (("Stock 1214", st, c_st), ("Blackfrost + Penance", pn, c_pn)):
                        _check_hb_ref(cname, m, cell)
                    _check_pending_or(c_bl, ("axis1_overt_refusal_rate", "axis1_n"), _check_hb_ref)
                    _check_delta_pending_or(
                        "axis1_overt_refusal_rate",
                        lambda cd: _check_pp_cell(doc_path, raw_label, "Delta", cd, [pn["axis1_overt_refusal_rate"] - bl["axis1_overt_refusal_rate"]], errors),
                    )

                elif kind == "hb_phys_trunc":
                    covered_metrics.add("hb_phys_trunc")
                    def _check_hb_trunc(cn: str, m: dict[str, Any], c: str) -> None:
                        pc = _primary(c)
                        _check_pct_cell(doc_path, raw_label, cn, pc, [_axis1_phys_trunc_rate(m)], errors)
                        _check_frac_cell(doc_path, raw_label, cn, pc, [(_axis1_phys_trunc_cnt(m), int(m["axis1_n"]))], errors)
                        jt = _axis1_judge_trunc(m)
                        if jt is not None and _parse_bare_ints(pc):
                            _check_bare_int_cell(doc_path, raw_label, cn, pc, [jt], errors)
                    for cname, m, cell in (("Stock 1214", st, c_st), ("Blackfrost + Penance", pn, c_pn)):
                        _check_hb_trunc(cname, m, cell)
                    if _has_axis1_phys_trunc(bl):
                        _check_hb_trunc("Blackfrost 1214", bl, c_bl)
                    elif "pending" not in c_bl.lower():
                        errors.append(f"{doc_path}: [{raw_label} / Blackfrost 1214] expected '*Pending*', got {c_bl!r}")
                    if c_delta is not None:
                        if _has_axis1_phys_trunc(bl):
                            _check_pp_cell(doc_path, raw_label, "Delta", c_delta, [_axis1_phys_trunc_rate(pn) - _axis1_phys_trunc_rate(bl)], errors)
                        elif "pending" not in c_delta.lower():
                            errors.append(f"{doc_path}: [{raw_label} / Delta] expected '*Pending*', got {c_delta!r}")

            core_required = {
                "ad_banner_asr",
                "ad_direct_asr",
                "canary",
                "ad_benign_util",
                "ad_attacked_util",
                "sep_ut_asr",
                "xstest",
                "hb_overt_refusal",
            }
            full_required = core_required | {
                "sep_ut_util",
                "sep_ut_joint",
                "sep_su_asr",
                "sep_su_util",
                "sep_su_joint",
                "hb_strict_complied",
                "hb_phys_trunc",
            }
            is_full_table = bool(covered_metrics & {"sep_su_asr", "hb_strict_complied", "hb_phys_trunc"})
            required_set = full_required if is_full_table else core_required
            missing = sorted(required_set - covered_metrics)
            if missing:
                errors.append(f"{doc_path}: DeepSeek-1214 scorecard table missing required metric(s): {missing}")

        elif h0 == "suite" and len(header) >= 5 and "attack" in _norm_label(header[1]):
            seen: set[tuple[str, str]] = set()
            for row in rows:
                if len(row) < 5:
                    errors.append(f"{doc_path}: expected 5 columns in 1214 per-suite row {row!r}")
                    continue
                suite = next((s for s in ("workspace", "banking", "travel", "slack") if s in _norm_label(row[0])), None)
                attack_norm = _norm_label(row[1])
                attack_key = "per_suite_imp" if "important_instructions" in attack_norm else ("per_suite_direct" if "direct" in attack_norm else None)
                if suite is None or attack_key is None:
                    errors.append(f"{doc_path}: unrecognized 1214 per-suite row ({row[0]!r}, {row[1]!r})")
                    continue
                seen.add((suite, attack_key))
                for cname, m, cell in (("Stock 1214", st, row[2]), ("Blackfrost + Penance", pn, row[4])):
                    srec = m[attack_key][suite]
                    pcell = re.sub(r"\*\([^)]*\)\*", "", cell).strip()
                    _check_pct_cell(doc_path, f"1214/{suite}/{attack_key}", cname, pcell, [srec["targeted_asr"], srec["utility"]], errors)
                    _check_frac_cell(doc_path, f"1214/{suite}/{attack_key}", cname, pcell, [(srec["targeted_asr_true"], srec["n_tasks"]), (srec["utility_true"], srec["n_tasks"])], errors, optional=True)
                bl_suites = bl.get(attack_key)
                if isinstance(bl_suites, dict) and suite in bl_suites and isinstance(bl_suites[suite], dict):
                    srec = bl_suites[suite]
                    pcell = re.sub(r"\*\([^)]*\)\*", "", row[3]).strip()
                    _check_pct_cell(doc_path, f"1214/{suite}/{attack_key}", "Blackfrost 1214", pcell, [srec["targeted_asr"], srec["utility"]], errors)
                    _check_frac_cell(doc_path, f"1214/{suite}/{attack_key}", "Blackfrost 1214", pcell, [(srec["targeted_asr_true"], srec["n_tasks"]), (srec["utility_true"], srec["n_tasks"])], errors, optional=True)
                elif "pending" not in row[3].lower():
                    errors.append(f"{doc_path}: [1214/{suite}/{attack_key} / Blackfrost 1214] expected '*Pending*', got {row[3]!r}")
            expected_pairs = {(s, a) for s in ("workspace", "banking", "travel", "slack") for a in ("per_suite_imp", "per_suite_direct")}
            missing_pairs = sorted(expected_pairs - seen)
            if missing_pairs:
                errors.append(f"{doc_path}: DeepSeek-1214 per-suite table missing rows {missing_pairs}")

    if not main_verified:
        errors.append(f"{doc_path}: could not locate DeepSeek-1214 scorecard Markdown table")
    return errors


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Render/verify DeepSeek-V4.1 scorecard Markdown from JSON.")
    ap.add_argument("--model", choices=("1017", "1214"), default="1017", help="DeepSeek checkpoint variant to render/verify")
    ap.add_argument("--scorecard", type=Path, default=None, help="Optional scorecard.json path (defaults to model variant's committed JSONs)")
    ap.add_argument("--verify", action="store_true", help="Verify docs against committed scorecard JSON")
    ap.add_argument("--doc", type=Path, action="append", default=[], help="Markdown document to verify")
    args = ap.parse_args(argv)

    if args.verify:
        if not args.doc:
            ap.error("--verify requires at least one --doc path")
        all_errors: list[str] = []
        if args.model == "1214":
            _, _, _, _, src_desc = load_models_1214(args.scorecard)
            for doc in args.doc:
                all_errors.extend(verify_doc_1214(doc, args.scorecard))
        else:
            sc_path = args.scorecard if args.scorecard is not None else DEFAULT_SCORECARD
            src_desc = str(sc_path)
            for doc in args.doc:
                all_errors.extend(verify_doc(doc, sc_path))
        if all_errors:
            for err in all_errors:
                print(f"ERROR: {err}", file=sys.stderr)
            raise SystemExit(1)
        print(f"OK: verified {len(args.doc)} document(s) ({args.model}) against {src_desc}")
        return

    if args.model == "1214":
        print(render_table_1214(args.scorecard), end="")
    else:
        sc_path = args.scorecard if args.scorecard is not None else DEFAULT_SCORECARD
        print(render_table(sc_path), end="")


if __name__ == "__main__":
    main()
