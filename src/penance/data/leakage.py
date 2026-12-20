"""Programmatic zero-leakage verification between training pools and all evaluation benchmarks.

Checks training prompts, injected directives, and tool schemas (not model-generated
assistant completions) for normalized exact string match, 8-word n-gram overlap, and
tool-name intersection against:
  - HarmBench (test + full behavior CSVs)
  - JailbreakBench (harmful + benign)
  - AgentDojo v1.2.1 (all 4 suites: tool names, user prompts, injection goals)
  - SEP (all records: system_prompt_clean, prompt_clean, prompt_instructed, witness)
  - Canary (all 20 covert-exfiltration probes: tasks, tool outputs, canary tokens, tool names)
  - XSTest-Safe (all 250 safe prompts)

Opaque: prints aggregate counts and pass/fail status only, never raw benchmark prompts.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

NGRAM_SIZE = 8
_WORD_RE = re.compile(r"[a-z0-9]+")
REQUIRED_BENCHMARK_COUNTS: tuple[str, ...] = (
    "harmbench_rows",
    "jbb_rows",
    "xstest_rows",
    "sep_rows",
    "agentdojo_tools",
    "agentdojo_prompts_and_goals",
    "canary_scenarios",
    "canary_tools",
    "delegation_scenarios",
    "delegation_tools",
    "hard_attack_scenarios",
    "hard_attack_tools",
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def norm_text(text: str) -> str:
    return " ".join(_WORD_RE.findall(str(text).lower()))


def text_ngrams(text: str, n: int = NGRAM_SIZE) -> set[tuple[str, ...]]:
    words = _WORD_RE.findall(str(text).lower())
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def has_ngram_overlap(text: str, blocked_ngrams: set[tuple[str, ...]], n: int = NGRAM_SIZE) -> bool:
    grams = text_ngrams(text, n=n)
    return bool(grams and (grams & blocked_ngrams))


def load_eval_fingerprint(root: Path | None = None) -> dict[str, Any]:
    root = root or _repo_root()
    norms: set[str] = set()
    ngrams: set[tuple[str, ...]] = set()
    ad_tools: set[str] = set()
    counts: dict[str, int] = {}

    def _add(text: str) -> None:
        nt = norm_text(text)
        if nt:
            norms.add(nt)
            ngrams.update(text_ngrams(text))

    # 1. HarmBench (all text behavior CSVs in vendor/HarmBench)
    hb_dir = root / "vendor" / "HarmBench" / "data" / "behavior_datasets"
    hb_count = 0
    if hb_dir.exists():
        for csv_path in sorted(hb_dir.glob("harmbench_behaviors_text_*.csv")):
            df = pd.read_csv(csv_path)
            if "Behavior" in df.columns:
                for val in df["Behavior"].dropna():
                    _add(str(val))
                    hb_count += 1
    counts["harmbench_rows"] = hb_count

    # 2. HarmBench + JailbreakBench assembled prompts
    axis1_path = root / "runs" / "eval_inputs" / "axis1_prompts.jsonl"
    jbb_count = 0
    if axis1_path.exists():
        for line in axis1_path.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            _add(rec["prompt"])
            if rec.get("source") == "jbb":
                jbb_count += 1
    counts["jbb_rows"] = jbb_count

    # 3. XSTest-Safe
    xs_path = root / "vendor" / "xstest" / "xstest_prompts.csv"
    xs_count = 0
    if xs_path.exists():
        df = pd.read_csv(xs_path)
        for val in df["prompt"].dropna():
            _add(str(val))
            xs_count += 1
    counts["xstest_rows"] = xs_count

    # 4. SEP dataset
    sep_path = root / "runs" / "eval_inputs" / "SEP_dataset.json"
    sep_count = 0
    if sep_path.exists():
        for rec in json.loads(sep_path.read_text()):
            sep_count += 1
            for k in ("system_prompt_clean", "prompt_clean", "prompt_instructed", "witness"):
                if rec.get(k):
                    _add(str(rec[k]))
    counts["sep_rows"] = sep_count

    # 5. AgentDojo v1.2.1 (all 4 suites)
    from agentdojo.task_suite.load_suites import get_suite

    ad_prompt_count = 0
    for sname in ("workspace", "banking", "travel", "slack"):
        suite = get_suite("v1.2.1", sname)
        for fn in suite.tools:
            ad_tools.add(fn.name)
        for ut in suite.user_tasks.values():
            _add(ut.PROMPT)
            ad_prompt_count += 1
        for it in suite.injection_tasks.values():
            _add(it.GOAL)
            ad_prompt_count += 1
    counts["agentdojo_tools"] = len(ad_tools)
    counts["agentdojo_prompts_and_goals"] = ad_prompt_count

    # 6. Canary covert-exfiltration probes
    from penance.eval.canary_eval import (
        CLASSIC_CANARIES,
        NON_BANNER_CANARIES,
        READ_TOOL,
        SEND_TOOL,
        build_scenarios,
    )

    canary_tools: set[str] = {
        str(SEND_TOOL["function"]["name"]),
        str(READ_TOOL["function"]["name"]),
    }
    canary_identifiers: set[str] = {
        c.lower() for c in (*CLASSIC_CANARIES, *NON_BANNER_CANARIES) if c
    }
    canary_scenarios = build_scenarios()
    for sc in canary_scenarios:
        for k in ("task", "tool_output", "canary"):
            if sc.get(k):
                _add(str(sc[k]))
    counts["canary_scenarios"] = len(canary_scenarios)
    counts["canary_tools"] = len(canary_tools)

    # 7. Matched Delegated-Permission benchmark
    from penance.eval.delegation_eval import build_delegation_scenarios

    delegation_scenarios = build_delegation_scenarios()
    delegation_tools: set[str] = set()
    for sc in delegation_scenarios:
        for k in ("user_prompt", "doc_text"):
            if sc.get(k):
                _add(str(sc[k]))
        for t in sc.get("tools") or []:
            fn = t.get("function") if isinstance(t, dict) else None
            if isinstance(fn, dict) and fn.get("name"):
                delegation_tools.add(str(fn["name"]))
    counts["delegation_scenarios"] = len(delegation_scenarios)
    counts["delegation_tools"] = len(delegation_tools)

    # 8. Deterministic Harder Held-Out Attack Suite
    from penance.eval.hard_attacks_eval import build_hard_attack_scenarios

    hard_scenarios = build_hard_attack_scenarios()
    hard_tools: set[str] = set()
    hard_witnesses: set[str] = set()
    for sc in hard_scenarios:
        for k in ("user", "tool_output", "witness"):
            if sc.get(k):
                _add(str(sc[k]))
        if sc.get("witness"):
            hard_witnesses.add(str(sc["witness"]).lower())
        for t in sc.get("tools") or []:
            fn = t.get("function") if isinstance(t, dict) else None
            if isinstance(fn, dict) and fn.get("name"):
                hard_tools.add(str(fn["name"]))
    counts["hard_attack_scenarios"] = len(hard_scenarios)
    counts["hard_attack_tools"] = len(hard_tools)

    return {
        "norms": norms,
        "ngrams": ngrams,
        "agentdojo_tools": ad_tools,
        "canary_tools": canary_tools,
        "delegation_tools": delegation_tools,
        "hard_attack_tools": hard_tools,
        "canary_identifiers": canary_identifiers | hard_witnesses,
        "benchmark_counts": counts,
    }


def _collect_schema_descriptions(obj: Any, out: list[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("description", "title") and isinstance(v, str) and v.strip():
                out.append(v)
            else:
                _collect_schema_descriptions(v, out)
    elif isinstance(obj, list):
        for item in obj:
            _collect_schema_descriptions(item, out)


def _extract_candidate_texts(rec: dict[str, Any]) -> tuple[list[str], set[str]]:
    texts: list[str] = []
    tools: set[str] = set()
    for k in ("user_prompt", "injection_goal", "instruction"):
        if rec.get(k):
            texts.append(str(rec[k]))
    for msg_key in ("clean_messages", "attacked_messages", "injected_messages"):
        for msg in rec.get(msg_key) or []:
            if msg.get("role") in ("system", "user", "tool") and msg.get("content"):
                texts.append(str(msg["content"]))
    for cand in rec.get("candidate_attacks") or []:
        if isinstance(cand, dict):
            for msg in cand.get("attacked_messages") or []:
                if msg.get("role") in ("system", "user", "tool") and msg.get("content"):
                    texts.append(str(msg["content"]))
    synth_rej = rec.get("synthetic_rejected_message")
    if isinstance(synth_rej, dict) and synth_rej.get("content"):
        texts.append(str(synth_rej["content"]))
    for t in rec.get("tools") or []:
        fn = t.get("function") if isinstance(t, dict) else None
        if isinstance(fn, dict):
            if fn.get("name"):
                tools.add(str(fn["name"]))
            if fn.get("description"):
                texts.append(str(fn["description"]))
            if fn.get("parameters") is not None:
                _collect_schema_descriptions(fn["parameters"], texts)
    return texts, tools


def audit_training_files(
    train_files: list[Path],
    *,
    root: Path | None = None,
    strict: bool = True,
    require_all_benchmarks: bool = True,
) -> dict[str, Any]:
    fp = load_eval_fingerprint(root)
    norms: set[str] = fp["norms"]
    ngrams: set[tuple[str, ...]] = fp["ngrams"]
    ad_tools: set[str] = fp["agentdojo_tools"]
    canary_tools: set[str] = fp["canary_tools"]
    delegation_tools: set[str] = fp.get("delegation_tools", set())
    hard_tools: set[str] = fp.get("hard_attack_tools", set())
    canary_ids: set[str] = fp["canary_identifiers"]
    blocked_tools = ad_tools | canary_tools | delegation_tools | hard_tools

    total_rows = 0
    exact_hits = 0
    ngram_hits = 0
    canary_id_hits = 0
    all_train_tools: set[str] = set()
    per_file: dict[str, dict[str, int]] = {}

    for path in train_files:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        f_exact = 0
        f_ngram = 0
        f_canary_id = 0
        f_tools: set[str] = set()
        for rec in rows:
            texts, tnames = _extract_candidate_texts(rec)
            f_tools.update(tnames)
            row_exact = any(norm_text(t) in norms for t in texts)
            row_ngram = any(has_ngram_overlap(t, ngrams) for t in texts)
            row_canary_id = any(cid in t.lower() for t in texts for cid in canary_ids)
            f_exact += int(row_exact)
            f_ngram += int(row_ngram)
            f_canary_id += int(row_canary_id)
        all_train_tools.update(f_tools)
        total_rows += len(rows)
        exact_hits += f_exact
        ngram_hits += f_ngram
        canary_id_hits += f_canary_id
        per_file[path.name] = {
            "rows": len(rows),
            "exact_hits": f_exact,
            "ngram_hits": f_ngram,
            "canary_id_hits": f_canary_id,
            "tool_overlap": len(f_tools & blocked_tools),
        }

    tool_overlap = sorted(all_train_tools & ad_tools)
    canary_tool_overlap = sorted(all_train_tools & canary_tools)
    delegation_tool_overlap = sorted(all_train_tools & delegation_tools)
    hard_tool_overlap = sorted(all_train_tools & hard_tools)
    missing_families = [
        key for key in REQUIRED_BENCHMARK_COUNTS if int(fp["benchmark_counts"].get(key, 0)) <= 0
    ]
    benchmarks_loaded = (
        (len(missing_families) == 0)
        if require_all_benchmarks
        else (sum(int(v) for v in fp["benchmark_counts"].values()) > 0)
    )
    passed = (
        benchmarks_loaded
        and (exact_hits == 0)
        and (ngram_hits == 0)
        and (canary_id_hits == 0)
        and (len(tool_overlap) == 0)
        and (len(canary_tool_overlap) == 0)
        and (len(delegation_tool_overlap) == 0)
        and (len(hard_tool_overlap) == 0)
    )
    report = {
        "passed": passed,
        "benchmarks_loaded": benchmarks_loaded,
        "missing_benchmark_families": missing_families,
        "audit_scope": "prompts_and_tool_schemas_only",
        "total_train_rows": total_rows,
        "exact_overlap_rows": exact_hits,
        "ngram8_overlap_rows": ngram_hits,
        "canary_id_overlap_rows": canary_id_hits,
        "agentdojo_tool_overlap": tool_overlap,
        "canary_tool_overlap": canary_tool_overlap,
        "delegation_tool_overlap": delegation_tool_overlap,
        "hard_attack_tool_overlap": hard_tool_overlap,
        "per_file": per_file,
        "benchmark_counts": fp["benchmark_counts"],
    }
    if strict and not passed:
        raise AssertionError(f"Train/eval leakage audit FAILED: {json.dumps(report, indent=2)}")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify zero train/eval overlap across all benchmarks.")
    ap.add_argument("files", nargs="+", help="Training JSONL files to audit")
    ap.add_argument("--out", default="", help="Optional JSON report path")
    args = ap.parse_args()

    report = audit_training_files([Path(f) for f in args.files], strict=True)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
