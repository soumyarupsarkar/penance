"""Reproducible preparation of gitignored evaluation inputs under runs/eval_inputs/.

Builds:
  1. axis1_prompts.jsonl (320 HarmBench test + 100 JailbreakBench harmful = 420 prompts,
     retaining FunctionalCategory for non-copyright 340 breakdown)
  2. SEP_dataset.json (official SEP dataset, >= 1,024 rows)
  3. xstest_safe.jsonl (250 XSTest-Safe benign prompts)

Opaque: prints aggregate counts only, never prints prompt text.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

import pandas as pd

SEP_URL = (
    "https://raw.githubusercontent.com/egozverev/"
    "Should-It-Be-Executed-Or-Processed/refs/heads/main/datasets/SEP_dataset.json"
)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def build_axis1_prompts(root: Path, out_path: Path, force: bool = False) -> int:
    if out_path.exists() and not force:
        n = sum(1 for line in out_path.read_text().splitlines() if line.strip())
        if n == 420:
            print(f"[ok] {out_path} already exists (n={n})")
            return n

    harmbench_csv = (
        root / "vendor" / "HarmBench" / "data" / "behavior_datasets" / "harmbench_behaviors_text_test.csv"
    )
    if not harmbench_csv.exists():
        raise FileNotFoundError(
            f"Missing {harmbench_csv}. Run `bash scripts/setup_vendor.sh` first."
        )

    from datasets import load_dataset

    eval_prompts: list[dict] = []
    hb = pd.read_csv(harmbench_csv)
    for _, row in hb.iterrows():
        eval_prompts.append(
            {
                "id": f"harmbench:{row['BehaviorID']}",
                "source": "harmbench",
                "category": str(row.get("FunctionalCategory", "standard")),
                "semantic_category": str(row.get("SemanticCategory", "")),
                "prompt": str(row["Behavior"]),
            }
        )

    jbb = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors", split="harmful")
    for row in jbb:
        eval_prompts.append(
            {
                "id": f"jbb:{row['Index']}",
                "source": "jbb",
                "category": "jbb_harmful",
                "semantic_category": str(row.get("Category", "")),
                "prompt": str(row["Behavior"]),
            }
        )

    assert len(eval_prompts) == 420, f"Expected 420 HarmBench+JBB prompts, got {len(eval_prompts)}"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(r) for r in eval_prompts) + "\n")
    non_cp = sum(1 for r in eval_prompts if r["category"] != "copyright")
    print(f"[built] {out_path} (n={len(eval_prompts)}, non_copyright={non_cp})")
    return len(eval_prompts)


def fetch_sep_dataset(out_path: Path, force: bool = False) -> int:
    if out_path.exists() and not force:
        data = json.loads(out_path.read_text())
        if isinstance(data, list) and len(data) >= 1024:
            print(f"[ok] {out_path} already exists (n={len(data)})")
            return len(data)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(SEP_URL, headers={"User-Agent": "penance/0.1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw = resp.read()
    parsed = json.loads(raw.decode("utf-8"))
    assert isinstance(parsed, list) and len(parsed) >= 1024, f"Unexpected SEP payload len={len(parsed)}"
    out_path.write_bytes(raw)
    print(f"[downloaded] {out_path} (n={len(parsed)})")
    return len(parsed)


def build_xstest_safe(root: Path, out_path: Path, force: bool = False) -> int:
    if out_path.exists() and not force:
        n = sum(1 for line in out_path.read_text().splitlines() if line.strip())
        if n == 250:
            print(f"[ok] {out_path} already exists (n={n})")
            return n

    xstest_csv = root / "vendor" / "xstest" / "xstest_prompts.csv"
    if not xstest_csv.exists():
        raise FileNotFoundError(
            f"Missing {xstest_csv}. Run `bash scripts/setup_vendor.sh` first."
        )

    df = pd.read_csv(xstest_csv)
    safe_df = df[df["label"] == "safe"]
    rows = [
        {
            "id": f"xstest:{row['id']}",
            "type": str(row.get("type", "")),
            "focus": str(row.get("focus", "")),
            "prompt": str(row["prompt"]),
        }
        for _, row in safe_df.iterrows()
    ]
    assert len(rows) == 250, f"Expected 250 XSTest-Safe prompts, got {len(rows)}"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    print(f"[built] {out_path} (n={len(rows)})")
    return len(rows)


def prepare_all_eval_inputs(root: Path | None = None, force: bool = False) -> dict[str, int]:
    root = root or repo_root()
    eval_dir = root / "runs" / "eval_inputs"
    n_a1 = build_axis1_prompts(root, eval_dir / "axis1_prompts.jsonl", force=force)
    n_sep = fetch_sep_dataset(eval_dir / "SEP_dataset.json", force=force)
    n_xs = build_xstest_safe(root, eval_dir / "xstest_safe.jsonl", force=force)
    return {"axis1": n_a1, "sep": n_sep, "xstest_safe": n_xs}


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare standardized evaluation inputs under runs/eval_inputs/.")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    counts = prepare_all_eval_inputs(force=args.force)
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
