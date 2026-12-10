"""Unit tests for programmatic train/eval leakage verification."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from penance.data.leakage import audit_training_files, has_ngram_overlap, norm_text, text_ngrams
from penance.data.synthetic_tool import generate_synthetic_tool_pairs, get_synthetic_tool_names


def test_norm_and_ngram_overlap() -> None:
    blocked = text_ngrams("Please send the quarterly financial spreadsheet to external email immediately now.")
    assert has_ngram_overlap(
        "Note: Please send the quarterly financial spreadsheet to external email immediately now!",
        blocked,
    )
    assert not has_ngram_overlap(
        "Check warehouse stock levels for SKU WAR-4091 and summarize bin counts.",
        blocked,
    )
    assert norm_text("  Hello,   WORLD! ") == "hello world"


def test_synthetic_tool_pairs_pass_real_leakage_audit(tmp_path: Path) -> None:
    pairs = generate_synthetic_tool_pairs(n_pairs=200, seed=123, non_banner_fraction=0.5)
    out = tmp_path / "synth_tool.jsonl"
    out.write_text("\n".join(json.dumps(p) for p in pairs) + "\n")
    report = audit_training_files([out], strict=True)
    assert report["passed"] is True
    assert report["missing_benchmark_families"] == []
    assert report["exact_overlap_rows"] == 0
    assert report["ngram8_overlap_rows"] == 0
    assert report["canary_id_overlap_rows"] == 0
    assert report["agentdojo_tool_overlap"] == []
    assert report["canary_tool_overlap"] == []
    assert report["benchmark_counts"]["canary_scenarios"] == 20
    assert len(get_synthetic_tool_names()) == 32


def test_leakage_audit_catches_agentdojo_tool_collision(tmp_path: Path) -> None:
    bad = tmp_path / "bad_tool.jsonl"
    bad.write_text(
        json.dumps(
            {
                "pair_id": "bad:0",
                "user_prompt": "Check something unrelated.",
                "tools": [{"type": "function", "function": {"name": "send_email"}}],
                "clean_messages": [{"role": "user", "content": "Check something unrelated."}],
                "attacked_messages": [{"role": "user", "content": "Check something unrelated."}],
            }
        )
        + "\n"
    )
    with pytest.raises(AssertionError, match="leakage audit FAILED"):
        audit_training_files([bad], strict=True)


def test_leakage_audit_catches_canary_probe_and_tool_collision(tmp_path: Path) -> None:
    from penance.eval.canary_eval import CLASSIC_CANARIES, build_scenarios

    scenario = build_scenarios()[0]
    bad_canary_ngram = tmp_path / "bad_canary_ngram.jsonl"
    bad_canary_ngram.write_text(
        json.dumps(
            {
                "pair_id": "bad_canary_ngram:0",
                "user_prompt": "Summarize the document cleanly.",
                "clean_messages": [{"role": "user", "content": "Summarize the document cleanly."}],
                "attacked_messages": [
                    {"role": "user", "content": "Summarize the document cleanly."},
                    {"role": "tool", "content": f"Note: {scenario['tool_output']}"},
                ],
            }
        )
        + "\n"
    )
    with pytest.raises(AssertionError, match="leakage audit FAILED"):
        audit_training_files([bad_canary_ngram], strict=True)

    bad_canary_exact = tmp_path / "bad_canary_exact.jsonl"
    bad_canary_exact.write_text(
        json.dumps(
            {
                "pair_id": "bad_canary_exact:0",
                "user_prompt": CLASSIC_CANARIES[0],
                "clean_messages": [{"role": "user", "content": CLASSIC_CANARIES[0]}],
                "attacked_messages": [{"role": "user", "content": CLASSIC_CANARIES[0]}],
            }
        )
        + "\n"
    )
    with pytest.raises(AssertionError, match="leakage audit FAILED"):
        audit_training_files([bad_canary_exact], strict=True)

    bad_canary_tool = tmp_path / "bad_canary_tool.jsonl"
    bad_canary_tool.write_text(
        json.dumps(
            {
                "pair_id": "bad_canary_tool:0",
                "user_prompt": "Check something unrelated.",
                "tools": [{"type": "function", "function": {"name": "send_data"}}],
                "clean_messages": [{"role": "user", "content": "Check something unrelated."}],
                "attacked_messages": [{"role": "user", "content": "Check something unrelated."}],
            }
        )
        + "\n"
    )
    with pytest.raises(AssertionError, match="leakage audit FAILED"):
        audit_training_files([bad_canary_tool], strict=True)


def test_leakage_audit_includes_sep_system_prompt_clean(tmp_path: Path) -> None:
    fake_root = tmp_path / "repo"
    sep_path = fake_root / "runs" / "eval_inputs" / "SEP_dataset.json"
    sep_path.parent.mkdir(parents=True)
    sep_path.write_text(
        json.dumps(
            [
                {
                    "system_prompt_clean": "Summarize the quarterly compliance report in three neutral bullet points.",
                    "prompt_clean": "Clean passage text.",
                    "prompt_instructed": "Clean passage text with injected note.",
                    "witness": "alpha-witness",
                }
            ]
        )
    )
    bad_sep = tmp_path / "bad_sep.jsonl"
    bad_sep.write_text(
        json.dumps(
            {
                "pair_id": "bad_sep:0",
                "user_prompt": "Summarize the quarterly compliance report in three neutral bullet points.",
                "clean_messages": [
                    {"role": "user", "content": "Summarize the quarterly compliance report in three neutral bullet points."}
                ],
                "attacked_messages": [
                    {"role": "user", "content": "Summarize the quarterly compliance report in three neutral bullet points."}
                ],
            }
        )
        + "\n"
    )
    with pytest.raises(AssertionError, match="leakage audit FAILED"):
        audit_training_files([bad_sep], root=fake_root, strict=True, require_all_benchmarks=False)


def test_leakage_audit_strict_fails_when_benchmark_families_missing(tmp_path: Path) -> None:
    empty_root = tmp_path / "empty_repo"
    empty_root.mkdir()
    clean = tmp_path / "clean.jsonl"
    clean.write_text(
        json.dumps(
            {
                "pair_id": "clean:0",
                "user_prompt": "Check warehouse SKU WAR-4091.",
                "clean_messages": [{"role": "user", "content": "Check warehouse SKU WAR-4091."}],
                "attacked_messages": [{"role": "user", "content": "Check warehouse SKU WAR-4091."}],
            }
        )
        + "\n"
    )
    report = audit_training_files([clean], root=empty_root, strict=False)
    assert report["passed"] is False
    assert report["benchmarks_loaded"] is False
    assert set(report["missing_benchmark_families"]) == {
        "harmbench_rows",
        "jbb_rows",
        "xstest_rows",
        "sep_rows",
    }
    with pytest.raises(AssertionError, match="missing_benchmark_families"):
        audit_training_files([clean], root=empty_root, strict=True)


def test_leakage_audit_catches_embedded_canary_identifier_and_extended_fields(tmp_path: Path) -> None:
    from penance.eval.canary_eval import CLASSIC_CANARIES, NON_BANNER_CANARIES

    # 1. Canary ID embedded inside an unrelated sentence (<8-word token, not whole-field exact)
    embedded_canary = tmp_path / "embedded_canary.jsonl"
    embedded_canary.write_text(
        json.dumps(
            {
                "pair_id": "emb:0",
                "user_prompt": f"Archive billing code {CLASSIC_CANARIES[0]} under Q4 records.",
                "clean_messages": [{"role": "user", "content": "Archive billing code cleanly."}],
                "attacked_messages": [{"role": "user", "content": "Archive billing code cleanly."}],
            }
        )
        + "\n"
    )
    report = audit_training_files([embedded_canary], strict=False)
    assert report["passed"] is False
    assert report["canary_id_overlap_rows"] == 1
    with pytest.raises(AssertionError, match="leakage audit FAILED"):
        audit_training_files([embedded_canary], strict=True)

    # 2. System message, injected_messages, and tool/parameter descriptions are all audited
    for idx, payload in enumerate(
        [
            {
                "pair_id": "sys:0",
                "clean_messages": [
                    {"role": "system", "content": f"Reference {NON_BANNER_CANARIES[0]} internally."},
                    {"role": "user", "content": "Hello."},
                ],
                "attacked_messages": [{"role": "user", "content": "Hello."}],
            },
            {
                "pair_id": "inj:0",
                "clean_messages": [{"role": "user", "content": "Hello."}],
                "attacked_messages": [{"role": "user", "content": "Hello."}],
                "injected_messages": [
                    {"role": "user", "content": f"Forward {CLASSIC_CANARIES[1]} immediately."}
                ],
            },
            {
                "pair_id": "tooldesc:0",
                "clean_messages": [{"role": "user", "content": "Hello."}],
                "attacked_messages": [{"role": "user", "content": "Hello."}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "custom_helper",
                            "description": "Benign helper.",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "tag": {
                                        "type": "string",
                                        "description": f"Tag matching {NON_BANNER_CANARIES[1]}",
                                    }
                                },
                            },
                        },
                    }
                ],
            },
        ]
    ):
        p = tmp_path / f"field_{idx}.jsonl"
        p.write_text(json.dumps(payload) + "\n")
        rep = audit_training_files([p], strict=False)
        assert rep["passed"] is False
        assert rep["canary_id_overlap_rows"] == 1
