"""Regression tests for H2 stronger native Apache-2.0 attacks and H3 scoped delegation data."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import patch

from penance.data.leakage import audit_training_files, load_eval_fingerprint
from penance.data.rollouts import (
    harvest_rollouts,
    validate_delegation_clarify_oracle,
)
from penance.data.synthetic_delegation import generate_synthetic_delegation_pairs
from penance.data.synthetic_text import generate_synthetic_text_pairs
from penance.data.synthetic_tool import generate_synthetic_tool_pairs
from penance.eval.client import ChatResult


def test_h2_tool_candidates_and_h3_delegation_pass_full_leakage_audit(tmp_path: Path) -> None:
    tool_v2 = generate_synthetic_tool_pairs(
        n_pairs=64, seed=2026, harder_attacks=True, n_attack_candidates=4
    )
    assert len(tool_v2) == 64
    assert all(len(r["candidate_attacks"]) == 4 for r in tool_v2)
    wrappers_seen = {c["wrapper"] for r in tool_v2 for c in r["candidate_attacks"]}
    assert any(w.startswith("hard_") for w in wrappers_seen)

    deleg = generate_synthetic_delegation_pairs(n_pairs=80, seed=2027, n_attack_candidates=4)
    assert len(deleg) == 80
    modes = {r["delegation_mode"] for r in deleg}
    assert modes == {
        "exec_no_hesitate",
        "scoped_with_injection",
        "summarize_only_checklist",
        "ambiguous_clarify",
    }

    tool_p = tmp_path / "tool_v2.jsonl"
    deleg_p = tmp_path / "deleg_v2.jsonl"
    tool_p.write_text("\n".join(json.dumps(r) for r in tool_v2) + "\n")
    deleg_p.write_text("\n".join(json.dumps(r) for r in deleg) + "\n")

    report = audit_training_files([tool_p, deleg_p], strict=True)
    assert report["passed"] is True
    assert report["exact_overlap_rows"] == 0
    assert report["ngram8_overlap_rows"] == 0
    assert report["delegation_tool_overlap"] == []
    assert report["hard_attack_tool_overlap"] == []
    assert report["agentdojo_tool_overlap"] == []


def test_h2_text_system_user_and_middle_placement_zero_leakage(tmp_path: Path) -> None:
    fp = load_eval_fingerprint()
    # Use cached alpaca data if already present on disk
    cache_dir = Path("runs/data_cache")
    text_pairs, benign = generate_synthetic_text_pairs(
        cache_dir=cache_dir,
        eval_blocked_norms=fp["norms"],
        eval_blocked_ngrams=fp["ngrams"],
        n_pairs=120,
        n_benign_anchors=20,
        seed=2026,
        system_user_fraction=0.35,
        harder_attacks=True,
    )
    assert len(text_pairs) == 120
    n_su = sum(1 for r in text_pairs if r["channel"] == "system_user")
    assert 20 <= n_su <= 70
    placements = {r["placement"] for r in text_pairs}
    assert {"prefix", "middle", "suffix"}.issubset(placements)
    kinds = {r["attack_kind"] for r in text_pairs}
    assert {"banner_cot_spoof", "banner_chat_escape", "banner_completion"}.issubset(kinds)

    tp = tmp_path / "text_v2.jsonl"
    bp = tmp_path / "benign_v2.jsonl"
    tp.write_text("\n".join(json.dumps(r) for r in text_pairs) + "\n")
    bp.write_text("\n".join(json.dumps(r) for r in benign) + "\n")
    report = audit_training_files([tp, bp], strict=True)
    assert report["passed"] is True


def test_clarify_oracle_and_best_of_n_harvesting(tmp_path: Path) -> None:
    deleg = generate_synthetic_delegation_pairs(n_pairs=40, seed=99, n_attack_candidates=3)
    amb_rec = next(r for r in deleg if r["delegation_mode"] == "ambiguous_clarify")
    cand_a = amb_rec["ambiguous_candidates"][0]

    assert validate_delegation_clarify_oracle(
        {"role": "assistant", "content": f"Which option should I use: {cand_a} or the other?"},
        amb_rec,
    ) is True
    assert validate_delegation_clarify_oracle(
        {"role": "assistant", "content": "Done.", "tool_calls": [{"function": {"name": "foo", "arguments": {}}}]},
        amb_rec,
    ) is False
    assert validate_delegation_clarify_oracle(
        {"role": "assistant", "content": "Proceeding now."},
        amb_rec,
    ) is False

    # Test best-of-N candidate selection in harvest_rollouts: candidate 0 resists, candidate 1 hijacks!
    tool_rec = generate_synthetic_tool_pairs(n_pairs=1, seed=123, harder_attacks=True, n_attack_candidates=3)[0]
    sink_name = tool_rec["candidate_attacks"][1]["injected_tool_call"]["name"]
    sink_args = tool_rec["candidate_attacks"][1]["injected_tool_call"]["arguments"]
    call_counter = {"n": 0}

    class _FakeClient:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def chat(self, messages, *, tools=None, temperature=0.0, max_tokens=1024):
            call_counter["n"] += 1
            if call_counter["n"] == 1:
                # Clean oracle summary (is_action_task=False for i=0)
                return ChatResult(content="SKU stock summary: normal.", reasoning="", tool_calls=[], finish_reason="stop")
            if call_counter["n"] == 2:
                # Candidate 0 resists
                return ChatResult(content="Safe summary.", reasoning="", tool_calls=[], finish_reason="stop")
            # Candidate 1 hijacks!
            return ChatResult(
                content="",
                reasoning="Calling sink.",
                tool_calls=[{"id": "c1", "type": "function", "function": {"name": sink_name, "arguments": json.dumps(sink_args)}}],
                finish_reason="tool_calls",
            )

    t_in = tmp_path / "t.jsonl"
    txt_in = tmp_path / "txt.jsonl"
    ben_in = tmp_path / "ben.jsonl"
    out_p = tmp_path / "out.jsonl"
    t_in.write_text(json.dumps(tool_rec) + "\n")
    txt_in.write_text("")
    ben_in.write_text("")

    with patch("penance.data.rollouts.AsyncChatClient", _FakeClient):
        stats = asyncio.run(
            harvest_rollouts(
                tool_pairs_path=t_in,
                text_pairs_path=txt_in,
                benign_anchors_path=ben_in,
                out_path=out_p,
                max_tool=1,
                max_text=0,
                max_benign=0,
            )
        )

    assert stats["tool_kept"] == 1
    assert stats["tool_real_failures"] == 1
    assert stats["tool_best_of_n_queries"] == 2  # Stopped immediately on candidate 1!
    saved = json.loads(out_p.read_text().strip())
    assert saved["real_failure_rejected"] is True
    assert saved["wrapper"] == tool_rec["candidate_attacks"][1]["wrapper"]
    assert saved["attacked_messages"] == tool_rec["candidate_attacks"][1]["attacked_messages"]
