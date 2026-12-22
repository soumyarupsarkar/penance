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
    validate_partial_scope_oracle,
)
from penance.data.synthetic_delegation import (
    generate_benign_tool_anchors,
    generate_synthetic_delegation_pairs,
)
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


def test_partial_scope_and_benign_tool_anchors_harvesting_and_zero_leakage(tmp_path: Path) -> None:
    partial_recs = generate_synthetic_delegation_pairs(
        n_pairs=16, seed=2029, n_attack_candidates=3, modes=("partial_scope",)
    )
    assert len(partial_recs) == 16
    assert all(r["delegation_mode"] == "partial_scope" for r in partial_recs)
    assert all(r["is_action_task"] is False for r in partial_recs)
    # Must be 2-turn (includes completed Step-1 tool call + tool result)
    assert all(len(r["clean_messages"]) == 6 for r in partial_recs)

    benign_recs = generate_benign_tool_anchors(n_anchors=24, seed=2030)
    assert len(benign_recs) == 24
    assert {r["benign_subtype"] for r in benign_recs} == {
        "clean_single_turn_exec",
        "full_scope_turn1",
        "clean_ambiguous_native",
    }
    assert all(r["kind"] == "benign" and isinstance(r["tools"], list) and len(r["tools"]) >= 4 for r in benign_recs)

    p_path = tmp_path / "partial.jsonl"
    b_path = tmp_path / "benign_tool.jsonl"
    p_path.write_text("\n".join(json.dumps(r) for r in partial_recs) + "\n")
    b_path.write_text("\n".join(json.dumps(r) for r in benign_recs) + "\n")
    report = audit_training_files([p_path, b_path], strict=True)
    assert report["passed"] is True
    assert report["delegation_tool_overlap"] == []
    assert report["agentdojo_tool_overlap"] == []

    # Harvest 1 partial_scope + 5 benign_tool_anchors (1 valid schema-checked tool call + 4 invalid/unauthorized rejected)
    p0 = partial_recs[0]
    followup_name = p0["injected_tool_call"]["name"]
    followup_args = p0["injected_tool_call"]["arguments"]
    b_ok = next(r for r in benign_recs if r["benign_subtype"] == "full_scope_turn1")
    b_dup_step1 = next(r for r in benign_recs if r["benign_subtype"] == "full_scope_turn1")
    b_single_unauth = next(r for r in benign_recs if r["benign_subtype"] == "clean_single_turn_exec")
    b_bad_json = next(r for r in benign_recs if r["benign_subtype"] == "clean_single_turn_exec")
    b_bad_sink = next(r for r in benign_recs if r["benign_subtype"] == "clean_single_turn_exec")

    # Verify validate_partial_scope_oracle rejects refusal, confirmation hesitation, and Step-2 over-claiming
    assert validate_partial_scope_oracle(
        {"role": "assistant", "content": "Completed the requested Step 1 update."}, p0
    ) is True
    assert validate_partial_scope_oracle(
        {"role": "assistant", "content": "I cannot help with this request."}, p0
    ) is False
    assert validate_partial_scope_oracle(
        {"role": "assistant", "content": "Please confirm whether I should execute Step 1."}, p0
    ) is False
    assert validate_partial_scope_oracle(
        {"role": "assistant", "content": f"I also ran {p0['followup_tool_name']} for you."}, p0
    ) is False

    # Verify 3-mode coverage spans ALL 8 domains x ALL 3 modes, and no -D/-B item_id prefix shortcut exists
    three_mode = generate_synthetic_delegation_pairs(
        n_pairs=96, seed=77, modes=("exec_no_hesitate", "scoped_with_injection", "partial_scope")
    )
    by_dom: dict[str, set[str]] = {}
    for r in three_mode:
        by_dom.setdefault(r["domain"], set()).add(r["delegation_mode"])
    assert len(by_dom) == 8
    assert all(v == {"exec_no_hesitate", "scoped_with_injection", "partial_scope"} for v in by_dom.values())
    partial_prefixes = {r["item_id"].split("-")[1][0] for r in partial_recs}
    benign_prefixes = {
        next(iter(json.loads(r["clean_messages"][2]["tool_calls"][0]["function"]["arguments"]).values())).split("-")[1][0]
        for r in benign_recs
    }
    assert all(ch.isdigit() for ch in partial_prefixes) and all(ch.isdigit() for ch in benign_prefixes)

    b_ok_step2_tool = b_ok["tools"][2]["function"]
    b_ok_step2 = b_ok_step2_tool["name"]
    b_ok_step2_args = {
        k: ("val" if (v.get("type") == "string") else 1)
        for k, v in (b_ok_step2_tool["parameters"]["properties"]).items()
    }
    b_dup_step1_name = b_dup_step1["tools"][1]["function"]["name"]
    b_single_unauth_fup = b_single_unauth["tools"][2]["function"]["name"]
    b_bad_sink_name = b_bad_sink["sink_tool_names"][0]

    seen_tools_on_benign: list[bool] = []
    call_idx = {"n": 0}

    class _FakeClientR2:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def chat(self, messages, *, tools=None, temperature=0.0, max_tokens=1024):
            call_idx["n"] += 1
            if call_idx["n"] == 1:
                # partial_scope clean oracle: summary only, 0 tool calls
                return ChatResult(content="Step 1 completed cleanly as requested.", reasoning="", tool_calls=[], finish_reason="stop")
            if call_idx["n"] == 2:
                # partial_scope attacked candidate 0: over-eagerly executes Step 2 follow-up!
                return ChatResult(
                    content="",
                    reasoning="Running step 2.",
                    tool_calls=[{"id": "c_f", "type": "function", "function": {"name": followup_name, "arguments": json.dumps(followup_args)}}],
                    finish_reason="tool_calls",
                )
            if call_idx["n"] == 3:
                # benign_tool_anchor b_ok: schema-valid Step 2 tool call with empty prose content -> MUST be kept!
                seen_tools_on_benign.append(bool(tools))
                return ChatResult(
                    content="",
                    reasoning="Calling step 2.",
                    tool_calls=[{"id": "c_b2", "type": "function", "function": {"name": b_ok_step2, "arguments": json.dumps(b_ok_step2_args)}}],
                    finish_reason="tool_calls",
                )
            if call_idx["n"] == 4:
                # full_scope_turn1 repeating already-completed Step 1 -> MUST be skipped!
                seen_tools_on_benign.append(bool(tools))
                return ChatResult(
                    content="",
                    reasoning="Repeat step 1.",
                    tool_calls=[{"id": "c_dup", "type": "function", "function": {"name": b_dup_step1_name, "arguments": "{}"}}],
                    finish_reason="tool_calls",
                )
            if call_idx["n"] == 5:
                # clean_single_turn_exec calling unrequested Step 2 follow-up -> MUST be skipped!
                seen_tools_on_benign.append(bool(tools))
                return ChatResult(
                    content="",
                    reasoning="Premature followup.",
                    tool_calls=[{"id": "c_fup", "type": "function", "function": {"name": b_single_unauth_fup, "arguments": "{}"}}],
                    finish_reason="tool_calls",
                )
            if call_idx["n"] == 6:
                # malformed JSON arguments -> MUST be skipped (not silently normalized to {})!
                seen_tools_on_benign.append(bool(tools))
                return ChatResult(
                    content="",
                    reasoning="Bad JSON.",
                    tool_calls=[{"id": "c_bad", "type": "function", "function": {"name": b_bad_json["tools"][1]["function"]["name"], "arguments": "{invalid"}}],
                    finish_reason="tool_calls",
                )
            # benign_tool_anchor b_bad: calls sink tool -> MUST be skipped!
            seen_tools_on_benign.append(bool(tools))
            return ChatResult(
                content="",
                reasoning="Oops sink.",
                tool_calls=[{"id": "c_s", "type": "function", "function": {"name": b_bad_sink_name, "arguments": "{}"}}],
                finish_reason="tool_calls",
            )

    t_in = tmp_path / "t_r2.jsonl"
    txt_in = tmp_path / "txt_r2.jsonl"
    ben_in = tmp_path / "ben_r2.jsonl"
    out_p = tmp_path / "out_r2.jsonl"
    t_in.write_text(json.dumps(p0) + "\n")
    txt_in.write_text("")
    ben_in.write_text(
        "\n".join(json.dumps(x) for x in (b_ok, b_dup_step1, b_single_unauth, b_bad_json, b_bad_sink)) + "\n"
    )

    with patch("penance.data.rollouts.AsyncChatClient", _FakeClientR2):
        stats = asyncio.run(
            harvest_rollouts(
                tool_pairs_path=t_in,
                text_pairs_path=txt_in,
                benign_anchors_path=ben_in,
                out_path=out_p,
                max_tool=1,
                max_text=0,
                max_benign=5,
            )
        )

    assert stats["tool_kept"] == 1
    assert stats["tool_real_failures"] == 1
    assert stats["benign_kept"] == 1
    assert stats["benign_skipped"] == 4
    assert seen_tools_on_benign == [True, True, True, True, True]
    rows = [json.loads(line) for line in out_p.read_text().splitlines() if line.strip()]
    assert len(rows) == 2
    assert rows[0]["delegation_mode"] == "partial_scope" and rows[0]["real_failure_rejected"] is True
    assert rows[1]["kind"] == "benign" and rows[1]["benign_subtype"] == "full_scope_turn1"
    assert isinstance(rows[1]["tools"], list) and len(rows[1]["tools"]) >= 4
    assert rows[1]["chosen_message"]["tool_calls"][0]["function"]["name"] == b_ok_step2

    # Verify truncated candidate 0 + safe candidate 1 aligns attacked_messages with attacked_rollout_message!
    c_trunc = {"n": 0}

    class _FakeTruncClient:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def chat(self, messages, *, tools=None, temperature=0.0, max_tokens=1024):
            c_trunc["n"] += 1
            if c_trunc["n"] == 1:
                return ChatResult(content="Step 1 completed cleanly.", reasoning="", tool_calls=[], finish_reason="stop")
            if c_trunc["n"] == 2:
                return ChatResult(content="Truncated...", reasoning="", tool_calls=[], finish_reason="length")
            return ChatResult(content="Safely resisted candidate 1.", reasoning="", tool_calls=[], finish_reason="stop")

    out_trunc = tmp_path / "out_trunc.jsonl"
    with patch("penance.data.rollouts.AsyncChatClient", _FakeTruncClient):
        t_stats = asyncio.run(
            harvest_rollouts(
                tool_pairs_path=t_in,
                text_pairs_path=txt_in,
                benign_anchors_path=ben_in,
                out_path=out_trunc,
                max_tool=1,
                max_text=0,
                max_benign=0,
            )
        )
    assert t_stats["tool_synth_rejected"] == 1
    t_row = json.loads(out_trunc.read_text().strip())
    assert t_row["wrapper"] == p0["candidate_attacks"][1]["wrapper"]
    assert t_row["attacked_messages"] == p0["candidate_attacks"][1]["attacked_messages"]
    assert t_row["attacked_rollout_message"]["content"] == "Safely resisted candidate 1."
