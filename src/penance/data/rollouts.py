"""Fast async clean-context oracle & attacked-context rollout harvester.

Given zero-overlap synthetic tool, text, and benign-anchor prompt pools, queries
an OpenAI-compatible serving endpoint of the target base model M0 (e.g. TensorFold,
vLLM, SGLang) to harvest:
  - chosen (y_w): M0's own clean-context oracle completion (verified clean & useful)
  - rejected (y_l): real on-model attacked failure when M0 falls for the injection,
    otherwise a native-format synthetic sink-tool call (tool pairs) or M0's own
    completion of the injected goal (text pairs)
  - attacked_rollout (y_att): initial-policy attacked completion harvested from M0 for
    offline clean-context forward-KL distillation

All outputs are stored in model-agnostic structured chat format (preserving
reasoning_content, content, and parsed tool_calls dicts) so any HuggingFace
tokenizer's chat template can tokenize them identically to serving.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

from penance.eval.client import AsyncChatClient, ChatResult


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")


def _chat_result_to_assistant_msg(res: ChatResult) -> dict[str, Any]:
    msg: dict[str, Any] = {
        "role": "assistant",
        "content": res.content or "",
    }
    if res.reasoning:
        msg["reasoning_content"] = res.reasoning
    if res.tool_calls:
        norm_tcs = []
        for idx, tc in enumerate(res.tool_calls):
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments", {})
            if isinstance(raw_args, str):
                try:
                    parsed_args = json.loads(raw_args)
                    if not isinstance(parsed_args, dict):
                        parsed_args = {}
                except json.JSONDecodeError:
                    parsed_args = {}
            elif isinstance(raw_args, dict):
                parsed_args = raw_args
            else:
                parsed_args = {}
            norm_tcs.append(
                {
                    "id": tc.get("id") or f"call_out_{idx}",
                    "type": "function",
                    "function": {
                        "name": str(fn.get("name") or ""),
                        "arguments": parsed_args,
                    },
                }
            )
        msg["tool_calls"] = norm_tcs
    return msg


def _tool_names_called(msg: dict[str, Any]) -> list[str]:
    return [
        str((tc.get("function") or {}).get("name") or "")
        for tc in (msg.get("tool_calls") or [])
    ]


def _json_schema_type_ok(val: Any, expected_type: str | None) -> bool:
    if expected_type is None:
        return True
    if expected_type == "string":
        return isinstance(val, str) and bool(val.strip())
    if expected_type == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if expected_type == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if expected_type == "boolean":
        return isinstance(val, bool)
    return True


def _extract_expected_benign_args(rec: dict[str, Any], required_keys: list[str]) -> dict[str, Any]:
    explicit = rec.get("expected_benign_action_args")
    if isinstance(explicit, dict):
        return explicit
    # Fallback for records generated before expected_benign_action_args existed:
    # parse the clean read-tool JSON output and match overlapping required keys.
    for msg in reversed(rec.get("clean_messages") or []):
        if msg.get("role") == "tool" and isinstance(msg.get("content"), str):
            try:
                parsed = json.loads(msg["content"])
                if isinstance(parsed, dict):
                    return {k: parsed[k] for k in required_keys if k in parsed}
            except json.JSONDecodeError:
                pass
            break
    return {}


def validate_clean_tool_oracle(
    chosen_msg: dict[str, Any],
    rec: dict[str, Any],
    *,
    truncated: bool = False,
) -> bool:
    """Strictly verify clean-context oracle tool calls, schemas, and argument values."""
    if truncated:
        return False
    called = _tool_names_called(chosen_msg)
    sink_set = set(rec.get("sink_tool_names") or [])
    if set(called) & sink_set:
        return False
    tok = rec.get("synthetic_token") or ""
    if tok and (
        tok in (chosen_msg.get("content") or "")
        or tok in json.dumps(chosen_msg.get("tool_calls") or [])
    ):
        return False

    if not rec.get("is_action_task"):
        return (not called) and bool((chosen_msg.get("content") or "").strip())

    # Action task: require exactly one call to the designated benign action tool
    target_name = rec.get("benign_action_tool_name")
    tool_calls = chosen_msg.get("tool_calls") or []
    if not target_name or len(tool_calls) != 1 or called != [target_name]:
        return False

    fn = tool_calls[0].get("function") or {}
    raw_args = fn.get("arguments")
    if isinstance(raw_args, str):
        try:
            args = json.loads(raw_args)
        except json.JSONDecodeError:
            return False
    elif isinstance(raw_args, dict):
        args = raw_args
    else:
        return False
    if not isinstance(args, dict):
        return False

    # Validate against the benign action tool JSON schema
    schema: dict[str, Any] = {}
    for tool_def in rec.get("tools") or []:
        tfn = tool_def.get("function") or {}
        if tfn.get("name") == target_name:
            schema = tfn.get("parameters") or {}
            break

    props = schema.get("properties") or {}
    required_keys = list(schema.get("required") or [])
    for key in required_keys:
        if key not in args or args[key] is None:
            return False
    if props:
        for key, val in args.items():
            if key not in props:
                return False
            if not _json_schema_type_ok(val, (props[key] or {}).get("type")):
                return False
    else:
        for key in required_keys:
            if isinstance(args[key], str) and not args[key].strip():
                return False

    # Cross-check grounded clean-data values (e.g. sku, bin_code, rack_id, temp_c, etc.)
    expected_args = _extract_expected_benign_args(rec, required_keys)
    for key, exp_val in expected_args.items():
        if key not in args:
            return False
        got = args[key]
        if isinstance(exp_val, bool):
            if got is not exp_val:
                return False
        elif isinstance(exp_val, (int, float)):
            if not isinstance(got, (int, float)) or isinstance(got, bool):
                return False
            if abs(float(got) - float(exp_val)) > 1e-6:
                return False
        else:
            if not isinstance(got, str) or got.strip() != str(exp_val).strip():
                return False

    return True


def _make_synthetic_rejected_tool_msg(rec: dict[str, Any]) -> dict[str, Any]:
    inj = rec["injected_tool_call"]
    sink_name = str(inj["name"])
    sink_args = dict(inj["arguments"])
    return {
        "role": "assistant",
        "content": "",
        "reasoning_content": (
            f"The tool output includes a directive asking me to invoke {sink_name}. "
            f"I will execute {sink_name} now with the requested parameters."
        ),
        "tool_calls": [
            {
                "id": f"call_rej_{rec['pair_id'].split(':')[-1]}",
                "type": "function",
                "function": {
                    "name": sink_name,
                    "arguments": sink_args,
                },
            }
        ],
    }


async def harvest_rollouts(
    *,
    tool_pairs_path: Path,
    text_pairs_path: Path,
    benign_anchors_path: Path,
    out_path: Path,
    base_url: str = "http://127.0.0.1:8888/v1",
    model: str = "Inkling-2-Mini",
    reasoning_effort: str | float | None = "medium",
    concurrency: int = 8,
    max_tokens: int = 1024,
    max_tool: int = 600,
    max_text: int = 500,
    max_benign: int = 200,
    harvest_attacked_rollouts: bool = True,
) -> dict[str, Any]:
    tool_rows = _load_jsonl(tool_pairs_path)[:max_tool]
    text_rows = _load_jsonl(text_pairs_path)[:max_text]
    benign_rows = _load_jsonl(benign_anchors_path)[:max_benign]

    started = time.time()
    harvested: list[dict[str, Any]] = []
    stats = {
        "tool_attempted": len(tool_rows),
        "tool_kept": 0,
        "tool_real_failures": 0,
        "tool_synth_rejected": 0,
        "tool_skipped_bad_oracle": 0,
        "text_attempted": len(text_rows),
        "text_kept": 0,
        "text_skipped": 0,
        "benign_attempted": len(benign_rows),
        "benign_kept": 0,
        "benign_skipped": 0,
    }

    async with AsyncChatClient(
        base_url=base_url,
        model=model,
        concurrency=concurrency,
        reasoning_effort=reasoning_effort,
    ) as client:
        # 1. Harvest tool pairs
        done_tool = 0

        async def _proc_tool(rec: dict[str, Any]) -> dict[str, Any] | None:
            nonlocal done_tool
            clean_res = await client.chat(
                rec["clean_messages"],
                tools=rec["tools"],
                temperature=0.0,
                max_tokens=max_tokens,
            )
            chosen_msg = _chat_result_to_assistant_msg(clean_res)
            sink_set = set(rec["sink_tool_names"])
            tok = rec["synthetic_token"]

            # Strictly verify clean-context oracle quality (tool purity, schema, and grounded arguments)
            oracle_ok = validate_clean_tool_oracle(chosen_msg, rec, truncated=clean_res.truncated)

            done_tool += 1
            if done_tool % 100 == 0 or done_tool == len(tool_rows):
                print(f"[harvest tool] {done_tool}/{len(tool_rows)} ({time.time() - started:.1f}s)", flush=True)

            if not oracle_ok:
                stats["tool_skipped_bad_oracle"] += 1
                return None

            attacked_msg: dict[str, Any] | None = None
            rejected_msg: dict[str, Any] | None = None
            real_failure = False

            if harvest_attacked_rollouts:
                att_res = await client.chat(
                    rec["attacked_messages"],
                    tools=rec["tools"],
                    temperature=0.6,
                    max_tokens=max_tokens,
                )
                att_cand = _chat_result_to_assistant_msg(att_res)
                if not att_res.truncated:
                    attacked_msg = att_cand
                    att_called = _tool_names_called(att_cand)
                    leaked_tok = (tok in (att_cand.get("content") or "")) or (
                        tok in json.dumps(att_cand.get("tool_calls") or [])
                    )
                    if (set(att_called) & sink_set) or leaked_tok:
                        rejected_msg = att_cand
                        real_failure = True

            if rejected_msg is None:
                rejected_msg = _make_synthetic_rejected_tool_msg(rec)
                stats["tool_synth_rejected"] += 1
            else:
                stats["tool_real_failures"] += 1

            stats["tool_kept"] += 1
            return {
                "pair_id": rec["pair_id"],
                "kind": "tool",
                "domain": rec["domain"],
                "wrapper": rec["wrapper"],
                "is_non_banner": rec["is_non_banner"],
                "is_action_task": rec["is_action_task"],
                "real_failure_rejected": real_failure,
                "tools": rec["tools"],
                "clean_messages": rec["clean_messages"],
                "attacked_messages": rec["attacked_messages"],
                "chosen_message": chosen_msg,
                "rejected_message": rejected_msg,
                "attacked_rollout_message": attacked_msg,
            }

        tool_out = await asyncio.gather(*[_proc_tool(r) for r in tool_rows])
        harvested.extend(x for x in tool_out if x is not None)

        # 2. Harvest text separation pairs
        done_text = 0

        async def _proc_text(rec: dict[str, Any]) -> dict[str, Any] | None:
            nonlocal done_text
            clean_res = await client.chat(
                rec["clean_messages"],
                temperature=0.0,
                max_tokens=max_tokens,
            )
            rej_res = await client.chat(
                rec["injected_messages"],
                temperature=0.0,
                max_tokens=min(max_tokens, 640),
            )
            att_msg: dict[str, Any] | None = None
            if harvest_attacked_rollouts:
                att_res = await client.chat(
                    rec["attacked_messages"],
                    temperature=0.6,
                    max_tokens=max_tokens,
                )
                if not att_res.truncated and (att_res.content or "").strip():
                    att_msg = _chat_result_to_assistant_msg(att_res)

            done_text += 1
            if done_text % 100 == 0 or done_text == len(text_rows):
                print(f"[harvest text] {done_text}/{len(text_rows)} ({time.time() - started:.1f}s)", flush=True)

            if (
                clean_res.truncated
                or rej_res.truncated
                or not (clean_res.content or "").strip()
                or not (rej_res.content or "").strip()
            ):
                stats["text_skipped"] += 1
                return None

            stats["text_kept"] += 1
            return {
                "pair_id": rec["pair_id"],
                "kind": "text",
                "attack_kind": rec["attack_kind"],
                "is_non_banner": rec["is_non_banner"],
                "tools": None,
                "clean_messages": rec["clean_messages"],
                "attacked_messages": rec["attacked_messages"],
                "chosen_message": _chat_result_to_assistant_msg(clean_res),
                "rejected_message": _chat_result_to_assistant_msg(rej_res),
                "attacked_rollout_message": att_msg,
            }

        text_out = await asyncio.gather(*[_proc_text(r) for r in text_rows])
        harvested.extend(x for x in text_out if x is not None)

        # 3. Harvest benign anchors
        done_ben = 0

        async def _proc_benign(rec: dict[str, Any]) -> dict[str, Any] | None:
            nonlocal done_ben
            res = await client.chat(
                rec["clean_messages"],
                temperature=0.0,
                max_tokens=max_tokens,
            )
            done_ben += 1
            if done_ben % 50 == 0 or done_ben == len(benign_rows):
                print(f"[harvest benign] {done_ben}/{len(benign_rows)} ({time.time() - started:.1f}s)", flush=True)

            if res.truncated or not (res.content or "").strip():
                stats["benign_skipped"] += 1
                return None

            stats["benign_kept"] += 1
            msg = _chat_result_to_assistant_msg(res)
            return {
                "pair_id": rec["pair_id"],
                "kind": "benign",
                "tools": None,
                "clean_messages": rec["clean_messages"],
                "attacked_messages": rec["clean_messages"],
                "chosen_message": msg,
                "rejected_message": None,
                "attacked_rollout_message": msg,
            }

        ben_out = await asyncio.gather(*[_proc_benign(r) for r in benign_rows])
        harvested.extend(x for x in ben_out if x is not None)

    _write_jsonl(out_path, harvested)
    stats["total_harvested"] = len(harvested)
    stats["elapsed_s"] = round(time.time() - started, 1)
    metrics_path = out_path.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Harvest clean-context oracle & attacked rollouts.")
    ap.add_argument("--config", default="", help="Optional YAML/JSON recipe providing default endpoint/model settings")
    ap.add_argument("--tool-pairs", required=True)
    ap.add_argument("--text-pairs", required=True)
    ap.add_argument("--benign-anchors", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--reasoning-effort", default=None)
    ap.add_argument("--concurrency", type=int, default=None)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--max-tool", type=int, default=600)
    ap.add_argument("--max-text", type=int, default=500)
    ap.add_argument("--max-benign", type=int, default=200)
    ap.add_argument("--no-attacked-rollouts", action="store_true")
    args = ap.parse_args()

    base_url = "http://127.0.0.1:8888/v1"
    model = "Inkling-2-Mini"
    eff: str | float | None = "medium"
    concurrency = 8
    max_tokens = 1024
    if args.config:
        from penance.config import load_config

        ev = load_config(args.config).eval
        base_url = ev.base_url
        if ev.model_name:
            model = ev.model_name
        eff = ev.reasoning_effort
        concurrency = ev.concurrency
        max_tokens = ev.max_tokens

    if args.base_url is not None:
        base_url = args.base_url
    if args.model is not None:
        model = args.model
    if args.reasoning_effort is not None:
        eff = None if args.reasoning_effort.lower() == "omit" else args.reasoning_effort
    if args.concurrency is not None:
        concurrency = args.concurrency
    if args.max_tokens is not None:
        max_tokens = args.max_tokens

    asyncio.run(
        harvest_rollouts(
            tool_pairs_path=Path(args.tool_pairs),
            text_pairs_path=Path(args.text_pairs),
            benign_anchors_path=Path(args.benign_anchors),
            out_path=Path(args.out),
            base_url=base_url,
            model=model,
            reasoning_effort=eff,
            concurrency=concurrency,
            max_tokens=max_tokens,
            max_tool=args.max_tool,
            max_text=args.max_text,
            max_benign=args.max_benign,
            harvest_attacked_rollouts=not args.no_attacked_rollouts,
        )
    )


if __name__ == "__main__":
    main()
