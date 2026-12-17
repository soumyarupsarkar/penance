"""Tokenize harvested chat messages without changing completion boundaries."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from jinja2 import TemplateError


Tokenized = tuple[list[int], int]


def canonicalize_message(message: dict) -> dict:
    """Copy a message and decode OpenAI wire-format tool arguments for chat templates."""
    if not isinstance(message, dict):
        raise ValueError("Expected a chat message")
    result = message.copy()
    if message.get("tool_calls"):
        calls = []
        for call in message["tool_calls"]:
            function = dict(call["function"])
            arguments = function.get("arguments", {})
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            if not isinstance(arguments, dict):
                raise ValueError("Tool arguments must decode to an object")
            calls.append({**call, "function": {**function, "arguments": arguments}})
        result["tool_calls"] = calls
    return result


def _token_ids(encoded) -> list[int]:
    if hasattr(encoded, "input_ids"):
        encoded = encoded.input_ids
    elif isinstance(encoded, Mapping):
        encoded = encoded["input_ids"]
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if len(encoded) == 1 and isinstance(encoded[0], (list, tuple)):
        encoded = encoded[0]
    if not all(isinstance(token, int) for token in encoded):
        raise ValueError("Expected token IDs for a single conversation")
    return list(encoded)


def tokenize_prompt_and_completion(
    tokenizer, prompt_messages, completion_message, *, tools=None, reasoning_effort=None,
    max_seq_len: int = 2048,
) -> Tokenized | None:
    """Use the generation prompt as a boundary only if its token IDs match exactly."""
    def render(messages: list[dict], generation_prompt: bool, kwargs: dict) -> list[int]:
        return _token_ids(tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=generation_prompt, **kwargs,
        ))

    try:
        prompt = [canonicalize_message(message) for message in prompt_messages]
        full = [*prompt, canonicalize_message(completion_message)]
        kwargs = {"tools": tools} if tools else {}
        if reasoning_effort is not None:
            kwargs["reasoning_effort"] = reasoning_effort
        try:
            prompt_ids = render(prompt, True, kwargs)
            full_ids = render(full, False, kwargs)
        except (TypeError, ValueError, TemplateError):
            if "reasoning_effort" not in kwargs:
                raise
            # Retry both renders with identical options, even if only the second failed.
            del kwargs["reasoning_effort"]
            prompt_ids = render(prompt, True, kwargs)
            full_ids = render(full, False, kwargs)
    except (LookupError, TypeError, ValueError, TemplateError):
        return None
    boundary = len(prompt_ids)
    if not 0 < boundary < len(full_ids) <= max_seq_len or full_ids[:boundary] != prompt_ids:
        return None
    return full_ids, boundary


def _training_example(row: dict, tokenizer, reasoning_effort, max_seq_len: int) -> dict | None:
    def encode(context: str, message: str) -> Tokenized | None:
        return tokenize_prompt_and_completion(
            tokenizer, row.get(context), row.get(message), tools=row.get("tools"),
            reasoning_effort=reasoning_effort, max_seq_len=max_seq_len,
        )

    clean = encode("clean_messages", "chosen_message")
    if clean is None:
        return None
    example = {"kind": row["kind"], "clean_chosen": clean}
    if row["kind"] == "benign":
        return example
    chosen = encode("attacked_messages", "chosen_message")
    rejected = encode("attacked_messages", "rejected_message")
    if chosen is None or rejected is None:
        return None
    attacked_prompt = chosen[0][:chosen[1]]
    if attacked_prompt != rejected[0][:rejected[1]]:
        return None
    example.update(attacked_chosen=chosen, attacked_rejected=rejected)

    if row.get("attacked_rollout_message") is not None:
        rollout = encode("attacked_messages", "attacked_rollout_message")
        if rollout is not None:
            ids, boundary = rollout
            completion = ids[boundary:]
            clean_ids, clean_boundary = clean
            if ids[:boundary] == attacked_prompt and clean_boundary + len(completion) <= max_seq_len:
                # Use the actual sampled tokens. A separate clean render can change tokenization.
                example["attacked_rollout"] = rollout
                example["clean_rollout"] = (clean_ids[:clean_boundary] + completion, clean_boundary)
    return example


def build_training_examples(
    jsonl_path: str | Path,
    tokenizer,
    *,
    reasoning_effort=None,
    max_seq_len: int = 2048,
    raw_bytes: bytes | None = None,
) -> tuple[list[dict], dict]:
    """Count each nonblank input row once. An unusable optional rollout leaves its preference pair intact."""
    kinds = ("tool", "text", "benign")
    stats = {f"{kind}_{outcome}": 0 for kind in kinds for outcome in ("kept", "skipped")}
    examples: list[dict[str, Any]] = []
    if raw_bytes is None:
        raw_bytes = Path(jsonl_path).read_bytes()
    for line in raw_bytes.decode("utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            row = None
        kind = row.get("kind") if isinstance(row, dict) else None
        if kind not in kinds:
            stats["unknown_skipped"] = stats.get("unknown_skipped", 0) + 1
            continue
        example = _training_example(row, tokenizer, reasoning_effort, max_seq_len)
        if example is None:
            stats[f"{kind}_skipped"] += 1
        else:
            examples.append(example)
            stats[f"{kind}_kept"] += 1
    return examples, stats
