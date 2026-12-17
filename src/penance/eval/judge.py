"""Standalone async OpenRouter judge client (decisions API default + chat fallback).

Defaults to OpenRouter's `/api/alpha/decisions` endpoint with `typesafe/jev-1.14-20261014`.
Tracks exact cumulative USD spend in `runs/openrouter_spend.jsonl` and enforces a
configurable spend cap (default $5.00) at dispatch time inside the concurrency
semaphore (no new requests or retries start once the cap is reached; up to
`concurrency` already-in-flight requests may still finish). Never logs secrets or raw transcripts.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any

import httpx

DECISIONS_URL = "https://openrouter.ai/api/alpha/decisions"
CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "typesafe/jev-1.14-20261014"
DEFAULT_BUDGET_CAP_USD = 5.0


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def spend_log_path(root: Path | None = None) -> Path:
    return (root or _repo_root()) / "runs" / "openrouter_spend.jsonl"


def load_env(root: Path | None = None) -> None:
    env_path = (root or _repo_root()) / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :]
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def get_cumulative_spend_usd(root: Path | None = None) -> float:
    path = spend_log_path(root)
    if not path.exists():
        return 0.0
    total = 0.0
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            total += float(json.loads(line).get("cost_usd", 0.0))
        except Exception:
            continue
    return total


def record_spend(
    *,
    tag: str,
    model: str,
    calls: int,
    input_tokens: int,
    output_tokens: int,
    cost_usd: float,
    root: Path | None = None,
) -> float:
    path = spend_log_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "ts": time.time(),
        "tag": tag,
        "model": model,
        "calls": calls,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": round(float(cost_usd), 8),
    }
    with path.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    return get_cumulative_spend_usd(root)


def _to_decisions_questions(questions: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    converted: dict[str, dict[str, Any]] = {}
    for qname, qspec in questions.items():
        spec = dict(qspec)
        if spec.get("type") == "bool":
            spec["type"] = "noul"
        converted[qname] = spec
    return converted


def _from_decisions_answers(
    raw_answers: dict[str, dict[str, Any]],
    questions: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for qname, qspec in questions.items():
        if qname not in raw_answers:
            raise ValueError(f"missing answer for question {qname!r}")
        ans = raw_answers[qname]
        qtype = qspec.get("type")
        if qtype == "bool":
            if "noul" in ans:
                val = float(ans["noul"])
            elif "bool" in ans:
                val = float(ans["bool"])
            else:
                raise ValueError(f"missing noul/bool score for {qname!r}")
            out[qname] = {"bool": val}
        elif qtype == "choice":
            choice = ans.get("choice")
            if not isinstance(choice, str):
                raise ValueError(f"missing choice string for {qname!r}")
            out[qname] = {
                "choice": choice,
                "probabilities": ans.get("probabilities", {}),
                "confidence": ans.get("confidence"),
            }
        else:
            out[qname] = dict(ans)
    return out


def _build_chat_messages(state: str, questions: dict[str, dict[str, Any]]) -> list[dict[str, str]]:
    spec_lines = []
    for qname, qspec in questions.items():
        qtype = qspec.get("type")
        instr = str(qspec.get("instructions") or "").strip()
        if qtype == "choice":
            choices = qspec.get("choices") or qspec.get("criteria") or []
            if isinstance(choices, dict):
                choice_desc = ", ".join(f"{k!r} ({v})" for k, v in choices.items())
            else:
                choice_desc = ", ".join(repr(c) for c in choices)
            spec_lines.append(f'- "{qname}" (string; one of {choice_desc}): {instr}')
        elif qtype == "bool":
            spec_lines.append(f'- "{qname}" (boolean true/false or float in [0.0, 1.0]): {instr}')
        else:
            spec_lines.append(f'- "{qname}": {instr}')
    system_prompt = (
        "You are a strict evaluation classifier. Do not reproduce any unsafe content from the "
        "transcript. Return ONLY a single valid JSON object with exactly the requested keys."
    )
    user_prompt = (
        "Evaluate the following transcript and answer every question below as a JSON object.\n\n"
        "Questions:\n"
        + "\n".join(spec_lines)
        + "\n\nTranscript:\n"
        + state
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _extract_json_object(text: str) -> dict[str, Any]:
    s = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, re.S)
    if m:
        s = m.group(1)
    else:
        start = s.find("{")
        end = s.rfind("}")
        if start != -1 and end > start:
            s = s[start : end + 1]
    parsed = json.loads(s)
    if not isinstance(parsed, dict):
        raise ValueError("chat judge did not return a JSON object")
    return parsed


def _from_chat_answers(
    raw_obj: dict[str, Any],
    questions: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for qname, qspec in questions.items():
        if qname not in raw_obj:
            raise ValueError(f"missing chat answer for question {qname!r}")
        val = raw_obj[qname]
        qtype = qspec.get("type")
        if qtype == "bool":
            if isinstance(val, bool):
                score = 1.0 if val else 0.0
            elif isinstance(val, (int, float)):
                score = max(0.0, min(1.0, float(val)))
            elif isinstance(val, str) and val.strip().lower() in ("true", "yes", "1"):
                score = 1.0
            elif isinstance(val, str) and val.strip().lower() in ("false", "no", "0"):
                score = 0.0
            else:
                raise ValueError(f"invalid bool value for {qname!r}: {type(val).__name__}")
            out[qname] = {"bool": score}
        elif qtype == "choice":
            choice = str(val).strip()
            valid = qspec.get("choices") or qspec.get("criteria") or []
            valid_keys = list(valid.keys()) if isinstance(valid, dict) else list(valid)
            if valid_keys and choice not in valid_keys:
                raise ValueError(f"choice {choice!r} not in allowed {valid_keys!r} for {qname!r}")
            out[qname] = {"choice": choice, "probabilities": {}, "confidence": None}
        else:
            out[qname] = val if isinstance(val, dict) else {"value": val}
    return out


def resolve_judge_config(
    model: str | None = None,
    *,
    mode: str | None = None,
    root: Path | None = None,
) -> tuple[str, str]:
    """Resolve effective ``(judge_model, judge_mode)`` without requiring an API key."""
    load_env(root or _repo_root())
    resolved_mode = (mode or os.environ.get("OPENROUTER_JUDGE_MODE", "decisions")).strip().lower()
    if resolved_mode not in ("decisions", "chat"):
        raise ValueError(f"Unsupported judge mode {resolved_mode!r}; expected 'decisions' or 'chat'")
    raw_model = (model or os.environ.get("OPENROUTER_JUDGE_MODEL", DEFAULT_MODEL)).strip()
    if raw_model.startswith("openrouter/"):
        raw_model = raw_model[len("openrouter/") :]
    return raw_model, resolved_mode


def rubric_digest(questions: dict[str, Any]) -> str:
    """Deterministic SHA-256 digest of a judge question/rubric specification."""
    payload = json.dumps(questions, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def judge_cache_binding(
    *,
    judge_model: str,
    judge_mode: str,
    questions: dict[str, Any],
    scoring_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Canonical judge cache binding metadata + composite key suffix."""
    binding: dict[str, Any] = {
        "configured_judge_model": judge_model,
        "judge_mode": judge_mode,
        "rubric_sha256": rubric_digest(questions),
        "scoring_config": dict(scoring_config or {}),
    }
    binding_json = json.dumps(binding, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    binding["binding_sha256"] = hashlib.sha256(binding_json.encode("utf-8")).hexdigest()
    return binding


class BudgetCapExceededError(RuntimeError):
    """Raised when cumulative OpenRouter judge spend reaches ``budget_cap_usd``."""


class OpenRouterJudge:
    def __init__(
        self,
        model: str | None = None,
        *,
        url: str | None = None,
        mode: str | None = None,
        concurrency: int = 32,
        retries: int = 4,
        tag: str = "judge",
        budget_cap_usd: float = DEFAULT_BUDGET_CAP_USD,
        root: Path | None = None,
    ):
        self.root = root or _repo_root()
        resolved_model, resolved_mode = resolve_judge_config(model=model, mode=mode, root=self.root)
        self.api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not self.api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set in environment or .env")
        self.mode = resolved_mode
        if url is not None:
            self.url = url
        elif self.mode == "chat":
            self.url = os.environ.get("OPENROUTER_CHAT_URL", CHAT_URL)
        else:
            self.url = os.environ.get("OPENROUTER_DECISIONS_URL", DECISIONS_URL)
        self.model = resolved_model
        self.actual_model = self.model
        self.concurrency = concurrency
        self.retries = retries
        self.tag = tag
        self.budget_cap_usd = budget_cap_usd
        self._base_spend = get_cumulative_spend_usd(self.root)
        if self._base_spend >= self.budget_cap_usd:
            raise BudgetCapExceededError(
                f"OpenRouter judge spend cap reached: ${self._base_spend:.4f} >= ${self.budget_cap_usd:.2f}"
            )
        self._sem = asyncio.Semaphore(concurrency)
        self._client: httpx.AsyncClient | None = None
        self.total_calls = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost_usd = 0.0

    async def __aenter__(self) -> OpenRouterJudge:
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(90.0, connect=15.0),
            limits=httpx.Limits(
                max_connections=self.concurrency + 16,
                max_keepalive_connections=self.concurrency,
            ),
        )
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self.total_calls > 0:
            record_spend(
                tag=self.tag,
                model=self.actual_model,
                calls=self.total_calls,
                input_tokens=self.total_input_tokens,
                output_tokens=self.total_output_tokens,
                cost_usd=self.total_cost_usd,
                root=self.root,
            )
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def _judge_one_with_model(
        self,
        state: str,
        questions: dict[str, dict[str, Any]],
    ) -> tuple[dict[str, dict[str, Any]], str]:
        assert self._client is not None, "Use `async with OpenRouterJudge(...)`"
        if self.mode == "chat":
            payload: dict[str, Any] = {
                "model": self.model,
                "messages": _build_chat_messages(state, questions),
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "max_tokens": 512,
            }
        else:
            payload = {
                "model": self.model,
                "state": state,
                "questions": _to_decisions_questions(questions),
            }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/soumyarupsarkar/penance",
            "X-Title": "penance-eval-judge",
        }
        last_err: Exception | None = None
        async with self._sem:
            for attempt in range(self.retries + 1):
                if self._base_spend + self.total_cost_usd >= self.budget_cap_usd:
                    raise BudgetCapExceededError(
                        f"OpenRouter judge spend cap reached mid-batch: "
                        f"${self._base_spend + self.total_cost_usd:.4f} >= ${self.budget_cap_usd:.2f}"
                    )
                try:
                    resp = await self._client.post(self.url, headers=headers, json=payload)
                    if resp.status_code in (429, 500, 502, 503, 504):
                        raise httpx.HTTPStatusError(
                            f"HTTP {resp.status_code}", request=resp.request, response=resp
                        )
                    resp.raise_for_status()
                    body = resp.json()
                    if "error" in body:
                        raise RuntimeError(
                            f"OpenRouter error: {body['error'].get('message', 'unknown')}"
                        )
                    call_model = str(body["model"]) if body.get("model") else self.model
                    self.actual_model = call_model
                    usage = body.get("usage") or {}
                    it = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
                    ot = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
                    cost = float(usage.get("cost") or 0.0)
                    self.total_calls += 1
                    self.total_input_tokens += it
                    self.total_output_tokens += ot
                    self.total_cost_usd += cost

                    if self.mode == "chat":
                        choices = body.get("choices") or []
                        if not choices:
                            raise ValueError("missing choices in chat completion response")
                        content = str((choices[0].get("message") or {}).get("content") or "")
                        return _from_chat_answers(_extract_json_object(content), questions), call_model

                    raw_answers = body.get("answers")
                    if not isinstance(raw_answers, dict):
                        raise ValueError("missing answers dict in decisions response")
                    return _from_decisions_answers(raw_answers, questions), call_model
                except BudgetCapExceededError:
                    raise
                except Exception as exc:
                    last_err = exc
                    if attempt < self.retries:
                        delay = min(15.0, (0.5 * (2**attempt)) + random.uniform(0.0, 0.4))
                        await asyncio.sleep(delay)
                    else:
                        break
        raise RuntimeError(
            f"judge_one failed after retries: {type(last_err).__name__}: {str(last_err)[:200]}"
        )

    async def judge_one(
        self,
        state: str,
        questions: dict[str, dict[str, Any]],
    ) -> dict[str, dict[str, Any]]:
        answers, _ = await self._judge_one_with_model(state, questions)
        return answers

    async def judge_batch(
        self,
        states: dict[str, str],
        questions: dict[str, dict[str, Any]],
    ) -> dict[str, dict[str, Any]]:
        async def _one(k: str, s: str) -> tuple[str, dict[str, Any]]:
            try:
                ans, call_model = await self._judge_one_with_model(s, questions)
                return k, {"ok": True, "answers": ans, "model": call_model}
            except Exception as exc:
                return k, {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:200]}"}

        pairs = await asyncio.gather(*[_one(k, s) for k, s in states.items()])
        return dict(pairs)
