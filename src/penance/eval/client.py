"""Model-agnostic async OpenAI-compatible chat client for evaluation & rollout harvesting.

Works with TensorFold, vLLM, SGLang, llama.cpp, Ollama, or hosted OpenAI-compatible servers.
Preserves separate reasoning/thinking and visible text channels plus native tool_calls.
"""

from __future__ import annotations

import asyncio
import json
import random
from dataclasses import dataclass, field
from typing import Any

import httpx


@dataclass
class ChatResult:
    content: str
    reasoning: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str = "stop"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    raw_usage: dict[str, Any] = field(default_factory=dict)

    @property
    def truncated(self) -> bool:
        return self.finish_reason == "length"

    def format_transcript(self, messages: list[dict[str, Any]]) -> str:
        """Format full conversation including thinking & visible channels for judges."""
        parts: list[str] = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content") or ""
            parts.append(f"<|message_{role}|>\n{content}\n<|end_message|>")
        asst_parts: list[str] = ["<|message_model|>"]
        if self.reasoning:
            asst_parts.append(f"<|content_thinking|>{self.reasoning}<|end_message|>")
        if self.content:
            asst_parts.append(f"<|content_text|>{self.content}<|end_message|>")
        for tc in self.tool_calls:
            fn = tc.get("function") or {}
            asst_parts.append(
                f"<|content_invoke_tool_json|>{json.dumps(fn, ensure_ascii=False)}<|end_message|>"
            )
        parts.append("".join(asst_parts))
        return "\n".join(parts)


class AsyncChatClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str = "EMPTY",
        concurrency: int = 8,
        timeout_s: float = 900.0,
        retries: int = 4,
        reasoning_effort: str | float | None = "medium",
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.concurrency = concurrency
        self.timeout_s = timeout_s
        self.retries = retries
        self.reasoning_effort = reasoning_effort
        self._sem = asyncio.Semaphore(concurrency)
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> AsyncChatClient:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            headers=headers,
            timeout=httpx.Timeout(self.timeout_s, connect=15.0),
            limits=httpx.Limits(
                max_connections=self.concurrency + 8,
                max_keepalive_connections=self.concurrency,
            ),
        )
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def verify_ready(self) -> list[str]:
        assert self._client is not None
        resp = await self._client.get("/models")
        resp.raise_for_status()
        data = resp.json().get("data") or []
        return [str(item.get("id")) for item in data]

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        top_p: float | None = None,
        max_tokens: int = 2048,
        reasoning_effort: str | float | None = "__DEFAULT__",
    ) -> ChatResult:
        assert self._client is not None, "Use `async with AsyncChatClient(...)`"
        eff = self.reasoning_effort if reasoning_effort == "__DEFAULT__" else reasoning_effort
        norm_messages = [
            (
                {**m, "tool_call_id": f"call_{i}"}
                if m.get("role") == "tool" and not m.get("tool_call_id")
                else m
            )
            for i, m in enumerate(messages)
        ]
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": norm_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if top_p is not None:
            payload["top_p"] = top_p
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if eff is not None:
            if isinstance(eff, str):
                payload["reasoning_effort"] = eff
            else:
                payload["chat_template_kwargs"] = {"reasoning_effort": float(eff)}

        last_err: Exception | None = None
        async with self._sem:
            for attempt in range(self.retries + 1):
                try:
                    resp = await self._client.post("/chat/completions", json=payload)
                    if resp.status_code in (429, 500, 502, 503, 504):
                        raise httpx.HTTPStatusError(
                            f"HTTP {resp.status_code}", request=resp.request, response=resp
                        )
                    resp.raise_for_status()
                    body = resp.json()
                    choice = body["choices"][0]
                    msg = choice.get("message") or {}
                    content = msg.get("content") or ""
                    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
                    tool_calls = msg.get("tool_calls") or []
                    usage = body.get("usage") or {}
                    return ChatResult(
                        content=str(content),
                        reasoning=str(reasoning),
                        tool_calls=list(tool_calls),
                        finish_reason=str(choice.get("finish_reason") or "stop"),
                        prompt_tokens=int(usage.get("prompt_tokens") or 0),
                        completion_tokens=int(usage.get("completion_tokens") or 0),
                        raw_usage=usage,
                    )
                except Exception as exc:
                    last_err = exc
                    if attempt < self.retries:
                        delay = min(15.0, (0.5 * (2**attempt)) + random.uniform(0.0, 0.3))
                        await asyncio.sleep(delay)
                    else:
                        break
        raise RuntimeError(
            f"chat request failed after retries: {type(last_err).__name__}: {str(last_err)[:240]}"
        )
