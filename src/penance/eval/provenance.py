"""Shared evaluation provenance helpers (checkpoint identity, input digests, cache metadata checks)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import Any

import httpx


def normalize_base_url(base_url: str) -> str:
    return base_url.strip().rstrip("/")


def extract_checkpoint_identity(models_payload: Any, model: str) -> str | None:
    """Extract optional checkpoint/adapter identity from an OpenAI ``/models`` response."""
    if not isinstance(models_payload, dict):
        return None
    data = models_payload.get("data")
    if not isinstance(data, list) or not data:
        return None
    entry: dict[str, Any] | None = None
    for item in data:
        if isinstance(item, dict) and item.get("id") == model:
            entry = item
            break
    if entry is None and len(data) == 1 and isinstance(data[0], dict):
        entry = data[0]
    if entry is None:
        return None
    for key in ("checkpoint_identity", "adapter_digest", "checkpoint_sha256"):
        val = entry.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    root = entry.get("root")
    if isinstance(root, str) and root.strip() and root.strip() != model:
        return root.strip()
    return None


def resolve_checkpoint_identity(
    base_url: str,
    model: str,
    *,
    explicit: str | None = None,
    api_key: str = "EMPTY",
    require_reachable: bool = False,
    timeout: float | None = None,
) -> str | None:
    """Resolve checkpoint identity from explicit argument or ``GET {base_url}/models``.

    - If ``explicit`` is a non-empty string, returns it directly (while still verifying
      ``/models`` reachability when ``require_reachable=True``).
    - Otherwise probes ``GET {base_url}/models`` and extracts an optional identity field.
    - When ``require_reachable=False`` (e.g. cached/re-judge runs or unit tests without a
      live HTTP server), unreachable endpoints return ``None`` rather than raising.
    """
    explicit_clean = explicit.strip() if isinstance(explicit, str) and explicit.strip() else None
    if explicit_clean is not None and not require_reachable:
        return explicit_clean

    norm_base_url = normalize_base_url(base_url)
    headers: dict[str, str] = {}
    if api_key and api_key != "EMPTY":
        headers["Authorization"] = f"Bearer {api_key}"
    eff_timeout = float(timeout if timeout is not None else (10.0 if require_reachable else 3.0))

    try:
        resp = httpx.get(f"{norm_base_url}/models", headers=headers or None, timeout=eff_timeout)
        resp.raise_for_status()
        try:
            payload = resp.json()
        except Exception:
            payload = None
    except Exception:
        if require_reachable:
            raise
        return explicit_clean

    if explicit_clean is not None:
        return explicit_clean
    return extract_checkpoint_identity(payload, model)


def compute_inputs_sha256(items: Sequence[Any]) -> str:
    """Deterministic SHA-256 digest of the selected benchmark input records/prompts."""
    payload = json.dumps(list(items), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def find_meta_mismatches(
    cached_meta: dict[str, Any],
    expected_meta: dict[str, Any],
) -> dict[str, tuple[Any, Any]]:
    """Compare cached vs expected metadata symmetrically, including ``checkpoint_identity``.

    Checking ``checkpoint_identity`` unconditionally (even if omitted from ``expected_meta``)
    ensures that omitting ``--checkpoint-identity`` on a follow-up invocation cannot silently
    bypass a previously recorded checkpoint identity.
    """
    keys = set(expected_meta.keys()) | {"checkpoint_identity"}
    return {
        k: (cached_meta.get(k), expected_meta.get(k))
        for k in sorted(keys)
        if cached_meta.get(k) != expected_meta.get(k)
    }
