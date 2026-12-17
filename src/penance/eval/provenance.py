"""Shared evaluation provenance helpers (checkpoint identity, input digests, cache metadata checks)."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx


def atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text to ``path`` via fsync + rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file on disk."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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
    probe_models: bool = True,
    timeout: float | None = None,
) -> str | None:
    """Resolve checkpoint identity from explicit argument or ``GET {base_url}/models``.

    - If ``explicit`` is a non-empty string, returns it directly (while still verifying
      ``/models`` reachability when ``require_reachable=True``).
    - If ``probe_models=False`` (e.g. already resolved once at suite level, including an
      explicit unresolved ``None``), avoids re-discovering a different identity while still
      verifying ``/models`` reachability when ``require_reachable=True``.
    - When ``require_reachable=False``, unreachable endpoints return ``None`` rather than raising.
    """
    explicit_clean = explicit.strip() if isinstance(explicit, str) and explicit.strip() else None
    if not require_reachable and (explicit_clean is not None or not probe_models):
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

    if explicit_clean is not None or not probe_models:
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
