"""Shared evaluation provenance helpers (checkpoint identity, input digests, cache metadata checks)."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import subprocess
import tempfile
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import httpx

_GENERIC_MOUNT_NAMES = frozenset(
    {"model", "models", "weights", "checkpoint", "checkpoints", "base", "hf", "mnt", "data", ""}
)


def get_git_revision(repo_dir: Path) -> dict[str, Any] | None:
    """Return ``{'commit': ..., 'dirty': bool}`` for a git repository, or ``None`` if unavailable."""
    try:
        head = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(repo_dir), "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout
        return {"commit": head, "dirty": bool(status.strip())}
    except Exception:
        return None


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


def read_jsonl_with_sha256(path: Path) -> tuple[list[dict[str, Any]], str]:
    """Read raw bytes once, returning ``(parsed_rows, sha256_hex)`` from the exact same snapshot."""
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    text = raw.decode("utf-8")
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    return rows, digest


def write_jsonl_with_sha256(path: Path, rows: Sequence[dict[str, Any]]) -> str:
    """Atomically write JSONL rows and return the SHA-256 hex digest of the exact written bytes."""
    text = "\n".join(json.dumps(r) for r in rows) + "\n"
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    atomic_write_text(path, text)
    return digest


@contextlib.contextmanager
def exclusive_dir_lock(out_dir: Path, lock_name: str = ".eval.lock") -> Iterator[None]:
    """Acquire a non-blocking exclusive advisory lock on ``out_dir / lock_name``.

    Prevents concurrent evaluation processes targeting the same ``--name`` / ``--out-dir``
    from interleaving transcript writes, metadata commits, or judge-cache updates.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_path = out_dir / lock_name
    with lock_path.open("a+", encoding="utf-8") as fh:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                f"Another evaluation process is already writing to {out_dir} (lock: {lock_path}). "
                "Wait for it to finish or use a distinct --name/--out-dir."
            ) from exc
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def normalize_base_url(base_url: str) -> str:
    return base_url.strip().rstrip("/")


def _is_generic_root_hint(root: str) -> bool:
    cleaned = root.strip().rstrip("/")
    if not cleaned:
        return True
    p = Path(cleaned)
    if p.name.lower() in _GENERIC_MOUNT_NAMES:
        return True
    # Bare single-segment container mount paths (e.g. "/model", "/ckpt") are hints, not checkpoint identities
    if cleaned.startswith("/") and len(p.parts) <= 2:
        return True
    return False


def extract_checkpoint_identity(models_payload: Any, model: str) -> str | None:
    """Extract verifiable checkpoint/adapter identity from an OpenAI ``/models`` response.

    - Rejects mismatched singleton model IDs (e.g., server exposes only ``stock`` when ``blackfrost``
      was requested) instead of silently attributing another model's identity.
    - Treats generic container mount paths (e.g. ``/model``, ``/weights``) as non-verifiable hints.
    """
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
    if entry is None:
        if len(data) == 1 and isinstance(data[0], dict):
            served_id = data[0].get("id")
            if isinstance(served_id, str) and served_id.strip() and served_id.strip() != model:
                raise ValueError(
                    f"Endpoint /models serves singleton model {served_id!r}, which does not match "
                    f"requested --model {model!r}"
                )
        return None
    for key in ("checkpoint_identity", "adapter_digest", "checkpoint_sha256"):
        val = entry.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    root = entry.get("root")
    if isinstance(root, str) and root.strip() and root.strip() != model and not _is_generic_root_hint(root):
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

    # Always validate model identity against any fetched /models payload (even when explicit
    # checkpoint_identity is supplied or probe_models=False) so a singleton mismatch fails loud.
    discovered = extract_checkpoint_identity(payload, model)
    if explicit_clean is not None or not probe_models:
        return explicit_clean
    return discovered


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
