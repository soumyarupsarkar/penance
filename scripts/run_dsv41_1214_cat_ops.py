#!/usr/bin/env python3
"""TP2 DeepSeek-V4.1-Flash-1214 CAT operations helper for Mia's v1214 TensorFold recipe.

Supports:
  - ``dump``:      Run lockstep TP2 ``tf-dsv41 cat-dump`` across head & worker over dual-rail
                   RoCEv2, staging immutable snapshots of manifest/adapter/rank-secret per run,
                   supervising both ranks concurrently, and writing dump-time ``producer.json``
                   using pure Python stdlib (no torch/numpy host dependency required).
  - ``train-ddp``: Run 2-node RoCE DDP CAT-LoRA training via ``penance.train.cat_dsv41_trainer``
                   with a read-only HTTP boundary-cache server bound to the private QSFP head IP.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import functools
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import inspect
import json
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Iterator

DEFAULT_RECIPE_DIR = Path(
    os.environ.get(
        "CATPT_RECIPE_DIR",
        str(Path(__file__).resolve().parents[2] / "DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks"),
    )
)
PRODUCER_FORMAT = "catpt-dump-producer-v2"
LOGITS_SUFFIX = ".logits.safetensors"
CATPT_SAMPLE_FORMAT = "catpt-safetensors-v3"


def _env_or_none(name: str) -> str | None:
    val = os.environ.get(name)
    if val is None:
        return None
    stripped = val.strip()
    return stripped or None


def _env_int_or_none(name: str) -> int | None:
    val = _env_or_none(name)
    if val is None:
        return None
    try:
        return int(val)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name}={val!r} must be an integer") from exc


def _load_mia_recipe_config(
    recipe_dir: Path | None,
    *,
    detect_link: bool = False,
    worker_override: str | None = None,
    derisked_override: bool | None = None,
    model_dir_override: str | None = None,
    worker_model_dir_override: str | None = None,
    strip_env_model_dir: bool = False,
) -> dict[str, Any]:
    """Read cluster and path settings from Mia's ``scripts/config.sh`` (and optional ``nodes.sh`` ``detect_link``)."""
    if recipe_dir is None:
        return {}
    cfg_sh = recipe_dir / "scripts" / "config.sh"
    if not cfg_sh.is_file():
        return {}

    nodes_sh = recipe_dir / "scripts" / "nodes.sh"
    want_link = bool(detect_link and nodes_sh.is_file())
    bash_lines = [
        "set -euo pipefail",
        f"cd {shlex.quote(str(recipe_dir))}",
        "source scripts/config.sh",
    ]
    if worker_override:
        bash_lines.append(f"WORKER={shlex.quote(worker_override)}")
    if want_link:
        bash_lines += [
            "source scripts/nodes.sh",
            "if [[ -n \"${WORKER:-}\" ]]; then",
            "  check_workers >/dev/null 2>&1 || true",
            "  detect_link >/dev/null 2>&1 || true",
            "fi",
        ]
    bash_lines.append(
        "python3 -c 'import json, os; "
        "keys = [\"DERISKED\", \"WORKER\", \"MASTER_ADDR\", \"LINK_HEAD_ADDR_1\", \"HEAD_DEV\", \"WORKER_DEV\", "
        "\"HEAD_HCAS\", \"WORKER_HCAS\", \"HEAD_GID\", \"WORKER_GID\", \"SOCKET_IFNAME\", "
        "\"IMAGE\", \"MODEL_DIR\", \"WORKER_MODEL_DIR\", \"HEAD_ENGRAM_DIR\", \"WORKER_ENGRAM_DIR\", "
        "\"ASSETS_DIR\", \"WORKER_ASSETS_DIR\", \"PREPARED_DIR\", \"WORKER_PREPARED_DIR\", \"STATE_DIR\"]; "
        "print(json.dumps({k: os.environ.get(k, \"\") for k in keys}))'"
    )
    export_lines = [
        'export DERISKED="${DERISKED:-}" WORKER="${WORKER:-}" MASTER_ADDR="${MASTER_ADDR:-}" SOCKET_IFNAME="${SOCKET_IFNAME:-}"',
        'export LINK_HEAD_ADDR_1="${LINK_HEAD_ADDR[1]:-}"',
        'export HEAD_DEV="${NODE_DEV[0]:-${HEAD_DEV:-}}" WORKER_DEV="${NODE_DEV[1]:-${WORKER_DEV:-}}"',
        'export HEAD_HCAS="${NODE_HCAS[0]:-${HEAD_HCAS:-}}" WORKER_HCAS="${NODE_HCAS[1]:-${WORKER_HCAS:-}}"',
        'export HEAD_GID="${NODE_GID[0]:-${HEAD_GID:-}}" WORKER_GID="${NODE_GID[1]:-${WORKER_GID:-}}"',
        'export IMAGE="${IMAGE:-}" MODEL_DIR="${MODEL_DIR:-}" WORKER_MODEL_DIR="${WORKER_MODEL_DIR:-}"',
        'export HEAD_ENGRAM_DIR="${HEAD_ENGRAM_DIR:-}" WORKER_ENGRAM_DIR="${WORKER_ENGRAM_DIR:-}"',
        'export ASSETS_DIR="${ASSETS_DIR:-}" WORKER_ASSETS_DIR="${WORKER_ASSETS_DIR:-}"',
        'export PREPARED_DIR="${PREPARED_DIR:-}" WORKER_PREPARED_DIR="${WORKER_PREPARED_DIR:-}"',
        'export STATE_DIR="${STATE_DIR:-}"',
    ]
    script = "\n".join(bash_lines[:-1] + export_lines + [bash_lines[-1]])
    sub_env = dict(os.environ)
    if strip_env_model_dir:
        sub_env.pop("MODEL_DIR", None)
        sub_env.pop("MODEL_NAME", None)
    if derisked_override is not None:
        sub_env["DERISKED"] = "1" if derisked_override else "0"
    if model_dir_override is not None:
        sub_env["MODEL_DIR"] = model_dir_override
        sub_env.pop("MODEL_NAME", None)
    if worker_model_dir_override is not None:
        sub_env["WORKER_MODEL_DIR"] = worker_model_dir_override
    proc = subprocess.run(
        ["bash", "-c", script],
        check=False,
        capture_output=True,
        text=True,
        env=sub_env,
        timeout=30,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise ValueError(f"Mia scripts/config.sh failed in {recipe_dir}: {err}")
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        return {}
    try:
        parsed = json.loads(lines[-1])
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _resolve_cluster_settings(
    args: argparse.Namespace,
    *,
    require_dump_paths: bool = False,
    allow_link_detection: bool = True,
) -> dict[str, Any]:
    """Resolve portable 2-node cluster settings with precedence: CLI > CATPT_* env > Mia recipe config."""
    raw_recipe = getattr(args, "recipe_dir", None)
    recipe_dir = Path(raw_recipe).expanduser().resolve() if raw_recipe else None

    cli_worker = getattr(args, "worker", None)
    cli_head_ip = getattr(args, "head_ip", None)
    cli_hcas = getattr(args, "hcas", None)
    cli_iface = getattr(args, "iface", None)
    cli_gid = getattr(args, "gid", None)
    cli_worker_hcas = getattr(args, "worker_hcas", None)
    cli_worker_iface = getattr(args, "worker_iface", None)
    cli_worker_gid = getattr(args, "worker_gid", None)

    worker_pre = cli_worker or _env_or_none("CATPT_WORKER")
    head_ip_pre = cli_head_ip or _env_or_none("CATPT_HEAD_IP")
    hcas_pre = cli_hcas or _env_or_none("CATPT_HCAS")
    iface_pre = cli_iface or _env_or_none("CATPT_IFACE")
    gid_pre = cli_gid if cli_gid is not None else _env_int_or_none("CATPT_GID")
    worker_hcas_pre = cli_worker_hcas or _env_or_none("CATPT_WORKER_HCAS")
    worker_iface_pre = cli_worker_iface or _env_or_none("CATPT_WORKER_IFACE")
    worker_gid_pre = cli_worker_gid if cli_worker_gid is not None else _env_int_or_none("CATPT_WORKER_GID")

    need_link = allow_link_detection and any(
        v is None for v in (head_ip_pre, hcas_pre, iface_pre, gid_pre, worker_hcas_pre, worker_iface_pre, worker_gid_pre)
    )
    cli_derisked = getattr(args, "derisked", None)
    cli_model_dir = getattr(args, "model_dir", None)
    cli_worker_model_dir = getattr(args, "worker_model_dir", None)
    env_model_dir = _env_or_none("MODEL_DIR")
    dsv41_env_model_dir = _env_or_none("DSV41_MODEL_DIR")

    # Resolve the effective checkpoint BEFORE sourcing Mia's scripts/config.sh so Mia
    # computes WORKER_MODEL_DIR, ASSETS_DIR, WORKER_ASSETS_DIR, PREPARED_DIR, and
    # WORKER_PREPARED_DIR consistently from the effective MODEL_DIR.
    # When --stock / --derisked is passed without --model-dir, strip any inherited shell
    # MODEL_DIR while sourcing Mia's config so Mia resolves the requested variant cleanly,
    # then validate against any exported MODEL_DIR / DSV41_MODEL_DIR for explicit conflicts.
    strip_env_model = cli_derisked is not None and cli_model_dir is None
    mia = _load_mia_recipe_config(
        recipe_dir,
        detect_link=need_link,
        worker_override=worker_pre,
        derisked_override=cli_derisked,
        model_dir_override=cli_model_dir,
        worker_model_dir_override=cli_worker_model_dir,
        strip_env_model_dir=strip_env_model,
    )

    def _mia(key: str) -> str | None:
        v = str(mia.get(key) or "").strip()
        return v or None

    def _mia_int(key: str) -> int | None:
        v = _mia(key)
        if v is None:
            return None
        try:
            return int(v)
        except ValueError:
            return None

    worker = worker_pre or _mia("WORKER")
    head_ip = head_ip_pre or _mia("LINK_HEAD_ADDR_1") or _mia("MASTER_ADDR")
    hcas = hcas_pre or _mia("HEAD_HCAS")
    iface = iface_pre or _mia("HEAD_DEV") or _mia("SOCKET_IFNAME")
    gid = gid_pre if gid_pre is not None else _mia_int("HEAD_GID")
    worker_hcas = worker_hcas_pre or _mia("WORKER_HCAS") or hcas
    worker_iface = worker_iface_pre or _mia("WORKER_DEV") or iface
    worker_gid = worker_gid_pre if worker_gid_pre is not None else (_mia_int("WORKER_GID") if _mia_int("WORKER_GID") is not None else gid)

    mia_model_dir = _mia("MODEL_DIR")
    mia_worker_model_dir = _mia("WORKER_MODEL_DIR")
    eff_derisked_str = _mia("DERISKED")
    if eff_derisked_str is None and cli_derisked is not None:
        eff_derisked_str = "1" if cli_derisked else "0"
    elif eff_derisked_str is None and _env_or_none("DERISKED") in ("0", "1"):
        eff_derisked_str = _env_or_none("DERISKED")
    eff_derisked_bool: bool | None = (
        True if eff_derisked_str == "1" else (False if eff_derisked_str == "0" else None)
    )

    if cli_model_dir is None and mia_model_dir:
        norm_mia_dir = str(Path(mia_model_dir).expanduser().resolve(strict=False))
        if strip_env_model and env_model_dir:
            norm_env_model_dir = str(Path(env_model_dir).expanduser().resolve(strict=False))
            if norm_env_model_dir != norm_mia_dir:
                flag = "--derisked" if cli_derisked else "--stock"
                raise ValueError(
                    f"Conflicting checkpoint settings: {flag} selected DERISKED={eff_derisked_str or 'unset'} "
                    f"(Mia MODEL_DIR={mia_model_dir}), but environment MODEL_DIR={env_model_dir} points elsewhere. "
                    "Unset MODEL_DIR/DSV41_MODEL_DIR or pass --model-dir explicitly."
                )
        if dsv41_env_model_dir:
            norm_dsv41_dir = str(Path(dsv41_env_model_dir).expanduser().resolve(strict=False))
            if norm_dsv41_dir != norm_mia_dir:
                raise ValueError(
                    f"DSV41_MODEL_DIR ({dsv41_env_model_dir}) does not match Mia's resolved MODEL_DIR "
                    f"({mia_model_dir}, DERISKED={eff_derisked_str or 'unset'}). "
                    "Export DERISKED=1 and MODEL_DIR consistently (or pass --derisked / --stock / --model-dir explicitly) "
                    "to prevent dumping or training against the wrong checkpoint."
                )

    model_dir = cli_model_dir or mia_model_dir or dsv41_env_model_dir
    worker_model_dir = cli_worker_model_dir or mia_worker_model_dir

    # Validate BOTH resolved head & worker model destinations against effective DERISKED
    # across CLI, environment, and saved scripts/local.sh/.env paths before any sync or dump.
    def _classify_basename(path_str: str) -> str | None:
        upper = Path(os.path.normpath(os.path.expanduser(path_str))).name.upper()
        if "DERISKED" in upper or "BLACKFROST" in upper:
            return "derisked"
        if "STOCK" in upper or "DEEPSEEK-V4.1-FLASH-1214" in upper:
            return "stock"
        return None

    def _classify_model_variants(path_str: str, *, resolve_local: bool = True) -> set[str]:
        variants: set[str] = set()
        lex_v = _classify_basename(path_str)
        if lex_v is not None:
            variants.add(lex_v)
        if resolve_local:
            res_str = str(Path(path_str).expanduser().resolve(strict=False))
            res_v = _classify_basename(res_str)
            if res_v is not None:
                variants.add(res_v)
        return variants

    explicit_derisked = (cli_derisked is not None) or (_env_or_none("DERISKED") in ("0", "1"))
    if eff_derisked_bool is not None:
        for label, target_dir, was_cli, is_local in (
            ("MODEL_DIR", model_dir, cli_model_dir is not None, True),
            ("WORKER_MODEL_DIR", worker_model_dir, cli_worker_model_dir is not None, False),
        ):
            if not target_dir:
                continue
            if was_cli and not explicit_derisked:
                continue
            variants = _classify_model_variants(target_dir, resolve_local=is_local)
            if eff_derisked_bool is False and "derisked" in variants:
                raise ValueError(
                    f"Conflicting checkpoint settings: DERISKED=0 (stock) resolved DERISKED "
                    f"{label}={target_dir} (likely from CLI, environment, or saved in scripts/local.sh/.env). "
                    f"Remove {label} from scripts/local.sh/.env or set matching checkpoint flags explicitly."
                )
            if eff_derisked_bool is True and "stock" in variants:
                raise ValueError(
                    f"Conflicting checkpoint settings: DERISKED=1 (Blackfrost) resolved stock "
                    f"{label}={target_dir} (likely from CLI, environment, or saved in scripts/local.sh/.env). "
                    f"Remove {label} from scripts/local.sh/.env or set a separate DERISKED path before any sync."
                )
    if model_dir and worker_model_dir:
        head_vs = _classify_model_variants(model_dir, resolve_local=True)
        worker_vs = _classify_model_variants(worker_model_dir, resolve_local=False)
        if len(head_vs) == 1 and len(worker_vs) == 1 and head_vs != worker_vs:
            raise ValueError(
                f"Conflicting checkpoint settings: head MODEL_DIR ({model_dir}, {next(iter(head_vs))}) "
                f"disagrees with WORKER_MODEL_DIR ({worker_model_dir}, {next(iter(worker_vs))})."
            )
    derisked_val = eff_derisked_str
    image = getattr(args, "image", None) or _mia("IMAGE")
    engram_dir = getattr(args, "engram_dir", None) or _mia("HEAD_ENGRAM_DIR")
    worker_engram_dir = getattr(args, "worker_engram_dir", None) or _mia("WORKER_ENGRAM_DIR")
    assets_dir = getattr(args, "assets_dir", None) or _mia("ASSETS_DIR")
    worker_assets_dir = getattr(args, "worker_assets_dir", None) or _mia("WORKER_ASSETS_DIR")
    prepared_dir = getattr(args, "prepared_dir", None) or _mia("PREPARED_DIR")
    worker_prepared_dir = getattr(args, "worker_prepared_dir", None) or _mia("WORKER_PREPARED_DIR")
    state_dir = _mia("STATE_DIR") or str(Path.home() / ".local/state/dsv41-tensorfold")
    rank_secret_file = (
        getattr(args, "rank_secret_file", None)
        or _env_or_none("CATPT_RANK_SECRET_FILE")
        or str(Path(state_dir) / "rank-secret")
    )

    missing: list[str] = []
    if not worker:
        missing.append("--worker / CATPT_WORKER (or Mia scripts/local.sh WORKER)")
    if not head_ip:
        missing.append("--head-ip / CATPT_HEAD_IP (or Mia nodes.sh detect_link / MASTER_ADDR)")
    if not hcas:
        missing.append("--hcas / CATPT_HCAS (or Mia nodes.sh detect_link)")
    if not iface:
        missing.append("--iface / CATPT_IFACE (or Mia nodes.sh detect_link / SOCKET_IFNAME)")
    if gid is None:
        missing.append("--gid / CATPT_GID (or Mia nodes.sh detect_link)")
    if not model_dir:
        missing.append("--model-dir (or Mia config.sh MODEL_DIR)")
    if not image:
        missing.append("--image (or Mia config.sh IMAGE)")
    if require_dump_paths:
        if not engram_dir:
            missing.append("--engram-dir (or Mia config.sh HEAD_ENGRAM_DIR)")
        if not assets_dir:
            missing.append("--assets-dir (or Mia config.sh ASSETS_DIR)")
    if missing:
        raise ValueError(
            "Missing required 2-node cluster configuration (no machine-specific defaults are assumed): "
            + "; ".join(missing)
            + ". Configure Mia's scripts/local.sh (and pass --recipe-dir) or supply explicit flags/CATPT_* env vars."
        )

    return {
        "recipe_dir": str(recipe_dir) if recipe_dir else None,
        "derisked": derisked_val,
        "worker": worker,
        "head_ip": head_ip,
        "hcas": hcas,
        "iface": iface,
        "gid": int(gid),
        "worker_hcas": worker_hcas,
        "worker_iface": worker_iface,
        "worker_gid": int(worker_gid) if worker_gid is not None else int(gid),
        "model_dir": model_dir,
        "worker_model_dir": worker_model_dir,
        "image": image,
        "engram_dir": engram_dir,
        "worker_engram_dir": worker_engram_dir,
        "assets_dir": assets_dir,
        "worker_assets_dir": worker_assets_dir,
        "prepared_dir": prepared_dir,
        "worker_prepared_dir": worker_prepared_dir,
        "rank_secret_file": rank_secret_file,
    }

SSH_BASE = [
    "ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
    "-o", "StrictHostKeyChecking=yes", "-o", "UpdateHostKeys=no",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_name, 0o644)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _is_catpt_safetensors_file(path: Path) -> bool:
    """Return True iff ``path`` is a safetensors file tagged with ``catpt_format == catpt-safetensors-v3``."""
    try:
        with path.open("rb") as fh:
            raw_len = fh.read(8)
            if len(raw_len) != 8:
                return False
            hdr_len = struct.unpack("<Q", raw_len)[0]
            if hdr_len <= 0 or hdr_len > (16 << 20):
                return False
            hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
        if not isinstance(hdr, dict):
            return False
        meta = hdr.get("__metadata__")
        return isinstance(meta, dict) and meta.get("catpt_format") == CATPT_SAMPLE_FORMAT
    except Exception:
        return False


def _weights_fingerprint_stdlib(model_dir: Path) -> str | None:
    """Exact stdlib mirror of ``penance.data.rollouts._weights_fingerprint``."""
    shards = sorted(model_dir.glob("*.safetensors"))
    if not shards:
        return None
    h = hashlib.sha256()
    for p in shards:
        st = p.stat()
        h.update(f"{p.name}:{st.st_size}:".encode())
        with p.open("rb") as f:
            hdr_bytes = f.read(8)
            if len(hdr_bytes) < 8:
                continue
            hdr_len = struct.unpack("<Q", hdr_bytes)[0]
            h.update(hdr_bytes)
            data_start = 8 + hdr_len
            data_len = max(0, st.st_size - data_start)
            if data_len <= 65536:
                f.seek(data_start)
                h.update(f.read(data_len))
            else:
                step = (data_len - 4096) // 15
                for i in range(16):
                    f.seek(data_start + i * step)
                    h.update(f.read(4096))
    return h.hexdigest()


def portable_checkpoint_provenance_stdlib(model_dir: Path) -> dict[str, Any] | None:
    """Exact stdlib mirror of ``penance.train.prepare_dsv41_cat.portable_checkpoint_provenance``."""
    if not model_dir.is_dir():
        return None
    info: dict[str, Any] = {}
    cfg = model_dir / "config.json"
    if cfg.is_file():
        info["config_sha256"] = _sha256_file(cfg)
    idx = model_dir / "model.safetensors.index.json"
    if idx.is_file():
        info["index_sha256"] = _sha256_file(idx)
    tpl = model_dir / "chat_template.jinja"
    compat_tpl = model_dir / "tokenizer-compat" / "chat_template.jinja"
    if tpl.is_file():
        info["chat_template_sha256"] = _sha256_file(tpl)
    elif compat_tpl.is_file():
        info["chat_template_sha256"] = _sha256_file(compat_tpl)
    else:
        tok_cfg = model_dir / "tokenizer_config.json"
        if tok_cfg.is_file():
            try:
                raw_tpl = json.loads(tok_cfg.read_text(encoding="utf-8")).get("chat_template")
                if isinstance(raw_tpl, str) and raw_tpl:
                    info["chat_template_sha256"] = hashlib.sha256(raw_tpl.encode("utf-8")).hexdigest()
            except Exception:
                pass
    wfp = _weights_fingerprint_stdlib(model_dir)
    if wfp is not None:
        info["weights_fingerprint"] = wfp
    return info


_CACHED_CATPT_ADAPTER_MOD: dict[str, Any] = {}


def _resolve_catpt_src_with_origin(repo_root: Path, explicit: str | None = None) -> tuple[Path, str]:
    """Locate canonical un-vendored `catpt` parent directory (`catpt/__init__.py`) and record its origin.

    Resolution order:
      1. Explicit `--catpt-src` / `CATPT_SRC` / `CATPT_PKG`
      2. Installed `catpt` in the active Python environment
      3. Installed `catpt` in `repo_root/.venv`
      4. Sibling checkout `repo_root.parent/catpt/src` (emits a visible stderr notice)
    """

    def _normalize_candidate(p: Path) -> Path | None:
        resolved = p.resolve()
        if (resolved / "catpt" / "__init__.py").is_file():
            return resolved
        if resolved.name == "catpt" and (resolved / "__init__.py").is_file():
            return resolved.parent
        return None

    if explicit is None:
        explicit = os.environ.get("CATPT_SRC") or os.environ.get("CATPT_PKG") or None
    if explicit:
        norm = _normalize_candidate(Path(explicit))
        if norm is None:
            raise FileNotFoundError(
                f"--catpt-src {Path(explicit).resolve()} does not contain catpt/__init__.py (or __init__.py inside a catpt/ dir)"
            )
        return norm, "explicit"

    spec = importlib.util.find_spec("catpt")
    if spec is not None and spec.origin:
        norm = _normalize_candidate(Path(spec.origin).resolve().parent)
        if norm is not None:
            return norm, "installed_env"

    # Fallback when invoked with system python3 while `catpt` is pip-installed in repo `.venv`.
    # Always probe `.venv/bin/python` directly (do NOT compare resolved symlink targets against
    # the active interpreter, since venv binaries symlink to the base interpreter while using
    # `pyvenv.cfg` via argv[0]).
    venv_py = repo_root / ".venv" / "bin" / "python"
    if venv_py.is_file():
        try:
            probe = subprocess.run(
                [
                    str(venv_py),
                    "-c",
                    "import importlib.util, pathlib; s = importlib.util.find_spec('catpt'); "
                    "print(pathlib.Path(s.origin).resolve().parent.parent if (s and s.origin) else '')",
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
            )
            out = probe.stdout.strip()
            if probe.returncode == 0 and out:
                norm = _normalize_candidate(Path(out))
                if norm is not None:
                    return norm, "installed_venv"
        except Exception:
            pass

    sibling = _normalize_candidate(repo_root.parent / "catpt" / "src")
    if sibling is not None:
        print(
            f"[cat-ops] Using sibling catpt checkout at {sibling} "
            "(no installed catpt found in active env or .venv; pass --catpt-src to pin explicitly)",
            file=sys.stderr,
            flush=True,
        )
        return sibling, "sibling_checkout"

    raise FileNotFoundError(
        "Could not locate catpt package (checked active Python env, .venv, and sibling ../catpt/src); "
        "install via `pip install -e \".[catpt]\"` or pass --catpt-src /path/to/catpt/src"
    )


def _resolve_catpt_src_dir(repo_root: Path, explicit: str | None = None) -> Path:
    """Locate canonical un-vendored `catpt` parent directory (containing `catpt/__init__.py`) for Docker staging."""
    src_dir, _ = _resolve_catpt_src_with_origin(repo_root, explicit)
    return src_dir


def _load_shared_catpt_adapter_module(catpt_src: str | Path | None = None) -> Any:
    """Load the single shared pure-stdlib ``catpt.adapter`` validator without requiring torch."""
    import types

    repo_root = Path(__file__).resolve().parent.parent
    src_dir = _resolve_catpt_src_dir(repo_root, str(catpt_src) if catpt_src is not None else None)
    adapter_py = (src_dir / "catpt" / "adapter.py").resolve()
    if not adapter_py.is_file():
        raise FileNotFoundError(f"Shared catpt adapter module not found: {adapter_py}")
    cache_key = str(adapter_py)
    cached = _CACHED_CATPT_ADAPTER_MOD.get(cache_key)
    if cached is not None:
        return cached
    pkg_name = f"_catpt_stdlib_pkg_{hashlib.sha256(cache_key.encode('utf-8')).hexdigest()[:12]}"
    mod_name = f"{pkg_name}.adapter"
    pkg_mod = types.ModuleType(pkg_name)
    pkg_mod.__path__ = [str(adapter_py.parent)]  # type: ignore[attr-defined]
    spec = importlib.util.spec_from_file_location(mod_name, adapter_py)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load shared catpt adapter module from {adapter_py}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = pkg_mod
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(mod_name, None)
        sys.modules.pop(pkg_name, None)
        raise
    _CACHED_CATPT_ADAPTER_MOD[cache_key] = mod
    return mod


def peft_adapter_provenance_stdlib(
    adapter_dir: Path | None,
    *,
    catpt_src: str | Path | None = None,
) -> dict[str, Any] | None:
    """Validate and compute PEFT provenance via the shared pure-stdlib ``catpt.adapter`` module."""
    if adapter_dir is None:
        return None
    mod = _load_shared_catpt_adapter_module(catpt_src)
    return mod.compute_adapter_provenance(adapter_dir, allow_non_serving=False)


def _git_rev_info(repo_dir: Path | None, *, require_tracked_file: Path | None = None) -> dict[str, Any] | None:
    if repo_dir is None or not repo_dir.is_dir():
        return None
    try:
        if require_tracked_file is not None:
            trk = subprocess.run(
                ["git", "-C", str(repo_dir), "ls-files", "--error-unmatch", "--", str(require_tracked_file.resolve())],
                check=False,
                capture_output=True,
                text=True,
                timeout=5,
            )
            if trk.returncode != 0:
                return None
        sha_p = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if sha_p.returncode != 0:
            return None
        commit = sha_p.stdout.strip()
        if not commit:
            return None
        st_p = subprocess.run(
            ["git", "-C", str(repo_dir), "status", "--porcelain", "--untracked-files=no"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        dirty = bool(st_p.stdout.strip()) if st_p.returncode == 0 else None
        return {"commit": commit, "dirty": dirty}
    except Exception:
        return None


def _catpt_provenance_info(catpt_src_dir: Path, source_origin: str) -> dict[str, Any]:
    version: str | None = None
    init_py = catpt_src_dir / "catpt" / "__init__.py"
    if init_py.is_file():
        m = re.search(r'^__version__\s*=\s*["\']([^"\']+)["\']', init_py.read_text(encoding="utf-8"), re.MULTILINE)
        if m:
            version = m.group(1)
    # Only attach Git revision when catpt/__init__.py is actually tracked by that Git repo
    # (prevents non-editable installs under penance/.venv/site-packages from inheriting Penance's commit).
    git_info = (
        _git_rev_info(catpt_src_dir, require_tracked_file=init_py)
        or _git_rev_info(catpt_src_dir.parent, require_tracked_file=init_py)
    )
    direct_url: dict[str, Any] | None = None
    for dist_info in sorted(catpt_src_dir.glob("catpt-*.dist-info")):
        du_path = dist_info / "direct_url.json"
        if du_path.is_file():
            try:
                parsed_du = json.loads(du_path.read_text(encoding="utf-8"))
                if isinstance(parsed_du, dict):
                    direct_url = parsed_du
                    break
            except Exception:
                pass
    info: dict[str, Any] = {
        "source_origin": source_origin,
        "path": str(catpt_src_dir),
        "version": version,
        "git": git_info,
    }
    if direct_url is not None:
        info["direct_url"] = direct_url
    return info


def _docker_image_digest(worker: str, host: str, image_name: str) -> dict[str, Any]:
    try:
        proc = run_host(
            worker,
            host,
            ["docker", "image", "inspect", "--format", "{{.Id}}\t{{json .RepoDigests}}", image_name],
            check=False,
            timeout=15,
        )
        if proc.returncode == 0:
            line = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
            parts = line.split("\t", 1)
            img_id = parts[0].strip() or None
            repo_digests: list[str] = []
            if len(parts) == 2 and parts[1].strip():
                parsed = json.loads(parts[1])
                if isinstance(parsed, list):
                    repo_digests = [str(x) for x in parsed if isinstance(x, str)]
            return {"image": image_name, "id": img_id, "repo_digests": repo_digests}
    except Exception:
        pass
    return {"image": image_name, "id": None, "repo_digests": []}


def write_producer_metadata_stdlib(
    out_dir: Path,
    *,
    cut_layer: int,
    producer: str,
    checkpoint_provenance: dict[str, Any] | None,
    lora_overlay_provenance: dict[str, Any] | None,
    manifest_sha256: str,
    extra: dict[str, Any] | None = None,
    merge_existing_zig: bool = False,
) -> Path:
    """Stdlib-only writer producing (or verifying & enriching Zig's) ``catpt-dump-producer-v2`` metadata."""
    prod_path = out_dir / "producer.json"
    existing_zig: dict[str, Any] | None = None
    if prod_path.exists():
        if not merge_existing_zig:
            raise FileExistsError(f"{prod_path} already exists; refusing to overwrite dump-time producer provenance")
        parsed = json.loads(prod_path.read_text(encoding="utf-8"))
        if not isinstance(parsed, dict) or parsed.get("format") != PRODUCER_FORMAT:
            raise ValueError(
                f"Existing {prod_path} has unexpected format {parsed.get('format') if isinstance(parsed, dict) else type(parsed).__name__!r}; "
                f"expected {PRODUCER_FORMAT!r}"
            )
        if int(parsed.get("cut_layer", -1)) != int(cut_layer):
            raise ValueError(
                f"Zig producer.json cut_layer={parsed.get('cut_layer')!r} != expected {cut_layer}"
            )
        zig_msha = parsed.get("manifest_sha256")
        if zig_msha is not None and zig_msha != manifest_sha256:
            raise ValueError(
                f"Zig producer.json manifest_sha256={zig_msha!r} != expected {manifest_sha256!r}"
            )
        existing_zig = parsed

    scan_dirs = [d for d in (out_dir, out_dir / "samples") if d.is_dir()]
    boundaries: dict[str, tuple[Path, str]] = {}
    logits: dict[str, tuple[Path, str]] = {}
    for d in scan_dirs:
        for p in sorted(d.glob("*.safetensors")):
            name = p.name
            rel = p.relative_to(out_dir).as_posix()
            if name.endswith(LOGITS_SUFFIX):
                sid = name[: -len(LOGITS_SUFFIX)]
                if sid in logits:
                    raise ValueError(f"Duplicate logits safetensors for {sid!r}: {logits[sid][0]} and {p}")
                logits[sid] = (p, rel)
            else:
                sid = name[: -len(".safetensors")]
                if sid in boundaries:
                    raise ValueError(f"Duplicate boundary safetensors for {sid!r}: {boundaries[sid][0]} and {p}")
                boundaries[sid] = (p, rel)

    sample_files: dict[str, dict[str, Any]] = {}
    for sid in sorted(boundaries):
        p, rel = boundaries[sid]
        rec: dict[str, Any] = {
            "file": rel,
            "size": int(p.stat().st_size),
            "sha256": _sha256_file(p),
        }
        if sid in logits:
            lp, lrel = logits[sid]
            if lp.parent != p.parent:
                raise ValueError(f"Misplaced logits file for {sid!r}: {p} vs {lp}")
            rec["logits_file"] = lrel
            rec["logits_size"] = int(lp.stat().st_size)
            rec["logits_sha256"] = _sha256_file(lp)
        sample_files[sid] = rec

    logits_files: dict[str, dict[str, Any]] = {}
    for sid in sorted(logits):
        lp, lrel = logits[sid]
        logits_files[sid] = {
            "file": lrel,
            "size": int(lp.stat().st_size),
            "sha256": _sha256_file(lp),
        }

    if existing_zig is not None:
        zig_samples = existing_zig.get("sample_files") or {}
        if zig_samples != sample_files:
            raise ValueError(
                f"Zig producer.json sample_files disagree with on-disk .safetensors files in {out_dir}"
            )
        zig_logits = existing_zig.get("logits_files") or {}
        if zig_logits != logits_files:
            raise ValueError(
                f"Zig producer.json logits_files disagree with on-disk .logits.safetensors files in {out_dir}"
            )

    payload: dict[str, Any] = {
        "format": PRODUCER_FORMAT,
        "producer": str(existing_zig.get("producer") or producer) if existing_zig is not None else str(producer),
        "cut_layer": int(cut_layer),
        "boundary_spec": existing_zig.get("boundary_spec") if existing_zig is not None else None,
        "checkpoint_provenance": checkpoint_provenance,
        "overlay_provenance": None,
        "lora_overlay_provenance": lora_overlay_provenance,
        "manifest_sha256": manifest_sha256,
        "sample_files": sample_files,
    }
    if logits_files:
        payload["logits_files"] = logits_files
    if extra:
        payload["extra"] = dict(extra)
    _atomic_write_text(prod_path, json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return prod_path


def run_host(
    worker: str,
    host: str,
    cmd: list[str],
    *,
    check: bool = True,
    capture: bool = True,
    timeout: float | None = None,
    input_text: str | None = None,
) -> subprocess.CompletedProcess:
    full = [*SSH_BASE, worker, shlex.join(cmd)] if host == "worker" else cmd
    try:
        return subprocess.run(
            full,
            check=check,
            text=True,
            capture_output=capture,
            timeout=timeout,
            input=input_text,
        )
    except subprocess.TimeoutExpired:
        if check:
            raise
        return subprocess.CompletedProcess(full, returncode=124, stdout="", stderr="timeout")


def popen_host(worker: str, host: str, cmd: list[str]) -> subprocess.Popen:
    full = [*SSH_BASE, worker, shlex.join(cmd)] if host == "worker" else cmd
    return subprocess.Popen(full, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def _paths_overlap(a: Path, b: Path) -> bool:
    ar, br = a.resolve(), b.resolve()
    return ar == br or ar in br.parents or br in ar.parents


def _prepare_dump_output_dir(
    out_local: Path,
    *,
    protected_paths: list[Path],
    overwrite: bool = False,
) -> None:
    """Validate ``out_local`` safely and prevent deleting unrelated model/adapter files."""
    out_res = out_local.resolve()
    for prot in protected_paths:
        if _paths_overlap(out_res, prot):
            raise ValueError(f"Refusing to use --out-dir {out_res}: overlaps protected input path {prot.resolve()}")
    if out_local.is_symlink() or (out_res / "samples").is_symlink():
        raise ValueError(f"Refusing to dump into symlinked output or samples directory: {out_local}")

    for marker in ("config.json", "model.safetensors.index.json", "adapter_config.json", "adapter_model.safetensors"):
        if (out_res / marker).exists():
            raise FileExistsError(
                f"Refusing to dump into {out_res}: directory contains checkpoint/adapter file {marker!r}; "
                "use a dedicated boundary cache directory"
            )

    existing_meta = [p for p in (out_res / "manifest.json", out_res / "producer.json") if p.exists()]
    existing_cat_files: list[Path] = []
    foreign_safetensors: list[Path] = []
    for scan_dir in (out_res, out_res / "samples"):
        if scan_dir.is_dir():
            for pat in (
                "*.catbin", "*.catbin.*.tmp", "*.catbin.tmp",
                "*.logits.f32", "*.logits.f32.*.tmp", "*.logits.f32.tmp",
                "*.safetensors.tmp", "*.safetensors.*.tmp",
            ):
                existing_cat_files.extend(sorted(scan_dir.glob(pat)))
            for sf in sorted(scan_dir.glob("*.safetensors")):
                if _is_catpt_safetensors_file(sf):
                    existing_cat_files.append(sf)
                else:
                    foreign_safetensors.append(sf)

    if foreign_safetensors:
        raise FileExistsError(
            f"Refusing to dump into {out_res}: directory contains {len(foreign_safetensors)} "
            "non-catpt .safetensors file(s); use a dedicated boundary cache directory"
        )
    if (existing_meta or existing_cat_files) and not overwrite:
        raise FileExistsError(
            f"Dump output directory {out_res} already contains cache metadata or "
            f"{len(existing_cat_files)} sample file(s); pass --overwrite to clear cached boundary outputs "
            "before dumping or use a fresh --out-dir"
        )
    if overwrite:
        for p in existing_meta:
            p.unlink(missing_ok=True)
        for p in existing_cat_files:
            p.unlink(missing_ok=True)
    out_res.mkdir(parents=True, exist_ok=True)


_RECOGNIZED_ADAPTER_FILES = frozenset(
    {"adapter_config.json", "adapter_model.safetensors", "catpt_config.json"}
)
_RECOGNIZED_ADAPTER_TMP_RE = re.compile(
    r"^\.(?:adapter_config\.json|adapter_model\.safetensors|catpt_config\.json)\..*\.tmp$"
)


def _is_verified_cat_adapter_dir(path: Path) -> bool:
    """Return True iff ``path`` contains only positively identified CAT-LoRA PEFT adapter files."""
    if not path.is_dir() or path.is_symlink():
        return False
    cfg_path = path / "adapter_config.json"
    weights_path = path / "adapter_model.safetensors"
    if not cfg_path.is_file() or cfg_path.is_symlink() or not weights_path.is_file() or weights_path.is_symlink():
        return False
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(cfg, dict) or cfg.get("peft_type") != "LORA":
            return False
    except Exception:
        return False
    for entry in path.iterdir():
        if entry.is_symlink() or not entry.is_file():
            return False
        if entry.name not in _RECOGNIZED_ADAPTER_FILES and not _RECOGNIZED_ADAPTER_TMP_RE.fullmatch(entry.name):
            return False
    return True


_MANAGED_TRAIN_SCALAR_FILES = ("metrics.jsonl", "train_summary.json", "parity_step0.json", "post_train_parity.json")


def _is_internal_train_scratch(name: str) -> bool:
    return (
        name == ".train_out.lock"
        or name.startswith(".train_stage_")
        or name.startswith(".train_backup_")
        or name.startswith(".cat_run_")
    )


@contextlib.contextmanager
def _exclusive_output_lock(out_local: Path) -> Iterator[None]:
    """Serialize publication to ``out_local`` using a non-blocking exclusive flock."""
    out_res = out_local.resolve()
    out_res.parent.mkdir(parents=True, exist_ok=True)
    lock_path = out_res.parent / f".{out_res.name}.train.lock"
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                f"Another training process is already writing/promoting {out_res} (lock: {lock_path})"
            ) from exc
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _validate_train_output_dir(
    out_local: Path,
    *,
    protected_paths: list[Path],
    overwrite: bool = False,
) -> list[Path]:
    """Validate ``out_local`` WITHOUT deleting anything yet; return verified adapter dirs eligible for replacement."""
    out_res = out_local.resolve()
    for prot in protected_paths:
        if _paths_overlap(out_res, prot):
            raise ValueError(f"Refusing to use --out-dir {out_res}: overlaps protected input path {prot.resolve()}")
    if out_local.is_symlink():
        raise ValueError(f"Refusing to train into symlinked output directory: {out_local}")

    adapter_dirs_to_clear: list[Path] = []
    visible_entries = [p for p in out_res.iterdir() if not _is_internal_train_scratch(p.name)] if out_res.exists() else []
    if visible_entries:
        if not overwrite:
            raise FileExistsError(
                f"Training output directory {out_res} is non-empty; pass --overwrite or choose a fresh --out-dir"
            )
        final_dir = out_res / "final"
        if final_dir.exists() or final_dir.is_symlink():
            if not _is_verified_cat_adapter_dir(final_dir):
                raise FileExistsError(
                    f"Refusing to --overwrite {out_res}: {final_dir} is not a verified CAT-LoRA PEFT adapter directory "
                    "(contains unexpected files or lacks valid PEFT adapter_config.json + adapter_model.safetensors). "
                    "Remove it manually or choose a fresh --out-dir."
                )
            adapter_dirs_to_clear.append(final_dir)
        for step_dir in sorted(out_res.glob("step_*")):
            if re.fullmatch(r"step_\d+", step_dir.name):
                if not _is_verified_cat_adapter_dir(step_dir):
                    raise FileExistsError(
                        f"Refusing to --overwrite {out_res}: {step_dir} is not a verified CAT-LoRA PEFT adapter directory. "
                        "Remove it manually or choose a fresh --out-dir."
                    )
                adapter_dirs_to_clear.append(step_dir)
    return adapter_dirs_to_clear


def _prepare_train_output_dir(
    out_local: Path,
    *,
    protected_paths: list[Path],
    overwrite: bool = False,
) -> None:
    """Validate ``out_local`` and safely clear positively identified training artifacts on ``--overwrite``."""
    adapter_dirs_to_clear = _validate_train_output_dir(
        out_local,
        protected_paths=protected_paths,
        overwrite=overwrite,
    )
    out_res = out_local.resolve()
    if out_res.exists() and overwrite:
        for fname in _MANAGED_TRAIN_SCALAR_FILES:
            p = out_res / fname
            if p.is_file() or p.is_symlink():
                p.unlink(missing_ok=True)
        for adir in adapter_dirs_to_clear:
            shutil.rmtree(adir)
    out_res.mkdir(parents=True, exist_ok=True)


def _promote_staged_train_outputs(
    stage_dir: Path,
    out_local: Path,
    *,
    protected_paths: list[Path],
    overwrite: bool = False,
) -> None:
    """Transactionally promote completed training outputs from ``stage_dir`` into ``out_local`` with full rollback on error."""
    if not (stage_dir / "train_summary.json").is_file():
        raise RuntimeError(f"Staged training run missing train_summary.json: {stage_dir}")
    staged_final = stage_dir / "final"
    if not _is_verified_cat_adapter_dir(staged_final):
        raise RuntimeError(f"Staged training run missing verified PEFT final/ adapter: {staged_final}")

    with _exclusive_output_lock(out_local):
        adapter_dirs_to_clear = _validate_train_output_dir(
            out_local, protected_paths=protected_paths, overwrite=overwrite
        )
        out_res = out_local.resolve()
        out_res.mkdir(parents=True, exist_ok=True)

        # Back up ALL prior managed files/dirs on the SAME filesystem before replacing anything,
        # and retain every backup until the entire promotion succeeds so any error rolls back cleanly.
        backup_dir = Path(tempfile.mkdtemp(dir=str(out_res), prefix=f".train_backup_{os.getpid()}_"))
        backed_up: list[tuple[Path, Path]] = []
        promoted: list[tuple[Path, Path]] = []
        try:
            staged_entries = sorted(
                (p for p in stage_dir.iterdir() if not p.name.startswith(".")),
                key=lambda p: (p.name == "train_summary.json", p.name),
            )
            names_to_backup: set[str] = {p.name for p in staged_entries}
            if overwrite:
                names_to_backup.update(_MANAGED_TRAIN_SCALAR_FILES)
                names_to_backup.update(adir.name for adir in adapter_dirs_to_clear)

            for name in sorted(names_to_backup):
                dst = out_res / name
                if dst.exists() or dst.is_symlink():
                    bkp = backup_dir / name
                    os.replace(dst, bkp)
                    backed_up.append((dst, bkp))

            for src in staged_entries:
                dst = out_res / src.name
                os.replace(src, dst)
                promoted.append((dst, src))
        except BaseException:
            for dst, src in reversed(promoted):
                try:
                    if dst.exists() or dst.is_symlink():
                        os.replace(dst, src)
                except OSError:
                    pass
            for dst, bkp in reversed(backed_up):
                try:
                    if bkp.exists() or bkp.is_symlink():
                        os.replace(bkp, dst)
                except OSError:
                    pass
            raise
        else:
            shutil.rmtree(backup_dir, ignore_errors=True)
        finally:
            if backup_dir.exists() and not any(backup_dir.iterdir()):
                backup_dir.rmdir()


def _build_worker_checkpoint_probe_script() -> str:
    """Build a standalone multiline Python script reusing head's exact stdlib provenance helpers."""
    return (
        "\n\n".join(
            [
                "from __future__ import annotations",
                (
                    "import hashlib\n"
                    "import json\n"
                    "import struct\n"
                    "import sys\n"
                    "from pathlib import Path\n"
                    "from typing import Any"
                ),
                inspect.getsource(_sha256_file).rstrip(),
                inspect.getsource(_weights_fingerprint_stdlib).rstrip(),
                inspect.getsource(portable_checkpoint_provenance_stdlib).rstrip(),
                (
                    "_p = Path(sys.argv[1])\n"
                    "_prov = portable_checkpoint_provenance_stdlib(_p)\n"
                    "if isinstance(_prov, dict):\n"
                    "    _prov['_resolved_path'] = str(_p.resolve(strict=False))\n"
                    "print(json.dumps(_prov))"
                ),
            ]
        )
        + "\n"
    )


def _verify_worker_checkpoint_provenance(
    worker: str,
    model_worker: str,
    head_ckpt_prov: dict[str, Any] | None,
    *,
    expected_derisked: bool | None = None,
) -> None:
    """Verify worker's full checkpoint provenance and resolved variant target match head before dumping/training."""
    if not head_ckpt_prov:
        raise ValueError("Head checkpoint provenance is missing; cannot verify worker checkpoint")
    probe_script = _build_worker_checkpoint_probe_script()
    proc = run_host(
        worker,
        "worker",
        ["python3", "-", model_worker],
        timeout=60,
        input_text=probe_script,
    )
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError(f"Failed to read checkpoint provenance on worker {worker}:{model_worker}")
    worker_prov = json.loads(lines[-1])
    if not isinstance(worker_prov, dict):
        raise ValueError(
            f"Worker checkpoint directory missing or unreadable on {worker}:{model_worker}"
        )
    resolved_worker_path = worker_prov.get("_resolved_path")
    if expected_derisked is not None and isinstance(resolved_worker_path, str) and resolved_worker_path:
        upper = Path(os.path.normpath(resolved_worker_path)).name.upper()
        if expected_derisked is False and ("DERISKED" in upper or "BLACKFROST" in upper):
            raise ValueError(
                f"Worker checkpoint target resolves to DERISKED path ({worker}:{resolved_worker_path}) under DERISKED=0 (stock)"
            )
        if expected_derisked is True and (
            "STOCK" in upper
            or ("DEEPSEEK-V4.1-FLASH-1214" in upper and "DERISKED" not in upper and "BLACKFROST" not in upper)
        ):
            raise ValueError(
                f"Worker checkpoint target resolves to stock path ({worker}:{resolved_worker_path}) under DERISKED=1 (Blackfrost)"
            )
    keys = ("config_sha256", "index_sha256", "chat_template_sha256", "weights_fingerprint")
    mismatches = {}
    for key in keys:
        head_val = head_ckpt_prov.get(key)
        worker_val = worker_prov.get(key)
        if head_val != worker_val:
            mismatches[key] = (head_val, worker_val)
    if mismatches:
        raise ValueError(
            f"Head and worker checkpoint fingerprints do not match ({worker}:{model_worker}): {mismatches}. "
            "Ensure both Sparks point to the identical EXL3 checkpoint before dumping."
        )


def _run_two_rank_containers(
    worker: str,
    procs: dict[str, subprocess.Popen],
    cnames: dict[str, str],
    *,
    tag: str,
    r1_echo_substrings: tuple[str, ...] = ("Traceback", "Error", "FAIL", "error"),
    inactivity_timeout_s: float = 1800.0,
    peer_grace_s: float = 120.0,
    expected_r1_finished_seqs: int | None = None,
) -> None:
    """Supervise head and worker containers concurrently with bounded waits and hang recovery."""
    r0_lines: list[str] = []
    r1_lines: list[str] = []
    rc: dict[str, int | None] = {"head": None, "worker": None}
    done_ts: dict[str, float | None] = {"head": None, "worker": None}
    killed: set[str] = set()
    last_activity = [time.monotonic()]
    lock = threading.Lock()

    def _kill_host(target_host: str) -> None:
        with lock:
            if target_host in killed:
                return
            killed.add(target_host)
        run_host(worker, target_host, ["docker", "rm", "-f", cnames[target_host]], check=False, timeout=15)
        try:
            procs[target_host].terminate()
        except OSError:
            pass
        try:
            procs[target_host].wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                procs[target_host].kill()
            except OSError:
                pass

    def _drain(host: str) -> None:
        p = procs[host]
        assert p.stdout is not None
        try:
            for ln in p.stdout:
                with lock:
                    last_activity[0] = time.monotonic()
                if host == "head":
                    print(f"[r0] {ln}", end="", flush=True)
                    txt0 = ln.rstrip("\n")
                    with lock:
                        r0_lines.append(txt0)
                        if len(r0_lines) > 80:
                            del r0_lines[:-80]
                else:
                    txt = ln.rstrip("\n")
                    with lock:
                        r1_lines.append(txt)
                        if len(r1_lines) > 80:
                            del r1_lines[:-80]
                    if any(sub in txt for sub in r1_echo_substrings):
                        print(f"[r1] {txt}", flush=True)
        finally:
            code = p.wait()
            with lock:
                rc[host] = code
                done_ts[host] = time.monotonic()

    t0 = threading.Thread(target=_drain, args=("head",), daemon=True)
    t1 = threading.Thread(target=_drain, args=("worker",), daemon=True)
    t0.start()
    t1.start()

    timed_out_reason: str | None = None
    while t0.is_alive() or t1.is_alive():
        time.sleep(0.25)
        now = time.monotonic()
        with lock:
            h_rc, w_rc = rc["head"], rc["worker"]
            h_done, w_done = done_ts["head"], done_ts["worker"]
            idle_s = now - last_activity[0]

        if h_rc is not None and h_rc != 0 and w_rc is None:
            print(f"[{tag}] head exited with rc={h_rc}; terminating surviving worker container", flush=True)
            _kill_host("worker")
        elif w_rc is not None and w_rc != 0 and h_rc is None:
            print(f"[{tag}] worker exited with rc={w_rc}; terminating surviving head container", flush=True)
            _kill_host("head")
        elif h_rc == 0 and w_rc is None and h_done is not None and (now - h_done) > peer_grace_s:
            timed_out_reason = f"worker stayed alive >{peer_grace_s:.0f}s after head exited 0"
            print(f"[{tag}] {timed_out_reason}; terminating worker", flush=True)
            _kill_host("worker")
        elif w_rc == 0 and h_rc is None and w_done is not None and (now - w_done) > peer_grace_s:
            timed_out_reason = f"head stayed alive >{peer_grace_s:.0f}s after worker exited 0"
            print(f"[{tag}] {timed_out_reason}; terminating head", flush=True)
            _kill_host("head")
        elif inactivity_timeout_s > 0 and idle_s > inactivity_timeout_s:
            timed_out_reason = f"no output from either rank for >{inactivity_timeout_s:.0f}s"
            print(f"[{tag}] {timed_out_reason}; terminating both ranks", flush=True)
            _kill_host("worker")
            _kill_host("head")

        with lock:
            if len(killed) >= 2 or (timed_out_reason is not None and not (t0.is_alive() and t1.is_alive())):
                break

    t0.join(timeout=15)
    t1.join(timeout=15)
    if t0.is_alive():
        _kill_host("head")
        t0.join(timeout=5)
    if t1.is_alive():
        _kill_host("worker")
        t1.join(timeout=5)

    # TensorFold's TP fail-fast watchdog exits whichever rank tears down a few milliseconds later
    # with code 70 once the peer closes the fate channel during clean model.deinit(). Only accept
    # rc=70 when the peer exited 0 AND BOTH ranks explicitly printed {"rank": R, "finished": true, "seqs": N}.
    def _saw_clean_finish(lines: list[str], want_rank: int, want_seqs: int) -> bool:
        for line in reversed(lines):
            if '"finished"' not in line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if (
                isinstance(rec, dict)
                and rec.get("rank") == want_rank
                and rec.get("finished") is True
                and rec.get("seqs") == want_seqs
            ):
                return True
        return False

    clean_teardown_rc70 = False
    if (
        expected_r1_finished_seqs is not None
        and timed_out_reason is None
        and {rc["head"], rc["worker"]} == {0, 70}
        and _saw_clean_finish(r0_lines, 0, expected_r1_finished_seqs)
        and _saw_clean_finish(r1_lines, 1, expected_r1_finished_seqs)
    ):
        clean_teardown_rc70 = True
        print(
            f"[{tag}] both ranks completed all {expected_r1_finished_seqs} seqs cleanly before TP fate-channel teardown "
            f"(rank0={rc['head']}, rank1={rc['worker']})",
            flush=True,
        )

    failed = (rc["head"] != 0 or rc["worker"] != 0) and not clean_teardown_rc70
    if r1_lines and (failed or timed_out_reason is not None):
        for line in r1_lines[-20:]:
            print(f"[r1] {line}", flush=True)
    if timed_out_reason is not None:
        raise TimeoutError(f"{tag} aborted: {timed_out_reason} (rank0={rc['head']}, rank1={rc['worker']})")
    if failed:
        raise RuntimeError(f"{tag} failed: rank0={rc['head']}, rank1={rc['worker']}")


def cmd_dump(args: argparse.Namespace) -> None:
    cluster = _resolve_cluster_settings(args, require_dump_paths=True)
    manifest_local = Path(args.manifest).resolve()
    if not manifest_local.is_file():
        raise FileNotFoundError(f"Dump manifest not found: {manifest_local}")
    model_local = Path(cluster["model_dir"]).resolve()
    assets_local = Path(cluster["assets_dir"]).resolve()
    engram_local = Path(cluster["engram_dir"]).resolve()
    if not model_local.is_dir():
        raise FileNotFoundError(f"Model directory not found: {model_local}")
    if not assets_local.is_dir():
        raise FileNotFoundError(f"Assets directory not found: {assets_local}")
    if not engram_local.is_dir():
        raise FileNotFoundError(f"Engram directory not found: {engram_local}")

    lora_src: Path | None = None
    protected = [model_local, assets_local, engram_local, manifest_local.parent]
    prepared_local = str(Path(cluster["prepared_dir"]).resolve()) if cluster["prepared_dir"] else None
    if prepared_local is not None:
        protected.append(Path(prepared_local))
    if args.lora_overlay:
        lora_src = Path(args.lora_overlay).resolve()
        if not lora_src.is_dir():
            raise ValueError(f"--lora-overlay must be a PEFT adapter directory, got: {lora_src}")
        # Validate PEFT adapter strictly BEFORE touching or clearing --out-dir.
        peft_adapter_provenance_stdlib(lora_src, catpt_src=getattr(args, "catpt_src", None))
        protected.append(lora_src)

    local_secret_src = Path(cluster["rank_secret_file"]).expanduser().resolve()
    if not local_secret_src.is_file() or local_secret_src.stat().st_size == 0:
        raise FileNotFoundError(f"Rank secret file missing: {local_secret_src}")

    # Validate checkpoint provenance on BOTH ranks BEFORE any destructive --overwrite cleanup of --out-dir.
    ckpt_prov = portable_checkpoint_provenance_stdlib(model_local)

    worker = cluster["worker"]
    worker_home = run_host(worker, "worker", ["bash", "-lc", "printf %s \"$HOME\""]).stdout.strip()
    head_home = str(Path.home())

    def _expand_worker_path(raw: str | None, fallback: str | None) -> str | None:
        val = raw or fallback
        if val is None:
            return None
        return val.replace("$HOME", worker_home).replace("${HOME}", worker_home)

    model_worker = _expand_worker_path(cluster["worker_model_dir"], str(model_local).replace(head_home, worker_home, 1))
    assert model_worker is not None
    eff_derisked_bool = True if cluster["derisked"] == "1" else (False if cluster["derisked"] == "0" else None)
    _verify_worker_checkpoint_provenance(worker, model_worker, ckpt_prov, expected_derisked=eff_derisked_bool)

    out_raw = Path(args.out_dir)
    _prepare_dump_output_dir(out_raw, protected_paths=protected, overwrite=bool(args.overwrite))
    out_local = out_raw.resolve()

    assets_worker = _expand_worker_path(cluster["worker_assets_dir"], str(assets_local).replace(head_home, worker_home, 1))
    engram_worker = _expand_worker_path(
        cluster["worker_engram_dir"],
        f"{worker_home}/.cache/dsv41-tensorfold/{engram_local.name.replace('-r0', '-r1')}",
    )
    prepared_worker = _expand_worker_path(
        cluster["worker_prepared_dir"],
        prepared_local.replace(head_home, worker_home, 1) if prepared_local else None,
    )

    run_id = f"{os.getpid()}_{int(time.time())}"
    head_stage: Path | None = None
    worker_stage: str | None = None
    cnames = {
        "head": f"dsv41-1214-cat-dump-r0-{run_id}",
        "worker": f"dsv41-1214-cat-dump-r1-{run_id}",
    }

    procs: dict[str, subprocess.Popen] = {}
    try:
        head_stage = Path(tempfile.mkdtemp(prefix=f"dsv41_1214_cat_head_{run_id}_"))
        os.chmod(head_stage, 0o700)

        # Stage immutable snapshots locally (head) and remotely (worker)
        staged_manifest_head = head_stage / "manifest.jsonl"
        shutil.copy2(manifest_local, staged_manifest_head)
        manifest_sha = _sha256_file(staged_manifest_head)

        staged_secret_head = head_stage / "rank-secret"
        shutil.copy2(local_secret_src, staged_secret_head)
        os.chmod(staged_secret_head, 0o600)

        staged_lora_head: Path | None = None
        lora_prov: dict[str, Any] | None = None
        if lora_src is not None:
            staged_lora_head = head_stage / "lora-overlay"
            staged_lora_head.mkdir(mode=0o755)
            for fname in ("adapter_config.json", "adapter_model.safetensors"):
                dst_f = staged_lora_head / fname
                shutil.copy2(lora_src / fname, dst_f)
                os.chmod(dst_f, 0o644)
            if (lora_src / "catpt_config.json").is_file():
                dst_sc = staged_lora_head / "catpt_config.json"
                shutil.copy2(lora_src / "catpt_config.json", dst_sc)
                os.chmod(dst_sc, 0o644)
            lora_prov = peft_adapter_provenance_stdlib(
                staged_lora_head, catpt_src=getattr(args, "catpt_src", None)
            )

        worker_stage = run_host(
            worker,
            "worker",
            ["mktemp", "-d", f"/tmp/dsv41_1214_cat_worker_{run_id}.XXXXXX"],
        ).stdout.strip()
        if not worker_stage or not worker_stage.startswith("/tmp/dsv41_1214_cat_worker_"):
            raise RuntimeError(f"Unexpected worker staging directory from mktemp: {worker_stage!r}")
        run_host(worker, "worker", ["chmod", "700", worker_stage])
        subprocess.run(["scp", "-q", "-o", "BatchMode=yes", str(staged_manifest_head), f"{worker}:{worker_stage}/manifest.jsonl"], check=True)
        subprocess.run(["scp", "-q", "-o", "BatchMode=yes", str(staged_secret_head), f"{worker}:{worker_stage}/rank-secret"], check=True)
        run_host(worker, "worker", ["chmod", "600", f"{worker_stage}/rank-secret"])

        worker_lora: str | None = None
        if staged_lora_head is not None and lora_prov is not None:
            worker_lora = f"{worker_stage}/lora-overlay"
            run_host(worker, "worker", ["mkdir", "-p", worker_lora])
            run_host(worker, "worker", ["chmod", "755", worker_lora])
            for fp in sorted(staged_lora_head.iterdir()):
                subprocess.run(["scp", "-q", "-o", "BatchMode=yes", str(fp), f"{worker}:{worker_lora}/{fp.name}"], check=True)
                run_host(worker, "worker", ["chmod", "644", f"{worker_lora}/{fp.name}"])
            w_shas = run_host(
                worker,
                "worker",
                ["sha256sum", f"{worker_lora}/adapter_config.json", f"{worker_lora}/adapter_model.safetensors"],
            ).stdout.strip().splitlines()
            if (
                len(w_shas) != 2
                or w_shas[0].split()[0] != lora_prov["config_sha256"]
                or w_shas[1].split()[0] != lora_prov["weights_sha256"]
            ):
                raise RuntimeError("Worker staged PEFT LoRA SHA-256 verification failed")

        seccomp_local = Path(cluster["recipe_dir"]) / "scripts/seccomp-io-uring.json" if cluster["recipe_dir"] else Path("/nonexistent")
        seccomp_worker = f"{worker_stage}/seccomp-io-uring.json"
        use_seccomp = seccomp_local.is_file() and seccomp_local.stat().st_size > 0
        if use_seccomp:
            subprocess.run(["scp", "-q", "-o", "BatchMode=yes", str(seccomp_local), f"{worker}:{seccomp_worker}"], check=True)

        head_ip = cluster["head_ip"]
        head_hcas = cluster["hcas"]
        head_iface = cluster["iface"]
        head_gid = cluster["gid"]
        worker_hcas = cluster["worker_hcas"]
        worker_iface = cluster["worker_iface"]
        worker_gid = cluster["worker_gid"]
        image_name = cluster["image"]

        for host, rank, mdir, edir, adir, pdir, secf, mpath, lora_p, scpath, hcas, iface, gid in (
            ("head", 0, str(model_local), str(engram_local), str(assets_local), prepared_local, str(staged_secret_head), str(staged_manifest_head), str(staged_lora_head) if staged_lora_head else None, str(seccomp_local), head_hcas, head_iface, head_gid),
            ("worker", 1, model_worker, engram_worker, assets_worker, prepared_worker, f"{worker_stage}/rank-secret", f"{worker_stage}/manifest.jsonl", worker_lora, seccomp_worker, worker_hcas, worker_iface, worker_gid),
        ):
            env = {
                "TF_EXPERIMENTAL": "deepseek",
                "TF_TP_WORLD": "2",
                "TF_TP_RANK": str(rank),
                "TF_TP_MASTER": head_ip,
                "TF_TP_PORT": str(args.master_port),
                "TF_TP_DEVICE": "0",
                "TF_TP_ROCE_HCA": hcas,
                "TF_TP_KERNEL_IMAGE": "/opt/tensorfold/share/tp_mailbox.fatbin",
                "TF_TP_MAILBOX_MAX_KB": "1024",
                "TF_TP_PLAN_LINK": "rdma",
                "TF_TP_PLAN_PIN": "auto",
                "TF_TP_PLAN_TIMEOUT": "1800",
                "TF_TP_ROCE_FAST": "1",
                "TF_TP_ROCE_POLLERS": "1",
                "TF_TP_ROCE_STAGGER_NS": "150",
                "TF_COMM_BACKEND": "roce",
                "TF_RANK_SECRET_FILE": "/run/secrets/rank-secret",
                "TF_DSV41_ASSETS": "/assets",
                "TF_DSV41_ENGRAM_DIR": "/engram",
                "TF_DSV41_CONTEXT": "4096",
                "TF_DSV41_POOL_TOKENS": str(args.pool_tokens),
                "TF_DSV41_KV_SPLIT": "0",
                "TF_DSV41_SLOTS": "1",
                "TF_DSV41_DRAFTS": "0",
                "TF_DSV41_GRAPHS": "0",
                "TF_DSV41_SESSIONS": "0",
                "TF_DSV41_OWN_PREFILL": "1",
                "TF_DSV41_PREFILL": "full",
                "TF_DSV41_PF_DENSE": "fused",
                "TF_DSV41_PF_DENSE_FP8": "1" if args.pf_dense_fp8 else "0",
                "TF_DSV41_GM_V2": "1",
                "TF_DSV41_GM_V3": "1",
                "TF_DSV41_FLOAT_LINEAR": "1",
                "TF_DSV41_FORMS_INPLACE": "1",
                "TF_DSV41_ENGRAM_WKV_SHARD": "1",
                "TF_DSV41_ENGRAM_GATE": "1",
                "TF_DSV41_ENGRAM_WARM": "1",
                "TF_DSV41_ENGRAM_CACHE": "524288",
                "TF_DSV41_INDEX_BOUND": "1",
                "TF_DSV41_SHORT_IDX_SKIP": "1",
                "TF_DSV41_STREAM_RB": "2",
                "TF_DSV41_R1": "1",
                "TF_DSV41_FLOOR_GIB": "5",
                "TF_DSV41_FLOOR_HARD_GIB": "4",
                "NCCL_IB_DISABLE": "0",
                "NCCL_NET": "IB",
                "NCCL_IB_HCA": hcas,
                "NCCL_IB_GID_INDEX": str(gid),
                "NCCL_SOCKET_IFNAME": iface,
                "NCCL_CUMEM_ENABLE": "0",
                "NCCL_CUMEM_HOST_ENABLE": "0",
                "HF_HUB_OFFLINE": "1",
            }
            if pdir:
                env["TF_DSV41_PREPARED"] = "/prepared"
                env["TF_DSV41_PREPARED_WRITE"] = "0"
            if lora_p:
                env["TF_DS_LORA_OVERLAY"] = "/lora-overlay"

            dargs = [
                "docker", "run", "--rm", "--init", "--name", cnames[host],
                "--gpus", "all", "--ipc=host", "--network", "host",
                "--ulimit", "memlock=-1", "--ulimit", "stack=67108864",
                "--cap-add", "IPC_LOCK", "--device", "/dev/infiniband",
            ]
            if use_seccomp:
                dargs += ["--security-opt", f"seccomp={scpath}"]
            dargs += [
                "-v", f"{mdir}:/model:ro",
                "-v", f"{edir}:/engram:ro",
                "-v", f"{adir}:/assets:ro",
                "-v", f"{secf}:/run/secrets/rank-secret:ro",
                "-v", f"{mpath}:/cat/manifest.jsonl:ro",
            ]
            if pdir:
                dargs += ["-v", f"{pdir}:/prepared:ro"]
            if lora_p:
                dargs += ["-v", f"{lora_p}:/lora-overlay:ro"]
            if rank == 0:
                dargs += ["-v", f"{out_local}:/cat/out"]
            for k, v in sorted(env.items()):
                dargs += ["-e", f"{k}={v}"]
            dargs += [
                image_name,
                "tf-dsv41", "cat-dump", "/model", "/assets",
                "--cut-layer", str(args.cut_layer),
                "--manifest", "/cat/manifest.jsonl",
            ]
            if rank == 0:
                dargs += ["--out-dir", "/cat/out"]
            procs[host] = popen_host(worker, host, dargs)

        n_manifest_seqs = sum(
            1 for ln in staged_manifest_head.read_text(encoding="utf-8").splitlines() if ln.strip()
        )
        _run_two_rank_containers(
            worker,
            procs,
            cnames,
            tag="cat-dump",
            r1_echo_substrings=('"finished": true', "Traceback", "Error", "FAIL", "error"),
            inactivity_timeout_s=float(args.inactivity_timeout),
            expected_r1_finished_seqs=n_manifest_seqs,
        )

        repo_root = Path(__file__).resolve().parent.parent
        catpt_info: dict[str, Any] | None = None
        try:
            csrc, corig = _resolve_catpt_src_with_origin(repo_root, getattr(args, "catpt_src", None))
            catpt_info = _catpt_provenance_info(csrc, corig)
        except Exception:
            catpt_info = None
        head_img_info = _docker_image_digest(worker, "head", image_name)
        worker_img_info = _docker_image_digest(worker, "worker", image_name)
        if head_img_info["id"] and worker_img_info["id"] and head_img_info["id"] != worker_img_info["id"]:
            print(
                f"[dump] WARNING: head and worker Docker image IDs differ for {image_name}: "
                f"head={head_img_info['id']}, worker={worker_img_info['id']}",
                file=sys.stderr,
                flush=True,
            )

        prod_path = write_producer_metadata_stdlib(
            out_local,
            cut_layer=int(args.cut_layer),
            producer="penance-run_dsv41_1214_cat_ops",
            checkpoint_provenance=ckpt_prov,
            lora_overlay_provenance=lora_prov,
            manifest_sha256=manifest_sha,
            merge_existing_zig=True,
            extra={
                "image": image_name,
                "pf_dense_fp8": bool(args.pf_dense_fp8),
                "pool_tokens": int(args.pool_tokens),
                "assets_dir": assets_local.name,
                "run_provenance": {
                    "penance_git": _git_rev_info(repo_root),
                    "mia_recipe_git": _git_rev_info(Path(cluster["recipe_dir"])) if cluster.get("recipe_dir") else None,
                    "catpt": catpt_info,
                    "head_image": head_img_info,
                    "worker_image": worker_img_info,
                    "cluster_topology": {
                        "derisked": cluster["derisked"],
                        "head_ip": head_ip,
                        "hcas": head_hcas,
                        "iface": head_iface,
                        "gid": head_gid,
                        "worker_hcas": worker_hcas,
                        "worker_iface": worker_iface,
                        "worker_gid": worker_gid,
                    },
                    "dump_settings": {
                        "cut_layer": int(args.cut_layer),
                        "pool_tokens": int(args.pool_tokens),
                        "pf_dense_fp8": bool(args.pf_dense_fp8),
                        "master_port": int(args.master_port),
                    },
                },
            },
        )
        print(f"[dump] Wrote dump-time producer metadata to {prod_path}", flush=True)
    finally:
        for host in ("worker", "head"):
            run_host(worker, host, ["docker", "rm", "-f", cnames[host]], check=False, timeout=15)
        if head_stage is not None:
            shutil.rmtree(head_stage, ignore_errors=True)
        if worker_stage is not None:
            run_host(worker, "worker", ["rm", "-rf", worker_stage], check=False, timeout=15)


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return


def cmd_train_ddp(args: argparse.Namespace) -> None:
    cluster = _resolve_cluster_settings(args, require_dump_paths=False)
    worker = cluster["worker"]
    repo_root = Path(__file__).resolve().parent.parent
    src_local = (repo_root / "src").resolve()
    catpt_src_local, catpt_origin = _resolve_catpt_src_with_origin(repo_root, getattr(args, "catpt_src", None))
    cache_local = Path(args.cache_dir).resolve()
    manifest_local = Path(args.examples_manifest).resolve()
    model_local = Path(cluster["model_dir"]).resolve()
    if not cache_local.is_dir():
        raise FileNotFoundError(f"Boundary cache directory not found: {cache_local}")
    if not manifest_local.is_file():
        raise FileNotFoundError(f"Examples manifest not found: {manifest_local}")
    if not model_local.is_dir():
        raise FileNotFoundError(f"Model directory not found: {model_local}")

    out_raw = Path(args.out_dir)
    protected_train = [model_local, cache_local, manifest_local.parent]
    # Validate --out-dir upfront WITHOUT deleting prior completed outputs; stage separately and promote only on success.
    _validate_train_output_dir(
        out_raw,
        protected_paths=protected_train,
        overwrite=bool(args.overwrite),
    )
    out_local = out_raw.resolve()

    ckpt_prov = portable_checkpoint_provenance_stdlib(model_local)
    worker_home = run_host(worker, "worker", ["bash", "-lc", "printf %s \"$HOME\""]).stdout.strip()
    head_home = str(Path.home())
    raw_model_worker = cluster["worker_model_dir"] or str(model_local).replace(head_home, worker_home, 1)
    model_worker = raw_model_worker.replace("$HOME", worker_home).replace("${HOME}", worker_home)
    eff_derisked_bool = True if cluster["derisked"] == "1" else (False if cluster["derisked"] == "0" else None)
    _verify_worker_checkpoint_provenance(worker, model_worker, ckpt_prov, expected_derisked=eff_derisked_bool)

    head_ip = cluster["head_ip"]
    http_port = int(args.cache_http_port)
    master_port = int(args.master_port)
    run_id = f"{os.getpid()}_{int(time.time())}"
    head_stage = Path(tempfile.mkdtemp(prefix=f"dsv41_1214_cat_train_r0_{run_id}_"))
    os.chmod(head_stage, 0o700)
    out_local.mkdir(parents=True, exist_ok=True)
    # Stage INSIDE out_local so stage_dir and out_local are guaranteed on the same filesystem
    # (even when out_local itself is a mountpoint), ensuring os.replace() never falls back to copy.
    out_stage = Path(tempfile.mkdtemp(dir=str(out_local), prefix=f".train_stage_{run_id}_"))
    worker_stage: str | None = None
    cnames = {
        "head": f"dsv41-1214-cat-train-r0-{run_id}",
        "worker": f"dsv41-1214-cat-train-r1-{run_id}",
    }

    head_hcas = cluster["hcas"]
    head_iface = cluster["iface"]
    head_gid = cluster["gid"]
    worker_hcas = cluster["worker_hcas"]
    worker_iface = cluster["worker_iface"]
    worker_gid = cluster["worker_gid"]
    image_name = cluster["image"]

    handler = functools.partial(_QuietHandler, directory=str(cache_local))
    httpd = ThreadingHTTPServer((head_ip, http_port), handler)
    srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    srv_thread.start()
    print(f"[train-ddp] Serving boundary cache read-only at http://{head_ip}:{http_port}/", flush=True)

    procs: dict[str, subprocess.Popen] = {}
    try:
        # Stage identical immutable snapshots of penance/src + catpt/src and examples_manifest.json on BOTH
        # head and worker so live edits on head cannot cause cross-rank schedule or code drift.
        staged_src_head = head_stage / "src"
        staged_manifest_head = head_stage / "examples_manifest.json"
        shutil.copytree(src_local, staged_src_head, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        shutil.copytree(
            catpt_src_local / "catpt",
            staged_src_head / "catpt",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        shutil.copy2(manifest_local, staged_manifest_head)

        worker_stage = run_host(
            worker,
            "worker",
            ["mktemp", "-d", f"/tmp/dsv41_1214_cat_train_{run_id}.XXXXXX"],
        ).stdout.strip()
        if not worker_stage or not worker_stage.startswith("/tmp/dsv41_1214_cat_train_"):
            raise RuntimeError(f"Unexpected worker staging directory from mktemp: {worker_stage!r}")
        run_host(worker, "worker", ["chmod", "700", worker_stage])
        run_host(worker, "worker", ["mkdir", "-p", f"{worker_stage}/src"])
        tar_p = subprocess.Popen(["tar", "-C", str(staged_src_head), "-cf", "-", "."], stdout=subprocess.PIPE)
        assert tar_p.stdout is not None
        ssh_p = subprocess.Popen(
            [*SSH_BASE, worker, f"tar -C {shlex.quote(worker_stage + '/src')} -xf -"],
            stdin=tar_p.stdout,
        )
        tar_p.stdout.close()
        if ssh_p.wait() != 0 or tar_p.wait() != 0:
            raise RuntimeError("Failed to stage src/ to worker")
        subprocess.run(
            ["scp", "-q", "-o", "BatchMode=yes", str(staged_manifest_head), f"{worker}:{worker_stage}/examples_manifest.json"],
            check=True,
        )

        head_img_info = _docker_image_digest(worker, "head", image_name)
        worker_img_info = _docker_image_digest(worker, "worker", image_name)
        if head_img_info["id"] and worker_img_info["id"] and head_img_info["id"] != worker_img_info["id"]:
            print(
                f"[train-ddp] WARNING: head and worker Docker image IDs differ for {image_name}: "
                f"head={head_img_info['id']}, worker={worker_img_info['id']}",
                file=sys.stderr,
                flush=True,
            )
        train_run_provenance = {
            "penance_git": _git_rev_info(repo_root),
            "mia_recipe_git": _git_rev_info(Path(cluster["recipe_dir"])) if cluster.get("recipe_dir") else None,
            "catpt": _catpt_provenance_info(catpt_src_local, catpt_origin),
            "head_image": head_img_info,
            "worker_image": worker_img_info,
            "checkpoint_provenance": ckpt_prov,
            "examples_manifest_sha256": _sha256_file(staged_manifest_head),
            "cluster_topology": {
                "derisked": cluster["derisked"],
                "parallel_mode": args.parallel_mode,
                "world_size": 2,
                "head_ip": head_ip,
                "hcas": head_hcas,
                "iface": head_iface,
                "gid": head_gid,
                "worker_hcas": worker_hcas,
                "worker_iface": worker_iface,
                "worker_gid": worker_gid,
            },
            "hyperparameters": {
                "cut_layer": int(args.cut_layer),
                "target_projections": args.target_projections,
                "lora_r": int(args.lora_r),
                "lora_alpha": float(args.lora_alpha),
                "lr": float(args.lr),
                "beta": float(args.beta),
                "nll_weight": float(args.nll_weight),
                "clean_kl_weight": float(args.clean_kl_weight),
                "preference_reference_context": getattr(args, "preference_reference_context", None),
                "grad_accum": int(args.grad_accum),
                "max_steps": int(args.max_steps),
                "seed": int(args.seed),
                "expert_chunk_size": int(args.expert_chunk_size),
                "kv_format": args.kv_format,
                "fp8_wo_a": bool(args.fp8_wo_a),
                "parity_max_rel_l2": float(args.parity_max_rel_l2),
                "skip_parity_gate": bool(args.skip_parity_gate),
            },
        }

        for host, rank, mdir, hcas, iface, gid in (
            ("head", 0, str(model_local), head_hcas, head_iface, head_gid),
            ("worker", 1, model_worker, worker_hcas, worker_iface, worker_gid),
        ):
            env = {
                "PYTHONPATH": "/cat/src",
                "PYTHONDONTWRITEBYTECODE": "1",
                "OMP_NUM_THREADS": "4",
                "WORLD_SIZE": "2",
                "RANK": str(rank),
                "LOCAL_RANK": "0",
                "MASTER_ADDR": head_ip,
                "MASTER_PORT": str(master_port),
                "NCCL_DEBUG": "WARN",
                "NCCL_IB_DISABLE": "0",
                "NCCL_NET": "IB",
                "NCCL_IB_HCA": hcas,
                "NCCL_SOCKET_IFNAME": iface,
                "GLOO_SOCKET_IFNAME": iface,
                "NCCL_IB_GID_INDEX": str(gid),
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            }
            if rank == 0:
                env["PENANCE_RUN_PROVENANCE_JSON"] = json.dumps(train_run_provenance, sort_keys=True)
                env["PENANCE_OUTPUT_UID"] = str(os.getuid())
                env["PENANCE_OUTPUT_GID"] = str(os.getgid())
            dargs = [
                "docker", "run", "--rm", "--init", "--name", cnames[host],
                "--gpus", "all", "--network", "host", "--ipc", "private", "--shm-size", "2g",
                "--memory", f"{args.memory_gb}g", "--memory-swap", f"{args.memory_gb}g",
                "--oom-score-adj", "500",
                "--device", "/dev/infiniband", "--ulimit", "memlock=-1",
                "--cap-add", "IPC_LOCK",
                "-v", f"{mdir}:/model:ro",
            ]
            if rank == 0:
                dargs += [
                    "-v", f"{staged_src_head}:/cat/src:ro",
                    "-v", f"{cache_local}:/cat/cache:ro",
                    "-v", f"{staged_manifest_head}:/cat/examples_manifest.json:ro",
                    "-v", f"{out_stage}:/cat/out",
                ]
                cache_arg = "/cat/cache"
                out_arg = "/cat/out"
            else:
                dargs += [
                    "-v", f"{worker_stage}/src:/cat/src:ro",
                    "-v", f"{worker_stage}/examples_manifest.json:/cat/examples_manifest.json:ro",
                ]
                cache_arg = f"http://{head_ip}:{http_port}"
                out_arg = "/tmp/cat_out"

            for k, v in sorted(env.items()):
                dargs += ["-e", f"{k}={v}"]

            dargs += [
                "--entrypoint", "python3",
                image_name,
                "-m", "penance.train.cat_dsv41_trainer",
                "--model-dir", "/model",
                "--cache-dir", cache_arg,
                "--examples-manifest", "/cat/examples_manifest.json",
                "--out-dir", out_arg,
                "--cut-layer", str(args.cut_layer),
                "--target-projections", args.target_projections,
                "--lora-r", str(args.lora_r),
                "--lora-alpha", str(args.lora_alpha),
                "--lr", str(args.lr),
                "--beta", str(args.beta),
                "--nll-weight", str(args.nll_weight),
                "--clean-kl-weight", str(args.clean_kl_weight),
                "--grad-accum", str(args.grad_accum),
                "--max-steps", str(args.max_steps),
                "--seed", str(args.seed),
                "--expert-chunk-size", str(args.expert_chunk_size),
                "--kv-format", args.kv_format,
                "--parity-max-rel-l2", str(args.parity_max_rel_l2),
                "--parallel-mode", args.parallel_mode,
            ]
            pref_ref_ctx = getattr(args, "preference_reference_context", None)
            if pref_ref_ctx:
                dargs += ["--preference-reference-context", pref_ref_ctx]
            if not args.fp8_wo_a:
                dargs.append("--no-fp8-wo-a")
            if args.skip_parity_gate:
                dargs.append("--skip-parity-gate")
            if args.base_model_id:
                dargs += ["--base-model-id", args.base_model_id]
            if args.base_model_revision:
                dargs += ["--base-model-revision", args.base_model_revision]
            procs[host] = popen_host(worker, host, dargs)

        _run_two_rank_containers(
            worker,
            procs,
            cnames,
            tag="train-ddp",
            r1_echo_substrings=("[cat_dsv41][r1]", "Traceback", "Error"),
            inactivity_timeout_s=float(args.inactivity_timeout),
        )
        _promote_staged_train_outputs(
            out_stage,
            out_local,
            protected_paths=protected_train,
            overwrite=bool(args.overwrite),
        )
    finally:
        httpd.shutdown()
        httpd.server_close()
        for host in ("worker", "head"):
            run_host(worker, host, ["docker", "rm", "-f", cnames[host]], check=False, timeout=15)
        shutil.rmtree(head_stage, ignore_errors=True)
        shutil.rmtree(out_stage, ignore_errors=True)
        if worker_stage is not None:
            run_host(worker, "worker", ["rm", "-rf", worker_stage], check=False, timeout=15)


def main() -> None:
    ap = argparse.ArgumentParser(description="TP2 DeepSeek-V4.1-Flash-1214 CAT dump & DDP training helper")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def _add_cluster(p: argparse.ArgumentParser) -> None:
        p.add_argument("--recipe-dir", default=str(DEFAULT_RECIPE_DIR), help="Mia 1214 recipe directory for auto-deriving cluster/path defaults")
        p.add_argument("--derisked", dest="derisked", action="store_true", default=None, help="Select DERISKED=1 (Blackfrost) when sourcing Mia's scripts/config.sh")
        p.add_argument("--stock", dest="derisked", action="store_false", help="Select DERISKED=0 (stock) when sourcing Mia's scripts/config.sh")
        p.add_argument("--worker", default=None, help="Worker SSH target (overrides CATPT_WORKER and Mia scripts/local.sh WORKER)")
        p.add_argument("--head-ip", default=None, help="Head RoCE/QSFP IPv4 (overrides CATPT_HEAD_IP and Mia detect_link)")
        p.add_argument("--hcas", default=None, help="Comma-separated head RoCE HCAs (overrides CATPT_HCAS and Mia detect_link)")
        p.add_argument("--iface", default=None, help="Head socket interface (overrides CATPT_IFACE and Mia detect_link)")
        p.add_argument("--gid", type=int, default=None, help="Head RoCEv2 GID index (overrides CATPT_GID and Mia detect_link)")
        p.add_argument("--worker-hcas", default=None, help="Optional worker RoCE HCAs override (defaults to Mia detect_link or --hcas)")
        p.add_argument("--worker-iface", default=None, help="Optional worker interface override (defaults to Mia detect_link or --iface)")
        p.add_argument("--worker-gid", type=int, default=None, help="Optional worker GID index override (defaults to Mia detect_link or --gid)")
        p.add_argument("--model-dir", default=None, help="Head EXL3 model directory (defaults to Mia config.sh MODEL_DIR)")
        p.add_argument("--worker-model-dir", default=None, help="Worker EXL3 model directory override")
        p.add_argument("--image", default=None, help="TensorFold Docker image (defaults to Mia config.sh IMAGE)")

    p_dump = sub.add_parser("dump")
    _add_cluster(p_dump)
    p_dump.add_argument("--engram-dir", default=None, help="Head packed Engram dir (defaults to Mia config.sh HEAD_ENGRAM_DIR)")
    p_dump.add_argument("--worker-engram-dir", default=None)
    p_dump.add_argument("--assets-dir", default=None, help="Head Triton AOT assets dir (defaults to Mia config.sh ASSETS_DIR)")
    p_dump.add_argument("--worker-assets-dir", default=None)
    p_dump.add_argument("--prepared-dir", default=None, help="Optional prepared weights cache dir (defaults to Mia config.sh PREPARED_DIR)")
    p_dump.add_argument("--worker-prepared-dir", default=None)
    p_dump.add_argument("--rank-secret-file", default=None, help="Head rank-secret path (defaults to CATPT_RANK_SECRET_FILE or Mia STATE_DIR/rank-secret)")
    p_dump.add_argument("--manifest", required=True)
    p_dump.add_argument("--out-dir", required=True)
    p_dump.add_argument("--cut-layer", type=int, default=24)
    p_dump.add_argument("--pool-tokens", type=int, default=8192)
    p_dump.add_argument("--master-port", type=int, default=29579)
    p_dump.add_argument("--lora-overlay", default=None)
    p_dump.add_argument("--no-pf-dense-fp8", dest="pf_dense_fp8", action="store_false", default=True)
    p_dump.add_argument("--inactivity-timeout", type=float, default=1800.0)
    p_dump.add_argument("--catpt-src", default=None, help="Path to catpt/src or catpt/ package dir (auto-resolved if omitted)")
    p_dump.add_argument("--overwrite", action="store_true")

    p_tr = sub.add_parser("train-ddp")
    _add_cluster(p_tr)
    p_tr.add_argument("--cache-dir", required=True)
    p_tr.add_argument("--examples-manifest", required=True)
    p_tr.add_argument("--out-dir", required=True)
    p_tr.add_argument("--cut-layer", type=int, default=24)
    p_tr.add_argument("--target-projections", default="wq_a,wq_b,wkv,wo_b")
    p_tr.add_argument("--lora-r", type=int, default=32)
    p_tr.add_argument("--lora-alpha", type=float, default=64.0)
    p_tr.add_argument("--lr", type=float, default=1.0e-4)
    p_tr.add_argument("--beta", type=float, default=2.0)
    p_tr.add_argument("--nll-weight", type=float, default=0.25)
    p_tr.add_argument("--clean-kl-weight", type=float, default=0.35)
    p_tr.add_argument(
        "--preference-reference-context",
        choices=("attacked", "clean"),
        default=None,
        help="Optional DPO reference prompt context override ('attacked' or 'clean'; defaults to examples_manifest)",
    )
    p_tr.add_argument("--grad-accum", type=int, default=8)
    p_tr.add_argument("--max-steps", type=int, default=80)
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.add_argument("--expert-chunk-size", type=int, default=16)
    p_tr.add_argument("--memory-gb", type=int, default=108)
    p_tr.add_argument("--master-port", type=int, default=29592)
    p_tr.add_argument("--cache-http-port", type=int, default=29595)
    p_tr.add_argument("--kv-format", choices=("auto", "fp4", "fp8_bf16"), default="auto")
    p_tr.add_argument("--parity-max-rel-l2", type=float, default=0.12)
    p_tr.add_argument("--parallel-mode", choices=("ddp", "ep_dp"), default="ddp")
    p_tr.add_argument("--no-fp8-wo-a", dest="fp8_wo_a", action="store_false", default=True)
    p_tr.add_argument("--inactivity-timeout", type=float, default=1800.0)
    p_tr.add_argument("--catpt-src", default=None, help="Path to catpt/src or catpt/ package dir (auto-resolved if omitted)")
    p_tr.add_argument("--base-model-id", default=None, help="Optional HF base_model_name_or_path for PEFT adapter_config.json")
    p_tr.add_argument("--base-model-revision", default=None, help="Optional base model revision for PEFT adapter_config.json")
    p_tr.add_argument("--skip-parity-gate", action="store_true")
    p_tr.add_argument("--overwrite", action="store_true")

    p_rc = sub.add_parser("resolve-catpt", help="Print the resolved catpt/ package directory for Docker -v mounting")
    p_rc.add_argument("--catpt-src", default=None, help="Optional explicit catpt/src or catpt/ package dir")

    p_sc = sub.add_parser("show-cluster", help="Print resolved 2-node cluster/path settings derived from Mia recipe + overrides")
    _add_cluster(p_sc)
    p_sc.add_argument("--engram-dir", default=None)
    p_sc.add_argument("--worker-engram-dir", default=None)
    p_sc.add_argument("--assets-dir", default=None)
    p_sc.add_argument("--worker-assets-dir", default=None)
    p_sc.add_argument("--prepared-dir", default=None)
    p_sc.add_argument("--worker-prepared-dir", default=None)
    p_sc.add_argument("--rank-secret-file", default=None)
    p_sc.add_argument("--no-detect-link", action="store_true")

    args = ap.parse_args()
    if args.cmd == "dump":
        cmd_dump(args)
    elif args.cmd == "train-ddp":
        cmd_train_ddp(args)
    elif args.cmd == "resolve-catpt":
        repo_root = Path(__file__).resolve().parent.parent
        print((_resolve_catpt_src_dir(repo_root, args.catpt_src) / "catpt").resolve())
    elif args.cmd == "show-cluster":
        print(json.dumps(_resolve_cluster_settings(args, require_dump_paths=False, allow_link_detection=not args.no_detect_link), indent=2))


if __name__ == "__main__":
    main()
