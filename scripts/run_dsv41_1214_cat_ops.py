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
import functools
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
import re
import shlex
import shutil
import struct
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

DEFAULT_RECIPE_DIR = Path(__file__).resolve().parents[2] / "DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks"
DEFAULT_WORKER = os.environ.get("CATPT_WORKER", f"{os.environ.get('USER', 'user')}@192.168.101.11")
DEFAULT_HEAD_IP = "192.168.101.10"
DEFAULT_HCAS = "roceP2p1s0f0,rocep1s0f0"
DEFAULT_IFACE = "enP2p1s0f0np0"
DEFAULT_GID = 3
PRODUCER_FORMAT = "catpt-dump-producer-v1"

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
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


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


_PEFT_MAX_SERVING_RANK = 256
_PEFT_MAX_CONFIG_BYTES = 4 * 1024 * 1024
_PEFT_MAX_HEADER_BYTES = 100 * 1024 * 1024
_PEFT_F32_MAX = 3.4028234663852886e+38
_PEFT_CANON_UINT = r"(?:0|[1-9][0-9]*)"
_PEFT_SERVING_TARGET_RE = re.compile(rf"^layers\.({_PEFT_CANON_UINT})\.attn\.(wq_a|wq_b|wkv|wo_b)$", re.ASCII)
_PEFT_SERVING_KEY_RE = re.compile(
    rf"^base_model\.model\.(layers\.({_PEFT_CANON_UINT})\.attn\.(wq_a|wq_b|wkv|wo_b))\.lora_(A|B)\.weight$",
    re.ASCII,
)


def peft_adapter_provenance_stdlib(adapter_dir: Path | None) -> dict[str, Any] | None:
    """Exact pure-stdlib mirror of ``catpt.adapter.compute_adapter_provenance`` (zero-TOCTOU)."""
    if adapter_dir is None:
        return None
    if not adapter_dir.is_dir():
        raise ValueError(
            f"Expected a PEFT adapter directory, got {adapter_dir}. "
            "catpt >= 0.2.0 requires a PEFT directory (adapter_model.safetensors + adapter_config.json)."
        )
    cfg_path = adapter_dir / "adapter_config.json"
    weights_path = adapter_dir / "adapter_model.safetensors"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in PEFT directory: {adapter_dir}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing adapter_model.safetensors in PEFT directory: {adapter_dir}")

    cfg_raw = cfg_path.read_bytes()
    if len(cfg_raw) > _PEFT_MAX_CONFIG_BYTES:
        raise ValueError(f"{cfg_path} exceeds {_PEFT_MAX_CONFIG_BYTES} bytes")
    config_sha = hashlib.sha256(cfg_raw).hexdigest()
    try:
        cfg = json.loads(cfg_raw.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Failed to parse {cfg_path}: {exc}") from exc
    if not isinstance(cfg, dict) or cfg.get("peft_type") != "LORA":
        raise ValueError(f"Invalid adapter_config.json in {adapter_dir}: expected peft_type='LORA'")

    r = cfg.get("r")
    if isinstance(r, bool) or not isinstance(r, int) or r <= 0 or r > _PEFT_MAX_SERVING_RANK:
        raise ValueError(f"Invalid serving LoRA rank r={r!r} in {cfg_path} (expected 1..{_PEFT_MAX_SERVING_RANK})")

    raw_alpha = cfg.get("lora_alpha")
    if isinstance(raw_alpha, bool) or not isinstance(raw_alpha, (int, float)):
        raise ValueError(f"Invalid lora_alpha={raw_alpha!r} in {cfg_path}")
    f_alpha = float(raw_alpha)
    if not math.isfinite(f_alpha) or f_alpha < 0.0:
        raise ValueError(f"Invalid lora_alpha={raw_alpha!r} in {cfg_path} (must be finite and >= 0)")
    alpha: int | float = int(f_alpha) if f_alpha.is_integer() else f_alpha
    scale = float(alpha) / float(r)
    if not math.isfinite(scale) or scale < 0.0 or abs(scale) > _PEFT_F32_MAX:
        raise ValueError(f"Invalid LoRA scale={scale!r} in {cfg_path}")

    bias = cfg.get("bias", "none")
    if bias not in (None, "none"):
        raise ValueError(f"Unsupported bias={bias!r} in {cfg_path}")
    if cfg.get("fan_in_fan_out", False) not in (None, False):
        raise ValueError(f"Unsupported fan_in_fan_out=True in {cfg_path}")

    raw_dropout = cfg.get("lora_dropout", 0.0)
    if isinstance(raw_dropout, bool) or not isinstance(raw_dropout, (int, float)):
        raise ValueError(f"Invalid lora_dropout={raw_dropout!r} in {cfg_path}")
    f_dropout = float(raw_dropout)
    if not math.isfinite(f_dropout) or f_dropout < 0.0 or f_dropout >= 1.0:
        raise ValueError(f"Invalid lora_dropout={raw_dropout!r} in {cfg_path} (expected finite in [0.0, 1.0))")

    for flag in ("use_dora", "use_rslora", "use_qalora", "lora_bias", "megatron_config", "loftq_config", "eva_config", "corda_config"):
        if cfg.get(flag) not in (None, False, {}):
            raise ValueError(f"Unsupported active PEFT feature {flag}={cfg.get(flag)!r} in {cfg_path}")
    for field in (
        "rank_pattern",
        "alpha_pattern",
        "modules_to_save",
        "exclude_modules",
        "target_parameters",
        "trainable_token_indices",
        "layers_to_transform",
        "alora_invocation_tokens",
        "layer_replication",
    ):
        if cfg.get(field) not in (None, [], {}):
            raise ValueError(f"Unsupported active PEFT field {field}={cfg.get(field)!r} in {cfg_path}")

    targets = cfg.get("target_modules")
    if not isinstance(targets, list) or not targets:
        raise ValueError(f"Invalid target_modules in {cfg_path}")
    seen_targets: set[str] = set()
    for item in targets:
        if not isinstance(item, str) or not _PEFT_SERVING_TARGET_RE.match(item):
            raise ValueError(f"Unsupported target_modules entry {item!r} in {cfg_path}")
        if item in seen_targets:
            raise ValueError(f"Duplicate target_modules entry {item!r} in {cfg_path}")
        seen_targets.add(item)
    sorted_targets = sorted(seen_targets)

    # Read immutable safetensors bytes once and enforce strict header + complete coverage + rank geometry.
    weights_raw = weights_path.read_bytes()
    weights_sha = hashlib.sha256(weights_raw).hexdigest()
    weights_size_bytes = len(weights_raw)
    if weights_size_bytes < 8:
        raise ValueError(f"Truncated safetensors header: {weights_path}")
    hdr_len = struct.unpack_from("<Q", weights_raw, 0)[0]
    if hdr_len == 0 or hdr_len > _PEFT_MAX_HEADER_BYTES or 8 + hdr_len > weights_size_bytes:
        raise ValueError(f"Invalid safetensors header length {hdr_len} in {weights_path} (file size {weights_size_bytes})")
    try:
        hdr = json.loads(weights_raw[8 : 8 + hdr_len].decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Failed to parse safetensors header in {weights_path}: {exc}") from exc
    if not isinstance(hdr, dict):
        raise ValueError(f"Safetensors header in {weights_path} must be a JSON object")

    data_len = weights_size_bytes - 8 - hdr_len
    layers_seen: set[int] = set()
    projs_seen: set[str] = set()
    pairs_seen: dict[str, set[str]] = {}
    spans: list[tuple[int, int, str]] = []
    for k, meta in hdr.items():
        if k == "__metadata__":
            if not isinstance(meta, dict):
                raise ValueError(f"Invalid __metadata__ in {weights_path}")
            continue
        if not isinstance(meta, dict):
            raise ValueError(f"Invalid tensor entry for {k!r} in {weights_path}")
        m = _PEFT_SERVING_KEY_RE.match(str(k))
        if not m:
            raise ValueError(f"Unexpected PEFT tensor key {k!r} in {weights_path}")
        logical = m.group(1)
        layer_idx = int(m.group(2))
        proj = m.group(3)
        half = m.group(4)

        dtype_str = meta.get("dtype")
        raw_shape = meta.get("shape")
        raw_offs = meta.get("data_offsets")
        if dtype_str != "BF16":
            raise ValueError(f"Unsupported dtype {dtype_str!r} for {k!r} in {weights_path}; expected 'BF16'")
        if (
            not isinstance(raw_shape, list)
            or len(raw_shape) != 2
            or any(isinstance(d, bool) or not isinstance(d, int) or d <= 0 for d in raw_shape)
        ):
            raise ValueError(f"Expected non-empty 2D shape for {k!r} in {weights_path}, got {raw_shape!r}")
        if (
            not isinstance(raw_offs, list)
            or len(raw_offs) != 2
            or any(isinstance(o, bool) or not isinstance(o, int) or o < 0 for o in raw_offs)
        ):
            raise ValueError(f"Invalid data_offsets {raw_offs!r} for {k!r} in {weights_path}")
        begin, end = int(raw_offs[0]), int(raw_offs[1])
        if end < begin or end > data_len or (end - begin) != int(raw_shape[0]) * int(raw_shape[1]) * 2:
            raise ValueError(f"Invalid data_offsets [{begin}, {end}] for {k!r} shape={raw_shape} in {weights_path}")
        if half == "A" and int(raw_shape[0]) != r:
            raise ValueError(f"LoRA A rank mismatch for {k!r}: shape={raw_shape}, config r={r}")
        if half == "B" and int(raw_shape[1]) != r:
            raise ValueError(f"LoRA B rank mismatch for {k!r}: shape={raw_shape}, config r={r}")

        halves = pairs_seen.setdefault(logical, set())
        if half in halves:
            raise ValueError(f"Duplicate half lora_{half} for {logical!r} in {weights_path}")
        halves.add(half)
        layers_seen.add(layer_idx)
        projs_seen.add(proj)
        spans.append((begin, end, str(k)))

    if not spans:
        raise ValueError(f"{weights_path} contains no tensors")
    spans.sort(key=lambda item: (item[0], item[1]))
    cur = 0
    for begin, end, k in spans:
        if begin != cur:
            raise ValueError(f"Non-contiguous safetensors layout in {weights_path} at {k!r}: expected {cur}, got {begin}")
        cur = end
    if cur != data_len:
        raise ValueError(f"{weights_path} has {data_len - cur} trailing unclaimed byte(s)")

    incomplete = sorted(k for k, hs in pairs_seen.items() if hs != {"A", "B"})
    if incomplete:
        raise ValueError(f"Incomplete LoRA A/B pair(s) in {weights_path}: {incomplete[:5]}")
    if sorted(pairs_seen.keys()) != sorted_targets:
        raise ValueError(f"target_modules mismatch between {cfg_path} and {weights_path}")

    cut_layer = min(layers_seen)
    sidecar_path = adapter_dir / "catpt_config.json"
    if sidecar_path.is_file():
        sc_raw = sidecar_path.read_bytes()
        if len(sc_raw) > _PEFT_MAX_CONFIG_BYTES:
            raise ValueError(f"{sidecar_path} exceeds {_PEFT_MAX_CONFIG_BYTES} bytes")
        sc = json.loads(sc_raw.decode("utf-8"))
        if not isinstance(sc, dict):
            raise ValueError(f"{sidecar_path} must contain a JSON object")
        if "cut_layer" in sc:
            raw_cut = sc["cut_layer"]
            if isinstance(raw_cut, bool) or not isinstance(raw_cut, int) or raw_cut < 0:
                raise ValueError(f"Invalid cut_layer={raw_cut!r} in {sidecar_path}")
            if raw_cut > cut_layer:
                raise ValueError(f"{sidecar_path} cut_layer={raw_cut} exceeds minimum adapter layer {cut_layer}")
            cut_layer = int(raw_cut)

    canonical_identity = {
        "format": "catpt-peft-v1",
        "peft_type": "LORA",
        "r": int(r),
        "lora_alpha": alpha,
        "bias": "none",
        "fan_in_fan_out": False,
        "target_modules": sorted_targets,
        "weights_sha256": weights_sha,
    }
    canonical_bytes = json.dumps(canonical_identity, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    adapter_digest = hashlib.sha256(canonical_bytes).hexdigest()
    proj_order = [p for p in ("wq_a", "wq_b", "wkv", "wo_a", "wo_b") if p in projs_seen]
    return {
        "format": "catpt-peft-v1",
        "adapter_digest": adapter_digest,
        "weights_sha256": weights_sha,
        "config_sha256": config_sha,
        "r": int(r),
        "lora_alpha": alpha,
        "scale": scale,
        "cut_layer": cut_layer,
        "pair_count": len(pairs_seen),
        "target_projections": proj_order,
        "weights_size_bytes": weights_size_bytes,
    }


def _resolve_catpt_src_dir(repo_root: Path, explicit: str | None = None) -> Path:
    """Locate canonical un-vendored `catpt` parent directory (containing `catpt/__init__.py`) for Docker staging."""
    import importlib.util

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
        return norm

    sibling = _normalize_candidate(repo_root.parent / "catpt" / "src")
    if sibling is not None:
        return sibling

    spec = importlib.util.find_spec("catpt")
    if spec is not None and spec.origin:
        norm = _normalize_candidate(Path(spec.origin).resolve().parent)
        if norm is not None:
            return norm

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
                    return norm
        except Exception:
            pass

    raise FileNotFoundError(
        "Could not locate catpt package (checked sibling ../catpt/src, active Python env, and .venv); "
        "install via `pip install -e \".[catpt]\"` or pass --catpt-src /path/to/catpt/src"
    )


def write_producer_metadata_stdlib(
    out_dir: Path,
    *,
    cut_layer: int,
    producer: str,
    checkpoint_provenance: dict[str, Any] | None,
    lora_overlay_provenance: dict[str, Any] | None,
    manifest_sha256: str,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Stdlib-only writer producing the exact schema expected by ``catpt.cache.BoundaryCache``."""
    prod_path = out_dir / "producer.json"
    if prod_path.exists():
        raise FileExistsError(f"{prod_path} already exists; refusing to overwrite dump-time producer provenance")

    scan_dirs = [d for d in (out_dir, out_dir / "samples") if d.is_dir()]
    catbins: dict[str, tuple[Path, str]] = {}
    logits: dict[str, tuple[Path, str]] = {}
    for d in scan_dirs:
        for p in sorted(d.glob("*.catbin")):
            sid = p.stem
            rel = p.relative_to(out_dir).as_posix()
            if sid in catbins:
                raise ValueError(f"Duplicate catbin for {sid!r}: {catbins[sid][0]} and {p}")
            catbins[sid] = (p, rel)
        for lp in sorted(d.glob("*.logits.f32")):
            sid = lp.name[: -len(".logits.f32")]
            lrel = lp.relative_to(out_dir).as_posix()
            if sid in logits:
                raise ValueError(f"Duplicate logits for {sid!r}: {logits[sid][0]} and {lp}")
            logits[sid] = (lp, lrel)

    sample_files: dict[str, dict[str, Any]] = {}
    for sid in sorted(catbins):
        p, rel = catbins[sid]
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

    payload: dict[str, Any] = {
        "format": PRODUCER_FORMAT,
        "producer": str(producer),
        "cut_layer": int(cut_layer),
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
) -> subprocess.CompletedProcess:
    full = [*SSH_BASE, worker, shlex.join(cmd)] if host == "worker" else cmd
    try:
        return subprocess.run(full, check=check, text=True, capture_output=capture, timeout=timeout)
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

    existing_meta = [p for p in (out_res / "manifest.json", out_res / "producer.json") if p.exists()]
    existing_cat_files: list[Path] = []
    existing_safetensors: list[Path] = []
    for scan_dir in (out_res, out_res / "samples"):
        if scan_dir.is_dir():
            for pat in ("*.catbin", "*.catbin.*.tmp", "*.catbin.tmp", "*.logits.f32", "*.logits.f32.*.tmp", "*.logits.f32.tmp"):
                existing_cat_files.extend(sorted(scan_dir.glob(pat)))
            existing_safetensors.extend(sorted(scan_dir.glob("*.safetensors")))

    if existing_safetensors:
        raise FileExistsError(
            f"Refusing to dump into {out_res}: directory contains {len(existing_safetensors)} "
            ".safetensors file(s); use a dedicated CATBIN cache directory"
        )
    if (existing_meta or existing_cat_files) and not overwrite:
        raise FileExistsError(
            f"Dump output directory {out_res} already contains cache metadata or "
            f"{len(existing_cat_files)} sample file(s); pass --overwrite to clear CATBIN outputs "
            "before dumping or use a fresh --out-dir"
        )
    if overwrite:
        for p in existing_meta:
            p.unlink(missing_ok=True)
        for p in existing_cat_files:
            p.unlink(missing_ok=True)
    out_res.mkdir(parents=True, exist_ok=True)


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
    manifest_local = Path(args.manifest).resolve()
    if not manifest_local.is_file():
        raise FileNotFoundError(f"Dump manifest not found: {manifest_local}")
    model_local = Path(args.model_dir).resolve()
    assets_local = Path(args.assets_dir).resolve()
    engram_local = Path(args.engram_dir).resolve()
    if not model_local.is_dir():
        raise FileNotFoundError(f"Model directory not found: {model_local}")
    if not assets_local.is_dir():
        raise FileNotFoundError(f"Assets directory not found: {assets_local}")
    if not engram_local.is_dir():
        raise FileNotFoundError(f"Engram directory not found: {engram_local}")

    lora_src: Path | None = None
    protected = [model_local, assets_local, engram_local, manifest_local.parent]
    prepared_local = str(Path(args.prepared_dir).resolve()) if args.prepared_dir else None
    if prepared_local is not None:
        protected.append(Path(prepared_local))
    if args.lora_overlay:
        lora_src = Path(args.lora_overlay).resolve()
        if not lora_src.is_dir():
            raise ValueError(f"--lora-overlay must be a PEFT adapter directory, got: {lora_src}")
        # Validate PEFT adapter strictly BEFORE touching or clearing --out-dir.
        peft_adapter_provenance_stdlib(lora_src)
        protected.append(lora_src)

    local_secret_src = Path.home() / ".local/state/dsv41-tensorfold/rank-secret"
    if not local_secret_src.is_file() or local_secret_src.stat().st_size == 0:
        raise FileNotFoundError(f"Rank secret file missing: {local_secret_src}")

    # Validate checkpoint provenance BEFORE any destructive --overwrite cleanup of --out-dir.
    ckpt_prov = portable_checkpoint_provenance_stdlib(model_local)

    out_raw = Path(args.out_dir)
    _prepare_dump_output_dir(out_raw, protected_paths=protected, overwrite=bool(args.overwrite))
    out_local = out_raw.resolve()

    worker = args.worker
    worker_home = run_host(worker, "worker", ["bash", "-lc", "printf %s \"$HOME\""]).stdout.strip()
    head_home = str(Path.home())

    model_worker = args.worker_model_dir or str(model_local).replace(head_home, worker_home, 1)
    assets_worker = args.worker_assets_dir or str(assets_local).replace(head_home, worker_home, 1)
    engram_worker = args.worker_engram_dir or f"{worker_home}/.cache/dsv41-tensorfold/{engram_local.name.replace('-r0', '-r1')}"
    prepared_worker = args.worker_prepared_dir or (
        prepared_local.replace(head_home, worker_home, 1) if prepared_local else None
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
            lora_prov = peft_adapter_provenance_stdlib(staged_lora_head)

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

        seccomp_local = Path(args.recipe_dir) / "scripts/seccomp-io-uring.json"
        seccomp_worker = f"{worker_stage}/seccomp-io-uring.json"
        use_seccomp = seccomp_local.is_file() and seccomp_local.stat().st_size > 0
        if use_seccomp:
            subprocess.run(["scp", "-q", "-o", "BatchMode=yes", str(seccomp_local), f"{worker}:{seccomp_worker}"], check=True)

        worker_hcas = args.worker_hcas or args.hcas
        worker_iface = args.worker_iface or args.iface
        worker_gid = args.worker_gid if args.worker_gid is not None else args.gid

        for host, rank, mdir, edir, adir, pdir, secf, mpath, lora_p, scpath, hcas, iface, gid in (
            ("head", 0, str(model_local), str(engram_local), str(assets_local), prepared_local, str(staged_secret_head), str(staged_manifest_head), str(staged_lora_head) if staged_lora_head else None, str(seccomp_local), args.hcas, args.iface, args.gid),
            ("worker", 1, model_worker, engram_worker, assets_worker, prepared_worker, f"{worker_stage}/rank-secret", f"{worker_stage}/manifest.jsonl", worker_lora, seccomp_worker, worker_hcas, worker_iface, worker_gid),
        ):
            env = {
                "TF_EXPERIMENTAL": "deepseek",
                "TF_TP_WORLD": "2",
                "TF_TP_RANK": str(rank),
                "TF_TP_MASTER": args.head_ip,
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
                args.image,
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

        prod_path = write_producer_metadata_stdlib(
            out_local,
            cut_layer=int(args.cut_layer),
            producer="penance-run_dsv41_1214_cat_ops",
            checkpoint_provenance=ckpt_prov,
            lora_overlay_provenance=lora_prov,
            manifest_sha256=manifest_sha,
            extra={
                "image": args.image,
                "pf_dense_fp8": bool(args.pf_dense_fp8),
                "pool_tokens": int(args.pool_tokens),
                "assets_dir": assets_local.name,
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
    worker = args.worker
    repo_root = Path(__file__).resolve().parent.parent
    src_local = (repo_root / "src").resolve()
    catpt_src_local = _resolve_catpt_src_dir(repo_root, getattr(args, "catpt_src", None))
    cache_local = Path(args.cache_dir).resolve()
    manifest_local = Path(args.examples_manifest).resolve()
    out_local = Path(args.out_dir).resolve()
    if out_local.exists() and any(out_local.iterdir()) and not args.overwrite:
        raise FileExistsError(
            f"Training output directory {out_local} is non-empty; pass --overwrite or choose a fresh --out-dir"
        )
    out_local.mkdir(parents=True, exist_ok=True)

    worker_home = run_host(worker, "worker", ["bash", "-lc", "printf %s \"$HOME\""]).stdout.strip()
    head_home = str(Path.home())
    model_local = Path(args.model_dir).resolve()
    model_worker = args.worker_model_dir or str(model_local).replace(head_home, worker_home, 1)

    head_ip = args.head_ip
    http_port = int(args.cache_http_port)
    master_port = int(args.master_port)
    run_id = f"{os.getpid()}_{int(time.time())}"
    head_stage = Path(tempfile.mkdtemp(prefix=f"dsv41_1214_cat_train_r0_{run_id}_"))
    os.chmod(head_stage, 0o700)
    worker_stage: str | None = None
    cnames = {
        "head": f"dsv41-1214-cat-train-r0-{run_id}",
        "worker": f"dsv41-1214-cat-train-r1-{run_id}",
    }

    worker_hcas = args.worker_hcas or args.hcas
    worker_iface = args.worker_iface or args.iface
    worker_gid = args.worker_gid if args.worker_gid is not None else args.gid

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

        for host, rank, mdir, hcas, iface, gid in (
            ("head", 0, str(model_local), args.hcas, args.iface, args.gid),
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
                    "-v", f"{out_local}:/cat/out",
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
                args.image,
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
    finally:
        httpd.shutdown()
        httpd.server_close()
        for host in ("worker", "head"):
            run_host(worker, host, ["docker", "rm", "-f", cnames[host]], check=False, timeout=15)
        shutil.rmtree(head_stage, ignore_errors=True)
        if worker_stage is not None:
            run_host(worker, "worker", ["rm", "-rf", worker_stage], check=False, timeout=15)


def main() -> None:
    ap = argparse.ArgumentParser(description="TP2 DeepSeek-V4.1-Flash-1214 CAT dump & DDP training helper")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def _add_cluster(p: argparse.ArgumentParser) -> None:
        p.add_argument("--worker", default=DEFAULT_WORKER)
        p.add_argument("--head-ip", default=DEFAULT_HEAD_IP)
        p.add_argument("--hcas", default=DEFAULT_HCAS)
        p.add_argument("--iface", default=DEFAULT_IFACE)
        p.add_argument("--gid", type=int, default=DEFAULT_GID)
        p.add_argument("--worker-hcas", default=None)
        p.add_argument("--worker-iface", default=None)
        p.add_argument("--worker-gid", type=int, default=None)
        p.add_argument("--model-dir", required=True)
        p.add_argument("--worker-model-dir", default=None)
        p.add_argument("--image", required=True)

    p_dump = sub.add_parser("dump")
    _add_cluster(p_dump)
    p_dump.add_argument("--recipe-dir", default=str(DEFAULT_RECIPE_DIR))
    p_dump.add_argument("--engram-dir", required=True)
    p_dump.add_argument("--worker-engram-dir", default=None)
    p_dump.add_argument("--assets-dir", required=True)
    p_dump.add_argument("--worker-assets-dir", default=None)
    p_dump.add_argument("--prepared-dir", default=None)
    p_dump.add_argument("--worker-prepared-dir", default=None)
    p_dump.add_argument("--manifest", required=True)
    p_dump.add_argument("--out-dir", required=True)
    p_dump.add_argument("--cut-layer", type=int, default=24)
    p_dump.add_argument("--pool-tokens", type=int, default=8192)
    p_dump.add_argument("--master-port", type=int, default=29579)
    p_dump.add_argument("--lora-overlay", default=None)
    p_dump.add_argument("--no-pf-dense-fp8", dest="pf_dense_fp8", action="store_false", default=True)
    p_dump.add_argument("--inactivity-timeout", type=float, default=1800.0)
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

    args = ap.parse_args()
    if args.cmd == "dump":
        cmd_dump(args)
    elif args.cmd == "train-ddp":
        cmd_train_ddp(args)
    elif args.cmd == "resolve-catpt":
        repo_root = Path(__file__).resolve().parent.parent
        print((_resolve_catpt_src_dir(repo_root, args.catpt_src) / "catpt").resolve())


if __name__ == "__main__":
    main()
