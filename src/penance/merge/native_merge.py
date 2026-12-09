"""Merge low-rank updates without decoding or serializing quantized weights."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import struct
from collections.abc import Collection, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
from safetensors import SafetensorError, safe_open

from penance.models import ModelAdapter, detect_model_adapter, get_model_adapter

_GENERATED = {Path("merge-report.json"), Path("target.sha256")}
_FLOAT_DTYPES = {"F16": "<f2", "F32": "<f4", "F64": "<f8", "BF16": "<u2"}
_BLOCK_ELEMENTS = 128 * 1024
_IO_BYTES = 4 * 1024 * 1024


def _decode_bf16(words: np.ndarray) -> np.ndarray:
    fp32 = (words.astype(np.uint32) << 16).view(np.float32)
    with np.errstate(invalid="ignore"):  # signaling NaNs can have a zero update
        return fp32.astype(np.float64)


def _round_bf16(values: np.ndarray, rng: np.random.Generator | None) -> np.ndarray:
    # Within a binade BF16 has eight significant bits. Subnormals have a
    # fixed spacing of 2**-133. Round in float64 to avoid double rounding.
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite updated BF16 weight")
    magnitude = np.abs(values)
    _, exponent = np.frexp(magnitude)
    spacing = np.ldexp(1.0, np.maximum(exponent - 8, -133))
    units = magnitude / spacing
    if rng is None:
        units = np.rint(units)  # nearest, ties to even
    else:
        lower = np.floor(units)
        units = lower + (rng.random(values.shape) < units - lower)
    rounded = np.copysign(units * spacing, values)
    with np.errstate(over="ignore"):
        fp32 = rounded.astype(np.float32)
    if not np.isfinite(fp32).all():
        raise ValueError("LoRA update exceeds the finite BF16 range")
    return (fp32.view(np.uint32) >> 16).astype("<u2")


@dataclass(frozen=True)
class _Tensor:
    path: Path
    dtype: str
    shape: tuple[int, ...]
    offset: int  # absolute byte offset in the shard
    size: int

    def load_factor(self) -> np.ndarray:
        with self.path.open("rb") as stream:
            stream.seek(self.offset)
            raw = np.fromfile(stream, _FLOAT_DTYPES[self.dtype], math.prod(self.shape))
        values = _decode_bf16(raw) if self.dtype == "BF16" else raw.astype(np.float64, copy=False)
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite LoRA factor in {self.path}")
        return values.reshape(self.shape)


def _shard(path: Path) -> tuple[bytes, dict[str, _Tensor]]:
    # Let safetensors validate shapes, offsets, contiguity and file length.
    # Only its metadata is needed, including for dtypes NumPy cannot decode.
    try:
        with safe_open(path, framework="np"):
            pass
    except SafetensorError as exc:
        raise ValueError(f"Invalid safetensors shard {path}: {exc}") from exc
    with path.open("rb") as stream:
        prefix = stream.read(8)
        header = stream.read(struct.unpack("<Q", prefix)[0])
    start = 8 + len(header)
    tensors = {}
    for name, entry in json.loads(header).items():
        if name != "__metadata__":
            begin, end = entry["data_offsets"]
            tensors[name] = _Tensor(path, entry["dtype"], tuple(entry["shape"]), start + begin, end - begin)
    return prefix + header, tensors


def _weight_map(root: Path, filename: str = "model.safetensors") -> dict[str, Path]:
    index = root / (filename + ".index.json")
    if not index.is_file():
        return {}
    document = json.loads(index.read_text(encoding="utf-8"))
    mapping = document.get("weight_map") if isinstance(document, dict) else None
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError(f"Missing weight_map in {index}")
    paths = {}
    suffix = Path(filename).suffix
    for key, value in mapping.items():
        if not isinstance(value, str):
            raise ValueError(f"Invalid shard path for {key!r} in {index}")
        path = Path(value)
        if path.is_absolute() or ".." in path.parts or path.suffix != suffix:
            raise ValueError(f"Invalid shard path in {index}")
        paths[key] = path
    return paths


def _model_shards(root: Path, mapping: dict[str, Path]) -> list[Path]:
    if mapping:
        return [root / p for p in sorted(set(mapping.values()))]
    paths = sorted(root.glob("model-*.safetensors"))
    if (root / "model.safetensors").is_file():
        paths.append(root / "model.safetensors")
    if not paths:
        paths = sorted(p for p in root.glob("*.safetensors") if p.name != "mtp.safetensors")
    if not paths:
        raise ValueError(f"No model safetensors shards in {root}")
    return paths


def _index_tensors(paths: Iterable[Path]) -> dict[str, _Tensor]:
    index = {}
    for path in paths:
        _, tensors = _shard(path)
        duplicates = index.keys() & tensors.keys()
        if duplicates:
            raise ValueError(f"Duplicate tensor keys across shards: {sorted(duplicates)}")
        index.update(tensors)
    return index


def _lora_scale(adapter_dir: Path, scale: float) -> tuple[int, float]:
    config = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    if config.get("peft_type") != "LORA":
        raise ValueError("Expected peft_type LORA")
    for option in (
        "use_rslora", "use_dora", "rank_pattern", "alpha_pattern", "fan_in_fan_out", "alora_invocation_tokens",
    ):
        if config.get(option):
            raise ValueError(f"Unsupported native LoRA option {option}")
    rank, alpha = config.get("r"), config.get("lora_alpha")
    if type(rank) is not int or rank <= 0:
        raise ValueError("LoRA r must be a positive integer")
    if type(alpha) not in (int, float):
        raise ValueError("Expected numeric lora_alpha")
    effective = (alpha / rank) * float(scale)
    if not math.isfinite(effective):
        raise ValueError("Effective LoRA scale must be finite")
    return rank, effective


def _merge_plan(
    base: Path, factors: Path, adapter: ModelAdapter, rank: int,
) -> dict[str, tuple[_Tensor, _Tensor, _Tensor]]:
    mapping = _weight_map(base)
    weights = _index_tensors(_model_shards(base, mapping))
    lora = _index_tensors(sorted(factors.rglob("*.safetensors")))
    plan = {}
    for key, (a_key, b_key) in sorted(adapter.pair_lora_keys(lora).items()):
        if key not in weights:
            raise ValueError(f"Missing native weight {key!r}")
        w, a, b = weights[key], lora[a_key], lora[b_key]
        if mapping and mapping.get(key) != w.path.relative_to(base):
            raise ValueError(f"Shard index does not locate {key!r} in {w.path.name}")
        if w.dtype != "BF16" or len(w.shape) != 2 or min(w.shape) <= 0:
            raise ValueError(f"Expected a nonempty BF16 matrix for {key}")
        if a.dtype not in _FLOAT_DTYPES or b.dtype not in _FLOAT_DTYPES:
            raise ValueError(f"Expected floating-point LoRA tensors for {key}")
        rows, cols = w.shape
        if a.shape != (rank, cols) or b.shape != (rows, rank):
            raise ValueError(f"Incompatible LoRA shapes for {key}: W={w.shape}, A={a.shape}, B={b.shape}, r={rank}")
        plan[key] = (w, a, b)
    return plan


def _entries(root: Path) -> Iterator[Path]:
    """Walk checkpoint files and directories, excluding the two generated root reports."""
    def walk(folder: Path, ancestors: set[Path]) -> Iterator[Path]:
        physical = folder.resolve()
        if physical in ancestors:
            raise ValueError(f"Directory symlink cycle at {folder}")
        for item in sorted(folder.iterdir()):
            relative = item.relative_to(root)
            if relative in _GENERATED:
                continue
            yield relative
            if item.is_dir():
                yield from walk(item, ancestors | {physical})

    yield from walk(root, set())


def _stage_files(base: Path, stage: Path, private: set[Path], omit: Collection[Path] = ()) -> None:
    for relative in _entries(base):
        src, dst = base / relative, stage / relative
        if src.is_dir():
            if src.samefile(stage):
                raise ValueError("Output is reachable through an input directory symlink")
            dst.mkdir(exist_ok=True)
        elif not src.is_file():
            raise ValueError(f"Expected a regular checkpoint file at {src}")
        elif relative in omit or dst.exists():
            continue  # Standard HF saves its own weights, config and shard index.
        elif relative in private or src.suffix != ".safetensors":
            shutil.copyfile(src, dst)  # private, writable inode for modified shards & mutable metadata
        else:
            try:
                os.link(src.resolve(strict=True), dst)
            except OSError:
                shutil.copy2(src, dst)


def _check_output(base: Path, factors: Path, out: Path) -> None:
    if os.path.lexists(out):
        raise FileExistsError(f"Output already exists: {out}")
    if any(out.resolve().is_relative_to(root.resolve()) for root in (base, factors)):
        raise ValueError("Output must be outside both input directories")


@contextmanager
def _staging_directory(out: Path) -> Iterator[Path]:
    stage = out.with_name(out.name + ".tmp")
    stage.mkdir(parents=True, exist_ok=False)  # exclusively reserve this output
    try:
        yield stage
        if os.path.lexists(out):
            raise FileExistsError(f"Output already exists: {out}")
        stage.rename(out)
    except BaseException:
        shutil.rmtree(stage)
        raise


@dataclass
class _StoredDelta:
    base_sq: float = 0.0
    actual_sq: float = 0.0
    changed: int = 0
    count: int = 0

    def observe(self, old: np.ndarray, new: np.ndarray, changed: np.ndarray) -> np.ndarray:
        actual = np.subtract(new, old, where=changed, out=np.zeros_like(old))
        self.base_sq += float(np.vdot(old, old))
        self.actual_sq += float(np.vdot(actual, actual))
        self.changed += int(np.count_nonzero(changed))
        self.count += old.size
        return actual

    def metrics(self, intended_sq: float | None, projection: float | None) -> dict:
        relative = None
        if self.base_sq > 0 and math.isfinite(self.base_sq):
            relative = math.sqrt(self.actual_sq) / math.sqrt(self.base_sq)
        elif self.base_sq == self.actual_sq == 0:
            relative = 0.0
        cosine = survival = None
        if intended_sq and projection is not None:
            survival = projection / intended_sq
            if self.actual_sq:
                cosine = projection / (math.sqrt(self.actual_sq) * math.sqrt(intended_sq))
                cosine = float(np.clip(cosine, -1, 1))
        return {
            "relative_delta_norm": relative,
            "changed_element_fraction": self.changed / self.count,
            "cosine_fidelity": cosine,
            "projected_survival": survival,
            # Sufficient statistics for a subsequent audit without the adapter.
            "intended_delta_norm_squared": intended_sq,
            "delta_inner_product": projection,
        }


def _patch_weight(
    path: Path, key: str, weight: _Tensor, a: np.ndarray, b: np.ndarray,
    scale: float, rounding: str, seed: int,
) -> dict:
    rng = None
    if rounding == "stochastic":
        digest = hashlib.sha256(f"{seed}|{key}".encode()).digest()
        rng = np.random.Generator(np.random.PCG64(int.from_bytes(digest, "big")))

    rows, cols = weight.shape
    block_rows = max(1, _BLOCK_ELEMENTS // cols)
    base_hash, merged_hash = hashlib.sha256(), hashlib.sha256()
    stats = _StoredDelta()
    intended_sq = projection = 0.0
    with path.open("r+b") as stream:
        for start in range(0, rows, block_rows):
            stop = min(rows, start + block_rows)
            offset = weight.offset + 2 * start * cols
            stream.seek(offset)
            raw = stream.read(2 * (stop - start) * cols)
            before = np.frombuffer(raw, dtype="<u2").reshape(stop - start, cols)
            old = _decode_bf16(before)
            intended = (b[start:stop] @ a) * scale
            active = intended != 0
            # Preserve even signed zeros and NaN payloads at zero-delta positions.
            values = np.add(old, intended, where=active, out=np.zeros_like(old))
            after = np.where(active, _round_bf16(values, rng), before).astype("<u2", copy=False)
            if np.any(active):
                stream.seek(offset)
                stream.write(after)
            base_hash.update(raw)
            merged_hash.update(after)
            actual = stats.observe(old, _decode_bf16(after), before != after)
            intended_sq += float(np.vdot(intended, intended))
            projection += float(np.vdot(actual, intended))

    return stats.metrics(intended_sq, projection) | {
        "base_sha256": base_hash.hexdigest(),
        "merged_sha256": merged_hash.hexdigest(),
    }


def _file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _audit_tensor(
    src: BinaryIO, dst: BinaryIO, tensor: _Tensor, file_hash: Any, stats: _StoredDelta | None,
) -> dict[str, str]:
    base_hash, merged_hash = hashlib.sha256(), hashlib.sha256()
    block_bytes = _IO_BYTES
    if stats is not None:
        cols = tensor.shape[1]
        block_bytes = 2 * cols * max(1, _BLOCK_ELEMENTS // cols)
    remaining = tensor.size
    while remaining:
        size = min(block_bytes, remaining)
        source, merged = src.read(size), dst.read(size)
        if len(source) != size or len(merged) != size:
            raise ValueError(f"Truncated tensor in {tensor.path.name}")
        base_hash.update(source)
        merged_hash.update(merged)
        file_hash.update(merged)
        if stats is not None:
            before, after = np.frombuffer(source, "<u2"), np.frombuffer(merged, "<u2")
            stats.observe(_decode_bf16(before), _decode_bf16(after), before != after)
        remaining -= size
    return {"base_sha256": base_hash.hexdigest(), "merged_sha256": merged_hash.hexdigest()}


def _verify_shard(
    base: Path, merged: Path, expected: set[str], recorded: dict | None,
) -> tuple[str, dict]:
    header, tensors = _shard(base)
    file_hash = hashlib.sha256(header)
    targets = {}
    with base.open("rb") as src, merged.open("rb") as dst:
        if dst.read(len(header)) != header:
            raise ValueError(f"Safetensors header differs in {merged}")
        src.seek(len(header))
        # The validated header covers every byte after the header exactly once.
        for name, tensor in sorted(tensors.items(), key=lambda item: (item[1].offset, item[1].size)):
            stats = _StoredDelta() if name in expected else None
            if stats is not None and (tensor.dtype != "BF16" or len(tensor.shape) != 2 or not tensor.size):
                raise ValueError(f"Expected a nonempty BF16 matrix for {name}")
            hashes = _audit_tensor(src, dst, tensor, file_hash, stats)
            if stats is None:
                if hashes["base_sha256"] != hashes["merged_sha256"]:
                    raise ValueError(f"Untouched tensor {name!r} differs in {merged}")
                continue
            reference = {}
            if recorded is not None:
                reference = recorded.get(name, {})
                if any(reference.get(field) != value for field, value in hashes.items()):
                    raise ValueError(f"Target {name!r} differs from merge-report.json")
            targets[name] = stats.metrics(
                reference.get("intended_delta_norm_squared"), reference.get("delta_inner_product"),
            ) | hashes
        if dst.read(1):
            raise ValueError(f"Unexpected trailing bytes in {merged}")
    return file_hash.hexdigest(), targets


def _manifest(hashes: dict[str, str]) -> str:
    lines = []
    for name, digest in sorted(hashes.items()):
        # GNU sha256sum escapes backslashes and newlines in file names.
        escaped = name.replace("\\", "\\\\").replace("\n", "\\n")
        prefix = "\\" if escaped != name else ""
        lines.append(f"{prefix}{digest}  {escaped}\n")
    return "".join(lines)


def verify_merged_checkpoint(
    base_dir: str | Path, merged_dir: str | Path, expected_modified_keys: Iterable[str],
    *, reference_metrics: dict | None = None,
) -> dict:
    """Independently read both checkpoints and authenticate the merge metrics.

    Stored changes are measured from disk. Cosine fidelity and projected
    survival also need two inner products involving the unrounded LoRA update.
    The merger supplies these through reference_metrics and saves them in the
    report with the hashes of both weights. Without either reference those two
    metrics are undefined. The published manifest detects subsequent changes
    even to files sharing an inode with the base.
    """
    base, merged = Path(base_dir), Path(merged_dir)
    expected = set(expected_modified_keys)
    entries, outputs = set(_entries(base)), set(_entries(merged))
    if entries != outputs:
        raise ValueError(f"Checkpoint file inventory differs: {sorted(entries ^ outputs)}")
    report_path = merged / "merge-report.json"
    hashes = {}
    if report_path.exists():
        raw = report_path.read_bytes()
        if reference_metrics is None:
            report = json.loads(raw)
            if not isinstance(report, dict) or not isinstance(report.get("tensors"), dict):
                raise ValueError(f"Missing tensor metrics in {report_path}")
            reference_metrics = report["tensors"]
        hashes[report_path.name] = hashlib.sha256(raw).hexdigest()

    targets = {}
    shards = set(_model_shards(base, _weight_map(base)))
    for relative in sorted(entries):
        src, dst = base / relative, merged / relative
        if src.is_dir() and dst.is_dir():
            continue
        if not src.is_file() or not dst.is_file():
            raise ValueError(f"Checkpoint entry type differs for {relative}")
        if src in shards:
            digest, found = _verify_shard(src, dst, expected, reference_metrics)
            if targets.keys() & found.keys():
                raise ValueError(f"Duplicate merge target in {relative}")
            targets.update(found)
        else:
            digest = _file_sha256(dst)
            if _file_sha256(src) != digest:
                raise ValueError(f"Auxiliary file {relative} differs")
        hashes[relative.as_posix()] = digest
    if expected != targets.keys():
        raise ValueError(f"Missing expected merge targets: {sorted(expected - targets.keys())}")

    manifest = merged / "target.sha256"
    if manifest.exists() and manifest.read_text(encoding="utf-8") != _manifest(hashes):
        raise ValueError("Checkpoint hashes differ from target.sha256")
    return {"verified": True, "files": hashes, "tensors": targets}


def merge_bf16_inplace_safetensors(
    base_dir: str | Path,
    adapter_dir: str | Path,
    out_dir: str | Path,
    adapter: ModelAdapter,
    scale: float = 1.0,
    rounding: str = "stochastic",
    seed: int = 0,
    dry_run: bool = False,
    verify: bool = True,
) -> dict:
    """Merge in row blocks on private shard copies and publish by directory rename.

    For original weight W, intended delta D and stored delta S, the report
    gives ||S||/||W||, the fraction of changed BF16 words, cos(S,D), and
    <S,D>/||D||². Undefined ratios are JSON null. A dry run validates the
    entire key, dtype and shape plan without creating any output.
    """
    base, factors, out = Path(base_dir), Path(adapter_dir), Path(out_dir)
    if rounding not in {"nearest", "stochastic"}:
        raise ValueError(f"Unknown BF16 rounding mode {rounding!r}")
    if not adapter.uses_native_merge:
        raise ValueError(f"{adapter.name} requires a standard Hugging Face merge")
    _check_output(base, factors, out)
    rank, effective = _lora_scale(factors, scale)
    plan = _merge_plan(base, factors, adapter, rank)
    report = {
        "adapter_type": adapter.name,
        "effective_scale": effective,
        "rounding": rounding,
        "seed": seed,
        "modified_keys": list(plan),
        "dry_run": dry_run,
        "verified": False,
        "tensors": {},
    }
    if dry_run:
        return report
    with _staging_directory(out) as stage:
        private = {weight.path.relative_to(base) for weight, _, _ in plan.values()}
        _stage_files(base, stage, private)
        for key, (weight, a, b) in plan.items():
            path = stage / weight.path.relative_to(base)
            report["tensors"][key] = _patch_weight(
                path, key, weight, a.load_factor(), b.load_factor(), effective, rounding, seed,
            )
        if verify:
            audit = verify_merged_checkpoint(base, stage, plan, reference_metrics=report["tensors"])
            report["verified"] = True
            report["tensors"] = audit["tensors"]
            hashes = audit["files"]
        else:
            hashes = {
                rel.as_posix(): _file_sha256(stage / rel) for rel in _entries(stage)
                if (stage / rel).is_file()
            }
        report_path = stage / "merge-report.json"
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        hashes[report_path.name] = _file_sha256(report_path)
        (stage / "target.sha256").write_text(_manifest(hashes), encoding="utf-8")
    return report


def _hf_weight_files(base: Path) -> set[Path]:
    """Files replaced when HF saves a new checkpoint, possibly with different shards."""
    replaced = set()
    for name in ("model.safetensors", "pytorch_model.bin"):
        single = Path(name)
        replaced.update([single, Path(name + ".index.json")])
        replaced.update(_weight_map(base, name).values())
        pattern = f"{single.stem}-*-of-*{single.suffix}"
        replaced.update(p.relative_to(base) for p in base.glob(pattern))
    return replaced


def merge_checkpoint(
    base_dir: str | Path, adapter_dir: str | Path, out_dir: str | Path,
    adapter: ModelAdapter | str | None = None, scale: float = 1.0,
    rounding: str = "stochastic", seed: int = 0, dry_run: bool = False, verify: bool = True,
) -> dict:
    """Dispatch a local checkpoint to the registered native or standard PEFT merger."""
    base, factors, out = Path(base_dir), Path(adapter_dir), Path(out_dir)
    if adapter is None or adapter == "auto":
        adapter = detect_model_adapter(base)
    elif isinstance(adapter, str):
        adapter = get_model_adapter(adapter)
    if adapter.uses_native_merge:
        return merge_bf16_inplace_safetensors(base, factors, out, adapter, scale, rounding, seed, dry_run, verify)
    _check_output(base, factors, out)
    if not base.is_dir():
        raise FileNotFoundError(f"Base checkpoint directory not found: {base}")
    if not factors.is_dir():
        raise FileNotFoundError(f"Adapter directory not found: {factors}")
    if not math.isfinite(scale):
        raise ValueError("LoRA scale must be finite")
    if not dry_run:
        with _staging_directory(out) as stage:
            adapter.merge_hf(base, factors, stage, scale)
            _stage_files(base, stage, set(), omit=_hf_weight_files(base))
    return {"adapter_type": adapter.name, "method": "peft", "scale": scale, "dry_run": dry_run}
