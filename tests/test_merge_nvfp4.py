import hashlib
import json
import os
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from penance.merge import merge_bf16_inplace_safetensors, merge_checkpoint, verify_merged_checkpoint
from penance.merge import native_merge
from penance.models import Inkling2LoopAdapter


Q = "model.llm.layers.0.attn.wq_du.weight"
GATE = "model.llm.layers.1.attn.gate_attn.weight"
EXPERT = "model.llm.layers.0.experts.0.weight"
HF = "base_model.model.model.language_model.layers.0.self_attn.q_proj.linear"
TINKER = "language_model.layers.1.attn.gate_attn"
SHARDS = [f"model-{i:05}-of-00003.safetensors" for i in (1, 2, 3)]


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _write_shard(path, tensors):
    # Construct real wire dtypes without requiring torch or ml_dtypes to
    # represent an FP8 scale or a BF16 NaN payload.
    header = {"__metadata__": {"format": "pt", "note": "preserve header padding"}}
    payload = bytearray()
    for name, (dtype, array) in tensors.items():
        start = len(payload)
        payload.extend(array.tobytes())
        header[name] = {"dtype": dtype, "shape": list(array.shape), "data_offsets": [start, len(payload)]}
    raw = json.dumps(header).encode()
    raw += b" " * (8 + (-len(raw) % 8))
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + payload)


def _read_shard(path):
    raw = path.read_bytes()
    start = 8 + struct.unpack_from("<Q", raw)[0]
    tensors = {}
    for name, entry in json.loads(raw[8:start]).items():
        if name != "__metadata__":
            begin, end = entry["data_offsets"]
            tensors[name] = raw[start + begin:start + end]
    return raw[:start], tensors


def _bf16_words(values):
    fp32 = np.asarray(values, dtype="<f4").view("<u4")
    return ((fp32 + 0x7FFF + ((fp32 >> 16) & 1)) >> 16).astype("<u2")


def _decode(words):
    return (np.asarray(words, dtype="<u2").astype("<u4") << 16).view("<f4").astype(np.float64)


def _reference_neighbors(values):
    # Independent oracle: binary search the ordered table of all finite
    # positive BF16 values. Return the adjacent encodings and nearest-even.
    table = _decode(np.arange(0x7F80, dtype="<u2"))
    magnitude = np.abs(values)
    hi = np.searchsorted(table, magnitude)
    lo = np.where(table[hi] == magnitude, hi, np.maximum(hi - 1, 0))
    left, right = magnitude - table[lo], table[hi] - magnitude
    nearest = np.where((right < left) | ((right == left) & (hi % 2 == 0)), hi, lo)
    sign = np.signbit(values).astype(np.uint16) << 15
    return tuple(indices.astype(np.uint16) | sign for indices in (lo, hi, nearest))


def _snapshot(root):
    return {p.relative_to(root): _sha(p.read_bytes()) for p in root.rglob("*") if p.is_file()}


@dataclass
class Checkpoint:
    base: Path
    adapter: Path
    # Unscaled B @ A computed from the actual stored factor values.
    products: dict[str, np.ndarray]


def _checkpoint(root, zero=False):
    base, adapter = root / "base", root / "adapter"
    base.mkdir()
    adapter.mkdir()
    (base / "config.json").write_text('{"model_type":"inkling2_loop"}\n')
    (base / "tokenizer.json").write_text('{"test":"tokenizer"}\n')
    (base / "tiktoken" / "nested" / "empty").mkdir(parents=True)
    (base / "tiktoken" / "vocab.model").write_bytes(b"vocab\x00\xff")
    (base / "tiktoken" / "nested" / "special.tiktoken").write_bytes(bytes(range(256)))
    _write_shard(base / "mtp.safetensors", {Q: ("U8", np.arange(23, dtype="u1"))})

    rng = np.random.default_rng(514)
    q = _bf16_words(rng.normal(size=(19, 17)))
    gate = _bf16_words(rng.normal(size=(9, 13)))
    q[0, 0] = 0x8000  # negative zero at a zero-delta element
    q[1, 0] = 1       # smallest BF16 subnormal
    if zero:
        q[2, :3] = [0x7F81, 0x7FC5, 0xFF80]  # NaN payloads and negative infinity
    shards = [
        {
            Q: ("BF16", q),
            EXPERT: ("U8", rng.integers(0, 256, (8, 16), dtype="u1")),
            EXPERT + "_scale": ("F8_E4M3", np.arange(19, dtype="u1")),
            EXPERT + "_amax": ("F32", np.array([1.25, -0.0], dtype="<f4")),
            EXPERT + "_outer_scale_denominator": ("F32", np.array([2688], dtype="<f4")),
            "model.vision_tower.attn.q_proj.weight": ("BF16", q[::-1]),
        },
        {
            "model.llm.layers.0.attn.wk_dv.weight": ("BF16", gate),
            GATE: ("BF16", gate),
            "model.llm.layers.1.mxfp8.experts.weight": ("F8_E5M2", np.arange(97, dtype="u1")),
            "model.llm.layers.1.mxfp8.experts.scale": ("F8_E8M0", np.arange(13, dtype="u1")),
        },
        {
            "model.llm.embed_tokens.weight": ("BF16", q),
            "lm_head.weight": ("BF16", q.T),
        },
    ]
    weight_map = {}
    for filename, tensors in zip(SHARDS, shards, strict=True):
        _write_shard(base / filename, tensors)
        weight_map.update(dict.fromkeys(tensors, filename))
    (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    (adapter / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "r": 3, "lora_alpha": 6,
        "use_rslora": False, "use_dora": False, "rank_pattern": {}, "alpha_pattern": {},
    }))
    a_shard, b_shard, products = {}, {}, {}
    for name, stem, shape in [(Q, HF, q.shape), (GATE, TINKER, gate.shape)]:
        rows, cols = shape
        a = rng.normal(0, 0.1, (3, cols)).astype("<f4")
        b = rng.normal(0, 0.1, (rows, 3)).astype("<f4")
        a[:, 0] = 0
        b[0] = 0
        if zero:
            b[:] = 0
        if name == GATE:
            a_bits = _bf16_words(a)
            a_shard[stem + ".lora_A.weight"] = ("BF16", a_bits)
            b = b.astype("<f2")
            b_shard[stem + ".lora_B.weight"] = ("F16", b)
            a = _decode(a_bits)
        else:
            a_shard[stem + ".lora_A.weight"] = ("F32", a)
            b_shard[stem + ".lora_B.weight"] = ("F32", b)
        products[name] = b.astype(np.float64) @ a.astype(np.float64)
    _write_shard(adapter / "adapter_model-00001-of-00002.safetensors", a_shard)
    _write_shard(adapter / "adapter_model-00002-of-00002.safetensors", b_shard)
    return Checkpoint(base, adapter, products)


@pytest.fixture
def case(tmp_path):
    return _checkpoint(tmp_path)


@pytest.mark.parametrize("rounding", ["nearest", "stochastic"])
def test_native_merge_reference_and_untouched_bytes(tmp_path, case, rounding):
    out = tmp_path / "merged"
    before_merge = _snapshot(case.base)
    scale = 0.375
    report = merge_checkpoint(case.base, case.adapter, out, scale=scale, rounding=rounding)
    assert _snapshot(case.base) == before_merge
    assert report == json.loads((out / "merge-report.json").read_text())
    assert report["verified"] and set(report["modified_keys"]) == {Q, GATE}
    assert report["effective_scale"] == (6 / 3) * scale
    for shard in SHARDS:
        header, original = _read_shard(case.base / shard)
        merged_header, merged = _read_shard(out / shard)
        assert header == merged_header
        for key, raw in original.items():
            if key not in case.products:
                assert _sha(merged[key]) == _sha(raw)
                continue
            intended = (6 / 3) * scale * case.products[key]
            before = np.frombuffer(raw, dtype="<u2").reshape(intended.shape)
            after = np.frombuffer(merged[key], dtype="<u2").reshape(intended.shape)
            old = _decode(before)
            lo, hi, nearest = _reference_neighbors(old + intended)
            active = intended != 0
            np.testing.assert_array_equal(after[~active], before[~active])
            if rounding == "nearest":
                np.testing.assert_array_equal(after[active], nearest[active])
            else:
                assert ((after[active] == lo[active]) | (after[active] == hi[active])).all()
            actual = _decode(after) - old
            stats = report["tensors"][key]
            assert stats["relative_delta_norm"] == pytest.approx(np.linalg.norm(actual) / np.linalg.norm(old))
            assert stats["changed_element_fraction"] == pytest.approx(np.mean(after != before))
            dot = np.sum(actual * intended)
            assert stats["cosine_fidelity"] == pytest.approx(dot / (np.linalg.norm(intended) * np.linalg.norm(actual)))
            assert stats["projected_survival"] == pytest.approx(dot / np.sum(intended**2))
            assert stats["base_sha256"] == _sha(raw)
            assert stats["merged_sha256"] == _sha(merged[key])

    for relative, digest in before_merge.items():
        if relative.name not in SHARDS:
            assert _sha((out / relative).read_bytes()) == digest
    assert (out / "tiktoken/nested/empty").is_dir()
    assert not (out / SHARDS[0]).samefile(case.base / SHARDS[0])
    check = verify_merged_checkpoint(case.base, out, case.products)
    assert check["tensors"] == report["tensors"]
    expected_files = _snapshot(out)
    del expected_files[Path("target.sha256")]
    manifest = {
        Path(name): digest for digest, name in
        (line.split("  ", 1) for line in (out / "target.sha256").read_text().splitlines())
    }
    assert manifest == expected_files
    assert not out.with_suffix(".tmp").exists()


@pytest.mark.parametrize("rounding", ["nearest", "stochastic"])
def test_zero_delta_is_a_byte_identical_checkpoint(tmp_path, rounding):
    case = _checkpoint(tmp_path, zero=True)
    out = tmp_path / "merged"
    report = merge_bf16_inplace_safetensors(case.base, case.adapter, out, Inkling2LoopAdapter(), rounding=rounding)
    for relative, digest in _snapshot(case.base).items():
        assert _sha((out / relative).read_bytes()) == digest
    for name, metrics in report["tensors"].items():
        assert metrics["changed_element_fraction"] == 0
        assert metrics["relative_delta_norm"] == (None if name == Q else 0.0)
        assert metrics["cosine_fidelity"] is metrics["projected_survival"] is None


def test_stochastic_is_seeded_per_tensor_across_block_sizes(tmp_path, case, monkeypatch):
    first, second, third = (tmp_path / name for name in ("first", "second", "third"))
    merge_checkpoint(case.base, case.adapter, first, seed=27)
    monkeypatch.setattr(native_merge, "_BLOCK_ELEMENTS", 34)
    merge_checkpoint(case.base, case.adapter, second, seed=27)
    merge_checkpoint(case.base, case.adapter, third, seed=28)
    for shard in SHARDS:
        assert (first / shard).read_bytes() == (second / shard).read_bytes()
    assert (first / SHARDS[0]).read_bytes() != (third / SHARDS[0]).read_bytes()

    # Removing a preceding target must not advance the remaining target's RNG.
    for path in case.adapter.glob("*.safetensors"):
        raw_header, tensors = _read_shard(path)
        metadata = json.loads(raw_header[8:])
        remaining = {}
        for name, raw in tensors.items():
            if name.startswith(TINKER):
                dtype = metadata[name]["dtype"]
                data = np.frombuffer(raw, dtype={"BF16": "<u2", "F16": "<f2"}[dtype])
                remaining[name] = (dtype, data.reshape(metadata[name]["shape"]))
        _write_shard(path, remaining)
    single = tmp_path / "single"
    merge_checkpoint(case.base, case.adapter, single, seed=27)
    assert _read_shard(first / SHARDS[1])[1][GATE] == _read_shard(single / SHARDS[1])[1][GATE]


def _flip_byte(path, offset):
    with path.open("r+b") as stream:
        stream.seek(offset)
        value = stream.read(1)[0]
        stream.seek(offset)
        stream.write(bytes([value ^ 1]))


@pytest.mark.parametrize("tamper", ["untouched_tensor", "target", "header", "auxiliary", "hardlink"])
def test_verifier_detects_tampering(tmp_path, case, tamper):
    out = tmp_path / "merged"
    merge_checkpoint(case.base, case.adapter, out)
    path = out / SHARDS[0]
    header, _ = _read_shard(path)
    if tamper == "header":
        _flip_byte(path, len(header) - 1)
        message = "header"
    elif tamper in {"target", "untouched_tensor"}:
        key = Q if tamper == "target" else EXPERT
        offset = json.loads(header[8:])[key]["data_offsets"][0]
        _flip_byte(path, len(header) + offset)
        message = key
    elif tamper == "auxiliary":
        path = out / "tiktoken/nested/special.tiktoken"
        assert not path.samefile(case.base / path.relative_to(out))
        base_bytes = (case.base / path.relative_to(out)).read_bytes()
        path.write_bytes(b"replacement")
        assert (case.base / path.relative_to(out)).read_bytes() == base_bytes
        message = "Auxiliary file"
    else:
        path = out / "mtp.safetensors"
        assert path.samefile(case.base / path.relative_to(out))
        _flip_byte(path, 2)
        message = "target.sha256"
    with pytest.raises(ValueError, match=message):
        verify_merged_checkpoint(case.base, out, {Q, GATE})


def test_mutable_metadata_is_privately_copied_not_hardlinked(tmp_path, case):
    (case.base / "chat_template.jinja").write_text("original template\n")
    out = tmp_path / "merged"
    merge_checkpoint(case.base, case.adapter, out)
    # Non-safetensors metadata/tokenizer files are private copies so in-place edits
    # (e.g., replacing chat_template.jinja) cannot mutate the base checkpoint.
    for rel in ("config.json", "tokenizer.json", "chat_template.jinja"):
        assert not (out / rel).samefile(case.base / rel)
    (out / "chat_template.jinja").write_text("official template\n")
    assert (case.base / "chat_template.jinja").read_text() == "original template\n"
    # Untouched safetensors shards still hardlink when supported.
    assert (out / SHARDS[2]).samefile(case.base / SHARDS[2])
    assert (out / "mtp.safetensors").samefile(case.base / "mtp.safetensors")


@pytest.mark.parametrize(("option", "value"), [
    ("peft_type", "IA3"), ("use_rslora", True), ("use_dora", True), ("fan_in_fan_out", True),
    ("rank_pattern", {"module": 3}), ("alpha_pattern", {"module": 6}),
    ("r", 0), ("r", 2.5), ("lora_alpha", None),
])
def test_unsupported_adapter_config_fails_before_staging(tmp_path, case, option, value):
    path = case.adapter / "adapter_config.json"
    config = json.loads(path.read_text())
    path.write_text(json.dumps({**config, option: value}))
    with pytest.raises(ValueError, match=option):
        merge_checkpoint(case.base, case.adapter, tmp_path / "out")
    assert not (tmp_path / "out").exists()
    assert not (tmp_path / "out.tmp").exists()


@pytest.mark.parametrize(("name", "message"), [
    ("other.tensor", "Unmapped"),
    ("language_model.layers.3.attn.wr_du.lora_A.weight", "Unpaired"),
    (HF + ".lora_B.weight", "Duplicate"),
])
def test_no_adapter_tensor_is_silently_dropped(tmp_path, case, name, message):
    _write_shard(case.adapter / "extra.safetensors", {name: ("F32", np.ones((3, 17), dtype="<f4"))})
    with pytest.raises(ValueError, match=message):
        merge_checkpoint(case.base, case.adapter, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("mismatch", ["dtype", "shape", "missing", "factor_dtype"])
def test_dry_run_checks_every_merge_target(tmp_path, case, mismatch):
    if mismatch == "factor_dtype":
        _write_shard(case.adapter / "adapter_model-00001-of-00002.safetensors", {
            HF + ".lora_A.weight": ("U8", np.zeros((3, 17), dtype="u1")),
            TINKER + ".lora_A.weight": ("F32", np.ones((3, 13), dtype="<f4")),
        })
    else:
        key = Q if mismatch != "missing" else "model.other.weight"
        dtype = "F16" if mismatch == "dtype" else "BF16"
        shape = (17, 19) if mismatch == "shape" else (19, 17)
        _write_shard(case.base / SHARDS[0], {key: (dtype, np.zeros(shape, dtype="<u2"))})
    with pytest.raises(ValueError, match="BF16|shapes|Missing|floating-point"):
        merge_checkpoint(case.base, case.adapter, tmp_path / "out", dry_run=True)
    assert not (tmp_path / "out.tmp").exists()


def test_dry_run_and_existing_output_or_stage(tmp_path, case):
    out, stage = tmp_path / "out", tmp_path / "out.tmp"
    plan = merge_checkpoint(case.base, case.adapter, out, dry_run=True)
    assert plan["dry_run"] and set(plan["modified_keys"]) == {Q, GATE}
    assert not out.exists() and not stage.exists()
    stage.mkdir()
    (stage / "another-writer").touch()
    with pytest.raises(FileExistsError):
        merge_checkpoint(case.base, case.adapter, out)
    assert (stage / "another-writer").exists()
    out.mkdir()
    (out / "keep").touch()
    with pytest.raises(FileExistsError):
        merge_checkpoint(case.base, case.adapter, out)
    assert (out / "keep").exists()
    with pytest.raises(ValueError, match="outside"):
        merge_checkpoint(case.base, case.adapter, case.base / "nested-output")


def test_stale_shard_index_is_rejected_before_writing(tmp_path, case):
    index = case.base / "model.safetensors.index.json"
    metadata = json.loads(index.read_text())
    metadata["weight_map"][Q] = SHARDS[2]
    index.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="Shard index"):
        merge_checkpoint(case.base, case.adapter, tmp_path / "out")
    assert not (tmp_path / "out.tmp").exists()


def test_failed_verification_rolls_back_private_shards(tmp_path, case, monkeypatch):
    snapshot = _snapshot(case.base)
    out = tmp_path / "out"

    def fail(base, stage, targets, *, reference_metrics):
        assert not out.exists() and stage == tmp_path / "out.tmp"
        assert (base / SHARDS[0]).read_bytes() != (stage / SHARDS[0]).read_bytes()
        raise ValueError("verification failed")

    monkeypatch.setattr(native_merge, "verify_merged_checkpoint", fail)
    with pytest.raises(ValueError, match="verification failed"):
        merge_checkpoint(case.base, case.adapter, out)
    assert not out.exists() and not (tmp_path / "out.tmp").exists()
    assert _snapshot(case.base) == snapshot


def test_hardlink_fallback_and_independent_verification(tmp_path, case, monkeypatch):
    def refuse_link(*_args):
        raise OSError("cross-device link")

    monkeypatch.setattr(os, "link", refuse_link)
    out = tmp_path / "out"
    report = merge_checkpoint(case.base, case.adapter, out, verify=False)
    assert not report["verified"]
    assert not (out / SHARDS[2]).samefile(case.base / SHARDS[2])
    assert verify_merged_checkpoint(case.base, out, {Q, GATE})["verified"]


def test_nearest_even_midpoints_and_stochastic_probabilities(tmp_path):
    base, adapter = tmp_path / "base", tmp_path / "adapter"
    base.mkdir()
    adapter.mkdir()
    (base / "config.json").write_text('{"model_type":"inkling2_loop"}')
    (adapter / "adapter_config.json").write_text('{"peft_type":"LORA","r":1,"lora_alpha":1}')
    # F64 values straddling a BF16 midpoint all round to the same FP32 value.
    # The last 4096 elements each have a one-quarter-ULP update.
    half = 2.0 ** -8
    deltas = np.r_[[half, 3 * half, half - 2**-40, half + 2**-40, 2**-134, 3 * 2**-134],
                   np.full(4096, half / 2)].reshape(1, -1)
    old = np.ones_like(deltas)
    old[0, 4:6] = 0
    # A typical HF snapshot is a set of relative symlinks to read-only blobs.
    blob = tmp_path / "blob"
    _write_shard(blob, {Q: ("BF16", _bf16_words(old))})
    blob.chmod(0o444)
    (base / "model.safetensors").symlink_to("../blob")
    (tmp_path / "tokens").mkdir()
    (tmp_path / "tokens/vocab").write_bytes(b"original")
    (base / "tiktoken").symlink_to("../tokens", target_is_directory=True)
    _write_shard(adapter / "adapter_model.safetensors", {
        HF + ".lora_A.weight": ("F64", deltas),
        HF + ".lora_B.weight": ("F64", np.ones((1, 1))),
    })
    for mode in ("nearest", "stochastic"):
        out = tmp_path / mode
        merge_checkpoint(base, adapter, out, rounding=mode, seed=215)
        assert not (out / "model.safetensors").samefile(blob)
        assert (out / "tiktoken/vocab").read_bytes() == b"original"
        raw = _read_shard(out / "model.safetensors")[1][Q]
        words = np.frombuffer(raw, dtype="<u2").reshape(1, -1)
        lo, hi, nearest = _reference_neighbors(old + deltas)
        if mode == "nearest":
            np.testing.assert_array_equal(words, nearest)
        else:
            assert ((words == hi) | (words == lo)).all()
            assert np.mean(words[0, 6:] == hi[0, 6:]) == pytest.approx(0.25, abs=0.03)


def test_verify_without_report_measures_stored_changes(tmp_path, case):
    out = tmp_path / "out"
    report = merge_checkpoint(case.base, case.adapter, out)
    (out / "merge-report.json").unlink()
    (out / "target.sha256").unlink()
    checked = verify_merged_checkpoint(case.base, out, report["modified_keys"])
    for key, stats in checked["tensors"].items():
        assert stats["relative_delta_norm"] == report["tensors"][key]["relative_delta_norm"]
        assert stats["changed_element_fraction"] == report["tensors"][key]["changed_element_fraction"]
        assert stats["projected_survival"] is stats["cosine_fidelity"] is None


def test_remerge_preserves_previous_checkpoint_and_its_reports(tmp_path, case):
    first, second = tmp_path / "first", tmp_path / "second"
    merge_checkpoint(case.base, case.adapter, first)
    snapshot = _snapshot(first)
    merge_checkpoint(first, case.adapter, second, scale=-1)
    assert _snapshot(first) == snapshot
    assert verify_merged_checkpoint(first, second, case.products)["verified"]


def test_qwen4_moe_fp8_native_merge_preserves_experts_ple_vision_and_mtp(tmp_path):
    base, adapter, out = tmp_path / "base", tmp_path / "adapter", tmp_path / "merged"
    base.mkdir()
    adapter.mkdir()
    (base / "config.json").write_text('{"model_type":"qwen4_moe"}\n')
    (base / "tokenizer-compat").mkdir()
    (base / "tokenizer-compat" / "chat_template.jinja").write_text("{{ messages }}")

    rng = np.random.default_rng(404)
    q_key = "model.language_model.layers.3.self_attn.q_proj.weight"
    lin_key = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
    exp_key = "model.language_model.layers.0.mlp.experts.0.gate_proj.weight"
    exp_scale = "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv"
    ple_key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.0.weight"
    vis_key = "model.visual.blocks.0.attn.qkv.weight"
    mtp_key = "mtp.layers.0.self_attn.q_proj.weight"

    q_w = _bf16_words(rng.normal(size=(16, 12)))
    lin_w = _bf16_words(rng.normal(size=(18, 12)))
    shards = {
        "model-00001-of-00002.safetensors": {
            q_key: ("BF16", q_w),
            lin_key: ("BF16", lin_w),
            exp_key: ("F8_E4M3", rng.integers(0, 256, (16, 16), dtype="u1")),
            exp_scale: ("F32", np.array([[0.25]], dtype="<f4")),
        },
        "model-00002-of-00002.safetensors": {
            ple_key: ("F8_E4M3", rng.integers(0, 256, (32, 8), dtype="u1")),
            vis_key: ("BF16", _bf16_words(rng.normal(size=(12, 12)))),
            mtp_key: ("BF16", _bf16_words(rng.normal(size=(12, 12)))),
        },
    }
    weight_map = {}
    for fname, tensors in shards.items():
        _write_shard(base / fname, tensors)
        weight_map.update(dict.fromkeys(tensors, fname))
    (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))

    (adapter / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "r": 4, "lora_alpha": 8,
        "use_rslora": False, "use_dora": False, "rank_pattern": {}, "alpha_pattern": {},
    }))
    _write_shard(adapter / "adapter_model.safetensors", {
        f"base_model.model.{q_key.removesuffix('.weight')}.lora_A.weight": ("F32", rng.normal(0, 0.05, (4, 12)).astype("<f4")),
        f"base_model.model.{q_key.removesuffix('.weight')}.lora_B.weight": ("F32", rng.normal(0, 0.05, (16, 4)).astype("<f4")),
        f"base_model.model.{lin_key.removesuffix('.weight')}.lora_A.weight": ("F32", rng.normal(0, 0.05, (4, 12)).astype("<f4")),
        f"base_model.model.{lin_key.removesuffix('.weight')}.lora_B.weight": ("F32", rng.normal(0, 0.05, (18, 4)).astype("<f4")),
    })

    report = merge_checkpoint(base, adapter, out, rounding="stochastic", seed=0)
    assert report["adapter_type"] == "qwen4_moe"
    assert report["verified"] is True
    assert set(report["modified_keys"]) == {q_key, lin_key}
    # Untouched shard is hardlinked directly; modified shard is private copy
    assert not (out / "model-00001-of-00002.safetensors").samefile(base / "model-00001-of-00002.safetensors")
    assert (out / "model-00002-of-00002.safetensors").samefile(base / "model-00002-of-00002.safetensors")
    # Routed FP8 expert + scale inside the modified shard remain byte-identical
    _, orig_s1 = _read_shard(base / "model-00001-of-00002.safetensors")
    _, merg_s1 = _read_shard(out / "model-00001-of-00002.safetensors")
    assert _sha(orig_s1[exp_key]) == _sha(merg_s1[exp_key])
    assert _sha(orig_s1[exp_scale]) == _sha(merg_s1[exp_scale])
    assert _sha(orig_s1[q_key]) != _sha(merg_s1[q_key])
    assert _sha(orig_s1[lin_key]) != _sha(merg_s1[lin_key])
    assert verify_merged_checkpoint(base, out, {q_key, lin_key})["verified"] is True
