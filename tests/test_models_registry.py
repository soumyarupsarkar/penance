import json
import re
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from penance.config import ModelSpec, PenanceRecipeConfig, load_config, save_config
from penance.merge import merge_checkpoint
from penance.models import (
    GenericHFAdapter,
    Inkling2LoopAdapter,
    Qwen4MoeAdapter,
    detect_model_adapter,
    get_model_adapter,
    register_model_adapter,
)


PROJECTIONS = {
    "q_proj.linear": "wq_du",
    "k_proj.linear": "wk_dv",
    "v_proj.linear": "wv_dv",
    "relative_position_bias.linear": "wr_du",
    "o_proj.linear": "wo_ud",
    "o_proj.gate_proj": "gate_attn",
}


@pytest.mark.parametrize(("model_type", "expected"), [
    ("llama", GenericHFAdapter),
    ("gpt2", GenericHFAdapter),
    ("inkling2_loop", Inkling2LoopAdapter),
    ("qwen4_moe", Qwen4MoeAdapter),
    ("qwen4_moe_text", GenericHFAdapter),
])
def test_detect_adapter(tmp_path, model_type, expected):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}))
    assert isinstance(detect_model_adapter(tmp_path), expected)
    assert isinstance(get_model_adapter(model_type), expected)


def test_register_adapter_alias(tmp_path):
    class CustomAdapter(GenericHFAdapter):
        name = "custom_test_model"

    register_model_adapter(CustomAdapter.name, CustomAdapter)
    custom = get_model_adapter(CustomAdapter.name)
    register_model_adapter("test_alias", custom)
    (tmp_path / "config.json").write_text('{"model_type":"test_alias"}')
    assert isinstance(custom, CustomAdapter)
    assert detect_model_adapter(tmp_path) is custom


def test_exact_inkling_training_targets():
    regex = Inkling2LoopAdapter().resolve_target_modules()
    assert regex == (
        r"^model\.language_model\.layers\.\d+\.self_attn\."
        r"(?:q_proj\.linear|k_proj\.linear|v_proj\.linear|relative_position_bias\.linear|o_proj\.linear|o_proj\.gate_proj)$"
    )
    language = {
        f"model.language_model.layers.{layer}.self_attn.{projection}"
        for layer in range(24) for projection in PROJECTIONS
    }
    other = {name.replace("language_model", "vision_tower") for name in language}
    other |= {name.replace("self_attn", "mlp.experts.0") for name in language}
    other |= {name + ".weight" for name in language}
    assert len(language) == 144
    assert {name for name in language | other if re.fullmatch(regex, name)} == language


@pytest.mark.parametrize(("hf", "native"), PROJECTIONS.items())
def test_bidirectional_mapping_and_pairing(hf, native):
    adapter = Inkling2LoopAdapter()
    short = f"layers.17.self_attn.{hf}"
    canonical = "model.language_model." + short
    weight = f"model.llm.layers.17.attn.{native}.weight"
    tinker = f"language_model.layers.17.attn.{native}"
    assert adapter.native_to_hf(weight) == canonical
    for stem in [short, canonical, "base_model.model." + canonical, tinker, "base_model.model." + tinker]:
        assert adapter.hf_to_native(stem) == weight
        for suffix in [".weight", ".default.weight", ""]:
            a, b = (f"{stem}.lora_{side}{suffix}" for side in "AB")
            assert adapter.pair_lora_keys([b, a]) == {weight: (a, b)}


@pytest.mark.parametrize("stem", [
    "model.vision_tower.layers.1.self_attn.q_proj.linear",
    "model.language_model.layers.1.mlp.experts.0.q_proj.linear",
    "model.language_model.layers.1.self_attn.unknown.linear",
    "language_model.layers.1.attn.wq_du.weight",
    "base_model.model.layers.1.attn.gate_expert",
])
def test_unknown_stems_are_rejected(stem):
    with pytest.raises(ValueError, match="Unmapped"):
        Inkling2LoopAdapter().hf_to_native(stem)
    with pytest.raises(ValueError, match="Unmapped"):
        Inkling2LoopAdapter().native_to_hf(stem + ".weight")


def test_unpaired_unknown_and_duplicate_adapter_tensors():
    adapter = Inkling2LoopAdapter()
    hf = "model.language_model.layers.0.self_attn.q_proj.linear"
    tinker = "language_model.layers.0.attn.wq_du"
    a, b = (hf + f".lora_{side}.weight" for side in "AB")
    for keys, message in [
        ([a], "Unpaired"), ([b], "Unpaired"), ([a, b, hf + ".bias"], "Unmapped"),
        ([a, b, a], "Duplicate"), ([a, hf + ".lora_B.other.weight"], "Unpaired"),
        ([a, b, tinker + ".lora_A.weight", tinker + ".lora_B.weight"], "Multiple"),
    ]:
        with pytest.raises(ValueError, match=message):
            adapter.pair_lora_keys(keys)


def test_generic_attention_detection_and_explicit_targets():
    def model(*names):
        return SimpleNamespace(named_modules=lambda: [(name, object()) for name in names])

    adapter = GenericHFAdapter()
    llama = model(*(f"layers.1.self_attn.{side}_proj" for side in "qkvo"), "layers.1.mlp.up_proj")
    assert set(adapter.resolve_target_modules(llama)) == {f"{side}_proj" for side in "qkvo"}
    gpt = model("h.0.attn.c_attn", "h.0.attn.c_proj", "h.0.mlp.c_proj")
    assert set(adapter.resolve_target_modules(gpt)) == {"c_attn", "h.0.attn.c_proj"}
    unfamiliar = model("blocks.0.mixer.custom_projection")
    with pytest.raises(ValueError, match="target_modules"):
        adapter.resolve_target_modules(unfamiliar)
    assert adapter.resolve_target_modules(unfamiliar, ModelSpec(target_modules=["custom_projection"])) == [
        "custom_projection"
    ]
    regex = r"^blocks\.\d+\.mixer\.custom_projection$"
    assert adapter.resolve_target_modules(unfamiliar, ModelSpec(target_modules_regex=regex)) == regex


def test_generic_dispatch_calls_peft_and_preserves_tokenizer(tmp_path, monkeypatch):
    base, factors, out = (tmp_path / name for name in ("base", "adapter", "merged"))
    base.mkdir()
    factors.mkdir()
    (base / "config.json").write_text('{"model_type":"gpt2"}')
    (base / "model-00001-of-00001.safetensors").write_bytes(b"original")
    (base / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"transformer.wte.weight": "model-00001-of-00001.safetensors"}
    }))
    (base / "mtp.safetensors").write_bytes(b"auxiliary")
    (base / "tiktoken").mkdir()
    (base / "tiktoken" / "vocab").write_bytes(b"tokens")

    auto, peft = Mock(), Mock()
    layer = SimpleNamespace(scale_layer=Mock())
    wrapped = peft.from_pretrained.return_value
    wrapped.modules.return_value = [object(), layer]

    def save(path):
        (path / "model.safetensors").write_bytes(b"merged")
        (path / "config.json").write_text('{"saved":true}')

    wrapped.merge_and_unload.return_value.save_pretrained.side_effect = save
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoModelForCausalLM=auto))
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(PeftModel=peft))
    monkeypatch.setitem(sys.modules, "peft.tuners.lora.layer", SimpleNamespace(LoraLayer=type(layer)))
    assert merge_checkpoint(base, factors, out, scale=0.25)["method"] == "peft"
    auto.from_pretrained.assert_called_once_with(base, dtype="auto")
    peft.from_pretrained.assert_called_once_with(auto.from_pretrained.return_value, factors)
    wrapped.merge_and_unload.assert_called_once_with(safe_merge=True)
    layer.scale_layer.assert_called_once_with(0.25)
    assert (out / "model.safetensors").read_bytes() == b"merged"
    assert (out / "mtp.safetensors").read_bytes() == b"auxiliary"
    assert json.loads((out / "config.json").read_text()) == {"saved": True}
    assert (out / "tiktoken" / "vocab").read_bytes() == b"tokens"
    assert not (out / "model.safetensors.index.json").exists()
    assert not (out / "model-00001-of-00001.safetensors").exists()


@pytest.mark.parametrize("extension", [".json", ".yaml", ".yml"])
def test_recipe_round_trip_and_partial_defaults(tmp_path, extension):
    config = PenanceRecipeConfig.from_dict({
        "model": {"name": "tiny", "adapter_type": "generic_hf", "target_modules": ["q_proj"]},
        "train": {"algorithm": "offline_clean_kl", "lr": 0.0007},
        "eval": {"agentdojo_attacks": ["test"], "judge_budget_cap_usd": 1.5},
    })
    path = tmp_path / ("recipe" + extension)
    save_config(config, path)
    assert load_config(path) == config
    assert PenanceRecipeConfig().eval.agentdojo_attacks == []


@pytest.mark.parametrize("data", [
    {"train": {"algorithm": "invalid"}}, {"model": {"adapter_type": "invalid"}},
    {"train": {"typo": 42}}, {"model": []}, {"unexpected": {}},
])
def test_invalid_recipe(data):
    with pytest.raises(ValueError):
        PenanceRecipeConfig.from_dict(data)


def test_qwen4_moe_targets_and_mapping():
    adapter = Qwen4MoeAdapter()
    assert adapter.uses_native_merge is True
    regex = adapter.resolve_target_modules()

    full_layers = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]
    linear_layers = [i for i in range(40) if i not in full_layers]
    full_projs = ("q_proj", "k_proj", "v_proj", "o_proj")
    linear_projs = ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")

    expected = (
        {f"model.language_model.layers.{i}.self_attn.{p}" for i in full_layers for p in full_projs}
        | {f"model.language_model.layers.{i}.linear_attn.{p}" for i in linear_layers for p in linear_projs}
    )
    assert len(expected) == 190

    excluded = {
        "model.language_model.layers.3.self_attn.indexer.index_qk_proj",
        "model.language_model.layers.0.linear_attn.conv1d",
        "model.language_model.layers.0.mlp.shared_expert.gate_proj",
        "model.language_model.layers.0.mlp.experts.0.gate_proj",
        "model.language_model.layers.0.mlp.gate",
        "model.language_model.layers.1.ple.key_proj",
        "model.visual.blocks.0.attn.qkv",
        "mtp.layers.0.self_attn.q_proj",
        "lm_head",
    }
    assert {name for name in expected | excluded if re.fullmatch(regex, name)} == expected

    # Allowed native BF16 mappings include self_attn, linear_attn, and opt-in mlp.shared_expert
    for stem in (
        "model.language_model.layers.3.self_attn.q_proj",
        "model.language_model.layers.0.linear_attn.in_proj_qkv",
        "model.language_model.layers.0.mlp.shared_expert.down_proj",
        "model.language_model.layers.3.self_attn.indexer.index_qk_proj",
    ):
        weight = stem + ".weight"
        assert adapter.native_to_hf(weight) == stem
        for variant in (stem, "base_model.model." + stem, stem.removeprefix("model.language_model.")):
            assert adapter.hf_to_native(variant) == weight

    # Protected / quantized subsystems must always be rejected
    for bad in (
        "model.language_model.layers.0.mlp.experts.0.gate_proj",
        "model.language_model.layers.0.mlp.gate",
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding",
        "model.visual.blocks.0.attn.qkv",
        "mtp.layers.0.self_attn.q_proj",
        "model.language_model.layers.0.linear_attn.conv1d",
    ):
        with pytest.raises(ValueError, match="Unmapped"):
            adapter.hf_to_native(bad)
        with pytest.raises(ValueError, match="Unmapped"):
            adapter.native_to_hf(bad + ".weight")

    # Recipe config accepts adapter_type=qwen4_moe
    cfg = PenanceRecipeConfig.from_dict({"model": {"name": "cf35b", "adapter_type": "qwen4_moe"}})
    assert cfg.model.adapter_type == "qwen4_moe"
