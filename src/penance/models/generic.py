"""Standard Hugging Face causal language models."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from penance.config import ModelSpec

from .registry import ModelAdapter


class GenericHFAdapter(ModelAdapter):
    name = "generic_hf"

    def resolve_target_modules(self, model: Any, spec: ModelSpec | None = None) -> list[str] | str:
        if spec is not None:
            if spec.target_modules_regex is not None:
                return spec.target_modules_regex
            if spec.target_modules != "auto":
                return list(spec.target_modules)

        projections = {
            "q_proj", "k_proj", "v_proj", "o_proj", "c_attn", "c_proj",
            "query_key_value", "qkv_proj", "Wqkv", "out_proj",
        }
        attention_only = {"query", "key", "value", "dense", "q", "k", "v", "o", "proj"}
        paths: dict[str, list[str]] = defaultdict(list)
        for path, _ in model.named_modules():
            leaf = path.rsplit(".", 1)[-1]
            if leaf in projections or leaf in attention_only:
                paths[leaf].append(path)

        targets = []
        for leaf, names in paths.items():
            attention = [
                name for name in names
                if any("attn" in part or "attention" in part for part in name.lower().split(".")[:-1])
            ]
            if attention:
                # GPT-2, for example, also has an MLP named c_proj.
                targets.extend([leaf] if len(attention) == len(names) else attention)
            elif leaf in projections:
                targets.append(leaf)
        if not targets:
            raise ValueError("Could not detect attention projections. Set target_modules or target_modules_regex.")
        return sorted(targets)

    def merge_hf(self, base_dir: Path, adapter_dir: Path, out_dir: Path, scale: float = 1.0) -> None:
        from peft import PeftModel
        from peft.tuners.lora.layer import LoraLayer
        from transformers import AutoModelForCausalLM

        base = AutoModelForCausalLM.from_pretrained(base_dir, dtype="auto")
        model = PeftModel.from_pretrained(base, adapter_dir)
        if scale != 1.0:
            for layer in model.modules():
                if isinstance(layer, LoraLayer):
                    layer.scale_layer(scale)
        merged = model.merge_and_unload(safe_merge=True)
        merged.save_pretrained(out_dir)
