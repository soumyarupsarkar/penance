"""BF16 language attention projections in Inkling-2 native checkpoints."""

from __future__ import annotations

import re
from typing import Any

from penance.config import ModelSpec

from .registry import ModelAdapter


class Inkling2LoopAdapter(ModelAdapter):
    name = "inkling2_loop"
    uses_native_merge = True
    target_modules_regex = (
        r"^model\.language_model\.layers\.\d+\.self_attn\."
        r"(?:q_proj\.linear|k_proj\.linear|v_proj\.linear|relative_position_bias\.linear|o_proj\.linear|o_proj\.gate_proj)$"
    )
    _hf_names = {
        "q_proj.linear": "wq_du",
        "k_proj.linear": "wk_dv",
        "v_proj.linear": "wv_dv",
        "relative_position_bias.linear": "wr_du",
        "o_proj.linear": "wo_ud",
        "o_proj.gate_proj": "gate_attn",
    }
    _native_names = {native: hf for hf, native in _hf_names.items()}

    def resolve_target_modules(self, model: Any = None, spec: ModelSpec | None = None) -> str | list[str]:
        if spec is not None:
            if spec.target_modules_regex:
                return spec.target_modules_regex
            if spec.target_modules != "auto":
                return list(spec.target_modules)
        return self.target_modules_regex

    def hf_to_native(self, stem: str) -> str:
        match = re.fullmatch(
            r"(?:(?:model\.)?language_model\.)?layers\.(\d+)\.(self_attn|attn)\.(.+)",
            stem.removeprefix("base_model.model."),
        )
        if match:
            layer, block, projection = match.groups()
            if block == "self_attn" and projection in self._hf_names:
                return f"model.llm.layers.{layer}.attn.{self._hf_names[projection]}.weight"
            if block == "attn" and projection in self._native_names:
                return f"model.llm.layers.{layer}.attn.{projection}.weight"
        raise ValueError(f"Unmapped Inkling-2 adapter stem {stem!r}")

    def native_to_hf(self, key: str) -> str:
        match = re.fullmatch(r"model\.llm\.layers\.(\d+)\.attn\.(\w+)\.weight", key)
        if match and match[2] in self._native_names:
            return f"model.language_model.layers.{match[1]}.self_attn.{self._native_names[match[2]]}"
        raise ValueError(f"Unmapped Inkling-2 checkpoint weight {key!r}")
