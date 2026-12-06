"""BF16 language attention, DeltaNet, and shared-expert projections in Qwen4 MoE checkpoints."""

from __future__ import annotations

import re
from typing import Any

from penance.config import ModelSpec

from .registry import ModelAdapter


class Qwen4MoeAdapter(ModelAdapter):
    """Adapter for Qwen4MoE (`qwen4_moe`) BF16, block-FP8, and NVFP4 checkpoints.

    Targets the native BF16 full-attention (`self_attn`) and Gated DeltaNet
    (`linear_attn`) projections by default while leaving all routed MoE experts,
    N-gram PLE tables, vision encoder weights, routers, hyper-connections, and
    MTP layers byte-identical during native BF16 in-place merging.
    """

    name = "qwen4_moe"
    uses_native_merge = True
    target_modules_regex = (
        r"^model\.language_model\.layers\.\d+\.(?:"
        r"self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|"
        r"linear_attn\.(?:in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)"
        r")$"
    )
    _allowed_projections: dict[str, frozenset[str]] = {
        "self_attn": frozenset({"q_proj", "k_proj", "v_proj", "o_proj", "indexer.index_qk_proj"}),
        "linear_attn": frozenset({"in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"}),
        "mlp.shared_expert": frozenset({"gate_proj", "up_proj", "down_proj"}),
    }

    def resolve_target_modules(self, model: Any = None, spec: ModelSpec | None = None) -> str | list[str]:
        if spec is not None:
            if spec.target_modules_regex:
                return spec.target_modules_regex
            if spec.target_modules != "auto":
                return list(spec.target_modules)
        return self.target_modules_regex

    def hf_to_native(self, stem: str) -> str:
        cleaned = stem.removeprefix("base_model.model.")
        match = re.fullmatch(
            r"(?:(?:model\.)?language_model\.)?layers\.(\d+)\.(self_attn|linear_attn|mlp\.shared_expert)\.(.+)",
            cleaned,
        )
        if match:
            layer, block, projection = match.groups()
            if projection in self._allowed_projections[block]:
                return f"model.language_model.layers.{layer}.{block}.{projection}.weight"
        raise ValueError(f"Unmapped Qwen4 MoE adapter stem {stem!r}")

    def native_to_hf(self, key: str) -> str:
        match = re.fullmatch(
            r"model\.language_model\.layers\.(\d+)\.(self_attn|linear_attn|mlp\.shared_expert)\.(.+)\.weight",
            key,
        )
        if match and match[3] in self._allowed_projections[match[2]]:
            return f"model.language_model.layers.{match[1]}.{match[2]}.{match[3]}"
        raise ValueError(f"Unmapped Qwen4 MoE checkpoint weight {key!r}")
