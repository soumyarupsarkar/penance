"""Model-specific LoRA target selection and checkpoint naming conventions."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from collections.abc import Iterable
from pathlib import Path
from typing import Any, ClassVar

from penance.config import ModelSpec


class ModelAdapter(ABC):
    name: ClassVar[str]
    uses_native_merge: ClassVar[bool] = False

    @abstractmethod
    def resolve_target_modules(self, model: Any, spec: ModelSpec | None = None) -> list[str] | str:
        """Return a list of module names or a full-match regex for PEFT."""

    def hf_to_native(self, stem: str) -> str:
        """Translate an adapter module stem into a checkpoint weight key."""
        return stem.removeprefix("base_model.model.") + ".weight"

    def native_to_hf(self, key: str) -> str:
        """Return the canonical HF module stem for a checkpoint weight."""
        if not key.endswith(".weight"):
            raise ValueError(f"Unmapped checkpoint weight {key!r}")
        return key.removesuffix(".weight")

    def pair_lora_keys(self, keys: Iterable[str]) -> dict[str, tuple[str, str]]:
        """Index each native weight by its unique, complete (A key, B key) pair."""
        grouped: dict[tuple[str, str | None], dict[str, str]] = {}
        for key in keys:
            match = re.fullmatch(r"(.+)\.lora_([AB])(?:(?:\.([^.]+))?\.weight)?", key)
            if not match:
                raise ValueError(f"Unmapped adapter tensor {key!r}")
            stem, side, label = match.groups()
            pair = grouped.setdefault((stem, label), {})
            if side in pair:
                raise ValueError(f"Duplicate adapter tensor {key!r}")
            pair[side] = key

        pairs = {}
        for (stem, _), pair in grouped.items():
            native = self.hf_to_native(stem)
            if pair.keys() != {"A", "B"}:
                raise ValueError(f"Unpaired LoRA tensors for {stem!r}")
            if native in pairs:
                raise ValueError(f"Multiple LoRA pairs map to {native!r}")
            pairs[native] = (pair["A"], pair["B"])
        if not pairs:
            raise ValueError("No LoRA tensor pairs in the adapter")
        return pairs

    def merge_hf(self, base_dir: Path, adapter_dir: Path, out_dir: Path, scale: float = 1.0) -> None:
        """Save standard HF model weights in an empty staging directory."""
        raise NotImplementedError(f"{self.name} does not implement a standard HF merge")


_REGISTRY: dict[str, ModelAdapter] = {}


def register_model_adapter(name: str, adapter: ModelAdapter | type[ModelAdapter]) -> None:
    """Register an adapter class or instance under an HF model type or alias."""
    instance = adapter() if isinstance(adapter, type) else adapter
    if not isinstance(instance, ModelAdapter):
        raise TypeError("adapter must be a ModelAdapter instance or class")
    _REGISTRY[name.casefold()] = instance


def get_model_adapter(model_type_or_name: str) -> ModelAdapter:
    """Use the generic Hugging Face adapter for unregistered model types."""
    return _REGISTRY.get(model_type_or_name.casefold(), _REGISTRY["generic_hf"])


def detect_model_adapter(model_dir: str | Path) -> ModelAdapter:
    """Detect the architecture from local config.json without loading weights."""
    config = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    return get_model_adapter(config.get("model_type", "generic_hf"))
