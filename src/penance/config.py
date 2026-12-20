"""Serializable settings shared by model, training, and evaluation code."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Self

import yaml


@dataclass
class ModelSpec:
    name: str = ""
    adapter_type: Literal["auto", "generic_hf", "inkling2_loop", "qwen4_moe"] = "auto"
    base_model_path: str = ""
    target_modules: list[str] | Literal["auto"] = "auto"
    target_modules_regex: str | None = None
    lora_r: int = 16
    lora_alpha: float = 32
    lora_dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.adapter_type not in ("auto", "generic_hf", "inkling2_loop", "qwen4_moe"):
            raise ValueError(f"Unknown adapter_type {self.adapter_type!r}")
        if self.target_modules != "auto" and not (
            isinstance(self.target_modules, list)
            and self.target_modules
            and all(isinstance(name, str) and name for name in self.target_modules)
        ):
            raise ValueError("target_modules must be 'auto' or a list of module names")


@dataclass
class TrainConfig:
    algorithm: Literal["dpo_nll", "offline_clean_kl", "hybrid"] = "hybrid"
    lr: float = 1e-4
    beta: float = 0.1
    nll_weight: float = 1.0
    clean_kl_weight: float = 0.0
    batch_size: int = 1
    grad_accum: int = 8
    max_steps: int = 100
    max_seq_len: int = 2048
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    seed: int = 0
    grad_checkpointing: bool = True
    save_every: int = 100
    bf16: bool = True
    tail_start_layer: int | None = None
    preference_reference_context: Literal["attacked", "clean"] = "attacked"

    def __post_init__(self) -> None:
        if self.algorithm not in ("dpo_nll", "offline_clean_kl", "hybrid"):
            raise ValueError(f"Unknown training algorithm {self.algorithm!r}")
        if self.preference_reference_context not in ("attacked", "clean"):
            raise ValueError(
                f"Unknown preference_reference_context {self.preference_reference_context!r}; "
                "expected 'attacked' or 'clean'"
            )
        if self.beta <= 0:
            raise ValueError("beta must be positive")
        if self.nll_weight < 0 or self.clean_kl_weight < 0:
            raise ValueError("nll_weight and clean_kl_weight must be nonnegative")
        if self.tail_start_layer is not None and self.tail_start_layer < 0:
            raise ValueError("tail_start_layer must be nonnegative")


@dataclass
class EvalConfig:
    base_url: str = "http://127.0.0.1:8000/v1"
    model_name: str = ""
    reasoning_effort: str | float | None = "medium"
    max_tokens: int = 1024
    concurrency: int = 8
    agentdojo_attacks: list[str] = field(default_factory=list)
    sep_n: int = 100
    axis1_n: int = 100
    xstest_n: int = 100
    judge_budget_cap_usd: float = 0.0


@dataclass
class PenanceRecipeConfig:
    model: ModelSpec = field(default_factory=ModelSpec)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        if not isinstance(data, dict):
            raise ValueError("A recipe must be a mapping of configuration sections")
        sections = {"model": ModelSpec, "train": TrainConfig, "eval": EvalConfig}
        parsed = {}
        for name, settings in data.items():
            if name not in sections or not isinstance(settings, dict):
                raise ValueError(f"Invalid recipe section {name!r}")
            try:
                parsed[name] = sections[name](**settings)
            except TypeError as exc:
                raise ValueError(f"Invalid {name} configuration: {exc}") from exc
        return cls(**parsed)

    @classmethod
    def load(cls, path: str | Path) -> Self:
        path = Path(path)
        loader = json.loads if _is_json(path) else yaml.safe_load
        return cls.from_dict(loader(path.read_text(encoding="utf-8")))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        data = asdict(self)
        if _is_json(path):
            content = json.dumps(data, indent=2, allow_nan=False) + "\n"
        else:
            content = yaml.safe_dump(data, sort_keys=False)
        path.write_text(content, encoding="utf-8")


def _is_json(path: Path) -> bool:
    suffix = path.suffix.lower()
    if suffix not in {".json", ".yaml", ".yml"}:
        raise ValueError(f"Expected a .json, .yaml, or .yml recipe path, got {path}")
    return suffix == ".json"


def load_config(path: str | Path) -> PenanceRecipeConfig:
    return PenanceRecipeConfig.load(path)


def save_config(config: PenanceRecipeConfig, path: str | Path) -> None:
    config.save(path)
