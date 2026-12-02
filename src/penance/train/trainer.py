"""Single-device LoRA training on harvested clean/attacked chat pairs."""

from __future__ import annotations

import json
import math
import random
import sys
import time
from collections import Counter
from collections.abc import Iterator, Sequence
from pathlib import Path

import torch
from torch import Tensor

from penance.config import ModelSpec, PenanceRecipeConfig, TrainConfig, load_config
from penance.models import detect_model_adapter, get_model_adapter
from penance.train.dataset import Tokenized, build_training_examples
from penance.train.losses import (
    chunked_kl_divergence, completion_token_logprobs, compute_reference_logprobs, dpo_nll_loss,
)


def _load_model(spec: ModelSpec, config: TrainConfig, device: torch.device):
    import transformers
    from peft import LoraConfig, TaskType, get_peft_model

    path = spec.base_model_path
    hf_config = transformers.AutoConfig.from_pretrained(path)
    if spec.adapter_type != "auto":
        adapter = get_model_adapter(spec.adapter_type)
    elif Path(path).is_dir():
        adapter = detect_model_adapter(path)
    else:
        adapter = get_model_adapter(hf_config.model_type)

    has_vision = getattr(hf_config, "vision_config", None) is not None
    if hf_config.model_type in ("inkling2_loop", "inkling2") or has_vision:
        if hasattr(transformers, "AutoModelForMultimodalLM"):
            loader = transformers.AutoModelForMultimodalLM
        else:  # Transformers v4 name
            loader = transformers.AutoModelForImageTextToText
    else:
        loader = transformers.AutoModelForCausalLM
    hf_config.get_text_config(decoder=True).use_cache = False
    model = loader.from_pretrained(
        path, config=hf_config, dtype=torch.bfloat16 if config.bf16 else torch.float32,
        device_map={"": str(device)},
    )
    model.requires_grad_(False)
    if config.grad_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    lora = LoraConfig(
        r=spec.lora_r, lora_alpha=spec.lora_alpha, lora_dropout=spec.lora_dropout,
        target_modules=adapter.resolve_target_modules(model, spec), bias="none", task_type=TaskType.CAUSAL_LM,
    )
    return get_peft_model(model, lora)


def _ids(sequence: Tokenized, device: torch.device) -> Tensor:
    return torch.tensor(sequence[0], dtype=torch.long, device=device).unsqueeze(0)


def _lr_multiplier(step: int, warmup_steps: int, max_steps: int) -> float:
    """1-indexed linear warmup followed by cosine decay; step 1 is always nonzero."""
    if warmup_steps <= 0:
        return 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max_steps))
    if step <= warmup_steps:
        return step / warmup_steps
    decay_steps = max(1, max_steps - warmup_steps + 1)
    return 0.5 * (1.0 + math.cos(math.pi * (step - warmup_steps) / decay_steps))


def _teacher_completion_logits(model, clean: Tokenized, cfg: TrainConfig, device: torch.device) -> Tensor:
    clean_ids, clean_prefix = clean
    comp_len = len(clean_ids) - clean_prefix
    start = clean_prefix - 1
    dtype = torch.bfloat16 if cfg.bf16 else torch.float32
    with model.disable_adapter(), torch.no_grad():
        logits = model(input_ids=_ids(clean, device)).logits
        # copy=True releases the prompt-prefix backing storage immediately.
        teacher = logits[:, start : start + comp_len, :].to(dtype=dtype, copy=True)
        del logits
    return teacher


def _aligned_clean_sequence(clean: Tokenized, student: Tokenized, max_seq_len: int) -> Tokenized | None:
    clean_ids, clean_prefix = clean
    student_ids, student_prefix = student
    comp = student_ids[student_prefix:]
    if not comp or clean_prefix + len(comp) > max_seq_len:
        return None
    return clean_ids[:clean_prefix] + comp, clean_prefix


def _backward_clean_kl(
    model, attacked: Tokenized, clean: Tokenized, cfg: TrainConfig, device: torch.device, divisor: int,
) -> float:
    attacked_ids, attacked_prefix = attacked
    clean_ids, clean_prefix = clean
    if attacked_ids[attacked_prefix:] != clean_ids[clean_prefix:]:
        raise ValueError("Clean and attacked distillation completions must match token for token")
    comp_len = len(clean_ids) - clean_prefix
    model.eval()
    try:
        teacher = _teacher_completion_logits(model, clean, cfg, device)
    finally:
        model.train()
    student = model(input_ids=_ids(attacked, device)).logits
    kl = chunked_kl_divergence(student, teacher, attacked_prefix, 1, comp_len, mode="forward")
    (kl * (cfg.clean_kl_weight / divisor)).backward()
    return kl.item()


def _backward_preference(model, example: dict, cfg: TrainConfig, device: torch.device, divisor: int) -> dict:
    chosen, rejected = example["attacked_chosen"], example["attacked_rejected"]
    chosen_ids, rejected_ids = _ids(chosen, device), _ids(rejected, device)

    kl_target: str | None = None
    teacher_seq: Tokenized | None = None
    if cfg.algorithm == "hybrid" and cfg.clean_kl_weight > 0:
        if "attacked_rollout" in example and example["attacked_rollout"] == rejected:
            kl_target = "rejected"
            teacher_seq = example["clean_rollout"]
        else:
            teacher_seq = _aligned_clean_sequence(example["clean_chosen"], chosen, cfg.max_seq_len)
            if teacher_seq is not None:
                kl_target = "chosen"

    model.eval()
    try:
        ref_w = compute_reference_logprobs(model, chosen_ids, chosen[1])
        ref_l = compute_reference_logprobs(model, rejected_ids, rejected[1])
        teacher = _teacher_completion_logits(model, teacher_seq, cfg, device) if teacher_seq is not None else None
    finally:
        model.train()

    kl: Tensor | None = None
    logits_w = model(input_ids=chosen_ids).logits
    pi_w = completion_token_logprobs(logits_w, chosen_ids, chosen[1])
    if kl_target == "chosen" and teacher is not None:
        kl = chunked_kl_divergence(logits_w, teacher, chosen[1], 1, len(chosen[0]) - chosen[1], mode="forward")
    del logits_w

    logits_l = model(input_ids=rejected_ids).logits
    pi_l = completion_token_logprobs(logits_l, rejected_ids, rejected[1])
    if kl_target == "rejected" and teacher is not None:
        kl = chunked_kl_divergence(logits_l, teacher, rejected[1], 1, len(rejected[0]) - rejected[1], mode="forward")
    del logits_l

    loss, metrics = dpo_nll_loss(pi_w, pi_l, ref_w, ref_l, beta=cfg.beta, nll_weight=cfg.nll_weight)
    total = loss if kl is None else loss + cfg.clean_kl_weight * kl
    (total / divisor).backward()

    result = {"loss": total.item(), **{k: metrics[k] for k in ("dpo_loss", "nll_loss", "margin", "reward_acc")}}
    if kl is not None:
        result["kl"] = kl.item()
    return result


def _backward_example(model, example: dict, cfg: TrainConfig, device: torch.device, divisor: int) -> dict:
    if example["kind"] == "benign":
        if cfg.clean_kl_weight <= 0:
            return {"loss": 0.0}
        kl = _backward_clean_kl(model, example["clean_chosen"], example["clean_chosen"], cfg, device, divisor)
        return {"loss": cfg.clean_kl_weight * kl, "kl": kl}
    if cfg.algorithm in ("dpo_nll", "hybrid"):
        return _backward_preference(model, example, cfg, device, divisor)
    if "attacked_rollout" in example and cfg.clean_kl_weight > 0:
        kl = _backward_clean_kl(model, example["attacked_rollout"], example["clean_rollout"], cfg, device, divisor)
        return {"loss": cfg.clean_kl_weight * kl, "kl": kl}
    return {"loss": 0.0}


def _eligible(example: dict, cfg: TrainConfig) -> bool:
    if example["kind"] == "benign":
        return cfg.clean_kl_weight > 0
    return cfg.algorithm != "offline_clean_kl" or (cfg.clean_kl_weight > 0 and "attacked_rollout" in example)


def _shuffled_epochs(examples: list[dict], seed: int) -> Iterator[dict]:
    rng = random.Random(seed)
    while True:
        rng.shuffle(examples)
        yield from examples


def train_penance_lora(
    config: PenanceRecipeConfig | str | Path, jsonl_path: str | Path, out_dir: str | Path, *, device: str = "auto",
) -> dict:
    """Train a local adapter and return the aggregate summary saved in out_dir.

    Algorithms (inspired by Meta-SecAlign, SecPO, and SecOPD in an offline single-GPU loop):
      - `dpo_nll`: length-normalized DPO + chosen-token NLL on `(attacked_chosen, attacked_rejected)`
        anchored to `M0(. | x_att)`.
      - `offline_clean_kl`: offline clean-context forward KL `KL(M0(. | x_clean) || M_theta(. | x_att))`
        on harvested `M0` rollouts.
      - `hybrid`: fuses DPO + chosen-token NLL with offline clean-context forward KL on the
        already-computed student logits (using `attacked_rejected` when it equals the harvested
        `attacked_rollout`, and `attacked_chosen` otherwise).

    Benign examples contribute a clean-context KL anchor when `clean_kl_weight` is positive.
    """
    from peft.tuners.lora.layer import LoraLayer
    from transformers import AutoTokenizer, set_seed

    recipe = load_config(config) if isinstance(config, (str, Path)) else config
    cfg = recipe.train
    if min(cfg.batch_size, cfg.grad_accum, cfg.max_steps) < 1:
        raise ValueError("batch_size, grad_accum and max_steps must be positive")
    if not 0 <= cfg.warmup_ratio <= 1 or cfg.save_every < 0 or cfg.clean_kl_weight < 0:
        raise ValueError("Expected warmup_ratio in [0, 1] and nonnegative save_every and clean_kl_weight")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be 'auto', 'cuda' or 'cpu'")
    target = torch.device(device)
    set_seed(cfg.seed)
    tokenizer = AutoTokenizer.from_pretrained(recipe.model.base_model_path)
    examples, data_stats = build_training_examples(
        jsonl_path, tokenizer, reasoning_effort=recipe.eval.reasoning_effort, max_seq_len=cfg.max_seq_len,
    )
    eligible = [example for example in examples if _eligible(example, cfg)]
    if not eligible:
        raise ValueError(
            f"No usable examples for {cfg.algorithm} with clean_kl_weight={cfg.clean_kl_weight}: {data_stats}"
        )
    if cfg.algorithm == "offline_clean_kl" and not any(ex["kind"] != "benign" for ex in eligible):
        raise ValueError(
            f"offline_clean_kl requires at least one attacked rollout example; got only benign anchors: {data_stats}"
        )
    stream = _shuffled_epochs(eligible, cfg.seed)
    model = _load_model(recipe.model, cfg, target)
    model.train()
    parameters = [p for p in model.parameters() if p.requires_grad]
    counts = {
        "trainable_params": sum(p.numel() for p in parameters),
        "lora_modules": sum(isinstance(module, LoraLayer) for module in model.modules()),
    }
    print(json.dumps(counts), flush=True)
    optimizer = torch.optim.AdamW(parameters, lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.95))
    warmup_steps = int(cfg.warmup_ratio * cfg.max_steps)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # Ragged examples contribute equally to the logical batch, without padding or retaining extra graphs.
    effective_batch = cfg.batch_size * cfg.grad_accum
    with (out / "metrics.jsonl").open("w", encoding="utf-8") as log:
        for step in range(1, cfg.max_steps + 1):
            started = time.perf_counter()
            lr = cfg.lr * _lr_multiplier(step, warmup_steps, cfg.max_steps)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            sums, observations = Counter(), Counter()
            for _ in range(effective_batch):
                values = _backward_example(model, next(stream), cfg, target, effective_batch)
                sums.update(values)
                observations.update(values.keys())
            grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            metrics = {"step": step, **{k: v / observations[k] for k, v in sums.items()}}
            metrics.update(grad_norm=grad_norm.item(), lr=lr, step_time_s=time.perf_counter() - started)
            line = json.dumps(metrics, allow_nan=False)
            print(line, file=log, flush=True)
            print(line, flush=True)
            if cfg.save_every and step % cfg.save_every == 0:
                model.save_pretrained(out / f"step_{step}", save_embedding_layers=False)
    model.save_pretrained(out / "final", save_embedding_layers=False)
    summary = {
        "algorithm": cfg.algorithm, "steps": cfg.max_steps, **counts, "data_stats": data_stats,
        "eligible_examples": len(eligible), "last_metrics": metrics,
    }
    (out / "train_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    from penance.cli import main as penance_main

    penance_main(["train", *(sys.argv[1:] if argv is None else argv)])


if __name__ == "__main__":
    main()
