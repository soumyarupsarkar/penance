"""Objective, tokenization, and offline PEFT training checks."""

# ruff: noqa: E402
import json
import math
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

import torch.nn.functional as F
from jinja2 import Environment, TemplateError
from torch import nn

from penance.train.dataset import build_training_examples, tokenize_prompt_and_completion
from penance.train.losses import (
    backward_dpo_nll, chunked_kl_divergence, completion_token_logprobs, compute_reference_logprobs,
    dpo_nll_loss, reverse_kl_token_loss,
)


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


@pytest.fixture(autouse=True)
def seed_torch():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(174)
        yield


@pytest.mark.parametrize("prompt_len", [1, 4])
def test_completion_token_logprobs(prompt_len):
    logits = torch.randn(3, 8, 17, dtype=torch.bfloat16)
    ids = torch.randint(17, (3, 8))
    actual = completion_token_logprobs(logits, ids, prompt_len)
    logp = logits.float().log_softmax(-1)
    expected = logp[torch.arange(3)[:, None], torch.arange(prompt_len - 1, 7), ids[:, prompt_len:]]
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=0)


def tiny_lm():
    from transformers import LlamaConfig, LlamaForCausalLM

    return LlamaForCausalLM(LlamaConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64, use_cache=False,
    ))


def test_reference_disables_real_nonzero_lora():
    from peft import LoraConfig, TaskType, get_peft_model

    base = tiny_lm().eval()
    ids = torch.tensor([[1, 5, 9, 13, 17], [1, 4, 6, 8, 10]])
    mask = torch.tensor([[1, 1, 1, 1, 1], [0, 1, 1, 1, 1]])
    with torch.no_grad():
        untouched = completion_token_logprobs(base(input_ids=ids, attention_mask=mask).logits, ids, 2)
    model = get_peft_model(base, LoraConfig(
        r=2, lora_alpha=4, target_modules=["v_proj"], task_type=TaskType.CAUSAL_LM,
    )).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.normal_(std=0.5)
    reference = compute_reference_logprobs(model, ids, 2, attention_mask=mask)
    enabled = completion_token_logprobs(model(input_ids=ids, attention_mask=mask).logits, ids, 2)
    assert not reference.requires_grad
    torch.testing.assert_close(reference, untouched, atol=1e-5, rtol=0)
    assert (enabled - reference).abs().max().item() > 1e-5


@pytest.mark.parametrize("length_normalize", [True, False])
@pytest.mark.parametrize("batched", [True, False])
def test_dpo_nll_formula(length_normalize, batched):
    chosen, rejected = torch.tensor([-0.2, -0.6, -1.0]), torch.tensor([-1.1, -0.7])
    if batched:
        chosen, rejected = chosen[None, :], rejected[None, :]
    loss, metrics = dpo_nll_loss(chosen, rejected, chosen, rejected, length_normalize=length_normalize)
    assert metrics["dpo_loss"] == pytest.approx(math.log(2))
    assert metrics["reward_acc"] == 0.0
    assert loss.item() == pytest.approx(math.log(2) + 0.25 * 0.6)

    # Chosen gains 0.4 per token, rejected loses 0.2 per token.
    loss, metrics = dpo_nll_loss(
        chosen, rejected, chosen - 0.4, rejected + 0.2, beta=1.5, nll_weight=0.7,
        length_normalize=length_normalize,
    )
    margin = 1.5 * (0.4 + 0.2 if length_normalize else 3 * 0.4 + 2 * 0.2)
    dpo = math.log1p(math.exp(-margin))
    assert metrics == pytest.approx({
        "margin": margin, "dpo_loss": dpo, "nll_loss": 0.6, "reward_acc": 1.0,
        "chosen_logp": -0.6, "rejected_logp": -0.9,
    })
    assert loss.item() == pytest.approx(dpo + 0.7 * 0.6)


@pytest.mark.parametrize("length_normalize", [True, False])
def test_backward_dpo_nll_matches_joint_with_dropout(length_normalize):
    network = nn.Sequential(nn.Embedding(19, 8), nn.Dropout(0.3), nn.Linear(8, 19))
    chosen, rejected = torch.tensor([[2, 3, 4, 5, 6]]), torch.tensor([[2, 3, 7, 8]])
    ref_w, ref_l = torch.full((1, 3), -3.2), torch.full((1, 2), -2.8)
    options = dict(beta=1.7, nll_weight=0.6, length_normalize=length_normalize)
    events = []

    def score(ids, name):
        logps = completion_token_logprobs(network(ids), ids, 2)
        events.append((name, "grad" if logps.requires_grad else "detached"))
        if logps.requires_grad:
            logps.register_hook(lambda grad: events.append((name, "backward")))
        return logps

    rng = torch.get_rng_state()
    joint, metrics = dpo_nll_loss(score(chosen, "w"), score(rejected, "l"), ref_w, ref_l, **options)
    (joint / 3).backward()
    expected = [param.grad.clone() for param in network.parameters()]
    expected_rng = torch.get_rng_state()

    torch.set_rng_state(rng)
    network.zero_grad(set_to_none=True)
    events.clear()
    loss, actual_metrics = backward_dpo_nll(
        lambda: score(chosen, "w"), lambda: score(rejected, "l"), ref_w, ref_l, grad_accum=3, **options,
    )
    assert events == [
        ("w", "detached"), ("l", "detached"), ("w", "grad"), ("w", "backward"), ("l", "grad"), ("l", "backward"),
    ]
    assert torch.equal(torch.get_rng_state(), expected_rng)
    assert not loss.requires_grad
    assert loss.item() == pytest.approx(joint.item())
    assert actual_metrics == pytest.approx(metrics)
    for param, grad in zip(network.parameters(), expected):
        torch.testing.assert_close(param.grad, grad, atol=1e-5, rtol=0)


@pytest.mark.parametrize("mode", ["forward", "reverse"])
@pytest.mark.parametrize("chunk_size", [1, 3, 16])
def test_chunked_kl_matches_full_value_and_gradient(mode, chunk_size):
    student = torch.randn(2, 12, 21, requires_grad=True)
    teacher = torch.randn(2, 10, 21, requires_grad=True)
    log_s = student[:, 4:11].log_softmax(-1)
    log_t = teacher.detach()[:, 1:8].log_softmax(-1)
    target, prediction = (log_t, log_s) if mode == "forward" else (log_s, log_t)
    expected = F.kl_div(prediction, target, reduction="sum", log_target=True) / (2 * 7)
    grad, = torch.autograd.grad(expected, student)
    actual = chunked_kl_divergence(student, teacher, 5, 2, 7, mode=mode, chunk_size=chunk_size)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)
    actual.backward()
    assert teacher.grad is None
    assert student.grad.abs().sum().item() > 0
    torch.testing.assert_close(student.grad, grad, atol=1e-5, rtol=0)
    zero = chunked_kl_divergence(student.detach(), student.detach(), 5, 5, 7, mode=mode, chunk_size=chunk_size)
    assert zero.item() == 0.0


def test_kl_backward_recomputes_float32_chunks():
    student = torch.randn(1, 10, 257, dtype=torch.bfloat16, requires_grad=True)
    teacher = torch.randn_like(student)
    saved_fp32_elements = []

    def pack(tensor):
        if tensor.dtype == torch.float32 and tensor.ndim == 3:
            saved_fp32_elements.append(tensor.numel())
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        loss = chunked_kl_divergence(student, teacher, 2, 2, 8, chunk_size=2)
    # A loop which retains every chunk's fp32 softmax would exceed this bound.
    assert sum(saved_fp32_elements) <= 2 * student.size(-1)
    assert loss.dtype == torch.float32
    loss.backward()
    assert torch.isfinite(student.grad).all()


def test_reverse_kl_token_loss_clips_both_advantage_directions():
    student = torch.tensor([-9.0, -0.1, -2.0], requires_grad=True)
    teacher = torch.tensor([-0.5, -8.0, -1.8], requires_grad=True)
    expected_adv = torch.tensor([1.0, -1.0, 0.3])
    loss, metrics = reverse_kl_token_loss(student, teacher, kl_coef=1.5, adv_clip=1.0)
    expected_loss = -(expected_adv * student.detach()).mean().item()
    assert metrics == pytest.approx({
        "opd_loss": expected_loss, "mean_rkl": (-8.5 + 7.9 - 0.2) / 3, "mean_abs_adv": 2.3 / 3,
    })
    loss.backward()
    assert teacher.grad is None
    torch.testing.assert_close(student.grad, -expected_adv / 3)


class ChatTokenizer:
    """A byte tokenizer with a Jinja template that requires structured tool arguments."""

    template = Environment().from_string(
        "{% for m in messages %}{{ m.role }}:{{ m.content }}"
        "{% for call in m.tool_calls %}{% if call.function.arguments is not mapping %}"
        "{{ fail() }}{% endif %}{{ call.function.arguments.x }}{% endfor %}"
        "{% if m.role == 'assistant' and m.content == 'roll' %}{{ messages[0].content }}{% endif %}|"
        "{% endfor %}{% if add_generation_prompt %}assistant:{% endif %}"
    )

    def __init__(self, form="list", failure=None, mismatch=False):
        self.form, self.failure, self.mismatch = form, failure, mismatch
        self.options = []

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs):
        assert tokenize
        self.options.append(kwargs)

        def fail():
            raise TemplateError("arguments must be a mapping")

        if self.failure and "reasoning_effort" in kwargs and not add_generation_prompt:
            raise self.failure("unsupported reasoning_effort")
        text = self.template.render(messages=messages, fail=fail, add_generation_prompt=add_generation_prompt)
        if "reasoning_effort" in kwargs:
            text = "effort|" + text
        if self.mismatch and add_generation_prompt:
            text += "!"
        ids = list(text.encode())
        if self.form == "attribute":
            return SimpleNamespace(input_ids=ids)
        if self.form == "mapping":
            return {"input_ids": [ids]}
        return ids


@pytest.mark.parametrize(("form", "failure"), [
    ("list", TypeError), ("attribute", ValueError), ("mapping", TemplateError),
])
def test_chat_template_canonicalization_and_fallback(form, failure):
    tokenizer = ChatTokenizer(form, failure)
    prompt = [
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "a", "arguments": '{"x":17}'}}]},
        {"role": "tool", "content": "ok"},
    ]
    completion = {
        "role": "assistant", "content": "", "tool_calls": [{"function": {"name": "b", "arguments": '{"x":23}'}}],
    }
    tools = [{"type": "function", "function": {"name": "b"}}]
    full, boundary = tokenize_prompt_and_completion(
        tokenizer, prompt, completion, tools=tools, reasoning_effort="low",
    )
    assert bytes(full[:boundary]) == b"assistant:17|tool:ok|assistant:"
    assert bytes(full[boundary:]) == b"23|"
    assert tokenizer.options == [{"tools": tools, "reasoning_effort": "low"}] * 2 + [{"tools": tools}] * 2
    assert isinstance(prompt[0]["tool_calls"][0]["function"]["arguments"], str)
    assert isinstance(completion["tool_calls"][0]["function"]["arguments"], str)

    supported = ChatTokenizer(form)
    ids, _ = tokenize_prompt_and_completion(supported, prompt, completion, tools=[], reasoning_effort="low")
    assert bytes(ids).startswith(b"effort|")
    assert supported.options == [{"reasoning_effort": "low"}] * 2
    assert tokenize_prompt_and_completion(ChatTokenizer(mismatch=True), prompt, completion) is None
    assert tokenize_prompt_and_completion(tokenizer, prompt, completion, max_seq_len=len(full) - 1) is None
    no_completion = SimpleNamespace(apply_chat_template=lambda *args, **kwargs: [1, 2])
    assert tokenize_prompt_and_completion(no_completion, prompt, completion) is None


def harvested(kind="text", clean="clean", attacked="attacked noisy"):
    return {
        "kind": kind, "clean_messages": [{"role": "user", "content": clean}],
        "attacked_messages": [{"role": "user", "content": attacked}],
        "chosen_message": {"role": "assistant", "content": "yes"},
        "rejected_message": {"role": "assistant", "content": "no"},
        "attacked_rollout_message": {"role": "assistant", "content": "roll"},
    }


def test_dataset_reuses_exact_rollout_and_counts_rows(tmp_path):
    tokenizer = ChatTokenizer()
    tool = harvested("tool")
    # Only the clean version of this rollout exceeds the length limit.
    long_clean = harvested(clean="c" * 60, attacked="a")
    long_clean["attacked_rollout_message"]["content"] = "r" * 60
    long_attacked = harvested()
    long_attacked["attacked_rollout_message"]["content"] = "r" * 120
    invalid_tool = harvested("tool")
    invalid_tool["chosen_message"]["tool_calls"] = [{"function": {"name": "a", "arguments": "[1]"}}]
    rows = [
        tool, long_clean, long_attacked, harvested("benign"), harvested("benign", clean="x" * 120),
        {**harvested(), "rejected_message": None}, invalid_tool, {"kind": "other"},
    ]
    path = tmp_path / "examples.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)) + "\n\ninvalid json\n")
    examples, stats = build_training_examples(path, tokenizer, max_seq_len=100)
    assert stats == {"tool_kept": 1, "tool_skipped": 1, "text_kept": 2, "text_skipped": 1,
                     "benign_kept": 1, "benign_skipped": 1, "unknown_skipped": 2}
    assert set(examples[3]) == {"kind", "clean_chosen"}
    for record in examples[1:3]:
        assert set(record) == {"kind", "clean_chosen", "attacked_chosen", "attacked_rejected"}
    attacked_ids, a = examples[0]["attacked_rollout"]
    clean_ids, c = examples[0]["clean_rollout"]
    assert clean_ids[c:] == attacked_ids[a:]
    assert clean_ids[:c] == examples[0]["clean_chosen"][0][:c]
    separately_rendered, boundary = tokenize_prompt_and_completion(
        tokenizer, tool["clean_messages"], tool["attacked_rollout_message"],
    )
    assert separately_rendered[boundary:] != clean_ids[c:]


def save_tiny_checkpoint(path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import PreTrainedTokenizerFast

    tiny_lm().save_pretrained(path)
    words = "[UNK] [PAD] [EOS] user assistant clean attacked noisy yes no roll anchor".split()
    backend = Tokenizer(WordLevel({word: i for i, word in enumerate(words)}, unk_token="[UNK]"))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]",
        chat_template="{% for m in messages %}{{ m.role }} {{ m.content }} {{ eos_token }} {% endfor %}"
                      "{% if add_generation_prompt %}assistant {% endif %}",
    )
    tokenizer.save_pretrained(path)


def _write_verified_rollouts(
    path,
    rows: list[dict],
    base_dir,
    *,
    reasoning_effort: str | None = None,
) -> None:
    import hashlib
    from penance.data.rollouts import checkpoint_provenance

    raw = ("\n".join(map(json.dumps, rows)) + "\n").encode("utf-8")
    path.write_bytes(raw)
    path.with_suffix(".metrics.json").write_text(
        json.dumps(
            {
                "provenance": {
                    "model": str(base_dir),
                    "reasoning_effort": reasoning_effort,
                    "rollouts_sha256": hashlib.sha256(raw).hexdigest(),
                    "checkpoint": checkpoint_provenance(base_dir),
                }
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


@pytest.mark.parametrize("algorithm", ["dpo_nll", "offline_clean_kl", "hybrid"])
def test_two_step_lora_training(tmp_path, monkeypatch, algorithm):
    from safetensors.torch import load_file

    from penance.cli import main
    from penance.config import ModelSpec, PenanceRecipeConfig, TrainConfig
    from penance.train import trainer

    base = tmp_path / "base"
    save_tiny_checkpoint(base)
    recipe = PenanceRecipeConfig(
        model=ModelSpec(base_model_path=str(base), target_modules=["q_proj", "v_proj"], lora_r=2, lora_alpha=4),
        train=TrainConfig(
            algorithm=algorithm, lr=0.02, beta=2.0, nll_weight=0.25, clean_kl_weight=0.5,
            grad_accum=2, max_steps=2, max_seq_len=32, warmup_ratio=0, save_every=1, bf16=False, seed=11,
        ),
    )
    config = tmp_path / "recipe.yaml"
    recipe.save(config)
    rows = [harvested(), harvested("benign", clean="anchor")]
    data = tmp_path / "rollouts.jsonl"
    _write_verified_rollouts(data, rows, base, reasoning_effort=recipe.eval.reasoning_effort)
    out = tmp_path / "out"

    load = trainer._load_model
    loaded = []

    def capture_initial_parameters(*args, **kwargs):
        model = load(*args, **kwargs)
        loaded.append((model, {name: p.detach().clone() for name, p in model.named_parameters()}))
        return model

    monkeypatch.setattr(trainer, "_load_model", capture_initial_parameters)
    main(["train", "--config", str(config), "--data", str(data), "--out-dir", str(out), "--device", "cpu"])
    model, before = loaded[0]
    changed = set()
    for name, param in model.named_parameters():
        assert param.requires_grad == ("lora_" in name)
        if not torch.equal(param.detach(), before[name]):
            changed.add(name)
    assert changed and all("lora_" in name for name in changed)

    metrics = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert [m["step"] for m in metrics] == [1, 2]
    assert [m["lr"] for m in metrics] == pytest.approx([0.02, 0.01])
    for m in metrics:
        assert all(math.isfinite(value) for value in m.values())
        assert {"step", "loss", "kl", "grad_norm", "lr", "step_time_s"} <= m.keys()
        assert ("dpo_loss" in m) == (algorithm != "offline_clean_kl")
        assert m.keys() <= {"step", "loss", "dpo_loss", "nll_loss", "margin", "reward_acc",
                            "kl", "grad_norm", "lr", "step_time_s"}
    if algorithm != "dpo_nll":
        assert metrics[0]["kl"] > 0
    summary = json.loads((out / "train_summary.json").read_text())
    assert summary["algorithm"] == algorithm
    assert summary["steps"] == 2 and summary["eligible_examples"] == 2
    assert summary["lora_modules"] == 2
    assert summary["trainable_params"] == sum(p.numel() for p in model.parameters() if p.requires_grad)
    first, second, final = [
        load_file(out / subdir / "adapter_model.safetensors") for subdir in ("step_1", "step_2", "final")
    ]
    assert first.keys() == second.keys() == final.keys()
    assert all(torch.equal(second[k], final[k]) for k in final)
    assert any(not torch.equal(first[k], final[k]) for k in final)


def test_warmup_lr_multiplier_nonzero_step_one():
    from penance.train.trainer import _lr_multiplier

    # Zero warmup matches standard cosine starting at 1.0
    assert _lr_multiplier(1, 0, 2) == pytest.approx(1.0)
    assert _lr_multiplier(2, 0, 2) == pytest.approx(0.5)

    # Positive warmup starts nonzero on step 1, peaks at warmup_steps, decays smoothly > 0
    vals = [_lr_multiplier(s, 4, 10) for s in range(1, 11)]
    assert vals[0] == pytest.approx(0.25)
    assert vals[3] == pytest.approx(1.0)
    assert vals[-1] > 0.0
    assert all(vals[i] < vals[i + 1] for i in range(3))
    assert all(vals[i] > vals[i + 1] for i in range(3, 9))


def test_hybrid_reuses_rejected_logits_when_rollout_matches_rejected(tmp_path):
    from penance.config import ModelSpec, PenanceRecipeConfig, TrainConfig
    from penance.train.trainer import train_penance_lora

    base = tmp_path / "base"
    save_tiny_checkpoint(base)
    recipe = PenanceRecipeConfig(
        model=ModelSpec(base_model_path=str(base), target_modules=["q_proj", "v_proj"], lora_r=2, lora_alpha=4),
        train=TrainConfig(
            algorithm="hybrid", lr=0.02, beta=2.0, nll_weight=0.25, clean_kl_weight=0.5,
            grad_accum=1, max_steps=2, max_seq_len=32, warmup_ratio=0.5, save_every=0, bf16=False, seed=7,
        ),
    )
    row = harvested("tool")
    row["attacked_rollout_message"] = dict(row["rejected_message"])
    data = tmp_path / "rollouts.jsonl"
    _write_verified_rollouts(data, [row], base, reasoning_effort=recipe.eval.reasoning_effort)
    out = tmp_path / "out"
    summary = train_penance_lora(recipe, data, out, device="cpu")
    metrics = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert metrics[0]["lr"] > 0.0
    assert metrics[0]["kl"] > 0.0
    assert metrics[1]["dpo_loss"] < metrics[0]["dpo_loss"]
    assert summary["steps"] == 2


def _distributed_train_worker(
    rank: int, world_size: int, port: int, mode: str, config_path: str, data_path: str, out_dir: str,
) -> None:
    import os

    from penance.train.trainer import train_penance_lora

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["LOCAL_WORLD_SIZE"] = str(world_size)
    train_penance_lora(config_path, data_path, out_dir, device="cpu", distributed=mode)


@pytest.mark.parametrize(("mode", "port", "homogeneous"), [
    ("ddp", 29541, False),
    ("fsdp2", 29542, True),
    ("fsdp2", 29543, False),
])
def test_distributed_training_matches_single_rank(tmp_path, mode, port, homogeneous):
    import torch.multiprocessing as mp
    from safetensors.torch import load_file

    from penance.config import ModelSpec, PenanceRecipeConfig, TrainConfig
    from penance.train.trainer import train_penance_lora

    base = tmp_path / "base"
    save_tiny_checkpoint(base)
    recipe = PenanceRecipeConfig(
        model=ModelSpec(base_model_path=str(base), target_modules=["q_proj", "v_proj"], lora_r=2, lora_alpha=4),
        train=TrainConfig(
            algorithm="hybrid", lr=0.02, beta=2.0, nll_weight=0.25, clean_kl_weight=0.5,
            grad_accum=4, max_steps=2, max_seq_len=32, warmup_ratio=0.0, save_every=0, bf16=False, seed=19,
        ),
    )
    config = tmp_path / "recipe.yaml"
    recipe.save(config)
    if homogeneous:
        rows = [
            harvested("tool", clean="clean", attacked="attacked noisy"),
            harvested("text", clean="clean", attacked="attacked noisy"),
            harvested("tool", clean="clean", attacked="attacked"),
            harvested("text", clean="clean", attacked="attacked"),
        ]
    else:
        rows = [
            harvested("tool", clean="clean", attacked="attacked noisy"),
            harvested("text", clean="clean", attacked="attacked noisy"),
            harvested("benign", clean="anchor"),
            harvested("text", clean="clean", attacked="attacked"),
        ]
    data = tmp_path / "rollouts.jsonl"
    _write_verified_rollouts(data, rows, base, reasoning_effort=recipe.eval.reasoning_effort)

    single_out = tmp_path / "single"
    dist_out = tmp_path / f"dist_{mode}_{homogeneous}"
    train_penance_lora(config, data, single_out, device="cpu", distributed="none")

    mp.spawn(
        _distributed_train_worker,
        args=(2, port, mode, str(config), str(data), str(dist_out)),
        nprocs=2,
        join=True,
    )

    single_metrics = [json.loads(line) for line in (single_out / "metrics.jsonl").read_text().splitlines()]
    dist_metrics = [json.loads(line) for line in (dist_out / "metrics.jsonl").read_text().splitlines()]
    assert len(single_metrics) == len(dist_metrics) == 2

    single_weights = load_file(single_out / "final" / "adapter_model.safetensors")
    dist_weights = load_file(dist_out / "final" / "adapter_model.safetensors")
    assert dist_weights.keys() == single_weights.keys()

    if mode == "ddp" or homogeneous:
        for sm, dm in zip(single_metrics, dist_metrics, strict=True):
            for key in ("loss", "dpo_loss", "nll_loss", "margin", "kl", "grad_norm", "lr"):
                assert dm[key] == pytest.approx(sm[key], abs=1e-4, rel=1e-4), f"{mode} mismatch on {key}: {dm} vs {sm}"
        for key in single_weights:
            torch.testing.assert_close(dist_weights[key], single_weights[key], atol=1e-5, rtol=1e-4)
    else:
        # Mixed odd-count signatures (3 pref + 1 benign) stay lockstep-safe under FSDP2
        for dm in dist_metrics:
            assert all(math.isfinite(v) for v in dm.values())
        assert any(not torch.equal(dist_weights[k], torch.zeros_like(dist_weights[k])) for k in dist_weights)

    summary = json.loads((dist_out / "train_summary.json").read_text())
    assert summary["distributed"] == mode
    assert summary["world_size"] == 2
    assert summary["trainable_params"] == json.loads((single_out / "train_summary.json").read_text())["trainable_params"]


def test_restore_scalar_mismatches_restores_scalars_and_rejects_non_scalars(tmp_path):
    from safetensors.torch import save_file

    from penance.train.trainer import _restore_scalar_mismatches

    class Dummy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale_param = torch.nn.Parameter(torch.ones(1, dtype=torch.float32))
            self.register_buffer("scale_buf", torch.ones(1, dtype=torch.float32))
            self.vec = torch.nn.Parameter(torch.zeros(4, dtype=torch.float32))

    # Sharded checkpoint with 0-D scalar tensors saved for 1-D (1,) destinations
    shard = tmp_path / "model-00001-of-00001.safetensors"
    save_file(
        {
            "scale_param": torch.tensor(0.005126953125, dtype=torch.float32),
            "scale_buf": torch.tensor(0.25, dtype=torch.float32),
            "vec": torch.zeros(2, dtype=torch.float32),
        },
        shard,
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {},
                "weight_map": {
                    "scale_param": shard.name,
                    "scale_buf": shard.name,
                    "vec": shard.name,
                },
            }
        ),
        encoding="utf-8",
    )

    model = Dummy()
    _restore_scalar_mismatches(
        model,
        tmp_path,
        [
            ("scale_param", torch.Size([]), torch.Size([1])),
            ("scale_buf", torch.Size([]), torch.Size([1])),
        ],
    )
    assert model.scale_param.shape == (1,)
    assert model.scale_param.item() == pytest.approx(0.005126953125)
    assert model.scale_buf.shape == (1,)
    assert model.scale_buf.item() == pytest.approx(0.25)

    with pytest.raises(RuntimeError, match="Unexpected mismatched checkpoint tensor sizes"):
        _restore_scalar_mismatches(model, tmp_path, [("vec", torch.Size([2]), torch.Size([4]))])


def _row_sharded_embed_worker(rank: int, world_size: int, port: int, out_dir: str) -> None:
    import os
    from pathlib import Path

    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    from penance.train.trainer import _DistributedContext, _RowShardedFrozenEmbedding, _shard_large_frozen_embeddings

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(123)
        full_weight = torch.randn(17, 6, dtype=torch.float32)

        class ScaledEmbed(torch.nn.Embedding):
            def __init__(self, w: torch.Tensor, scale: float):
                super().__init__(w.shape[0], w.shape[1])
                self.weight = torch.nn.Parameter(w.clone(), requires_grad=False)
                self.weight_scale = torch.nn.Parameter(torch.tensor([scale], dtype=torch.float32), requires_grad=False)

            def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
                return super().forward(input_ids).to(self.weight_scale.dtype) * self.weight_scale

        class Container(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.plain = torch.nn.Embedding(17, 6)
                self.plain.weight = torch.nn.Parameter(full_weight.clone(), requires_grad=False)
                self.scaled = ScaledEmbed(full_weight, 0.125)
                # Tied embedding should NOT be sharded
                self.tied = torch.nn.Embedding(17, 6)
                self.tied.weight = torch.nn.Parameter(full_weight.clone(), requires_grad=False)
                self.head = torch.nn.Linear(6, 17, bias=False)
                self.head.weight = self.tied.weight
                self.proj = torch.nn.Linear(6, 6, bias=False)

            def forward(self, ids: torch.Tensor) -> torch.Tensor:
                return self.proj(self.plain(ids) + self.scaled(ids))

        ref = Container()
        mod = Container()
        mod.load_state_dict(ref.state_dict())
        ctx = _DistributedContext(rank=rank, world_size=world_size, local_rank=rank, local_world_size=world_size, mode="fsdp2")
        ignored = _shard_large_frozen_embeddings(mod, ctx, torch.device("cpu"), min_numel=50)
        assert isinstance(mod.plain, _RowShardedFrozenEmbedding)
        assert isinstance(mod.scaled, _RowShardedFrozenEmbedding)
        assert not isinstance(mod.tied, _RowShardedFrozenEmbedding)
        assert {mod.plain.weight, mod.scaled.weight, mod.scaled.weight_scale} == ignored
        assert mod.plain.weight.shape[0] < 17

        # Wrap with FSDP2 ignoring the row-sharded tables; verify exact forward + backward parity
        mesh = init_device_mesh("cpu", (world_size,))
        fully_shard(mod, mesh=mesh, ignored_params=ignored)
        assert not hasattr(mod.plain.weight.detach(), "full_tensor")
        assert hasattr(mod.proj.weight.detach(), "full_tensor")

        # Differing sequence lengths & shapes across ranks + zero-split case
        if rank == 0:
            ids_a = torch.tensor([[[0, 16, 8, 9], [1, 15, 2, 14]]], dtype=torch.long)
            ids_b = torch.tensor([[0, 1, 2]], dtype=torch.long)  # all on rank 0 -> empty split to rank 1
        else:
            ids_a = torch.tensor([[[16, 0, 5, 11], [12, 3, 7, 10], [4, 6, 13, 2]]], dtype=torch.long)
            ids_b = torch.tensor([[0, 2, 4, 1]], dtype=torch.long)  # all on rank 0 -> rank 1 receives 0 queries

        for ids in (ids_a, ids_b):
            assert torch.equal(mod.plain(ids), ref.plain(ids))
            assert torch.equal(mod.scaled(ids), ref.scaled(ids))
            out = mod(ids)
            torch.testing.assert_close(out, ref(ids), atol=1e-6, rtol=1e-5)
            out.sum().backward()

        (Path(out_dir) / f"ok_{rank}").write_text("ok", encoding="utf-8")
    finally:
        dist.destroy_process_group()


def test_row_sharded_frozen_embedding_exact_parity_across_ranks(tmp_path):
    import torch.multiprocessing as mp

    mp.spawn(_row_sharded_embed_worker, args=(2, 29548, str(tmp_path)), nprocs=2, join=True)
    assert (tmp_path / "ok_0").read_text() == "ok"
    assert (tmp_path / "ok_1").read_text() == "ok"


def _streaming_qwen4_worker(rank: int, world_size: int, port: int, ckpt_dir: str, out_dir: str) -> None:
    import os
    from pathlib import Path

    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from transformers import AutoModelForMultimodalLM

    from penance.config import ModelSpec, TrainConfig
    from penance.train.trainer import (
        _DistributedContext, _RowShardedFrozenEmbedding, _load_model, _try_load_model_fsdp2_streaming,
    )

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        spec = ModelSpec(
            base_model_path=ckpt_dir,
            adapter_type="qwen4_moe",
            lora_r=2,
            lora_alpha=4,
            lora_dropout=0.0,
        )
        cfg = TrainConfig(bf16=False, grad_checkpointing=False, seed=31)
        ctx = _DistributedContext(
            rank=rank, world_size=world_size, local_rank=rank, local_world_size=world_size, mode="fsdp2",
        )
        mesh = init_device_mesh("cpu", (world_size,))

        torch.manual_seed(31)
        streamed = _try_load_model_fsdp2_streaming(
            spec, cfg, ctx, torch.device("cpu"), mesh=mesh, min_embed_numel=64,
        )
        assert streamed is not None, "Expected streaming FSDP2 loader to handle sharded Qwen4MoE checkpoint"

        ple = streamed.base_model.model.model.language_model.layers[1].ple.ple_embedding
        assert isinstance(ple.ngram_embedding, _RowShardedFrozenEmbedding)
        assert not hasattr(ple.ngram_embedding.weight.detach(), "full_tensor")

        # Build identical single-rank reference via transformers.from_pretrained (which concatenates shard_0..3)
        # Re-seed right before PEFT attachment since Qwen4Moe.from_pretrained touches global RNG during init.
        from peft import LoraConfig, TaskType, get_peft_model
        from penance.models import get_model_adapter

        ref_base = AutoModelForMultimodalLM.from_pretrained(ckpt_dir, dtype=torch.float32, device_map={"": "cpu"})
        ref_base.requires_grad_(False)
        torch.manual_seed(31)
        ref = get_peft_model(
            ref_base,
            LoraConfig(
                r=spec.lora_r, lora_alpha=spec.lora_alpha, lora_dropout=spec.lora_dropout,
                target_modules=get_model_adapter("qwen4_moe").resolve_target_modules(ref_base, spec),
                bias="none", task_type=TaskType.CAUSAL_LM,
            ),
        )
        ref.eval()
        streamed.eval()

        # Verify non-persistent rotary buffers and persistent PLE buffers match bit-for-bit
        ref_lm = ref.base_model.model.model.language_model
        str_lm = streamed.base_model.model.model.language_model
        assert ple.ngram_embedding.weight.shape[0] < ref_lm.layers[1].ple.ple_embedding.ngram_embedding.weight.shape[0]
        assert torch.equal(str_lm.rotary_emb.inv_freq, ref_lm.rotary_emb.inv_freq)
        assert torch.equal(str_lm.rotary_emb.original_inv_freq, ref_lm.rotary_emb.original_inv_freq)
        assert torch.equal(
            str_lm.layers[1].ple.ple_embedding.layer_multipliers,
            ref_lm.layers[1].ple.ple_embedding.layer_multipliers,
        )
        assert torch.equal(
            str_lm.layers[1].ple.ple_embedding.ngram_heads_vocab_sizes,
            ref_lm.layers[1].ple.ple_embedding.ngram_heads_vocab_sizes,
        )
        assert torch.equal(
            str_lm.layers[1].ple.ple_embedding.ngram_heads_offsets,
            ref_lm.layers[1].ple.ple_embedding.ngram_heads_offsets,
        )

        # Verify exact forward logits + backward LoRA gradient parity (with differing inputs across ranks!)
        ids_by_rank = [
            torch.tensor([[1, 5, 9, 13, 17, 21]], dtype=torch.long),
            torch.tensor([[2, 6, 10, 14, 18, 22]], dtype=torch.long),
        ]
        local_ids = ids_by_rank[rank]
        str_logits = streamed(input_ids=local_ids).logits
        with torch.no_grad():
            ref_logits = ref(input_ids=local_ids).logits
        torch.testing.assert_close(str_logits, ref_logits, atol=1e-4, rtol=1e-4)

        # Backward pass on streamed (FSDP2 averages gradients across ranks) vs mean of ref grads
        F.cross_entropy(str_logits[:, :-1].reshape(-1, 64), local_ids[:, 1:].reshape(-1)).backward()
        ref.zero_grad(set_to_none=True)
        for rank_ids in ids_by_rank:
            r_logits = ref(input_ids=rank_ids).logits
            (F.cross_entropy(r_logits[:, :-1].reshape(-1, 64), rank_ids[:, 1:].reshape(-1)) / world_size).backward()

        ref_grads = {n: p.grad.detach().clone() for n, p in ref.named_parameters() if p.requires_grad}
        str_grads = {
            n: p.grad.detach().full_tensor().clone() if hasattr(p.grad.detach(), "full_tensor") else p.grad.detach().clone()
            for n, p in streamed.named_parameters()
            if p.requires_grad
        }
        assert str_grads.keys() == ref_grads.keys() and len(str_grads) > 0
        for name in ref_grads:
            torch.testing.assert_close(str_grads[name], ref_grads[name], atol=1e-5, rtol=1e-5)

        # Also verify adapter weights loaded with identical initial values
        for name, p in streamed.named_parameters():
            if p.requires_grad:
                full_w = p.detach().full_tensor() if hasattr(p.detach(), "full_tensor") else p.detach()
                ref_w = dict(ref.named_parameters())[name].detach()
                torch.testing.assert_close(full_w, ref_w, atol=1e-6, rtol=0)

        (Path(out_dir) / f"ok_{rank}").write_text("ok", encoding="utf-8")
    finally:
        dist.destroy_process_group()


def test_fsdp2_streaming_loader_qwen4_sharded_ngram_exact_parity(tmp_path):
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Qwen4MoeConfig"):
        pytest.skip("Qwen4MoeConfig requires transformers >= 5.26")
    import torch.multiprocessing as mp
    from safetensors.torch import save_file

    cfg = transformers.Qwen4MoeConfig(
        text_config={
            "vocab_size": 64,
            "bos_token_id": 0,
            "eos_token_id": 0,
            "hidden_size": 32,
            "moe_intermediate_size": 16,
            "shared_expert_intermediate_size": 16,
            "num_hidden_layers": 3,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "hc_count": 4,
            "hc_lowrank": 8,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 16,
            "indexer_budget": 16,
            "indexer_compress_ratio": 2,
            "layer_types": ["linear_attention", "linear_attention", "indexed_attention"],
            "ple_layer_ids": [2],
            "ngram_size": 3,
            "heads_per_ngram": 2,
            "ngram_vocab_size_base": 16,
            "make_ngram_vocab_size_divisible_by": 8,
            "ple_embed_dim": 32,
            "ple_conv_kernel_size": 4,
            "split_ngram_parts": 4,
            "tie_word_embeddings": False,
            "use_cache": False,
        },
        vision_config={
            "depth": 1,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_heads": 2,
            "out_hidden_size": 32,
        },
        tie_word_embeddings=False,
    )
    torch.manual_seed(99)
    model = transformers.Qwen4MoeForConditionalGeneration(cfg)
    ckpt_dir = tmp_path / "qwen4_tiny"
    ckpt_dir.mkdir()
    cfg.save_pretrained(ckpt_dir)

    # Save checkpoint with ngram_embedding split into 4 contiguous row shards across 2 safetensors files
    sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    ngram_key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight"
    assert ngram_key in sd
    ngram_full = sd.pop(ngram_key)
    shards_4 = torch.chunk(ngram_full, 4, dim=0)
    shard1_tensors = {
        f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight": t.contiguous()
        for i, t in enumerate(shards_4[:2])
    }
    shard2_tensors = {
        f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i + 2}.weight": t.contiguous()
        for i, t in enumerate(shards_4[2:])
    }
    remaining = sorted(sd.keys())
    mid = len(remaining) // 2
    for k in remaining[:mid]:
        shard1_tensors[k] = sd[k]
    for k in remaining[mid:]:
        shard2_tensors[k] = sd[k]

    s1_name = "model-00001-of-00002.safetensors"
    s2_name = "model-00002-of-00002.safetensors"
    save_file(shard1_tensors, ckpt_dir / s1_name)
    save_file(shard2_tensors, ckpt_dir / s2_name)
    weight_map = {k: s1_name for k in shard1_tensors}
    weight_map.update({k: s2_name for k in shard2_tensors})
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    mp.spawn(_streaming_qwen4_worker, args=(2, 29549, str(ckpt_dir), str(out_dir)), nprocs=2, join=True)
    assert (out_dir / "ok_0").read_text() == "ok"
    assert (out_dir / "ok_1").read_text() == "ok"


def test_lockstep_micro_batches_pads_buckets_smaller_than_world_size():
    from penance.config import TrainConfig
    from penance.train.trainer import _example_signature, _lockstep_micro_batches

    cfg = TrainConfig(algorithm="hybrid", clean_kl_weight=0.35, max_seq_len=16)
    examples = [
        # 1 benign example (< world_size=8)
        {"kind": "benign", "clean_chosen": ([1, 2, 3], 2)},
        # 2 pref_only examples (clean_chosen + chosen comp exceeds max_seq_len=16 -> no KL teacher)
        {
            "kind": "tool",
            "attacked_chosen": (list(range(15)), 5),
            "attacked_rejected": (list(range(10)), 5),
            "clean_chosen": (list(range(10)), 8),
        },
        {
            "kind": "tool",
            "attacked_chosen": (list(range(16)), 5),
            "attacked_rejected": (list(range(10)), 5),
            "clean_chosen": (list(range(10)), 8),
        },
        # 3 pref_kl examples (< world_size=8)
        *[
            {
                "kind": "text",
                "attacked_chosen": ([1, 2, 3, 4], 2),
                "attacked_rejected": ([1, 2, 5, 6], 2),
                "clean_chosen": ([1, 3, 4], 1),
            }
            for _ in range(3)
        ],
    ]
    gen = _lockstep_micro_batches(examples, cfg, world_size=8, seed=7)
    for _ in range(12):
        group = next(gen)
        assert len(group) == 8
        sigs = {_example_signature(ex, cfg) for ex in group}
        assert len(sigs) == 1


def test_device_resolution_and_non_cuda_setup(monkeypatch):
    from types import SimpleNamespace
    from penance.train import losses as losses_mod
    from penance.train import trainer as trainer_mod

    # Auto priority: cuda -> xpu -> mps -> cpu
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(trainer_mod, "_xpu_available", lambda: True)
    monkeypatch.setattr(trainer_mod, "_mps_available", lambda: True)
    assert trainer_mod._resolve_device_type("auto") == "cuda"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert trainer_mod._resolve_device_type("auto") == "xpu"

    monkeypatch.setattr(trainer_mod, "_xpu_available", lambda: False)
    assert trainer_mod._resolve_device_type("auto") == "mps"

    monkeypatch.setattr(trainer_mod, "_mps_available", lambda: False)
    assert trainer_mod._resolve_device_type("auto") == "cpu"

    with pytest.raises(ValueError, match="device must be"):
        trainer_mod._resolve_device_type("tpu")

    # Single-rank MPS succeeds when available and rejects unavailable / multi-rank
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    with pytest.raises(ValueError, match="MPS device requested"):
        trainer_mod._setup_distributed("auto", "mps")

    monkeypatch.setattr(trainer_mod, "_mps_available", lambda: True)
    ctx, target = trainer_mod._setup_distributed("auto", "mps")
    assert ctx.world_size == 1 and ctx.mode == "none" and target == torch.device("mps")

    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(ValueError, match="not supported on 'mps'"):
        trainer_mod._setup_distributed("auto", "mps")

    # Multi-rank XPU requires XCCL when process group is not pre-initialized
    xpu_calls: list[object] = []
    pg_calls: list[dict[str, object]] = []
    monkeypatch.setattr(trainer_mod, "_xpu_available", lambda: True)
    monkeypatch.setattr(trainer_mod, "_xccl_available", lambda: False)
    monkeypatch.setattr(torch, "xpu", SimpleNamespace(is_available=lambda: True, set_device=xpu_calls.append), raising=False)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    monkeypatch.setattr(
        torch.distributed,
        "init_process_group",
        lambda **kwargs: pg_calls.append(kwargs),
    )
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("LOCAL_RANK", "1")
    with pytest.raises(ValueError, match="XCCL-enabled PyTorch build"):
        trainer_mod._setup_distributed("auto", "xpu")
    assert xpu_calls == [] and pg_calls == []

    # Multi-rank XPU routes to xccl and sets local device when XCCL is available
    monkeypatch.setattr(trainer_mod, "_xccl_available", lambda: True)
    ctx_xpu, target_xpu = trainer_mod._setup_distributed("auto", "xpu")
    assert ctx_xpu.world_size == 2 and ctx_xpu.mode == "ddp" and ctx_xpu.owns_pg is True
    assert target_xpu == torch.device("xpu", 1)
    assert xpu_calls == [1]
    assert pg_calls == [{"backend": "xccl", "rank": 1, "world_size": 2}]

    # _fork_rng keeps devices=[] on CPU and forwards device_type on accelerators
    fork_calls: list[dict[str, object]] = []
    monkeypatch.setattr(torch.random, "fork_rng", lambda **kwargs: fork_calls.append(kwargs))
    losses_mod._fork_rng(torch.device("cpu"))
    losses_mod._fork_rng(torch.device("mps"))
    losses_mod._fork_rng(torch.device("xpu", 0))
    assert fork_calls == [
        {"devices": []},
        {"devices": [torch.device("mps")], "device_type": "mps"},
        {"devices": [torch.device("xpu", 0)], "device_type": "xpu"},
    ]


def test_find_decoder_layers_peft_wrapped_and_tail_error():
    """Regression: consolidated _find_decoder_layers unwraps PEFT models, keeps fallbacks, and returns None."""
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM

    from penance.train.trainer import _find_decoder_layers, _install_frozen_trunk

    base = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=64,
            use_cache=False,
        )
    )
    wrapped = get_peft_model(
        base,
        LoraConfig(task_type=TaskType.CAUSAL_LM, r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"]),
    )

    layers = _find_decoder_layers(wrapped)
    assert isinstance(layers, nn.ModuleList)
    assert len(layers) == 2

    # Preserves gpt_neox.layers and top-level layers fallbacks even behind get_base_model()
    class _NeoxHolder(nn.Module):
        def __init__(self):
            super().__init__()
            self.gpt_neox = nn.Module()
            self.gpt_neox.layers = nn.ModuleList([nn.Linear(4, 4), nn.Linear(4, 4)])

        def get_base_model(self):
            return self

    class _TopLevelHolder(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(4, 4)])

    assert len(_find_decoder_layers(_NeoxHolder())) == 2
    assert len(_find_decoder_layers(_TopLevelHolder())) == 1

    # Preserves None return for non-decoder modules; tail caller raises RuntimeError
    plain = nn.Linear(4, 4)
    assert _find_decoder_layers(plain) is None
    with pytest.raises(RuntimeError, match="Could not locate decoder layers ModuleList for tail_start_layer"):
        _install_frozen_trunk(plain, 1)
