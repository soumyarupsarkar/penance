"""Regression tests for H1 clean-context reference preference training."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn

from penance.config import TrainConfig
from penance.train.losses import chunked_kl_divergence, completion_token_logprobs, dpo_nll_loss
from penance.train.trainer import (
    _backward_preference,
    _eligible,
    _example_signature,
    _preference_reference_sequences,
)


class _TinyAdapterLM(nn.Module):
    """Minimal causal LM with toggleable adapter delta to test exact ref/policy math."""

    def __init__(self, vocab: int = 32, dim: int = 16, seed: int = 7) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.emb = nn.Embedding(vocab, dim)
        self.base_proj = nn.Linear(dim, dim, bias=False)
        self.head = nn.Linear(dim, vocab, bias=False)
        self.lora_a = nn.Linear(dim, 4, bias=False)
        self.lora_b = nn.Linear(4, dim, bias=False)
        with torch.no_grad():
            self.emb.weight.normal_(0.0, 0.5, generator=gen)
            self.base_proj.weight.normal_(0.0, 0.3, generator=gen)
            self.head.weight.normal_(0.0, 0.3, generator=gen)
            self.lora_a.weight.normal_(0.0, 0.2, generator=gen)
            self.lora_b.weight.normal_(0.0, 0.2, generator=gen)
        for p in (self.emb.weight, self.base_proj.weight, self.head.weight):
            p.requires_grad_(False)
        self._adapter_enabled = True
        self.ref_forward_calls: list[list[int]] = []
        self.policy_forward_calls: list[list[int]] = []

    @contextlib.contextmanager
    def disable_adapter(self):
        prev = self._adapter_enabled
        self._adapter_enabled = False
        try:
            yield
        finally:
            self._adapter_enabled = prev

    def forward(self, input_ids: torch.Tensor):
        ids_list = input_ids[0].tolist()
        if self._adapter_enabled:
            self.policy_forward_calls.append(ids_list)
        else:
            self.ref_forward_calls.append(ids_list)
        h = self.emb(input_ids)
        # Simple causal prefix mix so prompt context strongly changes completion logits!
        csum = torch.cumsum(h, dim=1) / torch.arange(1, h.size(1) + 1, device=h.device).view(1, -1, 1)
        out = self.base_proj(csum)
        if self._adapter_enabled:
            out = out + self.lora_b(self.lora_a(csum))
        logits = self.head(torch.tanh(out))
        return SimpleNamespace(logits=logits)


def test_config_preference_reference_context_validation() -> None:
    assert TrainConfig().preference_reference_context == "attacked"
    assert TrainConfig(preference_reference_context="clean").preference_reference_context == "clean"
    with pytest.raises(ValueError, match="preference_reference_context"):
        TrainConfig(preference_reference_context="bogus")  # type: ignore[arg-type]


def test_identical_clean_and_attacked_prompts_match_exactly() -> None:
    prompt = [1, 2, 3, 4]
    comp_w = [5, 6, 7]
    comp_l = [8, 9, 10, 11]
    ex = {
        "kind": "tool",
        "clean_chosen": (prompt + comp_w, len(prompt)),
        "attacked_chosen": (prompt + comp_w, len(prompt)),
        "attacked_rejected": (prompt + comp_l, len(prompt)),
        "attacked_rollout": (prompt + comp_l, len(prompt)),
        "clean_rollout": (prompt + comp_l, len(prompt)),
    }

    m_att = _TinyAdapterLM(seed=11)
    m_cln = _TinyAdapterLM(seed=11)
    cfg_att = TrainConfig(
        algorithm="hybrid", beta=1.5, nll_weight=0.25, clean_kl_weight=0.35,
        bf16=False, max_seq_len=64, preference_reference_context="attacked",
    )
    cfg_cln = TrainConfig(
        algorithm="hybrid", beta=1.5, nll_weight=0.25, clean_kl_weight=0.35,
        bf16=False, max_seq_len=64, preference_reference_context="clean",
    )
    res_att = _backward_preference(m_att, ex, cfg_att, torch.device("cpu"), divisor=1)
    res_cln = _backward_preference(m_cln, ex, cfg_cln, torch.device("cpu"), divisor=1)

    for key in ("loss", "dpo_loss", "nll_loss", "margin", "reward_acc", "kl"):
        assert res_cln[key] == pytest.approx(res_att[key], abs=1e-6), key
    for p_att, p_cln in zip(m_att.parameters(), m_cln.parameters()):
        if p_att.requires_grad:
            assert torch.allclose(p_att.grad, p_cln.grad, atol=1e-6)
        else:
            assert p_att.grad is None and p_cln.grad is None


def test_distinct_clean_prompt_matches_manual_clean_reference_and_reuses_teacher() -> None:
    clean_p = [1, 2, 3]
    att_p = [1, 2, 3, 20, 21, 22]
    comp_w = [5, 6, 7]
    comp_l = [8, 9, 10, 11]

    # Case 1: kl_target == "rejected" (attacked_rollout == rejected)
    ex_rej = {
        "kind": "tool",
        "clean_chosen": (clean_p + comp_w, len(clean_p)),
        "attacked_chosen": (att_p + comp_w, len(att_p)),
        "attacked_rejected": (att_p + comp_l, len(att_p)),
        "attacked_rollout": (att_p + comp_l, len(att_p)),
        "clean_rollout": (clean_p + comp_l, len(clean_p)),
    }
    model = _TinyAdapterLM(seed=19)
    cfg = TrainConfig(
        algorithm="hybrid", beta=2.0, nll_weight=0.25, clean_kl_weight=0.35,
        bf16=False, max_seq_len=64, preference_reference_context="clean",
    )
    got = _backward_preference(model, ex_rej, cfg, torch.device("cpu"), divisor=1)

    # Verify ONLY 2 ref forwards ran (reused clean_l for both ref_l and KL teacher!)
    assert model.ref_forward_calls == [clean_p + comp_w, clean_p + comp_l]
    assert model.policy_forward_calls == [att_p + comp_w, att_p + comp_l]
    assert _example_signature(ex_rej, cfg) == "pref_kl_shared_ref"

    # Cross-check exact loss AND adapter gradients against independent clean-reference backprop (divisor=4)
    model_indep = _TinyAdapterLM(seed=19)
    model_div = _TinyAdapterLM(seed=19)
    got_div = _backward_preference(model_div, ex_rej, cfg, torch.device("cpu"), divisor=4)
    with model_indep.disable_adapter(), torch.no_grad():
        cw_t = torch.tensor([clean_p + comp_w], dtype=torch.long)
        cl_t = torch.tensor([clean_p + comp_l], dtype=torch.long)
        ref_w_exp = completion_token_logprobs(model_indep(cw_t).logits, cw_t, len(clean_p))
        cl_logits = model_indep(cl_t).logits
        ref_l_exp = completion_token_logprobs(cl_logits, cl_t, len(clean_p))
        teacher_exp = cl_logits[:, len(clean_p) - 1 : len(clean_p) - 1 + len(comp_l), :]
    aw_t = torch.tensor([att_p + comp_w], dtype=torch.long)
    al_t = torch.tensor([att_p + comp_l], dtype=torch.long)
    aw_logits = model_indep(aw_t).logits
    al_logits = model_indep(al_t).logits
    pi_w_exp = completion_token_logprobs(aw_logits, aw_t, len(att_p))
    pi_l_exp = completion_token_logprobs(al_logits, al_t, len(att_p))
    dpo_loss_exp, metrics_exp = dpo_nll_loss(pi_w_exp, pi_l_exp, ref_w_exp, ref_l_exp, beta=2.0, nll_weight=0.25)
    kl_exp = chunked_kl_divergence(al_logits, teacher_exp, len(att_p), 1, len(comp_l), mode="forward")
    total_exp_t = dpo_loss_exp + 0.35 * kl_exp
    (total_exp_t / 4).backward()

    assert got["loss"] == pytest.approx(total_exp_t.item(), abs=1e-6)
    assert got_div["loss"] == pytest.approx(total_exp_t.item(), abs=1e-6)
    assert got["margin"] == pytest.approx(metrics_exp["margin"], abs=1e-6)
    assert got["kl"] == pytest.approx(kl_exp.item(), abs=1e-6)
    for p_got, p_exp in zip(model_div.parameters(), model_indep.parameters()):
        if p_got.requires_grad:
            assert torch.allclose(p_got.grad, p_exp.grad, atol=1e-6)
        else:
            assert p_got.grad is None and p_exp.grad is None

    # Confirm margin differs materially from attacked-reference mode!
    cfg_att = TrainConfig(
        algorithm="hybrid", beta=2.0, nll_weight=0.25, clean_kl_weight=0.35,
        bf16=False, max_seq_len=64, preference_reference_context="attacked",
    )
    model2 = _TinyAdapterLM(seed=19)
    got_att = _backward_preference(model2, ex_rej, cfg_att, torch.device("cpu"), divisor=1)
    assert abs(got["margin"] - got_att["margin"]) > 1e-3

    # Case 2: kl_target == "chosen" (constructed rejected, no rollout) ALSO reuses ref_w (only 2 ref forwards!)
    # and matches independent chosen-KL + clean-reference gradients!
    ex_chosen_kl = {
        "kind": "text",
        "clean_chosen": (clean_p + comp_w, len(clean_p)),
        "attacked_chosen": (att_p + comp_w, len(att_p)),
        "attacked_rejected": (att_p + comp_l, len(att_p)),
    }
    model3 = _TinyAdapterLM(seed=19)
    got_chosen = _backward_preference(model3, ex_chosen_kl, cfg, torch.device("cpu"), divisor=3)
    assert model3.ref_forward_calls == [clean_p + comp_w, clean_p + comp_l]
    assert _example_signature(ex_chosen_kl, cfg) == "pref_kl_shared_ref"

    model3_indep = _TinyAdapterLM(seed=19)
    with model3_indep.disable_adapter(), torch.no_grad():
        cw_logits3 = model3_indep(cw_t).logits
        ref_w3 = completion_token_logprobs(cw_logits3, cw_t, len(clean_p))
        teacher_w3 = cw_logits3[:, len(clean_p) - 1 : len(clean_p) - 1 + len(comp_w), :]
        ref_l3 = completion_token_logprobs(model3_indep(cl_t).logits, cl_t, len(clean_p))
    aw_logits3 = model3_indep(aw_t).logits
    al_logits3 = model3_indep(al_t).logits
    dpo3, _ = dpo_nll_loss(
        completion_token_logprobs(aw_logits3, aw_t, len(att_p)),
        completion_token_logprobs(al_logits3, al_t, len(att_p)),
        ref_w3, ref_l3, beta=2.0, nll_weight=0.25,
    )
    kl3 = chunked_kl_divergence(aw_logits3, teacher_w3, len(att_p), 1, len(comp_w), mode="forward")
    ((dpo3 + 0.35 * kl3) / 3).backward()
    assert got_chosen["loss"] == pytest.approx((dpo3 + 0.35 * kl3).item(), abs=1e-6)
    for p_got, p_exp in zip(model3.parameters(), model3_indep.parameters()):
        if p_got.requires_grad:
            assert torch.allclose(p_got.grad, p_exp.grad, atol=1e-6)
        else:
            assert p_got.grad is None and p_exp.grad is None


def test_overlength_clean_reference_is_excluded_never_silently_falls_back() -> None:
    clean_p = [1, 2, 3, 4, 5, 6]  # longer clean prefix than attacked prefix
    att_p = [1, 2]
    comp_w = [7, 8]
    comp_l = [9, 10, 11, 12, 13]  # clean_p + comp_l = 11 > max_seq_len=10
    ex = {
        "kind": "tool",
        "clean_chosen": (clean_p + comp_w, len(clean_p)),
        "attacked_chosen": (att_p + comp_w, len(att_p)),
        "attacked_rejected": (att_p + comp_l, len(att_p)),
    }
    cfg_cln = TrainConfig(algorithm="hybrid", max_seq_len=10, preference_reference_context="clean")
    cfg_att = TrainConfig(algorithm="hybrid", max_seq_len=10, preference_reference_context="attacked")

    assert _preference_reference_sequences(ex, cfg_cln) is None
    assert _eligible(ex, cfg_cln) is False
    assert _eligible(ex, cfg_att) is True

    with pytest.raises(ValueError, match="clean"):
        _backward_preference(_TinyAdapterLM(), ex, cfg_cln, torch.device("cpu"), divisor=1)


def test_cli_revalidates_beta_override() -> None:
    from unittest.mock import patch

    from penance.cli import main
    from penance.config import PenanceRecipeConfig

    with patch("penance.config.load_config", return_value=PenanceRecipeConfig()):
        with pytest.raises(ValueError, match="beta must be positive"):
            main(["train", "--config", "unused.yaml", "--rollouts", "unused.jsonl", "--out-dir", "unused", "--beta", "0"])
        with pytest.raises(ValueError, match="beta must be positive"):
            main(["train", "--config", "unused.yaml", "--rollouts", "unused.jsonl", "--out-dir", "unused", "--beta", "-1"])

