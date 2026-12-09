"""Completion-level objectives for a causal language model."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint


def completion_token_logprobs(logits: Tensor, input_ids: Tensor, prompt_len: int) -> Tensor:
    """Return one float32 log probability per observed completion token."""
    if logits.ndim != 3 or logits.shape[:2] != input_ids.shape:
        raise ValueError("Expected logits [B, T, V] and matching input_ids [B, T]")
    batch, length, vocab = logits.shape
    if not 1 <= prompt_len <= length:
        raise ValueError("prompt_len must count at least one token and fit within input_ids")
    shift_logits = logits[:, prompt_len - 1 : length - 1, :]
    shift_targets = input_ids[:, prompt_len:]
    return -F.cross_entropy(
        shift_logits.float().reshape(-1, vocab), shift_targets.reshape(-1), reduction="none"
    ).reshape(batch, length - prompt_len)


def compute_reference_logprobs(
    model, input_ids: Tensor, prompt_len: int, attention_mask: Tensor | None = None
) -> Tensor:
    kwargs = {} if attention_mask is None else {"attention_mask": attention_mask}
    with model.disable_adapter(), torch.no_grad():
        logits = model(input_ids=input_ids, **kwargs).logits
        return completion_token_logprobs(logits, input_ids, prompt_len)


def _kl_chunk(student: Tensor, teacher: Tensor, mode: str) -> Tensor:
    log_student = F.log_softmax(student.float(), dim=-1)
    log_teacher = F.log_softmax(teacher.to(device=student.device, dtype=torch.float32), dim=-1)
    log_p, log_q = (log_teacher, log_student) if mode == "forward" else (log_student, log_teacher)
    zero_p = log_p.isneginf()
    safe_diff = torch.where(zero_p, torch.zeros_like(log_p), log_p - log_q)
    return torch.where(zero_p, torch.zeros_like(log_p), log_p.exp() * safe_diff).sum()


def chunked_kl_divergence(
    student_logits: Tensor, teacher_logits: Tensor, prompt_len_student: int,
    prompt_len_teacher: int, comp_len: int, mode: str = "forward", chunk_size: int = 32,
) -> Tensor:
    """Mean full-vocabulary KL at aligned next-token positions. The teacher may reside on CPU."""
    if mode not in ("forward", "reverse"):
        raise ValueError("mode must be 'forward' or 'reverse'")
    if chunk_size < 1 or comp_len < 1:
        raise ValueError("chunk_size and comp_len must be positive")
    if student_logits.ndim != 3 or teacher_logits.ndim != 3:
        raise ValueError("Expected student and teacher logits of shape [B, T, V]")
    if student_logits.size(0) != teacher_logits.size(0) or student_logits.size(2) != teacher_logits.size(2):
        raise ValueError("Student and teacher logits must have matching batch and vocabulary sizes")
    start_s, start_t = prompt_len_student - 1, prompt_len_teacher - 1
    if not (0 <= start_s <= student_logits.size(1) - comp_len
            and 0 <= start_t <= teacher_logits.size(1) - comp_len):
        raise ValueError("Completion positions must fit within both sets of logits")
    student = student_logits[:, start_s : start_s + comp_len, :]
    teacher = teacher_logits[:, start_t : start_t + comp_len, :].detach()
    total = student.new_zeros((), dtype=torch.float32)
    for s, t in zip(student.split(chunk_size, dim=1), teacher.split(chunk_size, dim=1)):
        if torch.is_grad_enabled() and s.requires_grad:
            # Recompute each chunk on backward so autograd never retains all its fp32 softmaxes.
            term = checkpoint(_kl_chunk, s, t, mode, use_reentrant=False, preserve_rng_state=False)
        else:
            term = _kl_chunk(s, t, mode)
        total = total + term
    return total / (student.size(0) * comp_len)


def _dpo_nll_terms(
    pi_w: Tensor, pi_l: Tensor, ref_w: Tensor, ref_l: Tensor,
    beta: float, nll_weight: float, length_normalize: bool,
) -> tuple[Tensor, Tensor, dict[str, float]]:
    for policy, ref in ((pi_w, ref_w), (pi_l, ref_l)):
        for tokens in (policy, ref):
            single_sequence = tokens.ndim == 1 or (tokens.ndim == 2 and tokens.size(0) == 1)
            if tokens.numel() == 0 or not single_sequence:
                raise ValueError("Each log probability sequence must have shape [L] or [1, L] with L > 0")
        if policy.numel() != ref.numel():
            raise ValueError("Each reference must score the same completion as its policy")
    reduce = torch.mean if length_normalize else torch.sum
    margin = beta * ((reduce(pi_w) - reduce(ref_w)) - (reduce(pi_l) - reduce(ref_l)))
    dpo = -F.logsigmoid(margin)
    nll = -pi_w.mean()
    loss = dpo + nll_weight * nll
    dpo_value, nll_value, margin_value, rejected_mean = torch.stack((dpo, nll, margin, pi_l.mean())).tolist()
    metrics = {
        "dpo_loss": dpo_value, "nll_loss": nll_value, "margin": margin_value,
        "reward_acc": float(margin_value > 0), "chosen_logp": -nll_value, "rejected_logp": rejected_mean,
    }
    return loss, margin, metrics


def dpo_nll_loss(
    policy_chosen_logps: Tensor, policy_rejected_logps: Tensor,
    ref_chosen_logps: Tensor, ref_rejected_logps: Tensor,
    *, beta: float = 2.0, nll_weight: float = 0.25, length_normalize: bool = True,
) -> tuple[Tensor, dict[str, float]]:
    """Length-normalized DPO with chosen-token NLL. Logged log probabilities are per-token means."""
    loss, _, metrics = _dpo_nll_terms(
        policy_chosen_logps, policy_rejected_logps, ref_chosen_logps, ref_rejected_logps,
        beta, nll_weight, length_normalize,
    )
    return loss, metrics


def _fork_rng(device: torch.device):
    if device.type == "cpu":
        return torch.random.fork_rng(devices=[])
    return torch.random.fork_rng(devices=[device], device_type=device.type)


def backward_dpo_nll(
    chosen_logps: Callable[[], Tensor], rejected_logps: Callable[[], Tensor],
    ref_chosen_logps: Tensor, ref_rejected_logps: Tensor,
    *, beta: float = 2.0, nll_weight: float = 0.25, length_normalize: bool = True, grad_accum: int = 1,
) -> tuple[Tensor, dict[str, float]]:
    """Backpropagate the joint DPO+NLL gradient using one policy graph at a time.

    Each callable scores one sequence on the same device as its reference.
    Replay the detached forwards' dropout masks during the two gradient passes.
    """
    if grad_accum < 1:
        raise ValueError("grad_accum must be positive")
    with _fork_rng(ref_chosen_logps.device), torch.no_grad():
        pi_w, pi_l = chosen_logps(), rejected_logps()
        loss, margin, metrics = _dpo_nll_terms(
            pi_w, pi_l, ref_chosen_logps, ref_rejected_logps, beta, nll_weight, length_normalize,
        )
        slope = beta * torch.sigmoid(-margin)
        # NLL always uses the mean, even if the preference score uses the sum.
        chosen_weight = -slope - nll_weight / (1 if length_normalize else pi_w.numel())
    reduce = torch.mean if length_normalize else torch.sum
    (reduce(chosen_logps()) * (chosen_weight / grad_accum)).backward()
    (reduce(rejected_logps()) * (slope / grad_accum)).backward()
    return loss, metrics


def reverse_kl_token_loss(
    student_logps: Tensor, teacher_logps: Tensor, *, kl_coef: float = 1.0, adv_clip: float = 5.0,
) -> tuple[Tensor, dict[str, float]]:
    """Score sampled tokens with a detached, clipped reverse-KL advantage."""
    if student_logps.shape != teacher_logps.shape or student_logps.numel() == 0:
        raise ValueError("student_logps and teacher_logps must be nonempty tensors with matching shapes")
    rkl = student_logps.detach() - teacher_logps.detach()
    adv = (-kl_coef * rkl).clamp(-adv_clip, adv_clip)
    loss = -(adv * student_logps).mean()
    return loss, {
        "opd_loss": loss.item(), "mean_rkl": rkl.mean().item(), "mean_abs_adv": adv.abs().mean().item(),
    }
