"""Policy objectives for aligned token log-probabilities."""

import math

import torch


def _check_mask(mask, expected_dim):
    if mask.ndim != expected_dim or mask.dtype != torch.bool or mask.numel() == 0:
        raise ValueError(f"Expected a nonempty {expected_dim}-D boolean mask")
    if not mask.any(dim=-1).all():
        raise ValueError("Every sequence must have at least one valid token")


def _aligned(mask, *values):
    for v in values:
        if v.shape != mask.shape or v.device != mask.device or not v.is_floating_point():
            raise ValueError("Expected aligned floating point tensors on the mask device")
        if not torch.isfinite(v[mask]).all():
            raise ValueError("Non-finite value on a valid token")


def sft_loss(logp, target_mask, observation_mask):
    """Inputs have shape [batch, sequence] after the causal shift."""
    _check_mask(target_mask, 2)
    if (
        observation_mask.shape != target_mask.shape
        or observation_mask.dtype != torch.bool
        or observation_mask.device != target_mask.device
    ):
        raise ValueError("Observation mask must match targets")
    trainable = target_mask & ~observation_mask
    _check_mask(trainable, 2)
    _aligned(trainable, logp)
    return -(logp.masked_fill(~trainable, 0).sum(-1) / trainable.sum(-1)).mean()


def icepop_loss(
    current_logp,
    old_train_logp,
    old_infer_logp,
    advantage,
    kl,
    token_mask,
    *,
    alpha,
    beta,
    epsilon,
    gamma,
):
    """Inputs have shape [prompt, rollout, token].

    kl is the differentiable per-position KL against the frozen reference.
    The caller provides the advantages and the behavior-policy log-probabilities.
    """
    _check_mask(token_mask, 3)
    _aligned(token_mask, current_logp, old_train_logp, old_infer_logp, advantage, kl)
    if not all(math.isfinite(x) for x in (alpha, beta, epsilon, gamma)):
        raise ValueError("Non-finite objective parameters")
    if not (0 < alpha <= beta and 0 <= epsilon < 1 and gamma >= 0):
        raise ValueError("Invalid gating, clipping or KL parameters")
    with torch.no_grad():
        delta = old_train_logp - old_infer_logp
        active = token_mask & (delta >= math.log(alpha)) & (delta <= math.log(beta))
    log_ratio = (current_logp - old_train_logp.detach()).masked_fill(~active, 0)
    ratio = log_ratio.exp()
    if not torch.isfinite(ratio).all():
        raise FloatingPointError("Non-finite importance ratio")
    adv = advantage.detach().masked_fill(~active, 0)
    surrogate = torch.minimum(ratio * adv, ratio.clamp(1 - epsilon, 1 + epsilon) * adv)
    # Apply KL to all valid tokens. Normalize by response length before averaging.
    objective = surrogate - gamma * kl.masked_fill(~token_mask, 0)
    return -(objective.sum(-1) / token_mask.sum(-1)).mean()


def categorical_kl(logits, reference_logits):
    """Exact KL for aligned vocabularies. Use chunks for large vocabularies."""
    if logits.shape != reference_logits.shape:
        raise ValueError("Policy and reference logits must align")
    log_p = logits.log_softmax(dim=-1)
    log_q = reference_logits.detach().log_softmax(dim=-1)
    return (log_p.exp() * (log_p - log_q)).sum(-1)
