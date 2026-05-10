"""
GRPO+ policy update with Clip High (DAPO stabilization).

Standard GRPO uses a symmetric clip [1-ε, 1+ε] on the importance-sampling
ratio. GRPO+ (DAPO variant) adds an asymmetric Clip High at epsilon_high > ε
to prevent reward-curve collapse on long training runs.

Update rule per token:
    ratio = π_θ(a|s) / π_old(a|s)
    clipped_ratio = clip(ratio, 1 - ε, 1 + ε_high)
    surrogate = min(ratio * A, clipped_ratio * A)
    loss = -mean(surrogate * egca_mask) + kl_coeff * KL(π_θ || π_ref)
"""
import torch
import torch.nn.functional as F
from typing import List, Optional


def compute_policy_loss(
    log_probs_new: torch.Tensor,
    log_probs_old: torch.Tensor,
    advantages: torch.Tensor,
    egca_masks: Optional[List[torch.Tensor]] = None,
    clip_epsilon: float = 0.20,
    clip_high: float = 0.28,
) -> torch.Tensor:
    """
    Compute the GRPO+ clipped surrogate loss for a single batch.

    Args:
        log_probs_new: Per-token log-probs under current policy, (N,) flat
        log_probs_old: Per-token log-probs under old policy, (N,) flat
        advantages: Per-sample advantages broadcast to token level, (N,) flat
        egca_masks: Optional per-token EGCA masks (same shape as log_probs_new)
        clip_epsilon: Standard lower/upper clip bound
        clip_high: DAPO upper clip bound (> clip_epsilon)

    Returns:
        Scalar loss (to be back-propagated)
    """
    ratio = torch.exp(log_probs_new - log_probs_old)

    # Asymmetric clip: standard lower bound, elevated upper bound
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_epsilon, 1.0 + clip_high)

    surrogate = torch.min(ratio * advantages, clipped_ratio * advantages)

    if egca_masks is not None:
        if len(egca_masks) != surrogate.shape[0]:
            raise ValueError(
                f"Expected {surrogate.shape[0]} EGCA masks, got {len(egca_masks)}"
            )

        sample_weights = []
        for idx, mask in enumerate(egca_masks):
            if mask.ndim != 1:
                raise ValueError(
                    f"EGCA mask {idx} must be 1D, got shape {tuple(mask.shape)}"
                )
            if mask.numel() == 0:
                weight = torch.tensor(1.0, device=surrogate.device, dtype=surrogate.dtype)
            else:
                weight = mask.float().mean().to(
                    device=surrogate.device,
                    dtype=surrogate.dtype,
                )
            sample_weights.append(weight)

        surrogate = surrogate * torch.stack(sample_weights)

    return -surrogate.mean()


def compute_kl_penalty(
    log_probs_new: torch.Tensor,
    log_probs_ref: torch.Tensor,
) -> torch.Tensor:
    """
    Compute per-token KL divergence KL(π_new || π_ref).

    Uses the approximation: KL ≈ exp(log_ref - log_new) - (log_ref - log_new) - 1
    which is non-negative and numerically stable.

    Returns scalar mean KL.
    """
    log_diff = log_probs_ref - log_probs_new
    kl = torch.exp(log_diff) - log_diff - 1.0
    return kl.mean()


def grpo_step(
    model,
    tokenizer,
    prompts: List[str],
    completions: List[str],
    advantages_flat: torch.Tensor,
    old_log_probs: torch.Tensor,
    ref_log_probs: Optional[torch.Tensor],
    egca_masks: Optional[List[torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    clip_epsilon: float = 0.20,
    clip_high: float = 0.28,
    kl_coeff: float = 0.01,
    max_grad_norm: float = 1.0,
) -> dict:
    """
    Perform one GRPO+ gradient step.

    Args:
        model: Current policy (PEFT-wrapped)
        tokenizer: Tokenizer
        prompts: List of prompt strings (one per sample in the flattened B*K batch)
        completions: List of completion strings
        advantages_flat: Per-sample advantages (B*K,) already flattened
        old_log_probs: Log-probs from the generation pass (B*K,) or token-level
        ref_log_probs: Optional reference model log-probs for KL
        egca_masks: Per-token EGCA masks
        optimizer: AdamW optimizer
        device: Torch device
        clip_epsilon, clip_high, kl_coeff, max_grad_norm: Hyperparameters

    Returns:
        Dict of scalar metrics {"policy_loss", "kl", "total_loss"}
    """
    model.train()
    optimizer.zero_grad()

    all_new_log_probs = []
    for prompt, completion in zip(prompts, completions):
        from ..generation.generator import compute_log_probs
        lp = compute_log_probs(model, tokenizer, prompt, completion, device)
        all_new_log_probs.append(lp.mean())

    new_lp = torch.stack(all_new_log_probs)

    policy_loss = compute_policy_loss(
        log_probs_new=new_lp,
        log_probs_old=old_log_probs.to(device),
        advantages=advantages_flat.to(device),
        egca_masks=egca_masks,
        clip_epsilon=clip_epsilon,
        clip_high=clip_high,
    )

    kl_loss = torch.tensor(0.0, device=device)
    if ref_log_probs is not None and kl_coeff > 0:
        kl_loss = compute_kl_penalty(new_lp, ref_log_probs.to(device))

    total_loss = policy_loss + kl_coeff * kl_loss
    total_loss.backward()

    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    optimizer.step()

    return {
        "policy_loss": policy_loss.item(),
        "kl": kl_loss.item(),
        "total_loss": total_loss.item(),
    }
