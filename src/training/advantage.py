"""
Group-relative advantage computation.

GRPO's key insight: the group mean IS the baseline. No critic network needed.

For each prompt, K rollouts are scored. The advantage for rollout i is:
    A_i = (r_i - mean(r)) / (std(r) + epsilon)

Positive advantage = reinforce. Negative advantage = suppress.
"""
import torch


def compute_group_advantages(
    rewards: torch.Tensor,
    epsilon: float = 1e-8,
) -> torch.Tensor:
    """
    Compute group-relative advantages for a batch of rewards.

    Args:
        rewards: Tensor of shape (B, K) where B = batch of prompts, K = rollouts per prompt
        epsilon: Small constant for numerical stability

    Returns:
        advantages: Tensor of shape (B, K)
    """
    group_mean = rewards.mean(dim=1, keepdim=True)   # (B, 1)
    group_std = rewards.std(dim=1, keepdim=True)       # (B, 1)

    advantages = (rewards - group_mean) / (group_std + epsilon)
    return advantages


def filter_zero_variance_groups(
    rewards: torch.Tensor,
    advantages: torch.Tensor,
) -> torch.Tensor:
    """
    Zero out advantages for groups where all rewards are identical.

    When all K rollouts get the same reward (e.g., all 0.0 or all 1.0),
    the std is 0 and advantages become meaningless noise. These groups
    contribute no gradient signal — expected behaviour when the graded
    reward cascade is working correctly.

    Args:
        rewards: (B, K) tensor
        advantages: (B, K) tensor

    Returns:
        Filtered advantages with zero-variance groups zeroed out
    """
    group_std = rewards.std(dim=1)       # (B,)
    zero_var_mask = group_std < 1e-8     # (B,)
    advantages = advantages.clone()
    advantages[zero_var_mask] = 0.0
    return advantages
