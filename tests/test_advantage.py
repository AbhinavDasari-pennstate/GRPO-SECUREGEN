"""Tests for src/training/advantage.py"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch

from src.training.advantage import compute_group_advantages, filter_zero_variance_groups


def test_advantages_zero_mean():
    rewards = torch.tensor([[0.0, 0.25, 0.5, 0.75, 1.0, 0.5, 0.25, 0.0]])
    adv = compute_group_advantages(rewards)
    assert abs(adv.mean().item()) < 1e-5


def test_advantages_unit_variance():
    rewards = torch.tensor([[0.0, 0.25, 0.5, 0.75, 1.0, 0.5, 0.25, 0.0]])
    adv = compute_group_advantages(rewards)
    assert abs(adv.std().item() - 1.0) < 0.1


def test_advantages_shape_preserved():
    rewards = torch.zeros(4, 8)
    rewards[0] = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0, 0.5, 0.25, 0.0])
    adv = compute_group_advantages(rewards)
    assert adv.shape == rewards.shape


def test_advantages_positive_for_above_mean():
    rewards = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])
    adv = compute_group_advantages(rewards)
    assert adv[0, -1].item() > 0, "Highest reward should have positive advantage"


def test_advantages_negative_for_below_mean():
    rewards = torch.tensor([[0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]])
    adv = compute_group_advantages(rewards)
    assert adv[0, 0].item() < 0, "Lowest reward should have negative advantage"


def test_zero_variance_filter():
    rewards = torch.tensor([
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # all zeros -> zero var
        [0.0, 0.25, 0.5, 0.75, 1.0, 0.5, 0.25, 0.0],  # varied -> non-zero
    ])
    adv = compute_group_advantages(rewards)
    filtered = filter_zero_variance_groups(rewards, adv)

    # First group should be zeroed out
    assert filtered[0].abs().max().item() < 1e-6
    # Second group should be non-zero somewhere
    assert filtered[1].abs().max().item() > 0.1


def test_all_same_reward_zeroed():
    rewards = torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]])
    adv = compute_group_advantages(rewards)
    filtered = filter_zero_variance_groups(rewards, adv)
    assert filtered.abs().max().item() < 1e-6


def test_batch_independence():
    """Each group's advantages should be normalised independently."""
    r1 = torch.tensor([[0.0, 1.0]])
    r2 = torch.tensor([[0.0, 100.0]])
    a1 = compute_group_advantages(r1)
    a2 = compute_group_advantages(r2)
    # Both should normalise to the same relative advantages regardless of scale
    assert abs(a1[0, 0].item() - a2[0, 0].item()) < 0.01


def test_graded_compile_rewards_produce_nonzero_advantages():
    """
    Graded compile rewards (different error counts → different scores) must
    produce non-zero GRPO advantages and survive filter_zero_variance_groups.

    This is the regression test for the zero-reward deadlock: before the fix,
    all-zero rewards produced zero advantages → zero loss → no learning.
    After the fix, varying compile-fail scores create the gradient signal GRPO needs.
    """
    # K=8 rollouts all fail compilation but with different error counts,
    # producing scores via _graded_compile_score (ceiling=0.25).
    rewards = torch.tensor([[0.214, 0.191, 0.169, 0.135, 0.113, 0.079, 0.034, 0.002]])
    adv = compute_group_advantages(rewards)
    filtered = filter_zero_variance_groups(rewards, adv)

    assert filtered.abs().max().item() > 0.1, (
        "graded compile rewards must produce non-zero advantages"
    )
    assert filtered[0, 0].item() > 0, "rollout with fewest errors must get positive advantage"
    assert filtered[0, -1].item() < 0, "rollout with most errors must get negative advantage"


def test_all_zero_rewards_still_produce_zero_advantages():
    """
    Structural-veto outputs (score=0 for all K) still yield zero advantages.
    The graded fix only helps when there is *some* score variation;
    when the cleaner returns empty strings for every rollout, GRPO correctly
    skips the update rather than producing noise.
    """
    rewards = torch.zeros(1, 8)
    adv = compute_group_advantages(rewards)
    filtered = filter_zero_variance_groups(rewards, adv)
    assert filtered.abs().max().item() < 1e-6
