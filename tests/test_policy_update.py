"""Tests for sample-level EGCA weighting in policy updates."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch

from src.training.policy_update import compute_policy_loss


def test_compute_policy_loss_applies_sample_level_egca_weights():
    log_probs_new = torch.zeros(2)
    log_probs_old = torch.zeros(2)
    advantages = torch.ones(2)
    egca_masks = [
        torch.tensor([1.0, 1.0, 1.0]),
        torch.tensor([0.0, 0.0, 1.0, 1.0]),
    ]

    loss = compute_policy_loss(
        log_probs_new=log_probs_new,
        log_probs_old=log_probs_old,
        advantages=advantages,
        egca_masks=egca_masks,
    )

    expected = -torch.tensor([1.0, 0.5]).mean()
    assert torch.isclose(loss, expected)


def test_compute_policy_loss_rejects_mask_count_mismatch():
    with pytest.raises(ValueError, match="EGCA masks"):
        compute_policy_loss(
            log_probs_new=torch.zeros(2),
            log_probs_old=torch.zeros(2),
            advantages=torch.ones(2),
            egca_masks=[torch.ones(3)],
        )
