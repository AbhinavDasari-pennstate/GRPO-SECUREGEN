"""Tests for src/training/egca.py"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch

from src.training.egca import (
    apply_egca,
    create_egca_mask,
    find_divergence_point,
)


# ---------------------------------------------------------------------------
# find_divergence_point
# ---------------------------------------------------------------------------

def test_identical_sequences_diverge_at_end():
    a = [1, 2, 3, 4, 5]
    b = [1, 2, 3, 4, 5]
    # Sequences are identical; divergence at len(a) (past end)
    point = find_divergence_point(a, b)
    assert point == len(a)


def test_diverge_at_start():
    a = [9, 2, 3]
    b = [1, 2, 3]
    point = find_divergence_point(a, b)
    assert point == 0


def test_common_prefix():
    a = [1, 2, 3, 99, 100]
    b = [1, 2, 3, 4, 5]
    point = find_divergence_point(a, b)
    assert point == 3


def test_empty_sequences():
    assert find_divergence_point([], []) == 0
    assert find_divergence_point([], [1, 2]) == 0
    assert find_divergence_point([1, 2], []) == 0


# ---------------------------------------------------------------------------
# create_egca_mask
# ---------------------------------------------------------------------------

def test_mask_zeros_before_divergence():
    mask = create_egca_mask(10, divergence_point=4, device=torch.device("cpu"))
    assert mask[:4].sum().item() == 0.0
    assert mask[4:].sum().item() == 6.0


def test_mask_full_when_divergence_zero():
    mask = create_egca_mask(8, divergence_point=0, device=torch.device("cpu"))
    assert mask.sum().item() == 8.0


def test_mask_full_when_divergence_past_end():
    mask = create_egca_mask(5, divergence_point=10, device=torch.device("cpu"))
    # divergence_point >= seq_length -> full mask
    assert mask.sum().item() == 5.0


def test_mask_shape():
    mask = create_egca_mask(12, divergence_point=3, device=torch.device("cpu"))
    assert mask.shape == (12,)


# ---------------------------------------------------------------------------
# apply_egca
# ---------------------------------------------------------------------------

def test_apply_egca_positive_advantages_get_full_mask():
    B, K = 1, 2
    advantages = torch.tensor([[0.5, -0.5]])  # first positive, second negative
    failed_seqs = [[1, 2, 3, 4, 5], [1, 2, 9, 9, 9]]
    ref_seqs = [[1, 2, 3, 4, 5]]
    masks = apply_egca(advantages, failed_seqs, ref_seqs)
    # First sample (positive advantage) -> full mask
    assert masks[0].sum().item() == len(failed_seqs[0])


def test_apply_egca_negative_advantages_get_partial_mask():
    B, K = 1, 2
    advantages = torch.tensor([[0.5, -0.5]])
    failed_seqs = [[1, 2, 3, 4, 5], [1, 2, 99, 99, 99]]
    ref_seqs = [[1, 2, 3, 4, 5]]
    masks = apply_egca(advantages, failed_seqs, ref_seqs)
    # Second sample diverges at index 2; mask should be 0 before, 1 after
    second_mask = masks[1]
    assert second_mask[0].item() == 0.0
    assert second_mask[2].item() == 1.0


def test_apply_egca_returns_bk_masks():
    B, K = 2, 4
    advantages = torch.randn(B, K)
    failed_seqs = [[1, 2, 3]] * (B * K)
    ref_seqs = [[1, 2, 3]] * B
    masks = apply_egca(advantages, failed_seqs, ref_seqs)
    assert len(masks) == B * K
