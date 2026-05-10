"""
EGCA: Execution-Grounded Credit Assignment (Kumar et al., 2026).

Localizes the GRPO advantage signal to the actual bug span rather than
dispersing it across correct boilerplate.

Process:
1. Run failed sample alongside a canonical reference trace
2. Identify the earliest point of semantic divergence
3. Create a token-level mask: 1.0 for tokens at/after divergence, 0.0 before
4. Multiply the advantage by this mask before the policy gradient step

This concentrates learning on the actual bug, not on correct #include lines.
"""
from typing import List

import torch


def find_divergence_point(
    failed_tokens: List[int],
    reference_tokens: List[int],
    threshold: float = 0.85,
) -> int:
    """
    Find the earliest token position where the failed sample diverges
    from the reference trace.

    Uses a simple prefix comparison; the divergence point is the first token
    index where the two sequences differ.

    Args:
        failed_tokens: Token IDs of the failed sample
        reference_tokens: Token IDs of the canonical reference
        threshold: Similarity threshold (reserved for future windowed comparison)

    Returns:
        Token index of first divergence (0 if diverges immediately)
    """
    del threshold  # Reserved for future windowed comparison.

    if not failed_tokens or not reference_tokens:
        return 0

    min_len = min(len(failed_tokens), len(reference_tokens))
    for idx in range(min_len):
        if failed_tokens[idx] != reference_tokens[idx]:
            return idx
    return min_len


def create_egca_mask(
    seq_length: int,
    divergence_point: int,
    device: torch.device,
) -> torch.Tensor:
    """
    Create a token-level mask for credit assignment.

    Tokens before the divergence point get mask=0.0 (no gradient).
    Tokens at and after the divergence point get mask=1.0 (full gradient).

    Args:
        seq_length: Total number of tokens in the sequence
        divergence_point: Index of first divergent token
        device: Torch device

    Returns:
        Mask tensor of shape (seq_length,) with values 0.0 or 1.0
    """
    mask = torch.zeros(seq_length, device=device)
    if 0 <= divergence_point < seq_length:
        mask[divergence_point:] = 1.0
    else:
        mask[:] = 1.0
    return mask


def apply_egca(
    advantages: torch.Tensor,
    failed_sequences: List[List[int]],
    reference_sequences: List[List[int]],
    threshold: float = 0.85,
) -> List[torch.Tensor]:
    """
    Apply EGCA masking to advantages for a batch of failed samples.

    Only apply to samples with negative advantage (failed relative to group).
    Positive-advantage samples keep their full advantage signal.

    Args:
        advantages: (B, K) advantage tensor
        failed_sequences: Token ID lists for each sample (flattened, length B*K)
        reference_sequences: Token ID lists for canonical references (length B)
        threshold: Divergence detection threshold

    Returns:
        List of per-token advantage masks, one per sample (length B*K)
    """
    masks = []
    B, K = advantages.shape

    for b in range(B):
        for k in range(K):
            flat_idx = b * K + k
            if advantages[b, k] < 0 and b < len(reference_sequences):
                seq = failed_sequences[flat_idx] if flat_idx < len(failed_sequences) else []
                div_point = find_divergence_point(seq, reference_sequences[b], threshold)
                seq_len = len(seq) if seq else 1
                mask = create_egca_mask(seq_len, div_point, advantages.device)
            else:
                seq_len = (
                    len(failed_sequences[flat_idx])
                    if flat_idx < len(failed_sequences) and failed_sequences[flat_idx]
                    else 1
                )
                mask = torch.ones(seq_len, device=advantages.device)
            masks.append(mask)

    return masks
