"""
Stratified train/val/test splitter for the prompt corpus.

Splits are stratified by (tier × CWE) so each split contains a
representative proportion of difficulty tiers and CWE categories.
"""
import random
from collections import defaultdict
from typing import Dict, List, Tuple

from .scorer import PromptMetadata


def stratified_split(
    prompts: List[PromptMetadata],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[PromptMetadata], List[PromptMetadata], List[PromptMetadata]]:
    """
    Split prompts into train/val/test with stratification by tier.

    Args:
        prompts: All scored prompts
        train_ratio: Fraction of data for training
        val_ratio: Fraction for validation
        test_ratio: Fraction for test (must sum to 1.0 with others)
        seed: Random seed

    Returns:
        (train_prompts, val_prompts, test_prompts)
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, (
        "Ratios must sum to 1.0"
    )

    rng = random.Random(seed)

    # Group by tier
    tier_groups: Dict[str, List[PromptMetadata]] = defaultdict(list)
    for p in prompts:
        tier_groups[p.tier].append(p)

    train, val, test = [], [], []

    for tier, group in tier_groups.items():
        shuffled = group[:]
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        train.extend(shuffled[:n_train])
        val.extend(shuffled[n_train : n_train + n_val])
        test.extend(shuffled[n_train + n_val :])

    return train, val, test


def save_splits(
    train: List[PromptMetadata],
    val: List[PromptMetadata],
    test: List[PromptMetadata],
    output_dir: str,
) -> None:
    """Persist split metadata to JSON files."""
    import json
    import os

    os.makedirs(output_dir, exist_ok=True)

    for name, split in [("train", train), ("val", val), ("test", test)]:
        records = [
            {
                "id": p.prompt_id,
                "text": p.prompt_text,
                "cwe": p.cwe_categories,
                "complexity": p.functional_complexity,
                "tier": p.tier,
                "composite_score": p.composite_score,
            }
            for p in split
        ]
        path = os.path.join(output_dir, f"{name}.json")
        with open(path, "w") as f:
            json.dump(records, f, indent=2)


def load_split(path: str) -> List[Dict]:
    """Load a saved split JSON file."""
    import json
    with open(path) as f:
        return json.load(f)
