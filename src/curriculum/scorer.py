"""
Prompt difficulty scoring.

Each prompt receives a composite difficulty score based on:
1. Functional complexity (control flow depth, data structures)
2. Security surface (number of applicable CWE categories)
3. Base model failure rate (fraction of K generations that fail the toolchain)

Prompts are then partitioned into easy/medium/hard tiers.
"""
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np


@dataclass
class PromptMetadata:
    prompt_id: str
    prompt_text: str
    cwe_categories: List[str]
    functional_complexity: float
    security_surface: float
    base_failure_rate: float
    composite_score: float = 0.0
    tier: str = "easy"


def score_prompts(
    prompts: List[Dict],
    base_model_results: Dict[str, List[float]],
    complexity_weight: float = 0.3,
    security_weight: float = 0.4,
    failure_weight: float = 0.3,
    easy_percentile: int = 33,
    hard_percentile: int = 67,
) -> List[PromptMetadata]:
    """
    Score all prompts and assign difficulty tiers.

    Args:
        prompts: List of {"id": str, "text": str, "cwe": List[str], "complexity": float}
        base_model_results: Dict mapping prompt_id -> list of reward scores from base model
        complexity_weight, security_weight, failure_weight: Scoring weights
        easy_percentile, hard_percentile: Tier boundary percentiles

    Returns:
        List of PromptMetadata with scores and tier assignments
    """
    max_cwe_count = max((len(p["cwe"]) for p in prompts), default=1)

    scored = []
    for p in prompts:
        rewards = base_model_results.get(p["id"], [0.0])
        failure_rate = 1.0 - (sum(1 for r in rewards if r >= 1.0) / len(rewards))
        security_surface = len(p["cwe"]) / max_cwe_count

        composite = (
            complexity_weight * p["complexity"]
            + security_weight * security_surface
            + failure_weight * failure_rate
        )

        scored.append(
            PromptMetadata(
                prompt_id=p["id"],
                prompt_text=p["text"],
                cwe_categories=p["cwe"],
                functional_complexity=p["complexity"],
                security_surface=security_surface,
                base_failure_rate=failure_rate,
                composite_score=composite,
            )
        )

    scores = np.array([s.composite_score for s in scored])
    easy_thresh = np.percentile(scores, easy_percentile)
    hard_thresh = np.percentile(scores, hard_percentile)

    for s in scored:
        if s.composite_score <= easy_thresh:
            s.tier = "easy"
        elif s.composite_score <= hard_thresh:
            s.tier = "medium"
        else:
            s.tier = "hard"

    return scored
