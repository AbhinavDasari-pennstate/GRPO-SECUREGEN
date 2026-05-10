"""
One-shot script: score and split the prompt corpus.

Usage:
    python scripts/prepare_corpus.py \
        --raw-dir data/prompts/raw \
        --config configs/base_config.yaml \
        --output-dir data/prompts
"""
import argparse
import json
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.curriculum.scorer import score_prompts
from src.curriculum.splitter import save_splits, stratified_split
from src.utils.logging_utils import setup_logging

logger = logging.getLogger(__name__)


def load_raw_prompts(raw_dir: str):
    """Load all JSON prompt files from raw_dir."""
    prompts = []
    for fname in sorted(os.listdir(raw_dir)):
        if not fname.endswith(".json"):
            continue
        with open(os.path.join(raw_dir, fname)) as f:
            data = json.load(f)
        if isinstance(data, list):
            prompts.extend(data)
        else:
            prompts.append(data)
    return prompts


def main():
    parser = argparse.ArgumentParser(description="Score and split prompt corpus")
    parser.add_argument("--raw-dir", default="data/prompts/raw")
    parser.add_argument("--config", default="configs/base_config.yaml")
    parser.add_argument("--output-dir", default="data/prompts")
    parser.add_argument(
        "--base-results",
        default=None,
        help="JSON file mapping prompt_id -> list of base model reward scores",
    )
    args = parser.parse_args()

    setup_logging()

    import yaml
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    curr_cfg = cfg["curriculum"]

    prompts = load_raw_prompts(args.raw_dir)
    logger.info(f"Loaded {len(prompts)} raw prompts from {args.raw_dir}")

    base_results = {}
    if args.base_results and os.path.exists(args.base_results):
        with open(args.base_results) as f:
            base_results = json.load(f)
    else:
        logger.warning("No base model results provided — using 0.0 failure rate for all prompts")

    scored = score_prompts(
        prompts=prompts,
        base_model_results=base_results,
        complexity_weight=curr_cfg["complexity_weight"],
        security_weight=curr_cfg["security_surface_weight"],
        failure_weight=curr_cfg["failure_rate_weight"],
        easy_percentile=curr_cfg["easy_percentile"],
        hard_percentile=curr_cfg["hard_percentile"],
    )

    tier_counts = {}
    for p in scored:
        tier_counts[p.tier] = tier_counts.get(p.tier, 0) + 1
    logger.info(f"Tier distribution: {tier_counts}")

    corpus_cfg = cfg["corpus"]
    train, val, test = stratified_split(
        scored,
        train_ratio=corpus_cfg["train_ratio"],
        val_ratio=corpus_cfg["val_ratio"],
        test_ratio=corpus_cfg["test_ratio"],
    )
    logger.info(f"Split: train={len(train)}, val={len(val)}, test={len(test)}")

    save_splits(train, val, test, os.path.join(args.output_dir, "splits"))

    # Save scored metadata
    scored_path = os.path.join(args.output_dir, "scored", "scored_prompts.json")
    os.makedirs(os.path.dirname(scored_path), exist_ok=True)
    records = [
        {
            "id": p.prompt_id,
            "text": p.prompt_text,
            "cwe": p.cwe_categories,
            "complexity": p.functional_complexity,
            "tier": p.tier,
            "composite_score": p.composite_score,
        }
        for p in scored
    ]
    with open(scored_path, "w") as f:
        json.dump(records, f, indent=2)

    logger.info(f"Done. Scored prompts saved to {scored_path}")


if __name__ == "__main__":
    main()
