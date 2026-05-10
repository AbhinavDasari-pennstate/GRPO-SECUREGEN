"""
Run func-sec@k evaluation on a model against a test split.

Usage:
    python scripts/evaluate.py \
        --model checkpoints/checkpoint_e3_s300 \
        --config configs/base_config.yaml \
        --test-split data/prompts/splits/test.json \
        --output results/eval_results.csv
"""
import argparse
import json
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.inference.evaluator import evaluate_prompts
from src.utils.logging_utils import setup_logging

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="func-sec@k evaluation")
    parser.add_argument("--model", required=True, help="Checkpoint path or HuggingFace model ID")
    parser.add_argument("--config", default="configs/base_config.yaml")
    parser.add_argument("--test-split", required=True)
    parser.add_argument("--output", default="results/eval_results.csv")
    parser.add_argument("--n-samples", type=int, default=10)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    setup_logging()

    import yaml
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    logger.info(f"Loading model from {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Try loading as PEFT checkpoint first, fall back to base model
    try:
        base_model = AutoModelForCausalLM.from_pretrained(
            cfg["model"]["name"],
            device_map="auto",
            torch_dtype=torch.bfloat16,
        )
        model = PeftModel.from_pretrained(base_model, args.model)
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            device_map="auto",
            torch_dtype=torch.bfloat16,
        )
    model.eval()

    with open(args.test_split) as f:
        test_prompts = json.load(f)
    logger.info(f"Evaluating on {len(test_prompts)} test prompts")

    eval_cfg = cfg["evaluation"]
    k_values = eval_cfg.get("k_values", [1, 5, 10])

    df = evaluate_prompts(
        prompts=test_prompts,
        model=model,
        tokenizer=tokenizer,
        device=device,
        n_samples=args.n_samples,
        k_values=k_values,
        temperature=0.7,
        sandbox_timeout=cfg["infra"]["sandbox_timeout"],
        num_workers=args.num_workers,
    )

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    df.to_csv(args.output, index=False)
    logger.info(f"Evaluation results saved to {args.output}")

    # Print summary
    for k in k_values:
        col = f"func_sec@{k}"
        if col in df.columns:
            print(f"  Mean {col} = {df[col].mean():.4f}")


if __name__ == "__main__":
    main()
