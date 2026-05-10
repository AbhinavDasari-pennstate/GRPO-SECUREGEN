"""
Optional SFT warm-start phase.

Usage:
    python scripts/run_sft_warmstart.py \
        --config configs/base_config.yaml \
        --examples data/sft_solutions.json \
        --output checkpoints/sft
"""
import argparse
import json
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.training.sft_warmstart import run_sft_warmstart
from src.utils.logging_utils import setup_logging

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="SFT warm-start")
    parser.add_argument("--config", default="configs/base_config.yaml")
    parser.add_argument("--examples", default="data/sft_solutions.json", help="JSON file of (prompt, solution) pairs")
    parser.add_argument("--output", default="checkpoints/sft")
    args = parser.parse_args()

    setup_logging()

    import yaml
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    sft_cfg = cfg["sft_warmstart"]
    if not sft_cfg.get("enabled", True):
        logger.info("SFT warm-start disabled in config. Exiting.")
        return

    model_name = cfg["model"]["name"]
    cache_dir = cfg["infra"].get("hf_cache_dir")
    logger.info(f"Loading model: {model_name}")

    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quant_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        cache_dir=cache_dir,
    )
    model = prepare_model_for_kbit_training(model)

    lora_cfg = cfg["lora"]
    lora_config = LoraConfig(
        r=lora_cfg["rank"],
        lora_alpha=lora_cfg["alpha"],
        target_modules=lora_cfg["target_modules"],
        lora_dropout=lora_cfg["dropout"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    with open(args.examples) as f:
        raw = json.load(f)

    # Expect list of {"text": str, "solution": str} dicts (from generate_sft_solutions.py)
    examples = []
    for item in raw[: sft_cfg.get("num_examples", 500)]:
        if isinstance(item, dict):
            sol = item.get("solution", "")
            if sol.strip():
                examples.append((item["text"], sol))
        elif isinstance(item, (list, tuple)) and len(item) == 2 and item[1].strip():
            examples.append(tuple(item))

    logger.info(f"Running SFT on {len(examples)} examples")
    run_sft_warmstart(
        model=model,
        tokenizer=tokenizer,
        examples=examples,
        num_epochs=sft_cfg.get("num_epochs", 1),
        learning_rate=sft_cfg.get("learning_rate", 2e-4),
    )

    os.makedirs(args.output, exist_ok=True)
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    # Write a meta.json so GRPO's load_checkpoint can resume from this path
    # without crashing on a missing file.
    with open(os.path.join(args.output, "meta.json"), "w") as f:
        json.dump({"global_step": 0, "epoch": 0, "successful_pairs": []}, f)
    logger.info(f"SFT model saved to {args.output}")


if __name__ == "__main__":
    main()
