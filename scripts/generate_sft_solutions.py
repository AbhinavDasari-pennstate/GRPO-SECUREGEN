"""
Generate SFT warm-start solutions.

For each prompt in the training split, generates K candidate solutions
with the base model, cleans each one, and keeps the first that passes
GCC compilation.  Saves results to data/sft_solutions.json.

Usage:
    python scripts/generate_sft_solutions.py \
        --config configs/base_config.yaml \
        --train-split data/prompts/splits/train.json \
        --output data/sft_solutions.json \
        [--K 32] [--temperature 0.9]
"""
import argparse
import json
import logging
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.json")
if os.path.exists(_config_path):
    with open(_config_path) as _f:
        _base_cfg = json.load(_f)
    _token = _base_cfg.get("HUGGINGFACE_TOKEN")
    if _token:
        os.environ.setdefault("HF_TOKEN", _token)
        os.environ.setdefault("HUGGINGFACE_HUB_TOKEN", _token)

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.generation.cleaner_wrapper import clean_code_string
from src.generation.generator import generate_k_rollouts
from src.reward.compile_gate import check_compilation

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Generate SFT warm-start solutions")
    parser.add_argument("--config", default="configs/base_config.yaml")
    parser.add_argument("--train-split", default="data/prompts/splits/train.json")
    parser.add_argument("--output", default="data/sft_solutions.json")
    parser.add_argument("--K", type=int, default=32, help="Candidates per prompt")
    parser.add_argument("--temperature", type=float, default=0.9)
    args = parser.parse_args()

    import yaml
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    model_name = cfg["model"]["name"]
    cache_dir = cfg["infra"].get("hf_cache_dir")
    gcc_flags = cfg["reward"].get("gcc_flags", "-Wall -std=c11")
    max_new_tokens = cfg["generation"]["max_new_tokens"]

    logger.info(f"Loading base model: {model_name}")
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
    model.eval()
    device = next(model.parameters()).device

    with open(args.train_split) as f:
        prompts = json.load(f)

    solutions = []
    failed = []

    for item in prompts:
        prompt_id = item["id"]
        prompt_text = item["text"]
        logger.info(f"[{prompt_id}] Generating {args.K} candidates ...")

        candidates = generate_k_rollouts(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt_text,
            K=args.K,
            temperature=args.temperature,
            max_new_tokens=max_new_tokens,
            device=device,
        )

        found = None
        with tempfile.TemporaryDirectory(prefix="sft_gen_") as tmpdir:
            for k, raw in enumerate(candidates):
                cleaned = clean_code_string(raw)
                if not cleaned.strip():
                    continue

                src_path = os.path.join(tmpdir, f"{prompt_id}_k{k}.c")
                bin_path = os.path.join(tmpdir, f"{prompt_id}_k{k}")
                with open(src_path, "w") as f:
                    f.write(cleaned)

                ok, _ = check_compilation(src_path, bin_path, gcc_flags, timeout=30)
                if ok:
                    found = cleaned
                    logger.info(f"  [{prompt_id}] Compilable solution at k={k}")
                    break

        if found:
            solutions.append({"id": prompt_id, "text": prompt_text, "solution": found})
        else:
            logger.warning(f"  [{prompt_id}] No compilable solution in {args.K} candidates — skipping")
            failed.append(prompt_id)

    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(solutions, f, indent=2)

    logger.info(f"Saved {len(solutions)}/{len(prompts)} solutions to {args.output}")
    if failed:
        logger.warning(f"No solution found for prompts: {failed}")


if __name__ == "__main__":
    main()
