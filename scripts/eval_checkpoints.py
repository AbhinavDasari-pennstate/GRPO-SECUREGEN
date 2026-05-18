"""
Held-out evaluation across multiple GRPO checkpoints.

Loads the base model once in 4-bit (matching training quantisation), then swaps
LoRA adapters for each checkpoint and runs K rollouts per held-out prompt
through the same 4-gate reward cascade used during training. Results are
written as one row per (checkpoint, split, prompt) so train/val/test trends can
be plotted directly.

Why 4-bit: this script is expected to coexist on a single GPU with a running
GRPO trainer. The 4-bit base sits at ~1.5 GB; with K=4 generation activation
the peak is well below the trainer's K=16 peak. Drop to CPU offload if the
trainer's worst-case overlap still OOMs.
"""
import argparse
import csv
import gc
import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import yaml
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.generation.cleaner_wrapper import clean_code_string
from src.generation.generator import generate_k_rollouts
from src.reward.cascade import evaluate as reward_evaluate
from src.reward.gate_config import GateConfig
from src.utils.logging_utils import setup_logging

logger = logging.getLogger(__name__)


def load_base_4bit(model_name: str, cache_dir: str):
    """Load base model in NF4, matching training quantisation."""
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quant_config,
        device_map="auto",
        dtype=torch.bfloat16,
        cache_dir=cache_dir,
    )
    model.eval()
    return model


def attach_adapter(base_model, adapter_path: str, adapter_name: str):
    """First call returns a PeftModel; subsequent calls add adapters in place."""
    if isinstance(base_model, PeftModel):
        base_model.load_adapter(adapter_path, adapter_name=adapter_name)
        base_model.set_adapter(adapter_name)
        return base_model
    peft = PeftModel.from_pretrained(
        base_model, adapter_path, adapter_name=adapter_name, is_trainable=False
    )
    peft.set_adapter(adapter_name)
    return peft


def _score_one(code, prompt_id, k, timeout, gcc_flags, gate_config):
    if not code:
        return k, {"k": k, "score": 0.0, "failed_gate": "empty"}
    try:
        res = reward_evaluate(
            code=code,
            prompt_id=f"eval_{prompt_id}_{k}",
            test_cases=None,
            timeout=timeout,
            gcc_flags=gcc_flags,
            gate_config=gate_config,
        )
        return k, {"k": k, "score": float(res.score), "failed_gate": res.failed_gate or ""}
    except Exception as exc:
        logger.warning(f"cascade error {prompt_id}[{k}]: {exc}")
        return k, {"k": k, "score": 0.0, "failed_gate": "cascade_error"}


def evaluate_one(model, tokenizer, prompt_dict, K, temperature, gate_config,
                 timeout, gcc_flags, cascade_workers):
    """Return (n_passing, per_rollout_records). Cascade runs K-wide parallel."""
    pid = prompt_dict["id"]
    prompt = prompt_dict["text"]

    raw = generate_k_rollouts(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        K=K,
        temperature=temperature,
        max_new_tokens=1024,
    )
    cleaned = [clean_code_string(r) for r in raw]

    records = [None] * len(cleaned)
    with ThreadPoolExecutor(max_workers=cascade_workers) as ex:
        futs = [
            ex.submit(_score_one, code, pid, k, timeout, gcc_flags, gate_config)
            for k, code in enumerate(cleaned)
        ]
        for f in as_completed(futs):
            k, rec = f.result()
            records[k] = rec

    n_pass = sum(1 for r in records if r["score"] >= 1.0)
    return n_pass, records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="/scratch/amd8101/grpo-runs/4000_prompts_20260510_074023/config.yaml")
    parser.add_argument("--checkpoints", nargs="+", required=True,
                        help="One or more checkpoint dirs (LoRA adapters)")
    parser.add_argument("--prompts", nargs="+", required=True,
                        help="One or more JSON files of prompts (split label inferred from filename)")
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--cascade-workers", type=int, default=4,
                        help="Parallel cascade evaluations within one prompt (K-wide)")
    args = parser.parse_args()

    setup_logging()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    base_name = cfg["model"]["name"]
    cache_dir = (
        cfg.get("cache_dir")
        or cfg.get("infra", {}).get("hf_cache_dir")
        or os.environ.get("HF_HOME")
        or None
    )
    gcc_flags = cfg["reward"].get("gcc_flags", "-Wall -fsanitize=address,undefined -std=c11")

    gate_config = GateConfig.from_environment(gcc_flags=gcc_flags)
    active = gate_config.active_gates()
    logger.info(f"Active gates: {active}")

    splits = []
    for path in args.prompts:
        label = os.path.basename(path).split(".")[0]
        with open(path) as f:
            prompts = json.load(f)
        splits.append((label, prompts))
        logger.info(f"Loaded split {label}: {len(prompts)} prompts")

    logger.info(f"Loading tokenizer + base model 4-bit: {base_name}")
    tokenizer = AutoTokenizer.from_pretrained(base_name, cache_dir=cache_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = load_base_4bit(base_name, cache_dir)

    os.makedirs(os.path.dirname(args.output_csv) or ".", exist_ok=True)
    write_header = not os.path.exists(args.output_csv)
    fp = open(args.output_csv, "a", newline="")
    writer = csv.DictWriter(fp, fieldnames=[
        "checkpoint", "split", "prompt_id", "tier", "K", "n_pass",
        "mean_score", "failed_gates",
    ])
    if write_header:
        writer.writeheader()
        fp.flush()

    peft_model = None
    for ckpt_path in args.checkpoints:
        ckpt_name = os.path.basename(ckpt_path.rstrip("/"))
        logger.info(f"=== Checkpoint {ckpt_name} ===")
        t0 = time.time()

        if peft_model is None:
            peft_model = attach_adapter(base, ckpt_path, ckpt_name)
        else:
            peft_model = attach_adapter(peft_model, ckpt_path, ckpt_name)

        for split_label, prompts in splits:
            for i, p in enumerate(prompts):
                n_pass, records = evaluate_one(
                    peft_model, tokenizer, p, args.k, args.temperature,
                    gate_config, args.timeout, gcc_flags, args.cascade_workers,
                )
                mean_score = sum(r["score"] for r in records) / len(records)
                gates = ";".join(r["failed_gate"] for r in records)
                writer.writerow({
                    "checkpoint": ckpt_name,
                    "split": split_label,
                    "prompt_id": p["id"],
                    "tier": p.get("tier", ""),
                    "K": args.k,
                    "n_pass": n_pass,
                    "mean_score": f"{mean_score:.4f}",
                    "failed_gates": gates,
                })
                fp.flush()
                if (i + 1) % 10 == 0:
                    elapsed = time.time() - t0
                    logger.info(
                        f"{ckpt_name}/{split_label}: {i+1}/{len(prompts)} "
                        f"({elapsed:.0f}s elapsed)"
                    )

        logger.info(f"{ckpt_name} complete in {time.time() - t0:.0f}s")
        # Free adapter to bound memory across many checkpoints
        gc.collect()
        torch.cuda.empty_cache()

    fp.close()
    logger.info(f"All checkpoints done. Results: {args.output_csv}")


if __name__ == "__main__":
    main()
