"""
Inference with RAG-augmented context.

Usage:
    python scripts/run_inference.py \
        --model checkpoints/checkpoint_e3_s300 \
        --config configs/base_config.yaml \
        --prompts data/prompts/splits/test.json \
        --output outputs/inference_results.json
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

from src.inference.rag_inference import RAGInferencePipeline
from src.inference.rag_store import RAGStore
from src.utils.logging_utils import setup_logging

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="RAG-augmented inference")
    parser.add_argument("--model", required=True, help="Fine-tuned model/checkpoint path")
    parser.add_argument("--config", default="configs/base_config.yaml")
    parser.add_argument("--prompts", required=True, help="JSON prompt list")
    parser.add_argument("--output", default="outputs/inference_results.json")
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.3)
    args = parser.parse_args()

    setup_logging()

    import yaml
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    logger.info(f"Loading fine-tuned model from {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    base_model = AutoModelForCausalLM.from_pretrained(
        cfg["model"]["name"],
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model = PeftModel.from_pretrained(base_model, args.model)
    model.eval()

    rag_cfg = cfg["rag"]
    store = RAGStore(
        persist_dir=rag_cfg["chromadb_path"],
        collection_name=rag_cfg["collection_name"],
        embedding_model=rag_cfg["embedding_model"],
    )
    logger.info(f"RAG store: {store.count()} documents")

    pipeline = RAGInferencePipeline(
        model=model,
        tokenizer=tokenizer,
        rag_store=store,
        top_k=rag_cfg["top_k"],
    )

    with open(args.prompts) as f:
        prompts = json.load(f)

    results = []
    for item in prompts:
        pid = item["id"]
        text = item["text"]
        samples = pipeline.generate(
            prompt=text,
            temperature=args.temperature,
            num_samples=args.num_samples,
        )
        results.append({"id": pid, "samples": samples})
        logger.info(f"Generated {len(samples)} sample(s) for {pid}")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
