"""
Post-training: build ChromaDB RAG index from successful (prompt, solution) pairs.

Usage:
    python scripts/build_rag_index.py \
        --pairs checkpoints/successful_pairs.json \
        --config configs/base_config.yaml
"""
import argparse
import json
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.inference.rag_store import RAGStore
from src.utils.logging_utils import setup_logging

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Build ChromaDB RAG index")
    parser.add_argument(
        "--pairs",
        required=True,
        help="JSON list of successful pair dicts or legacy [prompt, solution] pairs",
    )
    parser.add_argument("--config", default="configs/base_config.yaml")
    parser.add_argument("--scored-prompts", default=None, help="scored_prompts.json for CWE metadata")
    args = parser.parse_args()

    setup_logging()

    import yaml
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    rag_cfg = cfg["rag"]

    # Load CWE metadata if available
    cwe_map = {}
    if args.scored_prompts and os.path.exists(args.scored_prompts):
        with open(args.scored_prompts) as f:
            scored = json.load(f)
        cwe_map = {p["id"]: p.get("cwe", []) for p in scored}

    with open(args.pairs) as f:
        pairs = json.load(f)
    logger.info(f"Loading {len(pairs)} (prompt, solution) pairs")

    store = RAGStore(
        persist_dir=rag_cfg["chromadb_path"],
        collection_name=rag_cfg["collection_name"],
        embedding_model=rag_cfg["embedding_model"],
    )

    batch_pairs = []
    batch_ids = []
    batch_cwes = []

    for i, item in enumerate(pairs):
        if isinstance(item, (list, tuple)) and len(item) == 2:
            prompt, solution = item
            cwe = cwe_map.get(f"pair_{i:06d}", [])
            pid = f"pair_{i:06d}"
        elif isinstance(item, dict):
            prompt = item.get("prompt", "")
            solution = item.get("solution", "")
            cwe = item.get("cwe", [])
            pid = item.get("prompt_id", f"pair_{i:06d}")
        else:
            continue

        if isinstance(cwe, str):
            cwe = [cwe]

        if not isinstance(prompt, str) or not isinstance(solution, str):
            continue
        if not prompt.strip() or not solution.strip():
            continue

        batch_pairs.append((prompt, solution))
        batch_ids.append(pid)
        batch_cwes.append(cwe)

        if len(batch_pairs) >= 100:
            store.add_batch(batch_pairs, batch_ids, batch_cwes)
            batch_pairs, batch_ids, batch_cwes = [], [], []

    if batch_pairs:
        store.add_batch(batch_pairs, batch_ids, batch_cwes)

    logger.info(f"RAG index built: {store.count()} documents at {rag_cfg['chromadb_path']}")


if __name__ == "__main__":
    main()
