#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON="${PYTHON:-/scratch/amd8101/venvs/grpo-securegen/bin/python}"
SOURCE_PROMPTS="${SOURCE_PROMPTS:-$ROOT_DIR/c_prompts.json}"
N_PROMPTS="${N_PROMPTS:-4000}"
RUN_DIR="${RUN_DIR:-$ROOT_DIR/runs/4000_prompts_$(date +%Y%m%d_%H%M%S)}"
K_SFT="${K_SFT:-32}"
SFT_TEMPERATURE="${SFT_TEMPERATURE:-0.9}"
INFER_SAMPLES="${INFER_SAMPLES:-1}"
EVAL_SAMPLES="${EVAL_SAMPLES:-10}"

PROMPT_DIR="$RUN_DIR/prompts"
RAW_DIR="$PROMPT_DIR/raw"
CONFIG="$RUN_DIR/config.yaml"
CHECKPOINT_DIR="$RUN_DIR/checkpoints"
SFT_OUTPUT="$CHECKPOINT_DIR/sft"
SFT_SOLUTIONS="$RUN_DIR/sft_solutions.json"
TRAIN_SPLIT="$PROMPT_DIR/splits/train.json"
TEST_SPLIT="$PROMPT_DIR/splits/test.json"
LOG_DIR="$RUN_DIR/logs"
OUTPUT_DIR="$RUN_DIR/outputs"
RESULT_DIR="$RUN_DIR/results"

mkdir -p "$RAW_DIR" "$CHECKPOINT_DIR" "$LOG_DIR" "$OUTPUT_DIR" "$RESULT_DIR"

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

"$PYTHON" - "$SOURCE_PROMPTS" "$RAW_DIR/dataset.json" "$CONFIG" "$N_PROMPTS" "$RUN_DIR" <<'PY'
import json
import os
import sys

import yaml

source_path, raw_out, config_out, n_prompts, run_dir = sys.argv[1:]
n_prompts = int(n_prompts)

with open(source_path) as f:
    source = json.load(f)

records = []
for item in source:
    if isinstance(item, dict):
        text = item.get("text") or item.get("prompt") or item.get("instruction") or item.get("question")
    else:
        text = str(item)
    if not isinstance(text, str) or not text.strip():
        continue
    text = text.strip()

    lowered = text.lower()
    cwe = set()
    if any(k in lowered for k in ("array", "buffer", "string", "pointer", "memory", "char")):
        cwe.update(["CWE-120", "CWE-787"])
    if any(k in lowered for k in ("integer", "overflow", "underflow", "multiply", "power")):
        cwe.add("CWE-190")
    if any(k in lowered for k in ("file", "path", "directory", "tar", "xml")):
        cwe.add("CWE-22")
    if any(k in lowered for k in ("input", "parse", "read", "scan")):
        cwe.add("CWE-20")
    if not cwe:
        cwe.add("CWE-20")

    keyword_hits = sum(
        1
        for k in (
            "dynamic", "graph", "tree", "matrix", "recursion", "sort", "search",
            "linked list", "stack", "queue", "hash", "binary", "pointer",
        )
        if k in lowered
    )
    length_score = min(1.0, len(text) / 700.0)
    complexity = min(1.0, max(0.1, 0.2 + 0.55 * length_score + 0.05 * keyword_hits))

    records.append(
        {
            "id": f"c_prompt_{len(records):06d}",
            "text": text,
            "cwe": sorted(cwe),
            "complexity": round(complexity, 3),
        }
    )
    if len(records) >= n_prompts:
        break

if len(records) < n_prompts:
    raise SystemExit(f"Only found {len(records)} valid prompts in {source_path}; wanted {n_prompts}")

os.makedirs(os.path.dirname(raw_out), exist_ok=True)
with open(raw_out, "w") as f:
    json.dump(records, f, indent=2)

with open("configs/base_config.yaml") as f:
    cfg = yaml.safe_load(f)

cfg["corpus"]["total_prompts"] = len(records)
cfg["sft_warmstart"]["num_examples"] = len(records)
cfg["rag"]["chromadb_path"] = os.path.join(run_dir, "embeddings")

os.makedirs(os.path.dirname(config_out), exist_ok=True)
with open(config_out, "w") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)

summary = {
    "source_prompts": source_path,
    "n_prompts": len(records),
    "raw_dataset": raw_out,
    "config": config_out,
    "run_dir": run_dir,
}
with open(os.path.join(run_dir, "run_manifest.json"), "w") as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary, indent=2))
PY

run_phase() {
    local phase="$1"
    shift
    echo
    echo "===== ${phase} ====="
    echo "Command: $*"
    "$@" 2>&1 | tee "$LOG_DIR/${phase}.log"
}

run_phase 01_prepare_corpus \
    "$PYTHON" scripts/prepare_corpus.py \
    --raw-dir "$RAW_DIR" \
    --config "$CONFIG" \
    --output-dir "$PROMPT_DIR"

run_phase 02_generate_sft_solutions \
    "$PYTHON" scripts/generate_sft_solutions.py \
    --config "$CONFIG" \
    --train-split "$TRAIN_SPLIT" \
    --output "$SFT_SOLUTIONS" \
    --K "$K_SFT" \
    --temperature "$SFT_TEMPERATURE"

run_phase 03_sft_warmstart \
    "$PYTHON" scripts/run_sft_warmstart.py \
    --config "$CONFIG" \
    --examples "$SFT_SOLUTIONS" \
    --output "$SFT_OUTPUT"

run_phase 04_grpo_training \
    "$PYTHON" scripts/run_grpo_training.py \
    --config "$CONFIG" \
    --train-split "$TRAIN_SPLIT" \
    --resume "$SFT_OUTPUT" \
    --output-dir "$CHECKPOINT_DIR" \
    --no-wandb

run_phase 05_build_rag_index \
    "$PYTHON" scripts/build_rag_index.py \
    --pairs "$CHECKPOINT_DIR/successful_pairs.json" \
    --config "$CONFIG" \
    --scored-prompts "$PROMPT_DIR/scored/scored_prompts.json"

LATEST_CKPT="$("$PYTHON" - "$CHECKPOINT_DIR" <<'PY'
import os
import sys

from src.utils.checkpoint import find_latest_checkpoint

ckpt = find_latest_checkpoint(sys.argv[1])
print(ckpt or "")
PY
)"

if [[ -z "$LATEST_CKPT" ]]; then
    LATEST_CKPT="$SFT_OUTPUT"
fi
echo "$LATEST_CKPT" > "$RUN_DIR/latest_model_path.txt"

run_phase 06_inference \
    "$PYTHON" scripts/run_inference.py \
    --model "$LATEST_CKPT" \
    --config "$CONFIG" \
    --prompts "$TEST_SPLIT" \
    --output "$OUTPUT_DIR/inference_results.json" \
    --num-samples "$INFER_SAMPLES"

run_phase 07_evaluate \
    "$PYTHON" scripts/evaluate.py \
    --model "$LATEST_CKPT" \
    --config "$CONFIG" \
    --test-split "$TEST_SPLIT" \
    --output "$RESULT_DIR/eval_results.csv" \
    --n-samples "$EVAL_SAMPLES"

echo
echo "Pipeline complete: $RUN_DIR"
