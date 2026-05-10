# Experimental Findings — GRPO-SecureGen

## Run: 4000-Prompt Full Pipeline (May 2026)

### Setup
- Dataset: 4000 C prompts from `c_prompts.json` (symlinked from basic-rl-feedback-workflow)
- Base model: `deepseek-ai/deepseek-coder-1.3b-instruct`
- Train/val/test split: 2797 / 600 / 603
- Tier distribution (heuristic, not oracle): easy 1320 / medium 1360 / hard 1320
- **Note:** Corpus tiering used a length+keyword heuristic because no base-model failure rates were available. The `prepare_corpus` step logged: *"No base model results provided — using 0.0 failure rate for all prompts."* Curriculum difficulty labels are approximate.

---

## Finding 1: K_SFT Candidate Budget vs. SFT Dataset Completeness Tradeoff

### Context
Phase 02 (`generate_sft_solutions.py`) samples up to K candidates per prompt using the base model and keeps the first compilable one. We ran two configurations:

| K_SFT | Prompts processed | Compilable | Skipped | Skip rate | Throughput |
|-------|-------------------|------------|---------|-----------|------------|
| 32    | 119               | 113        | 5       | ~4%       | ~1.4 prompts/min |
| 8     | 170               | 139        | 30      | ~18%      | ~2.5 prompts/min |

### First-success k distribution (K=32 run, n=113 successes)
Most compilable solutions appear very early:
- k=0: 49 (43%)
- k=1: 20 (18%)
- k≤3: 90 (80%)
- k≤6: 99 (88%)
- k≤8: ~101 (89%)

### Interpretation
Reducing K from 32 to 8 gives roughly **1.8× throughput gain** but raises the skip rate from ~4% to ~18%. At 2797 training prompts, K=8 is projected to skip ~500 examples vs ~110 for K=32. This meaningfully reduces SFT warmstart training data. A value of **K=16** is estimated to halve the skip rate relative to K=8 while still being ~2× faster than K=32, and may represent a better operating point.

### Recommendation for paper
Report K as a hyperparameter with sensitivity analysis. The tradeoff between SFT dataset completeness (skip rate) and wall-clock cost is non-trivial at this scale and warrants a table or figure.

---

## Finding 2: Non-UTF-8 Compiler Output Bug

During phase 02, the pipeline crashed with:

```
UnicodeDecodeError: 'utf-8' codec can't decode byte 0xe8 in position 64
```

**Root cause:** `subprocess.run(..., text=True)` in `cleanCode.py:_probe()` defaulted to strict UTF-8 decoding of compiler stderr. GCC/Clang can emit non-UTF-8 bytes (e.g., localized error messages or path encoding on some systems).

**Fix applied:** Added `encoding="utf-8", errors="replace"` to the `subprocess.run` call (`cleanCode.py` line ~239). Replacement characters in compiler diagnostics are acceptable since stderr is only used for pass/fail determination, not content.

---

## Pipeline Status (as of 2026-05-10)

- Phase 01 (prepare_corpus): ✅ Complete
- Phase 02 (generate_sft_solutions): 🔄 Running — K=8, ~17h projected, output at `/scratch/amd8101/grpo-runs/4000_prompts_20260510_074023/`
- Phases 03–07: Not yet started (sequential dependency on phase 02)
- tmux session: `grpo-full-run`
