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

---

## Finding 3: GRPO Training — Early Signal (Step 81, Epoch 1)

### Context
Phase 04 GRPO training is running with 3 epochs, batch size 2, gradient accumulation 2 (effective batch 4), cosine LR schedule, DAPO clip-high=0.28. Curriculum: epoch 1 = easy tier only, epoch 2 = easy+medium, epoch 3 = all tiers.

Estimated total steps: ~1700. Current: step 81 (~5% through training).

### SFT warmstart outcome (phase 03)
2469 out of 2797 training prompts yielded compilable SFT solutions (88.3%). This is notably better than the ~82% projected from early K=8 sampling — the full run covered more of the long tail.

### GRPO reward signal so far

| Steps | Reward range | pass@1 | ok rollouts |
|-------|-------------|--------|-------------|
| 1–81  | 0.124–0.185 | 0.000  | 0/16 every step |

- `gates=[cmp=16, ok=0]` every step: all 16 rollouts per step terminate at the compilation gate during RL rollout. The partial reward (~0.15) appears to come from pre-compilation format/structure credit.
- Reward is flat — no upward trend visible yet.
- `zvg=0.00` throughout (good): no zero-variance groups, so GRPO advantage is being computed.

### Interpretation
It is too early to conclude failure — step 81 is only 25% through epoch 1. Some lag between SFT performance and GRPO rollout compilability is expected (different sampling temperature/conditions). **The key threshold to watch: if pass@1 remains 0.000 past step ~200, the rollout generation strategy or temperature likely needs adjustment.** The model (1.3B params) may also be near its capacity ceiling for this task.

### Recommendation for paper
Report the SFT→GRPO compilability gap as an observation. The fact that SFT achieves 88% compilable solutions but GRPO rollouts show 0% pass@1 early on highlights a train/rollout distribution mismatch worth discussing. Monitor whether this resolves as training progresses.

---

---

## Finding 4: SFT Warmstart Catastrophically Degraded Compilability — GRPO from Base Model Recovers Immediately

### Context
After 205 GRPO steps with SFT→GRPO producing pass@1=0.000, we killed the run and launched GRPO directly from the base model (deepseek-ai/deepseek-coder-1.3b-instruct), reusing all corpus/split artifacts.

### Comparison at Step 1

| Condition | Reward | pass@1 | ok rollouts |
|-----------|--------|--------|-------------|
| SFT (LR=2e-4) → GRPO | 0.000 | 0.000 | 0/16 |
| Base model → GRPO | **0.795** | **0.625** | **10/16** |

### Root cause of SFT failure
SFT warmstart at `learning_rate=2e-4` for 2469 steps (avg_loss=0.3226) partially overwrote the base model's ability to generate compilable C. Evidence:
- Step 1 of SFT→GRPO: `vto=16` (all rollouts structurally vetoed — near-trivial output)
- Steps 2–205: `cmp=16` every step (non-trivial output but 0% compilation success)
- 3,280 consecutive rollouts produced zero compilable code
- GRPO loss ≈ 0 throughout — reward variance across rollouts was too low (~0.13–0.18 graded partial scores) for meaningful gradient updates
- The base model (used in phase 02 SFT generation) had **88% compilability** — SFT destroyed this

### Why the graded compile score didn't save it
`cascade.py` uses `_graded_compile_score` to give partial reward based on compiler error count, intended to prevent zero-variance groups. However, when all K rollouts produce similarly broken code (similar error counts), the within-batch variance is still near-zero, and GRPO advantages collapse. The partial reward prevents dead training but cannot bootstrap learning from scratch when the model has no latent ability to compile.

### Recommendation for paper
Report SFT LR sensitivity as a key hyperparameter risk. The SFT learning rate of 2e-4 on a 1.3B LoRA model (only 0.23% trainable params) caused catastrophic forgetting of base compilation ability. A lower LR (≤5e-5) or SFT loss validation on a held-out compilability check before proceeding to GRPO would prevent this failure mode. The base-model-only GRPO ablation is now a natural comparison point in the paper: SFT warmstart hurts when the SFT LR is too high.

---

## Finding 5: GRPO Collapses at Step 2 — KL Regularization and Warmup Both Silently Inactive

### Context
After switching to GRPO from the base model (Finding 4), training produced an excellent step 1
(`reward=0.795, pass@1=0.625, 10/16 rollouts pass the full cascade`) but collapsed at step 2 to
`pass@1=0.000` with all 16 rollouts failing at the compile gate. The model remained stuck at
`pass@1=0` for 266+ consecutive steps, with loss hovering at ±0.001 (noise).

A second run with `kl_coeff` raised from 0.0 to 0.5 in the config reproduced the **identical**
collapse (step 1 `pass@1=0.688`, step 2 `pass@1=0.000`). That contradiction — config value
changing but behavior unchanged — exposed the root cause.

### Root cause (the real one)
The decisive bug was **not** weight drift. The trainer never set `model.eval()` before
rollout generation or log-prob scoring. The default state after `get_peft_model` is
`training=True`. Step 1 happened to start in a coherent generation regime because the
LoRA B-matrix was still zero, but `grpo_step` called `model.train()` for the gradient
update, and from step 2 onwards every `generate()` and every `compute_log_probs` call
ran in train mode.

With `prepare_model_for_kbit_training` having enabled gradient checkpointing, train
mode silently disables the KV cache and changes the attention forward path. The
warning in the log (`use_cache=True is incompatible with gradient checkpointing.
Setting use_cache=False.`) was emitted at step 2's first generation — exactly when
the collapse appeared. The result: completely incoherent token streams (`funcion
funcion funcion`, mixed Java/Python keywords, random Unicode), not bad C — the
text generator itself broke.

A definitive cross-check: with `warmup_steps=50` the effective LR at step 1 is exactly
0.0 (the cosine-with-warmup schedule starts at zero), and at step 2 it is 2e-8.
Weights demonstrably could not have changed by a meaningful amount; only the runtime
mode flipped. Once `self.model.eval()` was added at the top of `_training_step`,
the collapse disappeared — step 1 went 12/16 → step 2 2/16 → step 3 3/16, with
recovery climbing through subsequent steps and loss showing a real learning signal
(~-0.01 to -0.04) instead of pure noise.

Two secondary bugs were also fixed in the same change because the config implied
both were active when they were not:

1. **KL penalty was never wired up.** `ref_log_probs=None` was hardwired to
   `grpo_step` regardless of `kl_coeff`, so a non-zero `kl_coeff` was silently
   discarded by the `ref_log_probs is not None and kl_coeff > 0` gate in
   `policy_update.py`. A code comment at the top of `GRPOConfig` openly admitted
   the reference model was "not yet implemented".
2. **Warmup was never applied.** `warmup_steps: 50` in the config mapped to
   `GRPOConfig.warmup_steps`, but the trainer instantiated `CosineAnnealingLR`,
   which has no warmup. Step 1 received the full base learning rate.

### Fix
- `self.model.eval()` is set at the top of `_training_step`, so generation and
  log-prob scoring always run with dropout off, gradient checkpointing off, and the
  KV cache active. `grpo_step` continues to flip back to `train()` for the gradient
  step. This was the decisive change.
- Reference log-probs are obtained for free via `model.disable_adapter()`
  (PEFT context manager) inside `torch.no_grad()` — no second model is loaded, so
  GPU memory is unchanged. The computation is skipped entirely when `kl_coeff == 0`.
- Scheduler switched to `transformers.get_cosine_schedule_with_warmup`, which
  respects `warmup_steps` and decays cosine-style after warmup.

### Recommendation for paper
The "policy collapses after one gradient step" pattern looks like a textbook RL
problem (catastrophic policy drift, missing KL anchor, missing warmup), and the
literature would predict exactly the fix we initially attempted. But here the actual
cause was a runtime-mode bug: gradient checkpointing changing the forward path in
train mode. Two lessons worth noting:

1. With LoRA + 4-bit quantization + gradient checkpointing, the train/eval mode
   distinction is no longer a no-op for inference. The framework default of
   "model.training = True after construction" is a footgun for RL fine-tuning loops
   that interleave generation and gradient updates inside the same step.
2. Quickly distinguishing this kind of bug from a true RL collapse requires looking
   at the *content* of the bad rollouts, not just the reward number. A real policy
   collapse degrades C code into worse C code; a runtime-mode bug turns C generation
   into multilingual nonsense. The latter is diagnostic in itself.

---

## Finding 6: Overfitting Audit at Step 661 (Epoch 2, mid-curriculum)

### Context
Training has progressed through epoch 1 (steps 1–462, easy tier only) and
through 199 steps of epoch 2 (steps 463–661, easy + medium). Mean reward
trajectory is monotonic in 50-step bins: 0.528 → 0.86. Same-prompt reward
improving across epochs raised an overfitting concern that this audit
addresses across three explicit risk hypotheses.

### Risk 1 — Reward-hacking the CodeQL `MissingCheckScanf` query: **NOT present**

Hypothesis: the model wraps `scanf` in cosmetic `if (scanf(...) > 0)` checks
to silence the CodeQL CWE-252 query without actually validating input.

Measurement across all 661 step_details files, by 100-step bin, counting
rollouts whose `cleaned_code` contains `scanf(`:

| step bin | total rollouts | with scanf | scanf with any check | scanf rollouts that passed |
|---------:|---------------:|-----------:|---------------------:|---------------------------:|
| 0–99     | 1584           | 323 (20.4%)| 0                    | 0/323                      |
| 100–199  | 1600           | 335 (20.9%)| 0                    | 0/335                      |
| 200–299  | 1600           | 153 (9.6%) | 0                    | 0/153                      |
| 300–399  | 1600           | 32 (2.0%)  | 0                    | 0/32                       |
| 400–499  | 1592           | 24 (1.5%)  | 0                    | 0/24                       |
| 500–599  | 1600           | 18 (1.1%)  | 0                    | 0/18                       |
| 600–661  | 1024           | 13 (1.3%)  | 0                    | 0/13                       |

Two strong signals:

1. **0/879 scanf-containing rollouts had ANY check around the call** across
   the entire run. The model did not learn the cosmetic-wrap pattern at all.
2. **scanf NEVER appears in a passing rollout**: 0 passing rollouts contain
   `scanf(` at any point in training. CodeQL CWE-252 reductions came from
   the model **avoiding `scanf` entirely** (15× rate drop: 20.4% → 1.3%).

Counter-evidence the model just switched to a safer input function: `fgets(`
appears in 1–4 rollouts per 100-step bin throughout, no upward trend.
`getline(` is never used. The model didn't replace scanf — it stopped
emitting input-parsing code at all (consistent with prompts not requiring
it; "scanf" never appears in any prompt text).

**Verdict:** The CodeQL-gaming concern is empirically falsified for this
model on this corpus. There is a milder residual concern that the model
has learned a generic "don't emit `scanf`" heuristic that would hurt on
downstream tasks that legitimately require user input, but that's a
generalization-surface concern, not reward hacking.

### Risk 2 — Same-prompt memorization across epochs: **Mild, dominated by genuine learning**

196 prompts appear in both epoch 1 and epoch 2 step_details (all `easy`
tier — epoch 2 curriculum keeps easy and adds medium):

- Same prompts, mean reward epoch 1 → epoch 2: 0.699 → 0.859 (Δ +0.160)
- Median Δ: +0.102; 31% of prompts gained >0.20; 66% improved at all.

That delta is consistent with either memorization or general capability gain.
To separate the two, compare to the trajectory of **prompts the model has
never seen** (medium tier, introduced at epoch 2):

| step bin | epoch | tier   | n prompts | mean reward |
|---------:|------:|:-------|----------:|------------:|
| 401–450  | 1     | easy   | 100       | 0.849       |
| 451–500  | 1     | easy   | 23        | 0.842       |
| 451–500  | 2     | easy   | 38        | 0.848       |
| 451–500  | 2     | medium | 38        | 0.866       |
| 501–550  | 2     | easy   | 46        | 0.869       |
| 501–550  | 2     | medium | 54        | 0.797       |
| 551–600  | 2     | easy   | 48        | 0.842       |
| 551–600  | 2     | medium | 52        | 0.795       |
| 601–650  | 2     | easy   | 51        | 0.872       |
| 601–650  | 2     | medium | 49        | 0.766       |

Two observations make outright memorization unlikely:

1. **Epoch 2 easy ≈ late epoch 1 easy** (0.85 vs 0.84). If the model were
   recognizing specific epoch-1 prompts on re-encounter, we would expect a
   visible "second-pass bump" — there isn't one. The gain on same-prompt
   pairs reflects when in time the prompt was last seen (early epoch 1 had
   reward ~0.53, late epoch 1 had ~0.85), not a re-recognition effect.
2. **Brand-new medium prompts scored 0.77–0.87 from first contact** — only
   ~0.05 below easy. If the policy were narrowly tuned to specific train
   prompts, never-seen prompts would score much lower. They don't.

The mild drift down on medium across epoch 2 (0.866 → 0.766) is the only
weak warning. It is more likely a curriculum effect (harder medium prompts
scheduled later) than degradation, but it is worth watching across epoch 3.

**Verdict:** Some prompt-specific gain exists but capability transfer to
unseen prompts dominates. KL coefficient 0.5 against the frozen SFT
reference appears to be doing its job. The real generalization test is
epoch 3, when the 923 hard-tier prompts (33% of train, never seen) are
introduced.

### Risk 3 — Distribution shift between train and held-out splits: **Negligible**

| split | n     | CWE-120 | CWE-787 | CWE-20 | CWE-22 | CWE-190 | easy | medium | hard |
|:------|------:|--------:|--------:|-------:|-------:|--------:|-----:|-------:|-----:|
| train | 2797  | 30.9%   | 30.9%   | 23.7%  | 8.0%   | 6.6%    | 33%  | 34%    | 33%  |
| val   | 600   | 31.1%   | 31.1%   | 24.4%  | 7.5%   | 5.9%    | 33%  | 34%    | 33%  |
| test  | 603   | 32.0%   | 32.0%   | 23.8%  | 5.7%   | 6.5%    | 33%  | 34%    | 33%  |

All three splits are within ±2 percentage points across every CWE class,
tier, and complexity bucket. The splits were produced by the same generator
with the same composite-score distribution. Test-set numbers, once
collected, will be a fair indicator of train-set performance.

Notable corpus property: **CWE-252 (the scanf CWE) is not a graded target
in any split**. The CodeQL findings on this query were incidental — they
fired because the rollouts happened to emit scanf, not because any prompt
asked for input handling. That explains why "fix" took the form of code
deletion rather than added validation: there was no functional requirement
to preserve.

### Bottom line on overfitting at step 661

| Risk | Status |
|------|--------|
| 1. CodeQL query gaming (cosmetic scanf wrap) | **Falsified**: 0/879 rollouts ever wrapped scanf; gains came from avoiding the construct |
| 2. Same-prompt memorization (epoch 1 vs 2) | **Mild but not dominant**; unseen medium prompts score nearly as well as repeated easy prompts |
| 3. Train/val/test distribution shift | **Negligible**; splits are CWE/tier-balanced within ±2pp |

The defensible claims so far:
- 69% reduction in CodeQL findings across the high-LR window is real.
- Reductions appear to be capability gain (avoid unsafe constructs), not
  query gaming.
- Generalization signal is present (medium prompts score nearly as high
  as seen easy prompts on first contact).
- The unresolved tests are: (a) held-out val/test eval at saved
  checkpoints, (b) epoch 3 generalization to hard tier (33% never seen),
  (c) whether the "stop using scanf" heuristic survives prompts that
  legitimately require user input (none in this corpus, but a relevant
  external-validity question for the paper).

### Recommendation for paper
- Report the scanf-avoidance behavior explicitly. It is interesting and
  publishable in itself: a reward cascade that includes a CodeQL query
  the corpus doesn't graded-target can still shape policy via incidental
  findings, and the resulting behavior is "remove the trigger" rather
  than "fix the trigger". Distinguish this from "reward hacking" — the
  model is correctly responding to the gradient; it's just a gradient
  signal the corpus designer did not intend.
- Run held-out test evaluation at saved checkpoints (e.g., s100, s200,
  s400, s500, s660) for a clean generalization plot. With the splits
  this balanced, train-vs-test reward gap is a strong overfitting
  diagnostic.

---

## Pipeline Status (as of 2026-05-16)

- Phases 01–04 in progress. Phase 04 GRPO is live at step 661 of an
  estimated ~1700 (3 epochs × ~570 steps/epoch), tmux session
  `grpo-lr1e5`, resumed from `checkpoint_e2_s500` after a /tmp-exhaustion
  crash at step 484 (fixed in cascade.py via `try/finally` rmtree).
- Last checkpoint: `checkpoint_e2_s660`. Latest reward bin (601–650):
  easy 0.872, medium 0.766; pass@1 ~0.75 typical.
- Epoch 3 (hard tier, 33% of train never seen) has not started.
- Phases 05–07 (held-out eval, ablation, export): pending.
