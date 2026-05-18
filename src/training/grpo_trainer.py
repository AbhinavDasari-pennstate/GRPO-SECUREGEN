"""
GRPO+ Training Loop — the main training orchestrator.

Each iteration:
1. Sample B prompts from current curriculum tier
2. Generate K rollouts per prompt (temperature-controlled)
3. Clean all outputs
4. Run all B*K samples through the reward cascade (parallelised on CPU)
5. Compute group-relative advantages
6. Apply EGCA credit assignment masks
7. Compute GRPO+ policy gradient with Clip High stabilisation
8. Update LoRA weights
9. Log metrics, checkpoint periodically

GRPO+ uses the DAPO Clip High (epsilon_high=0.28) to prevent
reward-curve collapse observed in long vanilla GRPO runs.
"""
import json
import math
import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from torch.optim import AdamW
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)

from ..curriculum.scheduler import CurriculumScheduler
from ..generation.cleaner_wrapper import clean_code_string as clean_code
from ..generation.generator import compute_log_probs, generate_k_rollouts
from ..reward.cascade import evaluate as reward_evaluate
from ..reward.gate_config import GateConfig
from ..utils.checkpoint import load_checkpoint, save_checkpoint
from .advantage import compute_group_advantages, filter_zero_variance_groups
from .egca import apply_egca
from .policy_update import grpo_step

logger = logging.getLogger(__name__)


@dataclass
class GRPOConfig:
    """All GRPO training hyperparameters."""
    model_name: str = "deepseek-ai/deepseek-coder-6.7b-instruct"
    max_seq_length: int = 2048

    lora_rank: int = 16
    lora_alpha: int = 32
    lora_target_modules: Tuple[str, ...] = ("q_proj", "v_proj")
    lora_dropout: float = 0.05

    K: int = 8  # rollouts per prompt
    B: int = 2  # prompts per batch (matches base_config.yaml batch_size)
    max_new_tokens: int = 512
    num_epochs: int = 3
    learning_rate: float = 1e-5
    warmup_steps: int = 50
    max_grad_norm: float = 1.0
    clip_epsilon: float = 0.20
    clip_high: float = 0.28
    advantage_epsilon: float = 1e-8
    # KL penalty against the base model. With LoRA the reference distribution
    # is obtained for free by disabling the adapter during the reference
    # forward pass — no second model is loaded.
    kl_coeff: float = 0.0

    temp_schedule: Tuple[float, ...] = (0.7, 0.75, 0.8)

    egca_enabled: bool = True
    egca_threshold: float = 0.85

    num_cpu_workers: int = 4
    sandbox_timeout: int = 30
    gcc_flags: str = "-Wall -fsanitize=address,undefined -std=c11"
    cache_dir: Optional[str] = None
    checkpoint_every: int = 50
    eval_every: int = 100
    output_dir: str = "checkpoints"
    device: str = "auto"
    seed: int = 42


class GRPOTrainer:
    """Main GRPO+ training loop."""

    def __init__(
        self,
        config: GRPOConfig,
        scheduler: CurriculumScheduler,
        resume_checkpoint: Optional[str] = None,
        gate_config: Optional[GateConfig] = None,
    ):
        self.config = config
        self.scheduler = scheduler
        self.resume_checkpoint = resume_checkpoint
        self.gate_config = gate_config
        self.device = self._resolve_device(config.device)
        self.global_step = 0
        self.resume_epoch = 0
        self._resume_loaded = False
        self.successful_pairs: List[Any] = []

        self.tokenizer = AutoTokenizer.from_pretrained(
            config.model_name, cache_dir=config.cache_dir
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = self._load_model()

        self.optimizer = AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=0.01,
        )
        self.lr_scheduler = None  # Initialised in train() once total steps are known

        os.makedirs(config.output_dir, exist_ok=True)
        logger.info(f"GRPO Trainer ready: {config.model_name} on {self.device}")

    # ------------------------------------------------------------------
    # Setup helpers
    # ------------------------------------------------------------------

    def _resolve_device(self, device: str) -> torch.device:
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device)

    def _load_model(self):
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name,
            quantization_config=quant_config,
            device_map="auto",
            dtype=torch.bfloat16,
            cache_dir=self.config.cache_dir,
        )
        model = prepare_model_for_kbit_training(
            model,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )

        if self.resume_checkpoint:
            model = PeftModel.from_pretrained(
                model,
                self.resume_checkpoint,
                is_trainable=True,
            )
        else:
            lora_config = LoraConfig(
                r=self.config.lora_rank,
                lora_alpha=self.config.lora_alpha,
                target_modules=list(self.config.lora_target_modules),
                lora_dropout=self.config.lora_dropout,
                bias="none",
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(model, lora_config)

        model.print_trainable_parameters()
        return model

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------

    def train(self):
        """
        Run the full GRPO+ training loop across all curriculum epochs.

        Outer loop: epochs (curriculum phases)
        Inner loop: batches of B prompts, each with K rollouts
        """
        total_iterations = sum(
            math.ceil(len(self.scheduler.get_epoch_prompts(e)) / self.config.B)
            for e in range(1, self.config.num_epochs + 1)
        )
        self.lr_scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=self.config.warmup_steps,
            num_training_steps=max(total_iterations, 1),
        )

        if self.resume_checkpoint and not self._resume_loaded:
            meta = load_checkpoint(
                self.resume_checkpoint,
                self.model,
                self.tokenizer,
                self.optimizer,
                self.lr_scheduler,
            )
            self.global_step = meta["global_step"]
            self.resume_epoch = meta.get("epoch", 0)
            self.successful_pairs = meta.get("successful_pairs", [])
            self._resume_loaded = True
            logger.info(
                f"Resumed from {self.resume_checkpoint} at step {self.global_step}"
            )

            # Config is authoritative for learning rate. After resuming the
            # optimizer + scheduler state, retarget both to the config's
            # learning_rate so a re-run can lift the LR without restarting.
            target_lr = float(self.config.learning_rate)
            for pg in self.optimizer.param_groups:
                pg["lr"] = target_lr
            if hasattr(self.lr_scheduler, "base_lrs"):
                self.lr_scheduler.base_lrs = [target_lr for _ in self.lr_scheduler.base_lrs]
            logger.info(f"Optimizer + scheduler base_lr retargeted to {target_lr}")

        steps_to_skip = self.global_step

        for epoch in range(1, self.config.num_epochs + 1):
            epoch_prompts = self.scheduler.get_epoch_prompts(epoch)
            temperature = self.config.temp_schedule[epoch - 1]

            logger.info(
                f"=== Epoch {epoch}/{self.config.num_epochs} | "
                f"tiers={self.scheduler.epoch_tier_map[epoch]} | "
                f"prompts={len(epoch_prompts)} | T={temperature} ==="
            )

            num_iterations = math.ceil(len(epoch_prompts) / self.config.B)
            skipped_this_epoch = min(steps_to_skip, num_iterations)
            if skipped_this_epoch:
                self.scheduler.set_epoch_progress(epoch, skipped_this_epoch, self.config.B)
                steps_to_skip -= skipped_this_epoch
                if skipped_this_epoch >= num_iterations:
                    logger.info(
                        f"Skipping epoch {epoch}: {skipped_this_epoch} completed step(s) restored"
                    )
                    continue

                logger.info(
                    f"Resuming epoch {epoch} from iteration {skipped_this_epoch + 1}/{num_iterations}"
                )

            for iteration in range(skipped_this_epoch, num_iterations):
                self.global_step += 1
                metrics = self._training_step(epoch, iteration, temperature)
                self._log_metrics(metrics)

                if self.global_step % self.config.checkpoint_every == 0:
                    self._save_checkpoint(epoch, self.global_step)

    # ------------------------------------------------------------------
    # Single training step
    # ------------------------------------------------------------------

    def _training_step(self, epoch: int, iteration: int, temperature: float) -> Dict:
        batch_prompts = self.scheduler.sample_batch(epoch, self.config.B)
        actual_batch_size = len(batch_prompts)

        # Rollout generation and log-prob scoring must run in eval mode:
        # gradient checkpointing (enabled by train()) silently disables the
        # KV cache and changes attention behaviour, which produces incoherent
        # output and noisy log-probs.  The gradient update inside grpo_step
        # switches back to train() before backprop.
        self.model.eval()

        # --- Step 1: Generate K rollouts per prompt ---
        all_rollouts: List[List[str]] = []
        all_raw_rollouts: List[List[str]] = []
        all_token_ids: List[List[int]] = []

        for prompt_meta in batch_prompts:
            rollouts = generate_k_rollouts(
                model=self.model,
                tokenizer=self.tokenizer,
                prompt=prompt_meta.prompt_text,
                K=self.config.K,
                temperature=temperature,
                max_new_tokens=self.config.max_new_tokens,
                device=self.device,
            )
            cleaned = [clean_code(r) for r in rollouts]
            all_raw_rollouts.append(rollouts)
            all_rollouts.append(cleaned)

            # Tokenise for EGCA divergence analysis
            for r in cleaned:
                ids = self.tokenizer(r, truncation=True, max_length=1024)["input_ids"]
                all_token_ids.append(ids)

        # --- Step 2: Compute old log-probs (generation pass) ---
        old_log_probs_list = []
        prompt_texts_flat: List[str] = []
        completion_texts_flat: List[str] = []

        for b, prompt_meta in enumerate(batch_prompts):
            for k in range(self.config.K):
                code = all_rollouts[b][k]
                prompt_texts_flat.append(prompt_meta.prompt_text)
                completion_texts_flat.append(code if code else "")
                with torch.no_grad():
                    lp = compute_log_probs(
                        self.model, self.tokenizer,
                        prompt_meta.prompt_text, code or "",
                        self.device,
                    )
                old_log_probs_list.append(lp.mean().detach())

        old_log_probs = torch.stack(old_log_probs_list)

        # --- Step 2b: Reference log-probs from the base model (LoRA disabled) ---
        # The reference policy is the frozen base model, recovered by
        # temporarily disabling the LoRA adapter.  Skipped when kl_coeff is 0
        # to avoid the extra forward passes.
        ref_log_probs: Optional[torch.Tensor] = None
        if self.config.kl_coeff > 0:
            ref_log_probs_list = []
            with torch.no_grad(), self.model.disable_adapter():
                for prompt_text, completion in zip(prompt_texts_flat, completion_texts_flat):
                    lp = compute_log_probs(
                        self.model, self.tokenizer,
                        prompt_text, completion,
                        self.device,
                    )
                    ref_log_probs_list.append(lp.mean().detach())
            ref_log_probs = torch.stack(ref_log_probs_list)

        # --- Step 3: Parallel reward evaluation ---
        rewards = torch.zeros(actual_batch_size, self.config.K)
        reward_results = [[None] * self.config.K for _ in range(actual_batch_size)]

        with ThreadPoolExecutor(max_workers=self.config.num_cpu_workers) as executor:
            futures = {}
            for b, prompt_meta in enumerate(batch_prompts):
                for k in range(self.config.K):
                    code = all_rollouts[b][k]
                    if code:
                        future = executor.submit(
                            reward_evaluate,
                            code=code,
                            prompt_id=f"{prompt_meta.prompt_id}_e{epoch}_i{iteration}_k{k}",
                            timeout=self.config.sandbox_timeout,
                            gcc_flags=self.config.gcc_flags,
                            gate_config=self.gate_config,
                        )
                        futures[future] = (b, k)

            for future in as_completed(futures):
                b, k = futures[future]
                try:
                    result = future.result(timeout=self.config.sandbox_timeout * 2)
                    rewards[b, k] = result.score
                    reward_results[b][k] = result
                    if result.score >= 1.0:
                        self.successful_pairs.append(
                            {
                                "prompt_id": batch_prompts[b].prompt_id,
                                "prompt": batch_prompts[b].prompt_text,
                                "solution": all_rollouts[b][k],
                                "cwe": batch_prompts[b].cwe_categories,
                            }
                        )
                except Exception as exc:
                    logger.warning(f"Reward eval failed for ({b},{k}): {exc}")

        # Tally per-gate outcomes for log observability
        gate_tally = {
            "empty": 0, "veto": 0, "compile": 0,
            "runtime": 0, "static": 0, "functional": 0,
            "pass": 0, "eval_err": 0,
        }
        for b in range(actual_batch_size):
            for k in range(self.config.K):
                result = reward_results[b][k]
                if result is None:
                    key = "empty" if not all_rollouts[b][k] else "eval_err"
                    gate_tally[key] += 1
                elif result.vetoed:
                    gate_tally["veto"] += 1
                elif result.failed_gate is None:
                    gate_tally["pass"] += 1
                else:
                    gate_tally[result.failed_gate] = gate_tally.get(result.failed_gate, 0) + 1

        # --- Step 4: Group-relative advantages ---
        advantages = compute_group_advantages(rewards, epsilon=self.config.advantage_epsilon)
        advantages = filter_zero_variance_groups(rewards, advantages)

        # --- Step 5: EGCA masks (for failed samples) ---
        egca_masks = None
        if self.config.egca_enabled:
            ref_seqs = []
            for b, _prompt_meta in enumerate(batch_prompts):
                best_k = int(rewards[b].argmax().item())
                best_reward = rewards[b].max().item()
                best_rollout = all_rollouts[b][best_k] if best_reward > 0 else ""

                if best_reward <= 0 or not best_rollout.strip():
                    ref_seqs.append([])
                else:
                    ref_ids = self.tokenizer(
                        best_rollout,
                        truncation=True,
                        max_length=1024,
                    )["input_ids"]
                    ref_seqs.append(ref_ids)

            egca_masks = apply_egca(
                advantages,
                all_token_ids,
                ref_seqs,
                threshold=self.config.egca_threshold,
            )

        # --- Step 6: Policy gradient update ---
        advantages_flat = advantages.view(-1)
        step_metrics = grpo_step(
            model=self.model,
            tokenizer=self.tokenizer,
            prompts=prompt_texts_flat,
            completions=completion_texts_flat,
            advantages_flat=advantages_flat,
            old_log_probs=old_log_probs,
            ref_log_probs=ref_log_probs,
            egca_masks=egca_masks,
            optimizer=self.optimizer,
            device=self.device,
            clip_epsilon=self.config.clip_epsilon,
            clip_high=self.config.clip_high,
            kl_coeff=self.config.kl_coeff,
            max_grad_norm=self.config.max_grad_norm,
        )
        self.lr_scheduler.step()

        # Aggregate reward stats
        mean_reward = rewards.mean().item()
        full_pass_rate = (rewards >= 1.0).float().mean().item()
        zero_var_groups = (rewards.std(dim=1) < 1e-8).float().mean().item()

        summary = {
            "epoch": epoch,
            "step": self.global_step,
            "mean_reward": mean_reward,
            "full_pass_rate": full_pass_rate,
            "zero_var_group_fraction": zero_var_groups,
            "gate_empty": gate_tally["empty"],
            "gate_veto": gate_tally["veto"],
            "gate_compile": gate_tally["compile"],
            "gate_runtime": gate_tally["runtime"],
            "gate_static": gate_tally["static"],
            "gate_functional": gate_tally["functional"],
            "gate_pass": gate_tally["pass"],
            "gate_eval_err": gate_tally["eval_err"],
            **step_metrics,
        }
        self._write_step_detail(epoch, iteration, batch_prompts, all_raw_rollouts, all_rollouts, reward_results)
        return summary

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _log_metrics(self, metrics: Dict):
        gates = (
            f"emp={metrics.get('gate_empty', 0)}"
            f",vto={metrics.get('gate_veto', 0)}"
            f",cmp={metrics.get('gate_compile', 0)}"
            f",rnt={metrics.get('gate_runtime', 0)}"
            f",sta={metrics.get('gate_static', 0)}"
            f",fnc={metrics.get('gate_functional', 0)}"
            f",ok={metrics.get('gate_pass', 0)}"
        )
        msg = (
            f"step={metrics['step']} | reward={metrics['mean_reward']:.3f} | "
            f"pass@1={metrics['full_pass_rate']:.3f} | "
            f"zvg={metrics['zero_var_group_fraction']:.2f} | "
            f"gates=[{gates}] | "
            f"loss={metrics['total_loss']:.4f}"
        )
        logger.info(msg)

        try:
            import wandb
            if wandb.run is not None:
                wandb.log(metrics, step=metrics["step"])
        except ImportError:
            pass

    def _write_step_detail(self, epoch, iteration, batch_prompts, raw_rollouts, cleaned_rollouts, reward_results):
        """Write per-rollout detail (code, gate outputs, scores) to a JSON file."""
        detail_dir = os.path.join(self.config.output_dir, "step_details")
        os.makedirs(detail_dir, exist_ok=True)

        record = {
            "step": self.global_step,
            "epoch": epoch,
            "iteration": iteration,
            "prompts": [],
        }
        for b, prompt_meta in enumerate(batch_prompts):
            prompt_record = {
                "prompt_id": prompt_meta.prompt_id,
                "prompt_text": prompt_meta.prompt_text,
                "tier": prompt_meta.tier,
                "rollouts": [],
            }
            for k in range(self.config.K):
                result = reward_results[b][k]
                rollout = {
                    "k": k,
                    "raw_output": raw_rollouts[b][k] if b < len(raw_rollouts) else "",
                    "cleaned_code": cleaned_rollouts[b][k],
                    "score": result.score if result else 0.0,
                    "failed_gate": result.failed_gate if result else "eval_error",
                    "vetoed": result.vetoed if result else False,
                    "soft_penalty": result.soft_penalty if result else False,
                    "compile_output": result.compile_output if result else "",
                    "runtime_output": result.runtime_output if result else "",
                    "static_output": result.static_output if result else "",
                    "functional_output": result.functional_output if result else "",
                }
                prompt_record["rollouts"].append(rollout)
            record["prompts"].append(prompt_record)

        out_path = os.path.join(detail_dir, f"step_{self.global_step:04d}.json")
        with open(out_path, "w") as f:
            json.dump(record, f, indent=2)

    def _save_checkpoint(self, epoch: int, step: int):
        save_checkpoint(
            output_dir=self.config.output_dir,
            model=self.model,
            tokenizer=self.tokenizer,
            optimizer=self.optimizer,
            lr_scheduler=self.lr_scheduler,
            global_step=step,
            epoch=epoch,
            successful_pairs=self.successful_pairs,
        )
