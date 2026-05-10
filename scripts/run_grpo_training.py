"""
Main GRPO+ training entry point.

Usage:
    python scripts/run_grpo_training.py \
        --config configs/base_config.yaml \
        --train-split data/prompts/splits/train.json \
        [--resume checkpoints/checkpoint_e1_s50]
"""
import argparse
import json
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Load HF token from config.json if present (avoids rate-limit warnings)
_config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.json")
if os.path.exists(_config_path):
    with open(_config_path) as _f:
        _base_cfg = json.load(_f)
    _token = _base_cfg.get("HUGGINGFACE_TOKEN")
    if _token:
        os.environ.setdefault("HF_TOKEN", _token)
        os.environ.setdefault("HUGGINGFACE_HUB_TOKEN", _token)

from src.curriculum.scheduler import CurriculumScheduler
from src.curriculum.scorer import PromptMetadata
from src.reward.gate_config import GateConfig
from src.training.grpo_trainer import GRPOConfig, GRPOTrainer
from src.utils.checkpoint import find_latest_checkpoint
from src.utils.logging_utils import init_wandb, setup_logging

logger = logging.getLogger(__name__)


def load_train_split(path: str):
    with open(path) as f:
        records = json.load(f)
    prompts = []
    for r in records:
        prompts.append(
            PromptMetadata(
                prompt_id=r["id"],
                prompt_text=r["text"],
                cwe_categories=r.get("cwe", []),
                functional_complexity=r.get("complexity", 0.5),
                security_surface=0.0,
                base_failure_rate=0.0,
                composite_score=r.get("composite_score", 0.0),
                tier=r.get("tier", "easy"),
            )
        )
    return prompts


def main():
    parser = argparse.ArgumentParser(description="GRPO+ training")
    parser.add_argument("--config", default="configs/base_config.yaml")
    parser.add_argument("--train-split", default="data/prompts/splits/train.json")
    parser.add_argument("--resume", default=None, help="Resume from checkpoint dir")
    parser.add_argument("--output-dir", default="checkpoints")
    parser.add_argument("--wandb-project", default="grpo-securegen")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()

    setup_logging(log_file=os.path.join(args.output_dir, "train.log"))

    import yaml
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if not args.no_wandb:
        init_wandb(project=args.wandb_project, config=cfg)

    train_prompts = load_train_split(args.train_split)
    logger.info(f"Loaded {len(train_prompts)} training prompts")

    t_cfg = cfg["training"]
    curr_cfg = cfg["curriculum"]

    grpo_config = GRPOConfig(
        model_name=cfg["model"]["name"],
        max_seq_length=cfg["model"]["max_seq_length"],
        lora_rank=cfg["lora"]["rank"],
        lora_alpha=cfg["lora"]["alpha"],
        lora_target_modules=tuple(cfg["lora"]["target_modules"]),
        lora_dropout=cfg["lora"]["dropout"],
        K=cfg["generation"]["K"],
        max_new_tokens=cfg["generation"]["max_new_tokens"],
        B=t_cfg["batch_size"],
        num_epochs=t_cfg["num_epochs"],
        learning_rate=t_cfg["learning_rate"],
        warmup_steps=t_cfg["warmup_steps"],
        max_grad_norm=t_cfg["max_grad_norm"],
        clip_epsilon=t_cfg["clip_epsilon"],
        clip_high=t_cfg["clip_high"],
        advantage_epsilon=t_cfg["advantage_epsilon"],
        kl_coeff=t_cfg["kl_coeff"],
        temp_schedule=tuple(t_cfg["temp_schedule"]),
        egca_enabled=cfg["egca"]["enabled"],
        egca_threshold=cfg["egca"]["divergence_threshold"],
        num_cpu_workers=cfg["infra"]["num_cpu_workers"],
        sandbox_timeout=cfg["infra"]["sandbox_timeout"],
        gcc_flags=cfg["reward"].get("gcc_flags", "-Wall -std=c11"),
        checkpoint_every=t_cfg["checkpoint_every_steps"],
        eval_every=t_cfg["eval_every_steps"],
        output_dir=args.output_dir,
        device=cfg["infra"]["device"],
        seed=cfg["infra"]["seed"],
        cache_dir=cfg["infra"].get("hf_cache_dir", None),
    )
    gate_config = GateConfig.from_environment(
        gcc_flags=grpo_config.gcc_flags,
        codeql_path=cfg["infra"].get("codeql_path"),
        klee_path=cfg["infra"].get("klee_path"),
        clang_path=cfg["infra"].get("clang_path"),
    )
    logger.info(f"Active reward gates: {gate_config.active_gates()}")

    epoch_tier_map = {
        int(k): v for k, v in curr_cfg["epoch_tier_map"].items()
    }
    scheduler = CurriculumScheduler(train_prompts, epoch_tier_map, seed=grpo_config.seed)

    if args.resume:
        ckpt = args.resume
    else:
        ckpt = find_latest_checkpoint(args.output_dir)

    trainer = GRPOTrainer(
        grpo_config,
        scheduler,
        resume_checkpoint=ckpt,
        gate_config=gate_config,
    )

    if ckpt:
        logger.info(f"Will resume training from {ckpt}")

    trainer.train()

    # Save final successful pairs for RAG index
    pairs_out = os.path.join(args.output_dir, "successful_pairs.json")
    with open(pairs_out, "w") as f:
        json.dump(trainer.successful_pairs, f)
    logger.info(
        f"Training complete. {len(trainer.successful_pairs)} successful pairs "
        f"saved to {pairs_out}"
    )


if __name__ == "__main__":
    main()
