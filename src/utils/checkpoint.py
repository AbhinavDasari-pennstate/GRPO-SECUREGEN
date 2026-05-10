"""
Model + training-state checkpointing.

Saves and restores:
- PEFT adapter weights (via model.save_pretrained)
- Optimizer state dict
- LR scheduler state dict
- global_step, epoch
- Accumulated successful_pairs list
"""
import json
import logging
import os
from typing import Any, Dict, List, Optional

import torch

logger = logging.getLogger(__name__)


def save_checkpoint(
    output_dir: str,
    model,
    tokenizer,
    optimizer: torch.optim.Optimizer,
    lr_scheduler,
    global_step: int,
    epoch: int,
    successful_pairs: List[Any],
) -> str:
    """
    Save full training state to output_dir/checkpoint_e{epoch}_s{step}/.

    Returns the checkpoint directory path.
    """
    ckpt_dir = os.path.join(output_dir, f"checkpoint_e{epoch}_s{global_step}")
    os.makedirs(ckpt_dir, exist_ok=True)

    model.save_pretrained(ckpt_dir)
    tokenizer.save_pretrained(ckpt_dir)

    torch.save(optimizer.state_dict(), os.path.join(ckpt_dir, "optimizer.pt"))
    if lr_scheduler is not None:
        torch.save(lr_scheduler.state_dict(), os.path.join(ckpt_dir, "lr_scheduler.pt"))

    meta = {"global_step": global_step, "epoch": epoch}
    with open(os.path.join(ckpt_dir, "meta.json"), "w") as f:
        json.dump(meta, f)

    pairs_path = os.path.join(ckpt_dir, "successful_pairs.json")
    with open(pairs_path, "w") as f:
        json.dump(successful_pairs, f)

    logger.info(f"Checkpoint saved: {ckpt_dir}")
    return ckpt_dir


def load_checkpoint(
    ckpt_dir: str,
    model,
    tokenizer,
    optimizer: Optional[torch.optim.Optimizer] = None,
    lr_scheduler=None,
) -> Dict[str, Any]:
    """
    Restore training state from a checkpoint directory.

    Returns dict with keys: global_step, epoch, successful_pairs.
    """
    meta_path = os.path.join(ckpt_dir, "meta.json")
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
    else:
        # SFT checkpoints written before meta.json was added — treat as step 0.
        meta = {"global_step": 0, "epoch": 0}

    if optimizer and os.path.exists(os.path.join(ckpt_dir, "optimizer.pt")):
        optimizer.load_state_dict(
            torch.load(os.path.join(ckpt_dir, "optimizer.pt"), map_location="cpu", weights_only=False)
        )
    if lr_scheduler and os.path.exists(os.path.join(ckpt_dir, "lr_scheduler.pt")):
        lr_scheduler.load_state_dict(
            torch.load(os.path.join(ckpt_dir, "lr_scheduler.pt"), map_location="cpu", weights_only=False)
        )

    pairs_path = os.path.join(ckpt_dir, "successful_pairs.json")
    successful_pairs = []
    if os.path.exists(pairs_path):
        with open(pairs_path) as f:
            successful_pairs = json.load(f)

    logger.info(
        f"Checkpoint loaded: {ckpt_dir} "
        f"(step={meta['global_step']}, epoch={meta['epoch']})"
    )
    return {**meta, "successful_pairs": successful_pairs}


def find_latest_checkpoint(output_dir: str) -> Optional[str]:
    """Return the path to the latest checkpoint in output_dir, or None."""
    if not os.path.isdir(output_dir):
        return None
    ckpts = [
        d for d in os.listdir(output_dir)
        if d.startswith("checkpoint_") and os.path.isdir(os.path.join(output_dir, d))
    ]
    if not ckpts:
        return None

    def step_key(name: str) -> int:
        parts = name.split("_s")
        return int(parts[-1]) if len(parts) > 1 else 0

    latest = max(ckpts, key=step_key)
    return os.path.join(output_dir, latest)
