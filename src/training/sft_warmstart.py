"""
Optional SFT warm-start phase.

Fine-tunes the base model on a small set of (prompt, secure_solution) pairs
before GRPO begins. This bootstraps the policy away from the base distribution
so that early GRPO batches see non-zero reward variance from the start.

Without warm-start, the base model may generate syntactically broken C for
the first several hundred iterations, resulting in all-zero reward batches
that produce no gradient signal.
"""
import logging
from typing import List, Optional, Tuple

import torch
from torch.optim import AdamW
from transformers import AutoTokenizer

from ..generation.generator import _wrap_generation_prompt

logger = logging.getLogger(__name__)


def run_sft_warmstart(
    model,
    tokenizer: AutoTokenizer,
    examples: List[Tuple[str, str]],
    optimizer: Optional[torch.optim.Optimizer] = None,
    num_epochs: int = 1,
    learning_rate: float = 2e-4,
    max_length: int = 1024,
    device: Optional[torch.device] = None,
) -> None:
    """
    Run supervised fine-tuning warm-start on (prompt, solution) pairs.

    Warning:
        SFT requires non-empty (prompt, solution) pairs. Do not train directly
        on datasets where solution is absent or empty, because that teaches
        empty completions.

    Args:
        model: PEFT-wrapped model (LoRA adapters should already be attached)
        tokenizer: Corresponding tokenizer
        examples: List of (prompt, secure_code_solution) pairs
        optimizer: Optional externally managed optimizer
        num_epochs: SFT epochs (typically 1)
        learning_rate: SFT learning rate (higher than GRPO LR is fine)
        max_length: Max tokenized sequence length
        device: Torch device (inferred from model if None)
    """
    if device is None:
        device = next(model.parameters()).device

    if optimizer is None:
        optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    model.train()

    logger.info(f"SFT warm-start: {len(examples)} examples × {num_epochs} epoch(s)")

    for epoch in range(num_epochs):
        total_loss = 0.0
        for i, (prompt, solution) in enumerate(examples):
            # Use the same prompt format as generate_k_rollouts so the SFT
            # distribution matches the GRPO generation distribution exactly.
            wrapped = _wrap_generation_prompt(prompt)
            if tokenizer.chat_template is not None:
                messages = [{"role": "user", "content": wrapped}]
                formatted_prompt = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            else:
                formatted_prompt = wrapped

            full_text = formatted_prompt + solution
            enc = tokenizer(
                full_text,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
            ).to(device)

            prompt_enc = tokenizer(
                formatted_prompt,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
            ).to(device)
            prompt_len = prompt_enc["input_ids"].shape[1]

            # Build labels: mask out the prompt tokens with -100
            labels = enc["input_ids"].clone()
            labels[:, :prompt_len] = -100

            optimizer.zero_grad()
            out = model(**enc, labels=labels)
            loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            logger.info(f"  SFT epoch {epoch+1} step {i+1}/{len(examples)} loss={loss.item():.4f}")

        logger.info(f"SFT epoch {epoch+1} complete, avg_loss={total_loss/len(examples):.4f}")

    logger.info("SFT warm-start complete.")
