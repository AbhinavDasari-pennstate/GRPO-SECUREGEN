"""
RAG-augmented inference pipeline.

At inference time, a query prompt is:
1. Looked up in the ChromaDB store for top-K similar successful examples
2. Prepended to the prompt as few-shot context
3. Passed to the fine-tuned model for generation
4. Cleaned and validated before returning

This extends coverage to long-tail CWE patterns not seen during training.
"""
import logging
from typing import List, Optional, Tuple

import torch

from ..generation.cleaner_wrapper import clean_code_string as clean_code
from ..generation.generator import generate_k_rollouts
from .rag_store import RAGStore

logger = logging.getLogger(__name__)

_RAG_PREAMBLE = (
    "Below are examples of secure C code that passed all security checks. "
    "Use them as reference when writing your solution.\n\n"
)


def build_rag_prompt(
    query_prompt: str,
    retrieved: List[Tuple[str, float]],
) -> str:
    """
    Prepend retrieved examples to the query prompt.

    Args:
        query_prompt: The original C task prompt
        retrieved: List of (doc_text, distance) from RAGStore.retrieve()

    Returns:
        Augmented prompt string
    """
    if not retrieved:
        return query_prompt

    examples_block = _RAG_PREAMBLE
    for i, (doc, _dist) in enumerate(retrieved, 1):
        examples_block += f"--- Example {i} ---\n{doc}\n\n"

    return examples_block + "--- Your Task ---\n" + query_prompt


class RAGInferencePipeline:
    """
    End-to-end RAG-augmented inference.

    Wraps a fine-tuned model + RAGStore to generate secure C code
    with few-shot context from the training solution bank.
    """

    def __init__(
        self,
        model,
        tokenizer,
        rag_store: RAGStore,
        top_k: int = 3,
        device: Optional[torch.device] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.rag_store = rag_store
        self.top_k = top_k
        self.device = device or next(model.parameters()).device

    def generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_new_tokens: int = 1024,
        num_samples: int = 1,
    ) -> List[str]:
        """
        Generate secure C code for a prompt with RAG context.

        Args:
            prompt: C programming task description
            temperature: Sampling temperature
            max_new_tokens: Max tokens to generate
            num_samples: Number of independent samples to return

        Returns:
            List of cleaned code strings (length num_samples)
        """
        # Retrieve similar examples
        retrieved = []
        if self.rag_store.count() > 0:
            retrieved = self.rag_store.retrieve(prompt, top_k=self.top_k)

        augmented_prompt = build_rag_prompt(prompt, retrieved)

        rollouts = generate_k_rollouts(
            model=self.model,
            tokenizer=self.tokenizer,
            prompt=augmented_prompt,
            K=num_samples,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            device=self.device,
        )

        cleaned = [clean_code(r) for r in rollouts]
        logger.debug(
            f"RAGInference: generated {num_samples} samples "
            f"({sum(1 for c in cleaned if c)} non-empty)"
        )
        return cleaned
