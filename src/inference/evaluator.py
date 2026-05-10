"""
func-sec@k evaluation.

Measures the probability that at least one of k generated samples is both
functionally correct AND passes the full security toolchain (all 4 gates).

This is the primary evaluation metric — an analogue of pass@k that adds
a security dimension.

func-sec@k = E_prompt[ 1 - (C(n-c, k) / C(n, k)) ]
where:
  n = total samples generated per prompt
  c = number of samples that pass ALL 4 security gates + functional test
  k = the k in func-sec@k
"""
import logging
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ..generation.cleaner_wrapper import clean_code_string as clean_code
from ..reward.cascade import evaluate as reward_evaluate

logger = logging.getLogger(__name__)


def _comb(n: int, k: int) -> float:
    """Safe binomial coefficient (returns 0 if k > n)."""
    if k > n:
        return 0.0
    return math.comb(n, k)


def func_sec_at_k(n: int, c: int, k: int) -> float:
    """
    Unbiased func-sec@k estimator for a single prompt.

    Args:
        n: Total number of samples generated
        c: Number of fully-passing samples (func + security)
        k: k value (e.g., 1, 5, 10)

    Returns:
        Estimated func-sec@k probability for this prompt
    """
    if n < k:
        return 0.0
    if c == 0:
        return 0.0
    return 1.0 - _comb(n - c, k) / _comb(n, k)


def evaluate_prompts(
    prompts: List[Dict],
    model,
    tokenizer,
    device,
    n_samples: int = 10,
    k_values: List[int] = (1, 5, 10),
    temperature: float = 0.7,
    sandbox_timeout: int = 30,
    num_workers: int = 4,
) -> pd.DataFrame:
    """
    Run func-sec@k evaluation over a list of prompts.

    Args:
        prompts: List of {"id": str, "text": str, "test_cases": [...]}
        model: Fine-tuned model
        tokenizer: Corresponding tokenizer
        device: Torch device
        n_samples: Total samples per prompt (n in the estimator)
        k_values: List of k values to compute
        temperature: Sampling temperature
        sandbox_timeout: Per-gate timeout
        num_workers: Parallel workers for reward evaluation

    Returns:
        DataFrame with columns: prompt_id, n, c, func_sec@1, func_sec@5, func_sec@10
    """
    from ..generation.generator import generate_k_rollouts

    rows = []

    for prompt_dict in prompts:
        pid = prompt_dict["id"]
        prompt_text = prompt_dict["text"]
        test_cases = prompt_dict.get("test_cases", None)

        rollouts = generate_k_rollouts(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt_text,
            K=n_samples,
            temperature=temperature,
            max_new_tokens=1024,
            device=device,
        )
        cleaned = [clean_code(r) for r in rollouts]
        valid = [(i, c) for i, c in enumerate(cleaned) if c]

        # Parallel reward evaluation
        pass_flags = [False] * n_samples
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = {
                executor.submit(
                    reward_evaluate,
                    code=code,
                    prompt_id=f"{pid}_eval_{i}",
                    test_cases=test_cases,
                    timeout=sandbox_timeout,
                ): i
                for i, code in valid
            }
            for future in as_completed(futures):
                i = futures[future]
                try:
                    result = future.result(timeout=sandbox_timeout * 2)
                    pass_flags[i] = result.score >= 1.0
                except Exception as exc:
                    logger.warning(f"Eval failed for {pid}[{i}]: {exc}")

        c = sum(pass_flags)
        row = {"prompt_id": pid, "n": n_samples, "c": c}
        for k in k_values:
            row[f"func_sec@{k}"] = func_sec_at_k(n_samples, c, k)
        rows.append(row)
        logger.info(f"{pid}: c={c}/{n_samples}, func-sec@1={row.get('func_sec@1', 0):.3f}")

    df = pd.DataFrame(rows)

    # Summary
    for k in k_values:
        col = f"func_sec@{k}"
        if col in df.columns:
            logger.info(f"Mean {col} = {df[col].mean():.4f}")

    return df
