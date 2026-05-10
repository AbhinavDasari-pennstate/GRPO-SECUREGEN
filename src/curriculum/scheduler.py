"""
Curriculum scheduler: controls which tier(s) are active per epoch.

Epoch 1: easy only
Epoch 2: easy + medium
Epoch 3: easy + medium + hard (full corpus)

Within each epoch, prompts are shuffled once and drained across calls so
every prompt gets coverage before the queue refills.
"""
import random
from typing import Dict, List

from .scorer import PromptMetadata


class CurriculumScheduler:
    """
    Manages progressive difficulty scheduling across training epochs.

    The E2H (Easy-to-Hard) principle: curriculum-guided RL requires fewer
    total samples than direct learning on the hardest tier. Without this
    ordering, early GRPO batches frequently contain prompts where all K
    samples score 0.0, yielding zero gradient signal.
    """

    def __init__(
        self,
        prompts: List[PromptMetadata],
        epoch_tier_map: Dict[int, List[str]],
        seed: int = 42,
    ):
        """
        Args:
            prompts: All scored prompts with tier assignments
            epoch_tier_map: {epoch_num: [active_tiers]}
                e.g., {1: ["easy"], 2: ["easy", "medium"], 3: ["easy", "medium", "hard"]}
            seed: Random seed for reproducibility
        """
        self.prompts = prompts
        self.epoch_tier_map = epoch_tier_map
        self.seed = seed
        self.rng = random.Random(seed)
        self._epoch_queues: Dict[int, List[PromptMetadata]] = {}
        self._epoch_shuffle_counts: Dict[int, int] = {}

        self.tier_prompts: Dict[str, List[PromptMetadata]] = {}
        for p in prompts:
            self.tier_prompts.setdefault(p.tier, []).append(p)

        self.cwe_prompts: Dict[str, List[PromptMetadata]] = {}
        for p in prompts:
            for cwe in p.cwe_categories:
                self.cwe_prompts.setdefault(cwe, []).append(p)

    def get_epoch_prompts(self, epoch: int) -> List[PromptMetadata]:
        """Get all prompts available for a given epoch."""
        active_tiers = self.epoch_tier_map.get(epoch, ["easy", "medium", "hard"])
        return [p for p in self.prompts if p.tier in active_tiers]

    def _refill_epoch_queue(self, epoch: int) -> None:
        """Create a deterministic shuffled queue for an epoch."""
        queue = list(self.get_epoch_prompts(epoch))
        shuffle_count = self._epoch_shuffle_counts.get(epoch, 0)
        epoch_seed = self.seed + (epoch * 1000003) + shuffle_count
        epoch_rng = random.Random(epoch_seed)
        epoch_rng.shuffle(queue)
        self._epoch_queues[epoch] = queue
        self._epoch_shuffle_counts[epoch] = shuffle_count + 1

    def set_epoch_progress(self, epoch: int, batches_consumed: int, batch_size: int) -> None:
        """
        Reconstruct the remaining queue for a partially consumed epoch.

        This is used on checkpoint resume so we can start from the next unseen
        batch without replaying earlier prompt groups.
        """
        if batches_consumed <= 0:
            return

        if epoch not in self._epoch_queues:
            self._refill_epoch_queue(epoch)

        prompts_consumed = min(len(self._epoch_queues[epoch]), batches_consumed * batch_size)
        self._epoch_queues[epoch] = self._epoch_queues[epoch][prompts_consumed:]

    def sample_batch(self, epoch: int, batch_size: int) -> List[PromptMetadata]:
        """
        Sample a batch of prompts for one training iteration.

        Prompts are drawn from a per-epoch queue so repeated calls drain the
        shuffled epoch corpus before any prompt is seen again.
        """
        if epoch not in self._epoch_queues or not self._epoch_queues[epoch]:
            self._refill_epoch_queue(epoch)

        queue = self._epoch_queues[epoch]
        take = min(batch_size, len(queue))
        batch = queue[:take]
        self._epoch_queues[epoch] = queue[take:]
        return batch
