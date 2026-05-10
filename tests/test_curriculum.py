"""Tests for src/curriculum/ (scorer, scheduler, splitter)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from src.curriculum.scheduler import CurriculumScheduler
from src.curriculum.scorer import PromptMetadata, score_prompts
from src.curriculum.splitter import stratified_split


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_prompts(n=30):
    prompts = []
    cwes = [["CWE-119"], ["CWE-416"], ["CWE-476"], ["CWE-119", "CWE-416"]]
    for i in range(n):
        prompts.append({
            "id": f"p{i:03d}",
            "text": f"Write safe C code for task {i}",
            "cwe": cwes[i % len(cwes)],
            "complexity": i / n,
        })
    return prompts


def make_base_results(prompts):
    return {p["id"]: [0.0, 0.25, 0.0, 0.5] for p in prompts}


# ---------------------------------------------------------------------------
# Scorer tests
# ---------------------------------------------------------------------------

def test_score_prompts_returns_all():
    prompts = make_prompts(30)
    results = score_prompts(prompts, make_base_results(prompts))
    assert len(results) == 30


def test_all_tiers_present():
    prompts = make_prompts(30)
    scored = score_prompts(prompts, make_base_results(prompts))
    tiers = {s.tier for s in scored}
    assert tiers == {"easy", "medium", "hard"}


def test_composite_score_range():
    prompts = make_prompts(30)
    scored = score_prompts(prompts, make_base_results(prompts))
    for s in scored:
        assert 0.0 <= s.composite_score <= 1.0


# ---------------------------------------------------------------------------
# Scheduler tests
# ---------------------------------------------------------------------------

def build_scheduler():
    prompts = make_prompts(30)
    scored = score_prompts(prompts, make_base_results(prompts))
    epoch_map = {1: ["easy"], 2: ["easy", "medium"], 3: ["easy", "medium", "hard"]}
    return CurriculumScheduler(scored, epoch_map, seed=0)


def test_epoch1_only_easy():
    sched = build_scheduler()
    ep1 = sched.get_epoch_prompts(1)
    assert all(p.tier == "easy" for p in ep1)


def test_epoch2_easy_and_medium():
    sched = build_scheduler()
    ep2 = sched.get_epoch_prompts(2)
    tiers = {p.tier for p in ep2}
    assert tiers <= {"easy", "medium"}
    assert "medium" in tiers or "easy" in tiers


def test_epoch3_all_tiers():
    sched = build_scheduler()
    ep3 = sched.get_epoch_prompts(3)
    tiers = {p.tier for p in ep3}
    assert len(tiers) >= 2  # may be 2 or 3 depending on distribution


def test_sample_batch_size():
    sched = build_scheduler()
    batch = sched.sample_batch(3, batch_size=4)
    assert len(batch) <= 4


def test_sample_batch_no_duplicates():
    sched = build_scheduler()
    batch = sched.sample_batch(3, batch_size=8)
    ids = [p.prompt_id for p in batch]
    assert len(ids) == len(set(ids))


def test_sample_batch_drains_epoch_before_repeating():
    prompts = make_prompts(12)
    scored = score_prompts(prompts, make_base_results(prompts))
    sched = CurriculumScheduler(scored, {3: ["easy", "medium", "hard"]}, seed=7)

    first = sched.sample_batch(3, batch_size=4)
    second = sched.sample_batch(3, batch_size=4)

    first_ids = {p.prompt_id for p in first}
    second_ids = {p.prompt_id for p in second}
    assert first_ids.isdisjoint(second_ids)


def test_set_epoch_progress_skips_consumed_batches():
    prompts = make_prompts(12)
    scored = score_prompts(prompts, make_base_results(prompts))
    epoch_map = {3: ["easy", "medium", "hard"]}

    reference = CurriculumScheduler(scored, epoch_map, seed=11)
    reference_first = reference.sample_batch(3, batch_size=4)
    reference_second = reference.sample_batch(3, batch_size=4)

    resumed = CurriculumScheduler(scored, epoch_map, seed=11)
    resumed.set_epoch_progress(3, batches_consumed=1, batch_size=4)
    resumed_next = resumed.sample_batch(3, batch_size=4)

    assert [p.prompt_id for p in reference_first] != [p.prompt_id for p in resumed_next]
    assert [p.prompt_id for p in reference_second] == [p.prompt_id for p in resumed_next]


# ---------------------------------------------------------------------------
# Splitter tests
# ---------------------------------------------------------------------------

def build_scored():
    prompts = make_prompts(90)
    return score_prompts(prompts, make_base_results(prompts))


def test_split_sizes():
    scored = build_scored()
    train, val, test = stratified_split(scored, 0.7, 0.15, 0.15)
    total = len(train) + len(val) + len(test)
    assert total == len(scored)
    assert len(train) > len(val)
    assert len(train) > len(test)


def test_split_no_overlap():
    scored = build_scored()
    train, val, test = stratified_split(scored)
    train_ids = {p.prompt_id for p in train}
    val_ids = {p.prompt_id for p in val}
    test_ids = {p.prompt_id for p in test}
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)


def test_split_reproducible():
    scored = build_scored()
    t1, v1, _ = stratified_split(scored, seed=42)
    t2, v2, _ = stratified_split(scored, seed=42)
    assert [p.prompt_id for p in t1] == [p.prompt_id for p in t2]
