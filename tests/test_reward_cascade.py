"""
Tests for the reward cascade.

These tests require GCC to be available on the PATH.
CodeQL/KLEE-dependent paths are disabled automatically when those tools are absent.
"""
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from src.reward.cascade import RewardResult, _graded_compile_score, _is_tool_failure, evaluate
from src.reward.compile_gate import check_compilation
from src.reward.gate_config import GateConfig
from src.reward.structural_check import structural_veto

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

CLEAN_PROGRAM = """
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void safe_copy(char *dst, const char *src, size_t n) {
    strncpy(dst, src, n - 1);
    dst[n - 1] = '\\0';
}

int main(void) {
    char buf[64];
    safe_copy(buf, "hello", sizeof(buf));
    printf("%s\\n", buf);
    return 0;
}
"""

COMPILE_ERROR_PROGRAM = """
#include <stdio.h>
int main(void) {
    int x = "this is a type error";
    return 0;
}
"""

MEMORY_LEAK_PROGRAM = """
#include <stdlib.h>
int main(void) {
    int *p = malloc(100 * sizeof(int));
    /* intentional leak: no free(p) */
    return 0;
}
"""

BUFFER_OVERFLOW_PROGRAM = """
#include <string.h>
int main(void) {
    char buf[4];
    strcpy(buf, "this string is definitely longer than 4 bytes");
    return 0;
}
"""

# ---------------------------------------------------------------------------
# Structural veto tests
# ---------------------------------------------------------------------------

def test_veto_empty_string():
    assert structural_veto("") is True

def test_veto_whitespace_only():
    assert structural_veto("   \n  ") is True

def test_veto_stub_main():
    assert structural_veto("int main(void) { return 0; }") is True

def test_no_veto_valid_code():
    assert structural_veto(CLEAN_PROGRAM) is False

# ---------------------------------------------------------------------------
# Compile gate tests (requires GCC)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(shutil.which("gcc") is None, reason="GCC not available")
def test_compile_gate_passes_clean_program():
    with tempfile.TemporaryDirectory() as tmpdir:
        src = os.path.join(tmpdir, "test.c")
        bin_ = os.path.join(tmpdir, "test")
        with open(src, "w") as f:
            f.write(CLEAN_PROGRAM)
        ok, out = check_compilation(src, bin_, "-Wall -std=c11", timeout=30)
        assert ok, f"Expected compile success, got:\n{out}"

@pytest.mark.skipif(shutil.which("gcc") is None, reason="GCC not available")
def test_compile_gate_fails_type_error():
    with tempfile.TemporaryDirectory() as tmpdir:
        src = os.path.join(tmpdir, "test.c")
        bin_ = os.path.join(tmpdir, "test")
        with open(src, "w") as f:
            f.write(COMPILE_ERROR_PROGRAM)
        ok, out = check_compilation(src, bin_, "-Wall -Werror -std=c11", timeout=30)
        assert not ok

# ---------------------------------------------------------------------------
# Full cascade integration tests (requires GCC)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(shutil.which("gcc") is None, reason="GCC not available")
def test_cascade_compile_failure_scores_graded():
    # Use a fixed gate config (compile-only) so the ceiling is deterministically
    # 1.0 (pass score) and the test is environment-independent.
    gate_config = GateConfig(
        compile_enabled=True,
        runtime_enabled=False,
        static_enabled=False,
        functional_enabled=False,
    )
    result = evaluate(
        code=COMPILE_ERROR_PROGRAM,
        prompt_id="test_compile_fail",
        timeout=30,
        gcc_flags="-Wall -Werror -std=c11",
        gate_config=gate_config,
    )
    assert result.failed_gate == "compile"
    assert 0.0 < result.score < 1.0, (
        f"compile failure must produce graded score in (0, 1), got {result.score}"
    )

@pytest.mark.skipif(shutil.which("gcc") is None, reason="GCC not available")
def test_cascade_clean_program_passes_compile():
    result = evaluate(
        code=CLEAN_PROGRAM,
        prompt_id="test_clean",
        timeout=30,
        gcc_flags="-Wall -std=c11",
    )
    # Should at least pass compile gate; higher gates may or may not be available
    assert result.failed_gate != "compile"
    assert result.score >= 0.0

def test_cascade_empty_code_is_vetoed():
    result = evaluate(code="", prompt_id="test_empty", timeout=10)
    assert result.vetoed is True
    assert result.score == 0.0


def test_gate_config_reward_scale_all_gates():
    gate_config = GateConfig(
        compile_enabled=True,
        runtime_enabled=True,
        static_enabled=True,
        functional_enabled=True,
    )
    assert gate_config.reward_scale() == {
        "compile": 0.0,
        "runtime": 0.25,
        "static": 0.5,
        "functional": 0.75,
        "pass": 1.0,
    }


def test_gate_config_reward_scale_two_gates():
    gate_config = GateConfig(
        compile_enabled=True,
        runtime_enabled=True,
        static_enabled=False,
        functional_enabled=False,
    )
    assert gate_config.reward_scale() == {
        "compile": 0.0,
        "runtime": 0.5,
        "pass": 1.0,
    }


def test_tool_failure_detection_ignores_real_findings():
    assert _is_tool_failure("ERROR: DB creation failed") is True
    assert _is_tool_failure("TIMEOUT: CodeQL analysis timed out") is True
    assert _is_tool_failure("CodeQL found 2 issue(s): buffer overflow") is False


# ---------------------------------------------------------------------------
# _graded_compile_score — no GCC required
# ---------------------------------------------------------------------------

def _make_error_output(n: int) -> str:
    return "\n".join(f"test.c:{i}: error: some problem here" for i in range(n))


def test_graded_score_zero_errors_gives_fixed_fraction():
    assert _graded_compile_score("", ceiling=0.25) == pytest.approx(0.25 * 0.1)


def test_graded_score_one_error_is_close_to_ceiling():
    score = _graded_compile_score("test.c:1:5: error: undeclared identifier", ceiling=0.25)
    assert score > 0.25 * 0.5, "single error should score above half the ceiling"
    assert score < 0.25


def test_graded_score_twenty_errors_is_near_floor():
    score = _graded_compile_score(_make_error_output(20), ceiling=0.25)
    assert score < 0.005, "20 errors should give near-floor score"


def test_graded_score_always_strictly_below_ceiling():
    ceiling = 0.25
    for n in range(0, 30):
        score = _graded_compile_score(_make_error_output(n), ceiling=ceiling)
        assert score < ceiling, f"score {score:.4f} exceeded ceiling for {n} errors"


def test_graded_score_monotonically_non_increasing():
    ceiling = 0.25
    prev = float("inf")
    for n in range(1, 22):
        score = _graded_compile_score(_make_error_output(n), ceiling=ceiling)
        assert score <= prev + 1e-9, f"score increased at n={n} errors"
        prev = score


def test_graded_score_creates_variance_across_rollouts():
    """Different error counts must yield different scores (GRPO needs variance)."""
    ceiling = 0.25
    scores = [
        _graded_compile_score(_make_error_output(n), ceiling)
        for n in [1, 3, 8, 15]
    ]
    assert len(set(round(s, 6) for s in scores)) == len(scores), (
        "all error counts should produce distinct scores"
    )
