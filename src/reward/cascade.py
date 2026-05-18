"""
Multi-level verifiable reward cascade.

Evaluates C code through 4 sequential gates:
  Level 0: Compilation (GCC/Clang with strict flags)     -> fail = 0.00
  Level 1: Runtime safety (ASan/UBSan)                    -> fail = 0.25
  Level 2: Static analysis (CodeQL)                       -> fail = 0.50
  Level 3: Functional correctness (unit tests / KLEE)     -> fail = 0.75
  All pass                                                -> reward = 1.00

The reward is the score of the first active gate the sample definitively
fails. Tool execution failures receive a softer penalty than confirmed bugs,
and gates that are unavailable at startup are skipped and rescaled.
"""
import os
import shutil
import tempfile
from dataclasses import dataclass, replace
from typing import List, Optional, Tuple

from .compile_gate import check_compilation
from .functional_gate import check_functional
from .gate_config import GateConfig
from .runtime_gate import check_runtime
from .static_gate import check_static_analysis
from .structural_check import structural_veto


@dataclass
class RewardResult:
    """Result from the reward cascade evaluation."""
    score: float = 0.0
    failed_gate: Optional[str] = None
    compile_output: str = ""
    runtime_output: str = ""
    static_output: str = ""
    functional_output: str = ""
    vetoed: bool = False
    soft_penalty: bool = False


def _graded_compile_score(compile_output: str, ceiling: float) -> float:
    """Score compile failures in (0, ceiling * 0.9) by GCC error count.

    When all K rollouts fail compilation, hard-zeroing every sample produces
    zero reward variance → zero GRPO advantages → no gradient signal.  Grading
    by error count ensures at least one rollout scores higher than another,
    letting GRPO reinforce structurally-closer code even before it compiles.
    """
    error_count = compile_output.count(": error:")
    if error_count == 0:
        # Unclear failure (assembler / linker step) — give a small fixed score.
        return ceiling * 0.1
    frac = max(0.01, 1.0 - min(error_count, 20) / 20.0)
    return ceiling * frac * 0.9


def _is_tool_failure(output: str) -> bool:
    """Heuristically identify infrastructure/tool failures distinct from real findings."""
    if not output:
        return False

    if "CodeQL found" in output or "KLEE found" in output:
        return False

    markers = (
        "DB creation failed",
        "TIMEOUT:",
        "Cannot compile to bitcode",
        "timed out",
        "ERROR:",
        "FileNotFoundError",
        "PermissionError",
        "results file not generated",
    )
    return any(marker in output for marker in markers)


def evaluate(
    code: str,
    prompt_id: str,
    test_cases: Optional[List[Tuple[str, str]]] = None,
    sandbox_dir: Optional[str] = None,
    timeout: int = 30,
    gcc_flags: str = "-Wall -fsanitize=address,undefined -std=c11",
    gate_config: Optional[GateConfig] = None,
) -> RewardResult:
    """
    Run the full 4-gate reward cascade on a code sample.

    Each gate is sequential — if a gate fails, subsequent gates are skipped
    and the reward is the score associated with that gate.

    Args:
        code: Clean C source code string
        prompt_id: Unique identifier for this prompt (for logging)
        test_cases: Optional list of (input, expected_output) for functional testing
        sandbox_dir: Directory for sandboxed execution (uses tempdir if None)
        timeout: Max seconds per gate
        gcc_flags: Compiler flags
        gate_config: Active/disabled gate configuration and reward scaling

    Returns:
        RewardResult with score and diagnostic details
    """
    gate_config = gate_config or GateConfig.from_environment(gcc_flags=gcc_flags)
    if test_cases and not gate_config.functional_enabled:
        gate_config = replace(gate_config, functional_enabled=True)

    owns_workdir = sandbox_dir is None
    work_dir = sandbox_dir or tempfile.mkdtemp(prefix="grpo_reward_")
    safe_id = prompt_id.replace("/", "_").replace(" ", "_")
    src_path = os.path.join(work_dir, f"{safe_id}.c")
    bin_path = os.path.join(work_dir, safe_id)

    try:
        with open(src_path, "w") as f:
            f.write(code)

        result = RewardResult()

        # Structural veto
        if structural_veto(code):
            result.vetoed = True
            result.score = 0.0
            result.failed_gate = "structural_veto"
            return result

        # Level 0: Compilation
        if gate_config.compile_enabled:
            compile_ok, compile_out = check_compilation(src_path, bin_path, gcc_flags, timeout)
            result.compile_output = compile_out
            if not compile_ok:
                result.failed_gate = "compile"
                if _is_tool_failure(compile_out):
                    result.score = gate_config.soft_penalty_score("compile")
                    result.soft_penalty = True
                else:
                    # Grade by error count instead of hard-zeroing so GRPO has
                    # reward variance even when all K rollouts fail compilation.
                    active = gate_config.active_gates()
                    scale = gate_config.reward_scale()
                    ci = active.index("compile") if "compile" in active else 0
                    ceiling = scale[active[ci + 1]] if ci + 1 < len(active) else scale["pass"]
                    result.score = _graded_compile_score(compile_out, ceiling)
                return result

        # Level 1: Runtime safety
        if gate_config.runtime_enabled:
            runtime_ok, runtime_out = check_runtime(bin_path, timeout)
            result.runtime_output = runtime_out
            if not runtime_ok:
                result.failed_gate = "runtime"
                if _is_tool_failure(runtime_out):
                    result.score = gate_config.soft_penalty_score("runtime")
                    result.soft_penalty = True
                    # Tool failure (e.g. binary missing) — still run static analysis
                    # on the source since CodeQL does not need an executable.
                else:
                    result.score = gate_config.fail_score("runtime")
                    return result

        # Level 2: Static analysis
        if gate_config.static_enabled:
            static_ok, static_out = check_static_analysis(
                src_path,
                work_dir,
                timeout,
                codeql_bin=gate_config.codeql_path,
            )
            result.static_output = static_out
            if not static_ok:
                result.failed_gate = "static"
                if _is_tool_failure(static_out):
                    result.score = gate_config.soft_penalty_score("static")
                    result.soft_penalty = True
                else:
                    result.score = gate_config.fail_score("static")
                return result

        # Level 3: Functional correctness
        if gate_config.functional_enabled:
            func_ok, func_out = check_functional(
                bin_path,
                test_cases,
                work_dir,
                timeout,
                klee_bin=gate_config.klee_path,
                clang_bin=gate_config.clang_path,
            )
            result.functional_output = func_out
            if not func_ok:
                result.failed_gate = "functional"
                if _is_tool_failure(func_out):
                    result.score = gate_config.soft_penalty_score("functional")
                    result.soft_penalty = True
                else:
                    result.score = gate_config.fail_score("functional")
                return result

        result.score = 1.00
        result.failed_gate = None
        return result
    finally:
        if owns_workdir:
            shutil.rmtree(work_dir, ignore_errors=True)
