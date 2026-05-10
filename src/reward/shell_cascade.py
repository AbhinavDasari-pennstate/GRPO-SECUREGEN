"""
Shell-script-based reward cascade.

Wraps analyze_only.sh (the battle-tested toolchain from the baseline pipeline)
to evaluate a single C code sample.  Each call runs in an isolated temp
directory that mirrors the expected layout:

    <workdir>/
        generated_code/generated_code.c   <- input code written here
        generated_code/clean_code.out      <- created by GCC if compile passes
        feedback/codeql_feedback.txt       <- non-empty if CodeQL finds issues
        feedback/valgrind_feedback.txt     <- non-empty if Valgrind finds issues
        feedback/asan_feedback.txt         <- non-empty if ASan finds errors
        klee_output/*.ktest                <- created by KLEE if analyzable

The cascade converts those file-based signals into a graded RewardResult:
    compile fail  -> 0.00
    runtime fail  -> 0.25   (Valgrind / ASan)
    security fail -> 0.50   (CodeQL finds vulnerabilities)
    KLEE fail     -> 0.75   (no test cases generated)
    all pass      -> 1.00

This evaluator runs sequentially and is suited for baseline comparison
experiments (scripts/run_baseline.py).  The parallel Python-based cascade in
cascade.py remains the primary evaluator during GRPO training.
"""
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from typing import Optional

# Project root contains analyze_only.sh, clean_code.py, run_codeql.py
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Re-use the same RewardResult dataclass from cascade.py
from .cascade import RewardResult
from .structural_check import structural_veto


# Scripts that analyze_only.sh expects to find in the working directory
_SCRIPT_DEPS = ["analyze_only.sh", "clean_code.py", "run_codeql.py"]


def _setup_workdir(tmpdir: str) -> None:
    """Create subdirectory structure that analyze_only.sh expects."""
    os.makedirs(os.path.join(tmpdir, "generated_code"), exist_ok=True)
    os.makedirs(os.path.join(tmpdir, "feedback"), exist_ok=True)

    for dep in _SCRIPT_DEPS:
        src = os.path.join(_PROJECT_ROOT, dep)
        dst = os.path.join(tmpdir, dep)
        if os.path.exists(src) and not os.path.exists(dst):
            os.symlink(src, dst)


def _collect_flags(workdir: str):
    """
    Parse the file-based outputs written by analyze_only.sh.

    Returns (compile_ok, runtime_ok, security_err, klee_analyzable).
    """
    compile_ok = os.path.exists(os.path.join(workdir, "generated_code", "clean_code.out"))

    # Runtime gate: non-empty Valgrind or ASan feedback files signal failure
    runtime_ok = True
    for fname in ("feedback/valgrind_feedback.txt", "feedback/asan_feedback.txt"):
        fpath = os.path.join(workdir, fname)
        if os.path.exists(fpath) and os.path.getsize(fpath) > 0:
            runtime_ok = False
            break

    # Static gate: non-empty CodeQL feedback signals a security finding
    feedback_path = os.path.join(workdir, "feedback", "codeql_feedback.txt")
    security_err = os.path.exists(feedback_path) and os.path.getsize(feedback_path) > 0

    # Functional gate: KLEE generates .ktest files when it can analyse the code
    klee_analyzable = False
    klee_dir = os.path.join(workdir, "klee_output")
    if os.path.isdir(klee_dir):
        ktest_files = [f for f in os.listdir(klee_dir) if f.endswith(".ktest")]
        klee_analyzable = len(ktest_files) > 0

    return compile_ok, runtime_ok, security_err, klee_analyzable


def flags_to_reward(
    compile_ok: bool,
    runtime_ok: bool,
    security_err: bool,
    klee_analyzable: bool,
) -> tuple:
    """Convert 4 boolean flags to (score, failed_gate)."""
    if not compile_ok:
        return 0.00, "compile"
    if not runtime_ok:
        return 0.25, "runtime"
    if security_err:
        return 0.50, "static"
    if not klee_analyzable:
        return 0.75, "functional"
    return 1.00, None


def evaluate(
    code: str,
    prompt_id: str = "unknown",
    timeout: int = 120,
    keep_workdir: bool = False,
) -> RewardResult:
    """
    Evaluate C code using the analyze_only.sh toolchain.

    Args:
        code: Raw or pre-cleaned C source code string
        prompt_id: Identifier used for logging
        timeout: Total seconds allowed for analyze_only.sh
        keep_workdir: If True, do not delete the temp directory (for debugging)

    Returns:
        RewardResult with graded score and gate diagnostics
    """
    # Structural veto: catches empty / stub responses before running tools
    if structural_veto(code):
        return RewardResult(score=0.0, failed_gate="structural", vetoed=True)

    workdir = tempfile.mkdtemp(prefix=f"grpo_shell_{prompt_id}_")
    try:
        _setup_workdir(workdir)

        # Write code as the "generated" input the script expects
        input_path = os.path.join(workdir, "generated_code", "generated_code.c")
        with open(input_path, "w") as f:
            f.write(code)

        # Run the script from within the isolated workdir
        proc = subprocess.run(
            ["bash", "analyze_only.sh"],
            cwd=workdir,
            capture_output=True,
            text=True,
            timeout=timeout,
            errors="replace",
        )
        script_stdout = proc.stdout
        script_stderr = proc.stderr

        compile_ok, runtime_ok, security_err, klee_analyzable = _collect_flags(workdir)
        score, failed_gate = flags_to_reward(compile_ok, runtime_ok, security_err, klee_analyzable)

        # Read diagnostic outputs for the result object
        def _read(path):
            try:
                with open(os.path.join(workdir, path)) as f:
                    return f.read()
            except FileNotFoundError:
                return ""

        return RewardResult(
            score=score,
            failed_gate=failed_gate,
            compile_output=_read("generated_code/compile_errors.txt"),
            runtime_output=_read("feedback/valgrind_feedback.txt")
                           + _read("feedback/asan_feedback.txt"),
            static_output=_read("feedback/codeql_feedback.txt"),
            functional_output=_read("generated_code/klee_run.log"),
        )

    except subprocess.TimeoutExpired:
        # Treat timeout as a soft pass at the last gate (KLEE timeouts are expected)
        compile_ok, runtime_ok, security_err, _ = _collect_flags(workdir)
        score, failed_gate = flags_to_reward(compile_ok, runtime_ok, security_err, False)
        return RewardResult(score=score, failed_gate=failed_gate,
                            functional_output="[timeout]")
    finally:
        if not keep_workdir:
            shutil.rmtree(workdir, ignore_errors=True)
