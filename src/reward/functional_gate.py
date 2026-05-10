"""Level 3: Functional correctness gate (unit tests / KLEE)."""
import os
import shutil
import subprocess
from typing import List, Optional, Tuple


def check_functional(
    bin_path: str,
    test_cases: Optional[List[Tuple[str, str]]],
    work_dir: str,
    timeout: int,
    klee_bin: Optional[str] = None,
    clang_bin: Optional[str] = None,
) -> Tuple[bool, str]:
    """
    Check functional correctness via unit tests or KLEE symbolic execution.

    If test_cases are provided, run the binary with each input and check output.
    If no test_cases, fall back to KLEE symbolic execution to find assertion
    violations or crashes on symbolic inputs.

    Args:
        bin_path: Path to compiled binary
        test_cases: List of (stdin_input, expected_stdout) pairs
        work_dir: Working directory
        timeout: Max seconds per test case

    Returns:
        (success: bool, test_output: str)
    """
    if test_cases:
        return run_unit_tests(bin_path, test_cases, timeout)
    else:
        return run_klee(
            bin_path,
            work_dir,
            timeout,
            klee_bin=klee_bin,
            clang_bin=clang_bin,
        )


def run_unit_tests(
    bin_path: str,
    test_cases: List[Tuple[str, str]],
    timeout: int,
) -> Tuple[bool, str]:
    """Run binary against input/output test cases."""
    results = []
    all_passed = True

    for i, (stdin_input, expected_output) in enumerate(test_cases):
        try:
            result = subprocess.run(
                [bin_path],
                input=stdin_input,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            actual = result.stdout.strip()
            expected = expected_output.strip()
            passed = actual == expected

            if not passed:
                all_passed = False
                results.append(f"Test {i+1} FAILED: expected '{expected}', got '{actual}'")
            else:
                results.append(f"Test {i+1} PASSED")
        except subprocess.TimeoutExpired:
            all_passed = False
            results.append(f"Test {i+1} TIMEOUT")
        except Exception as e:
            all_passed = False
            results.append(f"Test {i+1} ERROR: {str(e)}")

    return all_passed, "\n".join(results)


def run_klee(
    bin_path: str,
    work_dir: str,
    timeout: int,
    klee_bin: Optional[str] = None,
    clang_bin: Optional[str] = None,
) -> Tuple[bool, str]:
    """
    Run KLEE symbolic execution as a fallback for functional testing.

    Returns a hard failure for functional bugs and an ERROR/TIMEOUT marker when
    the toolchain itself fails.
    """
    src_path = bin_path + ".c"
    bc_path = os.path.join(work_dir, "klee_input.bc")
    klee_out = os.path.join(work_dir, "klee-out")
    resolved_klee = klee_bin or shutil.which("klee")
    resolved_clang = clang_bin or shutil.which("clang")

    if resolved_clang is None:
        return False, "ERROR: clang binary not found"
    if resolved_klee is None:
        return False, "ERROR: KLEE binary not found"

    try:
        # Compile to LLVM bitcode
        compile_cmd = [
            resolved_clang, "-emit-llvm", "-c", "-g", "-O0",
            "-o", bc_path, src_path,
        ]
        compile_result = subprocess.run(
            compile_cmd, capture_output=True, text=True, timeout=timeout
        )
        if compile_result.returncode != 0:
            output = compile_result.stderr or compile_result.stdout
            return False, f"ERROR: Cannot compile to bitcode: {output}"

        # Run KLEE
        klee_cmd = [
            resolved_klee,
            f"--max-time={timeout}s",
            "--only-output-states-covering-new",
            f"--output-dir={klee_out}",
            bc_path,
        ]
        klee_result = subprocess.run(
            klee_cmd, capture_output=True, text=True, timeout=timeout + 10
        )

        # Check for .err files
        if os.path.exists(klee_out):
            error_files = [f for f in os.listdir(klee_out) if f.endswith(".err")]
            if error_files:
                return False, f"KLEE found {len(error_files)} error(s): {error_files}"

        if klee_result.returncode != 0:
            output = klee_result.stderr or klee_result.stdout
            return False, f"ERROR: KLEE failed: {output}"

        return True, "KLEE: No errors found"

    except subprocess.TimeoutExpired:
        return False, "TIMEOUT: KLEE timed out"
    except Exception as e:
        return False, f"ERROR: KLEE exception: {str(e)}"
