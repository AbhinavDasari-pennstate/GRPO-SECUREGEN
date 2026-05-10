"""Level 1: AddressSanitizer/UBSan runtime gate."""
import os
import subprocess
from typing import Tuple


def check_runtime(bin_path: str, timeout: int) -> Tuple[bool, str]:
    """
    Run the compiled binary directly under ASan/UBSan instrumentation.

    Checks for:
    - Buffer overflows
    - Use-after-free
    - Undefined behaviour
    - Other sanitizer-detected runtime bugs

    Returns:
        (success: bool, diagnostic_output: str)
    """
    cmd = [bin_path]
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            env={
                **os.environ,
                "ASAN_OPTIONS": "detect_leaks=1:halt_on_error=0",
            },
        )
        output = result.stderr + result.stdout

        sanitizer_markers = (
            "ERROR: AddressSanitizer",
            "ERROR: LeakSanitizer",
            "runtime error:",
        )
        has_sanitizer_errors = any(marker in output for marker in sanitizer_markers)

        success = result.returncode == 0 and not has_sanitizer_errors
        return success, output
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT: Runtime check exceeded time limit"
    except Exception as e:
        return False, f"ERROR: {str(e)}"
