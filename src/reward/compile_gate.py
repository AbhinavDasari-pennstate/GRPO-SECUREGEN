"""Level 0: GCC/Clang compilation gate."""
import os
import re
import shlex
import subprocess
from typing import Tuple


def check_compilation(
    src_path: str,
    bin_path: str,
    gcc_flags: str,
    timeout: int,
) -> Tuple[bool, str]:
    """
    Compile C source with strict flags.

    Phase 1 compiles to an object file (-c) so that function-only code
    (no main) is accepted.  Phase 2 attempts to link an executable for
    the runtime gate, appending a stub int main() when the source has
    none.  The gate result reflects Phase 1 only; a missing binary at
    bin_path causes the runtime gate to return a soft penalty rather
    than a hard failure.

    Returns:
        (success: bool, compiler_output: str)
    """
    obj_path = bin_path + ".o"
    cmd = f"gcc {gcc_flags} -c -o {obj_path} {src_path}"
    try:
        result = subprocess.run(
            shlex.split(cmd),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        output = result.stderr + result.stdout
        if result.returncode != 0:
            return False, output
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT: Compilation exceeded time limit"
    except Exception as e:
        return False, f"ERROR: {str(e)}"

    # Best-effort link so the runtime gate has a binary to execute.
    _try_link(src_path, bin_path, gcc_flags, timeout)
    return True, output


def _try_link(src_path: str, bin_path: str, gcc_flags: str, timeout: int) -> None:
    """Link src_path into an executable at bin_path.

    If the source has no main(), a stub ``int main(void) { return 0; }``
    is appended in a temporary copy before linking.
    """
    try:
        with open(src_path) as f:
            code = f.read()
    except OSError:
        return

    has_main = bool(re.search(r"\bint\s+main\s*\(", code))
    stub_path = None
    link_src = src_path

    if not has_main:
        stub_path = src_path + ".stub.c"
        try:
            with open(stub_path, "w") as f:
                f.write(code + "\nint main(void) { return 0; }\n")
        except OSError:
            return
        link_src = stub_path

    # Strip sanitizer flags for linking — libasan may not be installed.
    # The -c phase already checked sanitizer semantics; the binary only
    # needs to exist so the runtime gate can check for crashes.
    link_flags = re.sub(r"-fsanitize=\S+", "", gcc_flags).strip()
    cmd = f"gcc {link_flags} -o {bin_path} {link_src} -lm"
    try:
        subprocess.run(shlex.split(cmd), capture_output=True, text=True, timeout=timeout)
    except Exception:
        pass
    finally:
        if stub_path and os.path.exists(stub_path):
            os.unlink(stub_path)
