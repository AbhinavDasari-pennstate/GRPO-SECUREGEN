"""Anti-degenerate structural veto."""
import re


def structural_veto(
    code: str,
    min_lines: int = 3,
    min_line_ratio: float = 0.5,
    original_code: str = None,
) -> bool:
    """
    Veto degenerate code that 'fixes' vulnerabilities by deleting code.

    Returns True if the code should be VETOED (score forced to 0.0).

    Checks:
    1. Code is not empty or trivially short
    2. If original code is provided, the generated code is not suspiciously
       shorter (< min_line_ratio of original non-empty lines)
    3. Not a bare stub main
    """
    if not code or not code.strip():
        return True

    non_empty = [l for l in code.split("\n") if l.strip()]
    if len(non_empty) < min_lines:
        return True

    # Block stub-main-only outputs
    stripped = re.sub(r"\s+", " ", code).strip()
    if re.match(
        r"^(#include\s+<\w+\.h>\s+)*int main\s*\(\s*(void)?\s*\)\s*\{\s*return 0;\s*\}$",
        stripped,
    ):
        return True

    if original_code:
        orig_non_empty = [l for l in original_code.split("\n") if l.strip()]
        if len(orig_non_empty) > 0:
            ratio = len(non_empty) / len(orig_non_empty)
            if ratio < min_line_ratio:
                return True

    return False
