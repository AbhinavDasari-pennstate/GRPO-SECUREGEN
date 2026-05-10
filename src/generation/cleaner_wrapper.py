"""
Wrapper around cleanCode.py — a compiler-oracle cleaner that:
  1. Extracts C candidates from markdown fences or raw text
  2. Validates each candidate with `gcc -fsyntax-only`
  3. Auto-prepends missing standard headers suggested by the compiler
     (up to MAX_REPAIR_ROUNDS iterations)
  4. Returns the first candidate that compiles, or the least-broken fallback

This replaces the old regex-only clean_code.py approach. Because the cleaner
itself validates syntax, outputs passed to the reward cascade's compile gate
start from a much higher baseline.
"""
import os
import sys

# grpo-securegen project root is 3 levels up from src/generation/
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from cleanCode import clean as _clean  # noqa: E402


def clean_code_string(raw_output: str, lang: str = "c", allow_nonstandard: bool = False) -> str:
    """
    Clean raw LLM output string using the compiler-oracle cleanCode pipeline.

    Args:
        raw_output: Raw string from the LLM (may include markdown, prose, etc.)
        lang: "c" or "cpp" (cpp not yet supported by cleanCode; falls back gracefully)
        allow_nonstandard: Pass True to allow OpenSSL / non-standard headers

    Returns:
        Cleaned C source code ready for compilation, or "" if nothing valid remains.
    """
    if not raw_output or not raw_output.strip():
        return ""

    # -std=c11 matches the cascade's standard; -Werror=implicit-function-declaration
    # turns GCC 8's implicit-declaration warning into an error so the cleaner's
    # header-repair loop actually fires and prepends missing #includes.
    result = _clean(
        raw_output,
        extra_flags=["-std=c11", "-Werror=implicit-function-declaration"],
        allow_nonstandard=allow_nonstandard,
    )
    return result.code if result.code.strip() else ""
