"""Tests for the strong cleaner wrapper."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.generation.cleaner_wrapper import clean_code_string


def test_clean_code_string_strips_markdown_fences():
    raw = "```c\n#include <stdio.h>\nint main(void) {\n    return 0;\n}\n```"
    result = clean_code_string(raw)

    assert result
    assert "```" not in result
    assert "int main" in result


def test_clean_code_string_plain_c_passes_through():
    raw = "#include <stdio.h>\nint main(void) {\n    return 0;\n}\n"
    result = clean_code_string(raw)

    assert result
    assert "#include <stdio.h>" in result
    assert "int main" in result


def test_clean_code_string_empty_input_returns_empty():
    assert clean_code_string("") == ""
    assert clean_code_string("   \n\t  ") == ""
