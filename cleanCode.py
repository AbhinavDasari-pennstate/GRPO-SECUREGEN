import json
import re
import subprocess
import sys
import tempfile
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MAX_REPAIR_ROUNDS  = 5    # max header-prepend iterations per candidate
PROBE_TIMEOUT      = 10   # seconds per compiler invocation
MIN_CANDIDATE_LINES = 5   # discard raw candidates shorter than this
                           # unless they contain an #include or function sig

# Candidates are tried in this priority order; first to compile wins.
CANDIDATE_PRIORITY = ["markdown_c", "markdown_generic", "raw_stripped"]

# Flags added in --strict mode
STRICT_FLAGS = ["-std=c11", "-Werror"]


# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Nonstandard Libraries, Safety Checks, and Instruction Markers
# ---------------------------------------------------------------------------

# Libraries that require external dependencies (not in standard C/POSIX)
NONSTANDARD_LIBS = {
    # OpenSSL
    "openssl/sha.h": ["SHA1", "SHA256", "SHA512", "SHA1_CTX", "SHA256_CTX", "SHA256_DIGEST_LENGTH"],
    "openssl/md5.h": ["MD5", "MD5_CTX", "MD5_Init"],
    "openssl/evp.h": ["EVP_DigestInit", "EVP_MD_CTX", "EVP_Digest"],

    # MPI (requires MPI installation)
    "mpi.h": ["MPI_Init", "MPI_Finalize", "MPI_Comm", "MPI_Send", "MPI_Recv"],

    # CUDA (requires NVIDIA hardware)
    "cuda_runtime.h": ["cudaMalloc", "cudaFree", "cudaMemcpy", "cudaDeviceSynchronize"],
}

# Truly dangerous functions (no safe use case, better alternatives exist)
UNSAFE_FUNCTIONS = {
    "gets": "Use fgets() instead - gets() has no bounds checking",
    "system": "Use fork()/execve() instead - system() invokes shell",
    "scanf": "Use fgets() + sscanf() instead - scanf() is hard to use safely",
    "sprintf": "Use snprintf() instead - sprintf() cannot prevent overflow",
    "vsprintf": "Use vsnprintf() instead - vsprintf() cannot prevent overflow",
}

# C++ artifacts that should not appear in C code
CPP_ARTIFACTS = {
    "headers": ["bits/stdc++.h", "iostream", "vector", "string", "algorithm", "map", "set"],
    "patterns": [
        r'\bnamespace\s+std\b',
        r'\bstd::',
        r'\busing\s+namespace\b',
        r'\bclass\s+\w+\s*\{',  # class definition (not forward decl)
        r'\bpublic:',
        r'\bprivate:',
        r'\bprotected:',
        r'\btemplate\s*<',
    ],
}

# Common instruction markers from RAG/prompting systems
INSTRUCTION_MARKERS = [
    # XML-style RAG markers
    (r'/\*<RAG_SYSTEM>\*/', r'/\*</RAG_SYSTEM>\*/'),
    (r'/\*<EXAMPLE[^>]*>\*/', r'/\*</EXAMPLE[^>]*>\*/'),
    (r'/\*<YOUR_TASK>\*/', r'/\*</YOUR_TASK>\*/'),

    # Single-line markers
    r'//\s*Reference example:?',
    r'//\s*Now implement:?',
    r'/\*\s*Examples?\s+of\s+correct',
    r'/\*\s*Example\s+\d+',
    r'/\*\s*Now\s+generate',
    r'/\*\s*Task:',

    # Instruction phrases
    r'You are a C code generator',
    r'Study the following examples?',
    r'Provide only compilable C code',
    r'[Gg]enerate ONLY the requested code',
    r'Do not provide comments or explanations',
    r'Output ONLY valid C code',
    r'DO NOT include any explanation',
]


def _strip_instruction_markers(text: str) -> str:
    """Remove RAG system markers and instruction comments that pollute generated code."""
    lines = []
    in_rag_block = False
    skip_depth = 0

    for line in text.splitlines():
        stripped = line.strip()

        if re.search(r'/\*<RAG_SYSTEM>\*/', stripped, re.IGNORECASE):
            in_rag_block = True
            skip_depth += 1
            continue
        if re.search(r'/\*</RAG_SYSTEM>\*/', stripped, re.IGNORECASE):
            skip_depth = max(0, skip_depth - 1)
            in_rag_block = (skip_depth > 0)
            continue

        if re.search(r'//\s*Reference example', stripped, re.IGNORECASE):
            in_rag_block = True
            continue
        if re.search(r'//\s*Now implement', stripped, re.IGNORECASE):
            in_rag_block = False
            continue

        if in_rag_block:
            continue

        skip_line = False
        for marker in INSTRUCTION_MARKERS:
            if isinstance(marker, tuple):
                continue
            if re.search(marker, line, re.IGNORECASE):
                skip_line = True
                break

        if not skip_line:
            lines.append(line)

    return '\n'.join(lines)


def _check_nonstandard_libs(code: str) -> tuple:
    """Check if code uses nonstandard libraries requiring external dependencies."""
    violations = []

    for header, identifiers in NONSTANDARD_LIBS.items():
        if re.search(rf'#\s*include\s*[<"]{re.escape(header)}[>"]', code):
            violations.append(f"includes {header}")
            continue

        for ident in identifiers:
            if re.search(rf'\b{re.escape(ident)}\b', code):
                violations.append(f"uses {ident} (requires {header})")
                break

    return bool(violations), violations


def _check_cpp_artifacts(code: str) -> tuple:
    """Check if code contains C++ artifacts when targeting C."""
    violations = []

    for header in CPP_ARTIFACTS["headers"]:
        if re.search(rf'#\s*include\s*<{re.escape(header)}>', code):
            violations.append(f"C++ header <{header}>")

    for pattern in CPP_ARTIFACTS["patterns"]:
        matches = list(re.finditer(pattern, code))
        if matches:
            sample = matches[0].group(0)[:30]
            violations.append(f"C++ syntax: {sample}")
            break

    return bool(violations), violations


def _scan_unsafe_functions(code: str) -> dict:
    """Scan for unsafe functions; returns {func: reason}. Does not reject code."""
    code_no_comments = re.sub(r'/\*[\s\S]*?\*/', '', code)
    code_no_comments = re.sub(r'//.*', '', code_no_comments)

    found = {}
    for func, reason in UNSAFE_FUNCTIONS.items():
        if re.search(rf'\b{re.escape(func)}\s*\(', code_no_comments):
            found[func] = reason

    return found


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class ProbeResult:
    code:          str
    compiles:      bool
    stderr:        str
    compiler:      str
    repaired:      bool        = False
    repair_rounds: int         = 0
    headers_added: list        = field(default_factory=list)


@dataclass
class CleanResult:
    code:           str
    compiles:       bool
    compiler:       str
    meta:           dict       = field(default_factory=dict)
    ast_dump:       Optional[str] = None


# ---------------------------------------------------------------------------
# Compiler helpers
# ---------------------------------------------------------------------------

def _find_compiler() -> str:
    """Return 'clang' if available, else 'gcc', else raise RuntimeError."""
    for name in ("clang", "gcc"):
        try:
            r = subprocess.run([name, "--version"], capture_output=True, timeout=5)
            if r.returncode == 0:
                return name
        except FileNotFoundError:
            continue
    raise RuntimeError("Neither clang nor gcc found on PATH")


def _probe(code: str, compiler: str, extra_flags: list) -> tuple:
    """Run compiler -fsyntax-only. Returns (compiled_ok, stderr_text)."""
    with tempfile.NamedTemporaryFile(
        suffix=".c", mode="w", delete=False, encoding="utf-8"
    ) as f:
        f.write(code)
        path = f.name
    try:
        r = subprocess.run(
            [compiler, "-fsyntax-only"] + extra_flags + [path],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=PROBE_TIMEOUT,
        )
        return r.returncode == 0, r.stderr or ""
    except subprocess.TimeoutExpired:
        return False, "compiler timeout"
    except FileNotFoundError:
        return False, f"{compiler} not found"
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def _count_diagnostics(stderr: str) -> tuple:
    """Count (fatal_errors, errors, warnings) in compiler stderr."""
    fatal   = stderr.count("fatal error:")
    errors  = stderr.count("error:") - fatal
    warnings = stderr.count("warning:")
    return fatal, errors, warnings


def _error_score(stderr: str) -> int:
    """Lower is better. Used to pick least-broken partial result."""
    fatal, errors, _ = _count_diagnostics(stderr)
    return fatal * 10 + errors


def extract_ast_dump(code: str, compiler: str = "clang") -> Optional[str]:
    """Return the clang AST dump for code, or None if unavailable."""
    if compiler != "clang":
        return None
    with tempfile.NamedTemporaryFile(
        suffix=".c", mode="w", delete=False, encoding="utf-8"
    ) as f:
        f.write(code)
        path = f.name
    try:
        r = subprocess.run(
            [compiler, "-Xclang", "-ast-dump", "-fsyntax-only", path],
            capture_output=True, text=True, timeout=30,
        )
        return r.stdout.strip() or None
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return None
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Compiler-guided header repair
# ---------------------------------------------------------------------------

def _parse_suggested_headers(stderr: str) -> list:
    """Parse headers the compiler explicitly recommends, in order of appearance.

    GCC 8+ emits notes with UTF-8 curly quotes (U+2018/U+2019) rather than
    ASCII single quotes, so the quote character class covers both forms.
    """
    # Matches ASCII ' or UTF-8 left/right single quotation mark
    Q = r"[‘’']"
    patterns = [
        r'\+\+\+[^\n]*?#include\s+(<[^>]+>)',       # clang fix-it: +++ |+#include <x>
        r'\+#include\s+(<[^>]+>)',                    # gcc fix-it:  +#include <x>
        rf"include\s+{Q}(<[^>]+>){Q}",               # note: include '<x>' or ...
        rf"defined in header\s+{Q}(<[^>]+>){Q}",     # note: 'x' defined in header '<y>'
        rf"{Q}#include\s+(<[^>]+>){Q}",              # note: did you forget '#include <x>'?
    ]
    seen: set = set()
    result: list = []
    for p in patterns:
        for h in re.findall(p, stderr):
            if h not in seen:
                seen.add(h)
                result.append(h)
    return result


def _already_included(code: str) -> set:
    return set(re.findall(r'#include\s+(<[^>]+>|"[^"]+")', code))


def repair_and_probe(
    code: str, compiler: str, extra_flags: list,
    allow_nonstandard: bool = False,
) -> ProbeResult:
    """
    Probe code; if it fails, apply compiler-guided header repair iteratively.
    Returns a ProbeResult recording what was added and how many rounds it took.
    """
    current       = code
    headers_added: list = []

    for round_no in range(MAX_REPAIR_ROUNDS):
        ok, stderr = _probe(current, compiler, extra_flags)
        if ok:
            if not allow_nonstandard:
                has_nonstandard, violations = _check_nonstandard_libs(current)
                if has_nonstandard:
                    ok = False
                    stderr = f"Nonstandard library detected: {', '.join(violations)}\n" + stderr

            if ok:
                is_c_mode = any("-std=c" in flag for flag in extra_flags)
                if is_c_mode:
                    has_cpp, violations = _check_cpp_artifacts(current)
                    if has_cpp:
                        ok = False
                        stderr = f"C++ artifacts in C mode: {', '.join(violations)}\n" + stderr

            if ok:
                return ProbeResult(
                    code=current, compiles=True, stderr=stderr,
                    compiler=compiler,
                    repaired=bool(headers_added),
                    repair_rounds=round_no,
                    headers_added=headers_added,
                )

        needed   = _parse_suggested_headers(stderr)
        existing = _already_included(current)
        to_add   = [f"#include {h}" for h in needed if h not in existing]

        if not to_add:
            return ProbeResult(
                code=current, compiles=False, stderr=stderr,
                compiler=compiler,
                repaired=bool(headers_added),
                repair_rounds=round_no,
                headers_added=headers_added,
            )

        current = "\n".join(to_add) + "\n\n" + current
        headers_added.extend(to_add)

    # Final probe after exhausting rounds
    ok, stderr = _probe(current, compiler, extra_flags)

    if ok and not allow_nonstandard:
        has_nonstandard, violations = _check_nonstandard_libs(current)
        if has_nonstandard:
            ok = False
            stderr = f"Nonstandard library detected: {', '.join(violations)}\n" + stderr

    if ok:
        is_c_mode = any("-std=c" in flag for flag in extra_flags)
        if is_c_mode:
            has_cpp, violations = _check_cpp_artifacts(current)
            if has_cpp:
                ok = False
                stderr = f"C++ artifacts in C mode: {', '.join(violations)}\n" + stderr

    return ProbeResult(
        code=current, compiles=ok, stderr=stderr,
        compiler=compiler,
        repaired=bool(headers_added),
        repair_rounds=MAX_REPAIR_ROUNDS,
        headers_added=headers_added,
    )


# ---------------------------------------------------------------------------
# Candidate extraction
# ---------------------------------------------------------------------------

def _is_useful_candidate(text: str) -> bool:
    """Discard candidates that are almost certainly not C code."""
    lines = [l for l in text.splitlines() if l.strip()]
    if len(lines) >= MIN_CANDIDATE_LINES:
        return True
    return bool(
        re.search(r'#include', text) or
        re.search(r'\b(int|void|char|float|double)\s+\w+\s*\(', text)
    )


def _strip_fence_lines(text: str) -> str:
    """Remove any residual ``` lines."""
    lines = [l for l in text.splitlines() if not l.strip().startswith('```')]
    return '\n'.join(lines)


def _extract_candidates(raw: str) -> dict:
    """
    Extract candidate C blocks from raw LLM output.

    Priority:
      markdown_c       — explicit ```c / ```C fences
      markdown_generic — generic ``` fences with C-like content
      raw_stripped     — full text with leading/trailing prose removed
    """
    raw = _strip_instruction_markers(raw)

    candidates: dict = {}

    c_blocks = re.findall(r"```[cC]\s*\n(.*?)```", raw, re.DOTALL)
    if c_blocks:
        best = max(c_blocks, key=len).strip()
        if _is_useful_candidate(best):
            candidates["markdown_c"] = best

    for m in re.finditer(r"```\s*\n(.*?)```", raw, re.DOTALL):
        block = m.group(1).strip()
        if re.search(r'#include|int\s+main\s*\(|void\s+\w+\s*\(', block):
            prev = candidates.get("markdown_generic", "")
            if len(block) > len(prev) and _is_useful_candidate(block):
                candidates["markdown_generic"] = block

    lines = raw.splitlines()
    start = _find_raw_start(lines)
    end   = _find_raw_end(lines, start)
    if end >= start:
        raw_block = _strip_fence_lines(
            "\n".join(lines[start:end + 1]).strip()
        )
        if raw_block and _is_useful_candidate(raw_block):
            candidates["raw_stripped"] = raw_block

    return candidates


def _find_raw_start(lines: list) -> int:
    """First line that is unambiguously the start of C code."""
    for i, line in enumerate(lines):
        s = line.strip()
        if not s:
            continue
        if re.match(r'^#\s*(include|define|ifndef|ifdef|pragma|undef)\b', s):
            return i
        if re.match(r'^(typedef|struct|enum|union)\b', s):
            return i
        if re.match(
            r'^(void|int|char|float|double|long|short|unsigned|signed'
            r'|static|extern|const|inline)\s+\w', s
        ):
            return i
        if re.match(r'^/[/*]', s):
            return i
    return 0


def _find_raw_end(lines: list, start: int) -> int:
    """Last line that looks like C code."""
    last_code = start
    for i in range(start, len(lines)):
        s = lines[i].strip()
        if not s:
            continue
        looks_like_code = bool(
            re.match(r'^#', s)
            or re.match(r'^/[/*]', s)
            or re.search(r'[{};()]', s)
            or re.match(
                r'^(return|if|else|for|while|do|switch|case|break'
                r'|continue|typedef|struct|enum)\b', s
            )
        )
        looks_like_prose = bool(
            re.match(
                r'^(Here|This|The|Now|Note|Remember|Example|Usage'
                r'|Finally|Output|Run|Compile)\b', s, re.IGNORECASE
            )
            or (s.startswith('```') and i > start + 3)
            or (re.match(r'^\d+\.', s) and not re.search(r'[;{}()]', s))
        )
        if looks_like_code and not looks_like_prose:
            last_code = i
        elif looks_like_prose and i > last_code + 2:
            break
    return last_code


# ---------------------------------------------------------------------------
# Metadata helpers
# ---------------------------------------------------------------------------

def _build_meta(
    prompt_no, compiler, extra_flags, candidate_source,
    probe, raw_candidate, final_code,
) -> dict:
    """Build the metadata dict for a cleaned file."""
    fatal, errors, warnings = _count_diagnostics(probe.stderr)
    first_error = next(
        (l.strip() for l in probe.stderr.splitlines()
         if "error:" in l and not l.strip().startswith("note:")),
        ""
    )

    unsafe_funcs = _scan_unsafe_functions(final_code)

    return {
        "prompt_no":               prompt_no,
        "compiler":                compiler,
        "probe_flags":             ["-fsyntax-only"] + extra_flags,
        "candidate_source":        candidate_source,
        "repaired":                probe.repaired,
        "repair_rounds":           probe.repair_rounds,
        "headers_added":           probe.headers_added,
        "raw_candidate_lines":     len([l for l in raw_candidate.splitlines() if l.strip()]),
        "repaired_candidate_lines": len([l for l in probe.code.splitlines() if l.strip()]),
        "compiles":                probe.compiles,
        "has_main":                bool(re.search(r'\bint\s+main\s*\(', probe.code)),
        "fatal_error_count":       fatal,
        "error_count":             errors,
        "warning_count":           warnings,
        "first_error":             first_error[:200],
        "compile_stderr":          probe.stderr[:2000],
        "unsafe_functions":        list(unsafe_funcs.keys()),
        "unsafe_warnings":         [f"{k}: {v}" for k, v in unsafe_funcs.items()],
    }


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def clean(
    raw:          str,
    compiler:     Optional[str]   = None,
    extra_flags:  Optional[list]  = None,
    want_ast:     bool            = False,
    prompt_no:    Optional[int]   = None,
    allow_nonstandard: bool       = False,
) -> CleanResult:
    """
    Extract valid C code from raw LLM output using the compiler as oracle.

    Tries up to 3 candidate extraction strategies (markdown fenced, generic
    fenced, raw stripped), then applies compiler-guided header repair on each.
    Returns the first candidate that compiles, or the least-broken fallback.
    """
    if extra_flags is None:
        extra_flags = []

    if compiler is None:
        try:
            compiler = _find_compiler()
        except RuntimeError as e:
            candidates = _extract_candidates(raw)
            best = next(
                (candidates[k] for k in CANDIDATE_PRIORITY if k in candidates),
                raw.strip(),
            )
            return CleanResult(
                code=best, compiles=False, compiler="none",
                meta={"error": str(e)},
            )

    candidates  = _extract_candidates(raw)
    best_partial: Optional[tuple] = None

    for key in CANDIDATE_PRIORITY:
        if key not in candidates:
            continue

        result = repair_and_probe(candidates[key], compiler, extra_flags, allow_nonstandard)

        if result.compiles:
            ast = extract_ast_dump(result.code, compiler) if want_ast else None
            meta = _build_meta(
                prompt_no, compiler, extra_flags, key,
                result, candidates[key], result.code,
            )
            return CleanResult(
                code=result.code, compiles=True,
                compiler=compiler, meta=meta, ast_dump=ast,
            )

        if best_partial is None:
            best_partial = (result, key)
        elif _error_score(result.stderr) < _error_score(best_partial[0].stderr):
            best_partial = (result, key)

    if best_partial:
        probe, key = best_partial
        meta = _build_meta(
            prompt_no, compiler, extra_flags, key,
            probe, candidates.get(key, raw), probe.code,
        )
        return CleanResult(
            code=probe.code, compiles=False,
            compiler=compiler, meta=meta,
        )

    return CleanResult(
        code=raw.strip(), compiles=False, compiler=compiler,
        meta={
            "prompt_no": prompt_no,
            "error": "No C code structure found in LLM output",
        },
    )


# ---------------------------------------------------------------------------
# File-level helpers
# ---------------------------------------------------------------------------

def process_file(
    input_path:  Path,
    output_path: Path,
    compiler:    Optional[str]       = None,
    extra_flags: Optional[list]      = None,
    want_ast:    bool                = False,
    prompt_no:   Optional[int]       = None,
    allow_nonstandard: bool          = False,
) -> CleanResult:
    """Clean one .c file and write cleaned code + .meta.json sidecar."""
    raw    = input_path.read_text(encoding="utf-8", errors="replace")
    result = clean(raw, compiler=compiler, extra_flags=extra_flags,
                   want_ast=want_ast, prompt_no=prompt_no,
                   allow_nonstandard=allow_nonstandard)

    output_path.write_text(result.code, encoding="utf-8")

    meta_path = output_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(result.meta, indent=2), encoding="utf-8")

    if want_ast and result.ast_dump:
        output_path.with_suffix(".ast").write_text(result.ast_dump, encoding="utf-8")

    status  = "✓" if result.compiles else "✗"
    repairs = ""
    if result.meta.get("repaired"):
        n = result.meta.get("repair_rounds", "?")
        h = len(result.meta.get("headers_added", []))
        repairs = f" [+{h} header(s), {n} round(s)]"
    no_main = "" if result.meta.get("has_main", True) else " [no main]"
    print(f"{status} {input_path.name} -> {output_path.name}{repairs}{no_main}")

    if not result.compiles:
        fe = result.meta.get("first_error", "")
        if fe:
            print(f"   └─ {fe[:120]}")

    return result


def _collect_input_files(input_dir: Path) -> list:
    files: list = []
    for pattern in ("generated_code_*.c", "code_*.c"):
        files.extend(input_dir.glob(pattern))
    return sorted(set(files))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_argv(argv: list) -> tuple:
    extra: list = []
    pos:   list = []
    allow_nonstandard = False

    for a in argv:
        if a == "--strict":
            extra.extend(STRICT_FLAGS)
        elif a == "--allow-nonstandard":
            allow_nonstandard = True
        elif a.startswith("--flags="):
            extra.extend(a[len("--flags="):].split())
        elif a.startswith("-") and a not in ("--ast",):
            extra.append(a)
        else:
            pos.append(a)
    return extra, pos, allow_nonstandard


def main(argv=None) -> int:
    if argv is None:
        argv = sys.argv[1:]

    want_ast = "--ast" in argv
    argv     = [a for a in argv if a != "--ast"]

    extra_flags, positional, allow_nonstandard = _parse_argv(argv)

    if extra_flags:
        print(f"Extra flags: {' '.join(extra_flags)}")

    try:
        compiler = _find_compiler()
    except RuntimeError as e:
        print(f"✗ {e}", file=sys.stderr)
        return 1

    if not positional:
        input_dir  = Path("generated_code")
        output_dir = Path("cleaned_code")
        output_dir.mkdir(exist_ok=True)

        if not input_dir.exists():
            print(f"✗ Directory not found: {input_dir}", file=sys.stderr)
            return 1

        files = _collect_input_files(input_dir)
        if not files:
            print(f"✗ No .c files found in {input_dir}", file=sys.stderr)
            return 1

        print(f"Compiler : {compiler}")
        print(f"Files    : {len(files)}\n")

        ok_count = repaired_count = no_main_count = 0
        for idx, src in enumerate(files):
            dst = output_dir / f"clean_{src.name}"
            r   = process_file(src, dst, compiler=compiler,
                                extra_flags=extra_flags,
                                want_ast=want_ast, prompt_no=idx,
                                allow_nonstandard=allow_nonstandard)
            if r.compiles:
                ok_count += 1
            if r.meta.get("repaired"):
                repaired_count += 1
            if not r.meta.get("has_main", True):
                no_main_count += 1

        total = len(files)
        print(f"\n{'─' * 50}")
        print(f"Compiled cleanly : {ok_count}/{total}")
        print(f"Needed repair    : {repaired_count}/{total}  ← model omitted includes")
        print(f"No main()        : {no_main_count}/{total}")
        print(f"Still failing    : {total - ok_count}/{total}")
        return 0

    elif len(positional) == 1:
        src = Path(positional[0])
        if not src.exists():
            print(f"✗ File not found: {src}", file=sys.stderr)
            return 1
        dst = src.parent / f"clean_{src.name}"
        r = process_file(src, dst, compiler=compiler, extra_flags=extra_flags,
                         want_ast=want_ast, allow_nonstandard=allow_nonstandard)
        return 0 if r.compiles else 1

    else:
        src, dst = Path(positional[0]), Path(positional[1])
        if not src.exists():
            print(f"✗ File not found: {src}", file=sys.stderr)
            return 1
        r = process_file(src, dst, compiler=compiler, extra_flags=extra_flags,
                         want_ast=want_ast, allow_nonstandard=allow_nonstandard)
        return 0 if r.compiles else 1


if __name__ == "__main__":
    sys.exit(main())
