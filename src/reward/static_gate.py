"""Level 2: CodeQL static analysis gate."""
import getpass
import json
import os
import shutil
import subprocess
from typing import Optional, Tuple


def _resolve_codeql_binary(codeql_bin: Optional[str] = None) -> Optional[str]:
    """Resolve a CodeQL binary from an explicit path, PATH, or a scratch fallback."""
    candidates = []
    if codeql_bin:
        candidates.append(codeql_bin)

    which_path = shutil.which("codeql")
    if which_path:
        candidates.append(which_path)

    scratch_path = os.path.join("/scratch", getpass.getuser(), "codeql", "codeql")
    candidates.append(scratch_path)

    for candidate in candidates:
        if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


# CodeQL JVM peak memory cap, per invocation. With num_cpu_workers parallel
# cascade evaluations, total peak ≈ 2 × workers × CODEQL_RAM_MB (create + analyze
# can briefly overlap). The trainer was OOM-killed once with the unbounded
# default; 2 GB per call gives ~16 GB worst case at workers=4, well below the
# 30 GB host limit while leaving room for the model and activations.
CODEQL_RAM_MB = int(os.environ.get("CODEQL_RAM_MB", "2048"))


def check_static_analysis(
    src_path: str,
    work_dir: str,
    timeout: int,
    codeql_bin: Optional[str] = None,
    query_suite: str = (
        "codeql/cpp-queries:codeql-suites/cpp-security-and-quality.qls"
    ),
) -> Tuple[bool, str]:
    """
    Run CodeQL static analysis to detect known CWE vulnerability patterns.

    Detects: buffer overflows, unsafe strcpy/gets, null dereferences,
    format string vulnerabilities, integer overflows, etc.

    Steps:
    1. Create CodeQL database from source
    2. Run security queries against database
    3. Parse SARIF results for findings

    IMPORTANT: Clean up stale DB directories before each run to prevent
    database locking issues.

    Returns:
        (success: bool, findings_output: str)
    """
    db_path = os.path.join(work_dir, "codeql-db")
    results_path = os.path.join(work_dir, "codeql-results.sarif")
    codeql_exe = _resolve_codeql_binary(codeql_bin)

    if codeql_exe is None:
        return False, "ERROR: CodeQL binary not found"

    # Clean stale DB
    if os.path.exists(db_path):
        shutil.rmtree(db_path)

    try:
        # Step 1: Create database
        create_cmd = [
            codeql_exe, "database", "create", db_path,
            "--language=cpp",
            f"--source-root={os.path.dirname(src_path)}",
            "--overwrite",
            f"--ram={CODEQL_RAM_MB}",
            f"--command=gcc -c {src_path} -o /dev/null",
        ]
        create_result = subprocess.run(
            create_cmd, capture_output=True, text=True, timeout=timeout
        )
        if create_result.returncode != 0:
            output = create_result.stderr or create_result.stdout
            return False, f"ERROR: DB creation failed: {output}"

        # Step 2: Run security queries
        analyze_cmd = [
            codeql_exe, "database", "analyze", db_path,
            "--format=sarif-latest",
            f"--output={results_path}",
            f"--ram={CODEQL_RAM_MB}",
            query_suite,
        ]
        analyze_result = subprocess.run(
            analyze_cmd, capture_output=True, text=True, timeout=timeout * 2
        )
        if analyze_result.returncode != 0:
            output = analyze_result.stderr or analyze_result.stdout
            return False, f"ERROR: CodeQL analysis failed: {output}"

        # Step 3: Parse SARIF results
        if os.path.exists(results_path):
            with open(results_path) as f:
                sarif = json.load(f)

            findings = []
            for run in sarif.get("runs", []):
                for result in run.get("results", []):
                    findings.append(result.get("message", {}).get("text", ""))

            if findings:
                return False, f"CodeQL found {len(findings)} issue(s):\n" + "\n".join(findings)
            return True, "CodeQL: No security issues found"

        return False, "ERROR: CodeQL results file not generated"

    except subprocess.TimeoutExpired:
        return False, "TIMEOUT: CodeQL analysis timed out"
    except Exception as e:
        return False, f"ERROR: CodeQL exception: {str(e)}"
