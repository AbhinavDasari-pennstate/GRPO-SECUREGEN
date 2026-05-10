"""Reward-gate availability and scoring helpers."""
import getpass
import os
import shutil
from dataclasses import dataclass
from typing import Dict, List, Optional


_GATE_ORDER = ["compile", "runtime", "static", "functional"]


def _resolve_binary(
    explicit_path: Optional[str],
    binary_name: str,
    extra_fallback: Optional[str] = None,
) -> Optional[str]:
    """Resolve a tool path from an explicit path, PATH, or an optional fallback."""
    candidates = []
    if explicit_path:
        candidates.append(explicit_path)

    which_path = shutil.which(binary_name)
    if which_path:
        candidates.append(which_path)

    if extra_fallback:
        candidates.append(extra_fallback)

    for candidate in candidates:
        if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


@dataclass
class GateConfig:
    compile_enabled: bool = True
    runtime_enabled: bool = True
    static_enabled: bool = True
    functional_enabled: bool = True
    codeql_path: Optional[str] = None
    klee_path: Optional[str] = None
    clang_path: Optional[str] = None

    @classmethod
    def from_environment(
        cls,
        gcc_flags: str,
        codeql_path: Optional[str] = None,
        klee_path: Optional[str] = None,
        clang_path: Optional[str] = None,
    ) -> "GateConfig":
        """Build a gate configuration from the currently available toolchain."""
        gcc_available = shutil.which("gcc") is not None
        codeql_fallback = os.path.join("/scratch", getpass.getuser(), "codeql", "codeql")

        resolved_codeql = _resolve_binary(codeql_path, "codeql", codeql_fallback)
        resolved_klee = _resolve_binary(klee_path, "klee")
        resolved_clang = _resolve_binary(clang_path, "clang")

        return cls(
            compile_enabled=gcc_available,
            runtime_enabled=gcc_available and "-fsanitize" in gcc_flags,
            static_enabled=gcc_available and resolved_codeql is not None,
            functional_enabled=(
                resolved_klee is not None and resolved_clang is not None
            ),
            codeql_path=resolved_codeql,
            klee_path=resolved_klee,
            clang_path=resolved_clang,
        )

    def active_gates(self) -> List[str]:
        """Return active gates in cascade order."""
        enabled = {
            "compile": self.compile_enabled,
            "runtime": self.runtime_enabled,
            "static": self.static_enabled,
            "functional": self.functional_enabled,
        }
        return [gate for gate in _GATE_ORDER if enabled[gate]]

    def reward_scale(self) -> Dict[str, float]:
        """Spread active gate failures evenly across [0.0, 1.0)."""
        active = self.active_gates()
        if not active:
            return {"pass": 1.0}

        step = 1.0 / len(active)
        scale = {gate: idx * step for idx, gate in enumerate(active)}
        scale["pass"] = 1.0
        return scale

    def fail_score(self, gate_name: str) -> float:
        """Reward assigned when a gate definitively fails."""
        scale = self.reward_scale()
        if gate_name not in scale:
            raise KeyError(f"Gate {gate_name!r} is not active")
        return scale[gate_name]

    def soft_penalty_score(self, gate_name: str) -> float:
        """
        Reward assigned when a gate fails due to tool execution problems.

        This keeps the score below the next-gate threshold without treating the
        sample as a confirmed vulnerability.
        """
        active = self.active_gates()
        if gate_name not in active:
            raise KeyError(f"Gate {gate_name!r} is not active")

        scale = self.reward_scale()
        idx = active.index(gate_name)
        next_score = scale["pass"] if idx == len(active) - 1 else scale[active[idx + 1]]
        return (scale[gate_name] + next_score) / 2.0
