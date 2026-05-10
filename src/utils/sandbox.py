"""
Docker sandbox helper for toolchain execution.

Wraps reward-cascade evaluation in an isolated Docker container to prevent
the compiled C code from affecting the host filesystem or network.

Usage:
    sandbox = DockerSandbox(image="grpo-securegen-sandbox:latest")
    result = sandbox.evaluate(code, prompt_id, timeout=30)

Falls back to host-level evaluation (no Docker) when Docker is unavailable.
"""
import logging
import os
import subprocess
import tempfile
from typing import Optional

logger = logging.getLogger(__name__)


class DockerSandbox:
    """
    Runs reward cascade evaluation inside an isolated Docker container.
    """

    def __init__(
        self,
        image: str = "grpo-securegen-sandbox:latest",
        fallback_to_host: bool = True,
    ):
        self.image = image
        self.fallback_to_host = fallback_to_host
        self._docker_available = self._check_docker()

    def _check_docker(self) -> bool:
        try:
            subprocess.run(
                ["docker", "info"],
                capture_output=True,
                timeout=5,
                check=True,
            )
            return True
        except Exception:
            logger.warning("Docker not available — reward evaluation will run on host.")
            return False

    def evaluate(
        self,
        code: str,
        prompt_id: str,
        timeout: int = 30,
        gcc_flags: str = "-Wall -Werror -fsanitize=address,undefined -std=c11",
    ):
        """
        Evaluate code in a sandboxed environment.

        Returns a RewardResult (same type as cascade.evaluate).
        """
        from ..reward.cascade import evaluate as host_evaluate

        if not self._docker_available:
            if self.fallback_to_host:
                return host_evaluate(code, prompt_id, timeout=timeout, gcc_flags=gcc_flags)
            raise RuntimeError("Docker unavailable and fallback_to_host=False")

        with tempfile.TemporaryDirectory() as tmpdir:
            src = os.path.join(tmpdir, f"{prompt_id}.c")
            with open(src, "w") as f:
                f.write(code)

            # Mount tmpdir into the container and run the cascade via CLI
            cmd = [
                "docker", "run", "--rm",
                "--network=none",
                "--memory=512m",
                "--cpus=1",
                "-v", f"{tmpdir}:/workspace",
                self.image,
                "python", "-m", "src.reward.cascade_cli",
                f"--src=/workspace/{prompt_id}.c",
                f"--prompt-id={prompt_id}",
                f"--timeout={timeout}",
                f"--gcc-flags={gcc_flags}",
            ]
            try:
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=timeout * 5,
                )
                # Parse JSON result from stdout
                import json
                data = json.loads(result.stdout)
                from ..reward.cascade import RewardResult
                return RewardResult(**data)
            except Exception as exc:
                logger.warning(f"Docker eval failed ({exc}), falling back to host")
                if self.fallback_to_host:
                    return host_evaluate(code, prompt_id, timeout=timeout, gcc_flags=gcc_flags)
                raise
