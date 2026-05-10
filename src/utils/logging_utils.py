"""
Logging utilities: W&B + standard Python logging setup.
"""
import logging
import os
import sys
from typing import Any, Dict, Optional


def setup_logging(
    level: int = logging.INFO,
    log_file: Optional[str] = None,
    run_name: Optional[str] = None,
) -> None:
    """Configure root logger with console (and optional file) handlers."""
    handlers = [logging.StreamHandler(sys.stdout)]
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        handlers.append(logging.FileHandler(log_file))

    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
        force=True,
    )


def init_wandb(
    project: str = "grpo-securegen",
    run_name: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
) -> bool:
    """
    Initialise a W&B run. Returns True if W&B is available and init succeeded.
    """
    try:
        import wandb
        wandb.init(project=project, name=run_name, config=config or {})
        return True
    except Exception as exc:
        logging.getLogger(__name__).warning(f"W&B init failed (continuing without it): {exc}")
        return False


def log_metrics(metrics: Dict[str, Any], step: Optional[int] = None) -> None:
    """Log metrics to W&B if a run is active, else just print."""
    try:
        import wandb
        if wandb.run is not None:
            wandb.log(metrics, step=step)
            return
    except ImportError:
        pass
    logging.getLogger(__name__).info(f"metrics step={step}: {metrics}")
