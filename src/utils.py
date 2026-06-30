"""
Utility functions: logging, seed control, config loading, timing.

Paper reference: Engineering Quality requirements (reproducibility, logging).
"""

import logging
import os
import random
import time
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from dotenv import load_dotenv
from rich.console import Console
from rich.logging import RichHandler

load_dotenv()

console = Console()


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure rich-based logging for the project."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, rich_tracebacks=True)],
    )
    return logging.getLogger("code_harness")


def set_seed(seed: int = 42) -> None:
    """Fix all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML config file, merging with environment variables."""
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path) as f:
        config = yaml.safe_load(f)

    if "llm" in config:
        if os.getenv("LLM_PROVIDER"):
            config["llm"]["provider"] = os.getenv("LLM_PROVIDER")
        if os.getenv("LLM_MODEL"):
            config["llm"]["model"] = os.getenv("LLM_MODEL")

    return config


def save_results(results: dict[str, Any], output_dir: str | Path, filename: str = "results.json") -> Path:
    """Save experiment results to JSON."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / filename
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    return out_path


class Timer:
    """Context manager for measuring elapsed time."""

    def __init__(self, name: str = ""):
        self.name = name
        self.elapsed: float = 0.0

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_):
        self.elapsed = time.perf_counter() - self._start

    def __repr__(self) -> str:
        return f"Timer({self.name}: {self.elapsed:.3f}s)"


def truncate_code(code: str, max_lines: int = 30) -> str:
    """Truncate long code snippets for display."""
    lines = code.splitlines()
    if len(lines) <= max_lines:
        return code
    half = max_lines // 2
    return "\n".join(lines[:half]) + f"\n... [{len(lines) - max_lines} lines omitted] ...\n" + "\n".join(lines[-half:])


def extract_code_blocks(text: str, language: str = "python") -> list[str]:
    """Extract fenced code blocks from markdown-formatted LLM output."""
    import re
    pattern = rf"```(?:{language})?\n(.*?)```"
    matches = re.findall(pattern, text, re.DOTALL)
    if matches:
        return [m.strip() for m in matches]
    if "def " in text or "import " in text:
        return [text.strip()]
    return []
