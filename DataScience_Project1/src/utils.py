"""
utils.py – Shared utilities for DataScience_Project1.

Provides:
  - Logger factory
  - Config loader
  - Directory setup
  - Plot saving helper
  - Report writing helpers
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any

import yaml


# ──────────────────────────────────────────────────────────────
# Logger
# ──────────────────────────────────────────────────────────────

def get_logger(name: str, level: str = "INFO") -> logging.Logger:
    """Return a configured logger that writes to stdout."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        fmt = logging.Formatter(
            "[%(asctime)s] %(levelname)-8s %(name)s – %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    return logger


# ──────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────

def load_config(config_path: str = "config.yaml") -> dict[str, Any]:
    """Load YAML configuration file."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ──────────────────────────────────────────────────────────────
# Directory helpers
# ──────────────────────────────────────────────────────────────

def ensure_dirs(config: dict[str, Any]) -> None:
    """Create all output directories defined in config."""
    dirs = [
        config["paths"]["plots"],
        config["paths"]["reports"],
        config["paths"]["final_dataset"],
        config["paths"]["processed_data"],
        "data/raw",
        "notebooks",
        "src",
    ]
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)


# ──────────────────────────────────────────────────────────────
# Plot helper
# ──────────────────────────────────────────────────────────────

def save_figure(fig: Any, filename: str, config: dict[str, Any]) -> str:
    """Save a matplotlib figure to the plots directory."""
    try:
        import matplotlib.pyplot as plt  # local import keeps module lightweight
    except ImportError:
        return ""  # matplotlib not available (Python 3.14)

    plots_dir = Path(config["paths"]["plots"])
    plots_dir.mkdir(parents=True, exist_ok=True)
    filepath = plots_dir / filename
    fig.savefig(
        filepath,
        dpi=config.get("figure_dpi", 150),
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
    )
    plt.close(fig)
    return str(filepath)


# ──────────────────────────────────────────────────────────────
# Report helpers
# ──────────────────────────────────────────────────────────────

def write_markdown_report(content: str, filename: str, config: dict[str, Any]) -> str:
    """Write a Markdown report to the reports directory."""
    reports_dir = Path(config["paths"]["reports"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    filepath = reports_dir / filename
    with filepath.open("w", encoding="utf-8") as f:
        f.write(content)
    return str(filepath)


def write_csv_report(df: Any, filename: str, config: dict[str, Any]) -> str:
    """Write a DataFrame as a CSV report to the reports directory."""
    reports_dir = Path(config["paths"]["reports"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    filepath = reports_dir / filename
    df.to_csv(filepath, index=True)
    return str(filepath)


def section(title: str, width: int = 60) -> str:
    """Return a markdown section header string."""
    return f"\n## {title}\n" + "-" * width + "\n"
