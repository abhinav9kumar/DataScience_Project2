"""
scaling.py – Feature Scaling module.

Strategy:
  - StandardScaler  → features where |skewness| ≤ threshold (approximately normal)
  - MinMaxScaler    → features where |skewness| > threshold (skewed)

The target column is EXCLUDED from scaling.

Outputs:
  - Before/After distribution plots
  - Scaling decisions report (Markdown + CSV)
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    _PLOT_AVAILABLE = True
except ImportError:
    plt = None  # type: ignore
    sns = None  # type: ignore
    _PLOT_AVAILABLE = False

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.utils import get_logger, save_figure, write_markdown_report, write_csv_report, section

warnings.filterwarnings("ignore")
logger = get_logger(__name__)

PALETTE = "twilight"


# ──────────────────────────────────────────────────────────────
# Strategy selection
# ──────────────────────────────────────────────────────────────

def assign_scaling_strategy(
    df: pd.DataFrame,
    target_col: str,
    skewness_threshold: float = 0.5,
) -> dict[str, str]:
    """
    Assign StandardScaler or MinMaxScaler to each numerical column.

    Columns with |skewness| > skewness_threshold → MinMaxScaler
    Columns with |skewness| ≤ skewness_threshold → StandardScaler
    The target column is excluded.

    Returns
    -------
    strategy_map : col → 'standard' | 'minmax'
    """
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    strategy_map = {}
    for col in num_cols:
        if col == target_col:
            continue
        skew = abs(df[col].dropna().skew())
        strategy_map[col] = "minmax" if skew > skewness_threshold else "standard"
    return strategy_map


# ──────────────────────────────────────────────────────────────
# Scaling
# ──────────────────────────────────────────────────────────────

def apply_scaling(
    df: pd.DataFrame,
    strategy_map: dict[str, str],
) -> tuple[pd.DataFrame, list[dict[str, Any]], dict[str, Any]]:
    """
    Apply scalers according to strategy_map.

    Returns
    -------
    df_scaled : scaled DataFrame (target column untouched)
    scaling_log : list of dicts per column
    scaler_objects : dict of {col: fitted_scaler}
    """
    df_scaled = df.copy()
    scaling_log = []
    scaler_objects: dict[str, Any] = {}

    standard_cols = [c for c, s in strategy_map.items() if s == "standard" and c in df.columns]
    minmax_cols = [c for c, s in strategy_map.items() if s == "minmax" and c in df.columns]

    if standard_cols:
        ss = StandardScaler()
        df_scaled[standard_cols] = ss.fit_transform(df_scaled[standard_cols])
        for col in standard_cols:
            skew = abs(df[col].dropna().skew())
            scaling_log.append({
                "column": col,
                "scaler": "StandardScaler",
                "reason": f"|skewness| = {skew:.4f} ≤ {0.5} → approximately normal",
                "mean_before": round(df[col].mean(), 4),
                "std_before": round(df[col].std(), 4),
            })
            scaler_objects[col] = ss
        logger.info("StandardScaler applied to: %s", standard_cols)

    if minmax_cols:
        mms = MinMaxScaler()
        df_scaled[minmax_cols] = mms.fit_transform(df_scaled[minmax_cols])
        for col in minmax_cols:
            skew = abs(df[col].dropna().skew())
            scaling_log.append({
                "column": col,
                "scaler": "MinMaxScaler",
                "reason": f"|skewness| = {skew:.4f} > {0.5} → skewed distribution",
                "min_before": round(df[col].min(), 4),
                "max_before": round(df[col].max(), 4),
            })
            scaler_objects[col] = mms
        logger.info("MinMaxScaler applied to: %s", minmax_cols)

    return df_scaled, scaling_log, scaler_objects


# ──────────────────────────────────────────────────────────────
# Visualizations
# ──────────────────────────────────────────────────────────────

def plot_before_after_scaling(
    df_before: pd.DataFrame,
    df_after: pd.DataFrame,
    scaling_log: list[dict[str, Any]],
    config: dict[str, Any],
    max_cols: int = 8,
) -> list[str]:
    """Plot KDE distributions before and after scaling for scaled columns."""
    if not _PLOT_AVAILABLE:
        return []
    scaled_cols = [r["column"] for r in scaling_log if r["column"] in df_after.columns][:max_cols]
    if not scaled_cols:
        return []

    n_cols = min(4, len(scaled_cols))
    n_rows = int(np.ceil(len(scaled_cols) / n_cols))
    paths = []

    for title, df_plot, color, fname_suffix in [
        ("Before Scaling", df_before, "#4C72B0", "before"),
        ("After Scaling", df_after, "#2ecc71", "after"),
    ]:
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 4 * n_rows))
        fig.suptitle(f"Feature Distributions – {title}", fontsize=14,
                     fontweight="bold", color="white")
        fig.patch.set_facecolor("#1a1a2e")
        axes_flat = axes.flatten() if hasattr(axes, "flatten") else [axes]

        for i, col in enumerate(scaled_cols):
            ax = axes_flat[i]
            ax.set_facecolor("#16213e")
            try:
                df_plot[col].dropna().plot.kde(ax=ax, color=color, linewidth=2)
            except Exception:
                df_plot[col].dropna().hist(ax=ax, bins=30, color=color, alpha=0.6)
            ax.set_title(col, color="white", fontsize=9)
            ax.tick_params(colors="white")
            for spine in ax.spines.values():
                spine.set_edgecolor("#333355")

        for j in range(len(scaled_cols), len(axes_flat)):
            axes_flat[j].set_visible(False)

        fig.tight_layout()
        path = save_figure(fig, f"17_scaling_{fname_suffix}.png", config)
        paths.append(path)
        logger.info("Scaling distribution plot (%s) → %s", fname_suffix, path)

    return paths


def plot_scaler_assignment(
    strategy_map: dict[str, str], config: dict[str, Any]
) -> str:
    """Pie chart of StandardScaler vs MinMaxScaler assignment counts."""
    if not _PLOT_AVAILABLE or not strategy_map:
        return ""

    counts = pd.Series(strategy_map).value_counts()
    labels = ["StandardScaler" if k == "standard" else "MinMaxScaler" for k in counts.index]
    colors = ["#4C72B0", "#f0a500"]

    fig, ax = plt.subplots(figsize=(7, 7))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#1a1a2e")
    wedges, texts, autotexts = ax.pie(
        counts.values, labels=labels, autopct="%1.1f%%",
        colors=colors, startangle=90,
        wedgeprops=dict(edgecolor="#1a1a2e", linewidth=2),
        textprops=dict(color="white", fontsize=11),
    )
    for at in autotexts:
        at.set_color("white")
        at.set_fontsize(12)
    ax.set_title("Scaler Assignment Distribution", color="white",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    path = save_figure(fig, "18_scaler_assignment.png", config)
    logger.info("Saved scaler assignment pie → %s", path)
    return path


# ──────────────────────────────────────────────────────────────
# Report
# ──────────────────────────────────────────────────────────────

def generate_scaling_report(
    scaling_log: list[dict[str, Any]],
    strategy_map: dict[str, str],
    config: dict[str, Any],
) -> str:
    """Generate Markdown + CSV scaling report."""
    lines = ["# 📏 Feature Scaling Report\n\n"]

    lines.append(section("1. Strategy Rules"))
    thresh = config["scaling"]["skewness_threshold"]
    lines.append(f"| Condition | Scaler Applied |\n|---|---|\n")
    lines.append(f"| |skewness| ≤ {thresh} (approx. normal) | StandardScaler |\n")
    lines.append(f"| |skewness| > {thresh} (skewed) | MinMaxScaler |\n\n")

    lines.append(section("2. Column Decisions"))
    log_df = pd.DataFrame(scaling_log)
    if not log_df.empty:
        lines.append(log_df.to_markdown(index=False))
        lines.append("\n")

    std_count = sum(1 for s in strategy_map.values() if s == "standard")
    mm_count = sum(1 for s in strategy_map.values() if s == "minmax")
    lines.append(section("3. Summary"))
    lines.append(f"- **StandardScaler applied to:** {std_count} features\n")
    lines.append(f"- **MinMaxScaler applied to:** {mm_count} features\n")
    lines.append(f"- **Target column excluded from scaling.**\n")

    report = "".join(lines)
    path = write_markdown_report(report, "07_scaling_report.md", config)
    if not log_df.empty:
        write_csv_report(log_df, "07_scaling_log.csv", config)
    logger.info("Scaling report saved → %s", path)
    return path


# ──────────────────────────────────────────────────────────────
# Main entry point
# ──────────────────────────────────────────────────────────────

def run_scaling(
    df: pd.DataFrame, config: dict[str, Any]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Execute full scaling pipeline."""
    logger.info("═" * 60)
    logger.info("STAGE 7 – FEATURE SCALING")
    logger.info("═" * 60)

    target_col = config["multicollinearity"]["target_column"]
    skew_thresh = config["scaling"]["skewness_threshold"]

    strategy_map = assign_scaling_strategy(df, target_col, skew_thresh)
    logger.info("Scaling strategy: %s standard, %s minmax",
                sum(1 for v in strategy_map.values() if v == "standard"),
                sum(1 for v in strategy_map.values() if v == "minmax"))

    df_scaled, scaling_log, scaler_objects = apply_scaling(df, strategy_map)

    plot_paths = plot_before_after_scaling(df, df_scaled, scaling_log, config)
    plot_paths.append(plot_scaler_assignment(strategy_map, config))
    report_path = generate_scaling_report(scaling_log, strategy_map, config)

    return df_scaled, {
        "strategy_map": strategy_map,
        "scaling_log": scaling_log,
        "scaler_objects": scaler_objects,
        "plot_paths": [p for p in plot_paths if p],
        "report_path": report_path,
    }
