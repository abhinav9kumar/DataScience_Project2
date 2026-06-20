"""
outliers.py – Outlier Detection & Treatment module.

Detection Methods:
  1. IQR  : Q1 - 1.5*IQR  <  value  <  Q3 + 1.5*IQR
  2. Z-Score: |z| > 3

Treatment:
  Winsorization via numpy.clip() – cap at statistical boundaries.
  Rows are NOT deleted unless absolutely necessary.

Outputs:
  - Outlier detection report (Markdown + CSV)
  - Before/After boxplots
  - Distribution comparison charts
"""

from __future__ import annotations

import warnings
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
from scipy import stats

from src.utils import get_logger, save_figure, write_csv_report, write_markdown_report, section

warnings.filterwarnings("ignore")
logger = get_logger(__name__)

PALETTE = "plasma"


# ──────────────────────────────────────────────────────────────
# Detection – IQR
# ──────────────────────────────────────────────────────────────

def detect_outliers_iqr(
    df: pd.DataFrame, multiplier: float = 1.5
) -> dict[str, dict[str, Any]]:
    """Detect outliers using the IQR method."""
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    results = {}

    for col in num_cols:
        s = df[col].dropna()
        q1 = s.quantile(0.25)
        q3 = s.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - multiplier * iqr
        upper = q3 + multiplier * iqr
        outlier_mask = (s < lower) | (s > upper)
        results[col] = {
            "q1": q1, "q3": q3, "iqr": iqr,
            "lower_bound": lower, "upper_bound": upper,
            "n_outliers": int(outlier_mask.sum()),
            "outlier_pct": round(outlier_mask.mean() * 100, 2),
        }

    return results


# ──────────────────────────────────────────────────────────────
# Detection – Z-Score
# ──────────────────────────────────────────────────────────────

def detect_outliers_zscore(
    df: pd.DataFrame, threshold: float = 3.0
) -> dict[str, dict[str, Any]]:
    """Detect outliers using the Z-Score method."""
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    results = {}

    for col in num_cols:
        s = df[col].dropna()
        z = np.abs(stats.zscore(s))
        outlier_mask = z > threshold
        results[col] = {
            "threshold": threshold,
            "n_outliers": int(outlier_mask.sum()),
            "outlier_pct": round(outlier_mask.mean() * 100, 2),
            "max_zscore": round(float(z.max()), 4),
        }

    return results


# ──────────────────────────────────────────────────────────────
# Winsorization Treatment
# ──────────────────────────────────────────────────────────────

def winsorize(df: pd.DataFrame, iqr_results: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """
    Apply Winsorization using numpy.clip() based on IQR boundaries.
    Caps values at [lower_bound, upper_bound] without deleting rows.
    """
    df_clean = df.copy()
    for col, info in iqr_results.items():
        if col not in df_clean.columns:
            continue
        lo = info["lower_bound"]
        hi = info["upper_bound"]
        df_clean[col] = np.clip(df_clean[col], lo, hi)
        logger.debug("Winsorized '%s': clipped to [%.4f, %.4f]", col, lo, hi)
    logger.info("Winsorization applied to %d columns.", len(iqr_results))
    return df_clean


# ──────────────────────────────────────────────────────────────
# Visualizations
# ──────────────────────────────────────────────────────────────

def plot_outlier_boxplots_comparison(
    df_before: pd.DataFrame,
    df_after: pd.DataFrame,
    config: dict[str, Any],
    max_cols: int = 9,
) -> list[str]:
    """Side-by-side boxplots before and after Winsorization."""
    if not _PLOT_AVAILABLE:
        return []
    num_cols = df_before.select_dtypes(include=np.number).columns.tolist()[:max_cols]
    if not num_cols:
        return []

    n_cols = 3
    n_rows = int(np.ceil(len(num_cols) / n_cols))
    colors = sns.color_palette(PALETTE, len(num_cols))

    paths = []
    for label, df_plot, fname_suffix in [
        ("Before Winsorization", df_before, "before"),
        ("After Winsorization", df_after, "after"),
    ]:
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 4 * n_rows))
        fig.suptitle(f"Boxplots – {label}", fontsize=15, fontweight="bold", color="white")
        fig.patch.set_facecolor("#1a1a2e")
        axes_flat = axes.flatten() if hasattr(axes, "flatten") else [axes]

        for i, col in enumerate(num_cols):
            ax = axes_flat[i]
            ax.set_facecolor("#16213e")
            ax.boxplot(
                df_plot[col].dropna(),
                patch_artist=True,
                boxprops=dict(facecolor=colors[i % len(colors)], alpha=0.7),
                medianprops=dict(color="#f0a500", linewidth=2),
                whiskerprops=dict(color="white"),
                capprops=dict(color="white"),
                flierprops=dict(marker="o", color="red", markersize=3, alpha=0.4),
            )
            ax.set_title(col, color="white", fontsize=9)
            ax.tick_params(colors="white")
            for spine in ax.spines.values():
                spine.set_edgecolor("#333355")

        for j in range(len(num_cols), len(axes_flat)):
            axes_flat[j].set_visible(False)

        fig.tight_layout()
        path = save_figure(fig, f"09_boxplots_{fname_suffix}.png", config)
        paths.append(path)
        logger.info("Saved boxplot (%s) → %s", fname_suffix, path)

    return paths


def plot_distribution_comparison(
    df_before: pd.DataFrame,
    df_after: pd.DataFrame,
    config: dict[str, Any],
    max_cols: int = 6,
) -> str:
    """Distribution (KDE) comparison before vs after Winsorization."""
    if not _PLOT_AVAILABLE:
        return ""
    num_cols = df_before.select_dtypes(include=np.number).columns.tolist()[:max_cols]
    if not num_cols:
        return ""

    n_cols = 3
    n_rows = int(np.ceil(len(num_cols) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 4 * n_rows))
    fig.suptitle("Distribution Comparison – Before vs After Winsorization",
                 fontsize=13, fontweight="bold", color="white")
    fig.patch.set_facecolor("#1a1a2e")
    axes_flat = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for i, col in enumerate(num_cols):
        ax = axes_flat[i]
        ax.set_facecolor("#16213e")
        try:
            df_before[col].dropna().plot.kde(ax=ax, color="#e74c3c", linewidth=2, label="Before")
            df_after[col].dropna().plot.kde(ax=ax, color="#2ecc71", linewidth=2, label="After")
        except Exception:
            pass
        ax.set_title(col, color="white", fontsize=9)
        ax.tick_params(colors="white")
        ax.legend(facecolor="#16213e", labelcolor="white", fontsize=7)
        for spine in ax.spines.values():
            spine.set_edgecolor("#333355")

    for j in range(len(num_cols), len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.tight_layout()
    path = save_figure(fig, "10_distribution_comparison.png", config)
    logger.info("Saved distribution comparison → %s", path)
    return path


def plot_outlier_summary(
    iqr_results: dict[str, dict[str, Any]],
    zscore_results: dict[str, dict[str, Any]],
    config: dict[str, Any],
) -> str:
    """Bar chart comparing IQR vs Z-Score outlier counts per column."""
    if not _PLOT_AVAILABLE:
        return ""
    cols = list(iqr_results.keys())
    if not cols:
        return ""

    iqr_counts = [iqr_results[c]["n_outliers"] for c in cols]
    z_counts = [zscore_results[c]["n_outliers"] for c in cols]

    x = np.arange(len(cols))
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(12, len(cols) * 0.9), 6))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")

    bars1 = ax.bar(x - width / 2, iqr_counts, width, label="IQR", color="#4C72B0", alpha=0.8)
    bars2 = ax.bar(x + width / 2, z_counts, width, label="Z-Score", color="#f0a500", alpha=0.8)

    ax.set_xlabel("Feature", color="white")
    ax.set_ylabel("Outlier Count", color="white")
    ax.set_title("Outlier Count – IQR vs Z-Score Detection", color="white",
                 fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cols, rotation=40, ha="right", color="white")
    ax.tick_params(colors="white")
    ax.legend(facecolor="#16213e", labelcolor="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333355")

    fig.tight_layout()
    path = save_figure(fig, "11_outlier_summary.png", config)
    logger.info("Saved outlier summary → %s", path)
    return path


# ──────────────────────────────────────────────────────────────
# Comparison DataFrame
# ──────────────────────────────────────────────────────────────

def build_outlier_comparison(
    iqr_results: dict[str, dict[str, Any]],
    zscore_results: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Combine IQR and Z-Score results into a single comparison table."""
    records = []
    for col in iqr_results:
        iqr = iqr_results[col]
        z = zscore_results.get(col, {})
        records.append({
            "column": col,
            "iqr_lower": round(iqr["lower_bound"], 4),
            "iqr_upper": round(iqr["upper_bound"], 4),
            "iqr_outliers": iqr["n_outliers"],
            "iqr_outlier_pct": iqr["outlier_pct"],
            "zscore_outliers": z.get("n_outliers", 0),
            "zscore_outlier_pct": z.get("outlier_pct", 0),
            "max_zscore": z.get("max_zscore", 0),
        })
    return pd.DataFrame(records).set_index("column")


# ──────────────────────────────────────────────────────────────
# Report
# ──────────────────────────────────────────────────────────────

def generate_outlier_report(
    comparison_df: pd.DataFrame, config: dict[str, Any]
) -> str:
    """Generate Markdown + CSV outlier analysis report."""
    lines = ["# 📦 Outlier Analysis Report\n\n"]

    lines.append(section("1. Detection Methods"))
    lines.append("**Method 1 – IQR:**\n```\n")
    lines.append("lower = Q1 - 1.5 * IQR\nupper = Q3 + 1.5 * IQR\n```\n\n")
    lines.append("**Method 2 – Z-Score:**\n```\n")
    lines.append("abs(zscore(column)) > 3\n```\n\n")

    lines.append(section("2. Comparison Table"))
    lines.append(comparison_df.to_markdown())
    lines.append("\n\n")

    lines.append(section("3. Treatment"))
    lines.append("**Method:** Winsorization using `numpy.clip()`\n\n")
    lines.append("Values are capped at IQR boundaries. Rows are NOT deleted.\n\n")
    lines.append("```python\ndf[col] = numpy.clip(df[col], lower_bound, upper_bound)\n```\n")

    report = "".join(lines)
    path = write_markdown_report(report, "03_outlier_report.md", config)
    write_csv_report(comparison_df, "03_outlier_comparison.csv", config)
    logger.info("Outlier report saved → %s", path)
    return path


# ──────────────────────────────────────────────────────────────
# Main entry point
# ──────────────────────────────────────────────────────────────

def run_outliers(
    df: pd.DataFrame, config: dict[str, Any]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Execute full outlier detection & treatment pipeline."""
    logger.info("═" * 60)
    logger.info("STAGE 3 – OUTLIER DETECTION & TREATMENT")
    logger.info("═" * 60)

    multiplier = config["outliers"]["iqr_multiplier"]
    threshold = config["outliers"]["zscore_threshold"]

    iqr_results = detect_outliers_iqr(df, multiplier)
    zscore_results = detect_outliers_zscore(df, threshold)
    comparison_df = build_outlier_comparison(iqr_results, zscore_results)

    logger.info("Outlier summary:\n%s", comparison_df[["iqr_outliers", "zscore_outliers"]].to_string())

    # Treatment
    df_clean = winsorize(df, iqr_results)

    # Visualizations
    plot_paths = []
    plot_paths += plot_outlier_boxplots_comparison(df, df_clean, config)
    plot_paths.append(plot_distribution_comparison(df, df_clean, config))
    plot_paths.append(plot_outlier_summary(iqr_results, zscore_results, config))

    report_path = generate_outlier_report(comparison_df, config)

    return df_clean, {
        "iqr_results": iqr_results,
        "zscore_results": zscore_results,
        "comparison_df": comparison_df,
        "plot_paths": [p for p in plot_paths if p],
        "report_path": report_path,
    }
