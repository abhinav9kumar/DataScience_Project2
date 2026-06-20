"""
eda.py – Comprehensive Exploratory Data Analysis module.

Performs:
  - Dataset overview (shape, dtypes, memory, nulls, duplicates)
  - Numerical statistics (mean, median, mode, variance, std, skewness, kurtosis)
  - Categorical statistics (unique counts, top frequencies)
  - Visualizations: histograms, KDE, boxplots, countplots, pairplot, heatmap
  - Exports EDA report as Markdown + CSV
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

try:
    import matplotlib
    matplotlib.use("Agg")  # non-interactive backend – must set BEFORE importing pyplot
    import matplotlib.pyplot as plt
    import seaborn as sns
    _PLOT_AVAILABLE = True
except ImportError:  # Python 3.14 – no wheel yet
    plt = None  # type: ignore
    sns = None  # type: ignore
    _PLOT_AVAILABLE = False

import numpy as np
import pandas as pd
from scipy import stats

from src.utils import get_logger, save_figure, write_csv_report, write_markdown_report, section

warnings.filterwarnings("ignore")

logger = get_logger(__name__)

if _PLOT_AVAILABLE:
    logger.debug("matplotlib/seaborn available – plots enabled.")
else:
    logger.warning("matplotlib/seaborn NOT available (Python 3.14?). Plots will be skipped.")

# ──────────────────────────────────────────────────────────────
# Color palette / style
# ──────────────────────────────────────────────────────────────
PALETTE = "viridis"
ACCENT = "#4C72B0"
if _PLOT_AVAILABLE:
    sns.set_theme(style="darkgrid", palette=PALETTE)


# ──────────────────────────────────────────────────────────────
# Dataset Overview
# ──────────────────────────────────────────────────────────────

def dataset_overview(df: pd.DataFrame) -> dict[str, Any]:
    """Collect high-level dataset statistics."""
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

    overview = {
        "shape": df.shape,
        "total_rows": df.shape[0],
        "total_columns": df.shape[1],
        "numerical_columns": len(num_cols),
        "categorical_columns": len(cat_cols),
        "memory_usage_MB": round(df.memory_usage(deep=True).sum() / 1024**2, 4),
        "null_counts": df.isnull().sum().to_dict(),
        "null_percent": (df.isnull().mean() * 100).round(2).to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "dtypes": df.dtypes.astype(str).to_dict(),
    }
    return overview


# ──────────────────────────────────────────────────────────────
# Numerical Statistics
# ──────────────────────────────────────────────────────────────

def numerical_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Return extended descriptive stats for numerical columns."""
    num_df = df.select_dtypes(include=np.number)
    if num_df.empty:
        return pd.DataFrame()

    stats_df = num_df.describe().T
    stats_df["variance"] = num_df.var()
    stats_df["skewness"] = num_df.skew()
    stats_df["kurtosis"] = num_df.kurtosis()
    stats_df["median"] = num_df.median()
    stats_df["mode"] = num_df.mode().iloc[0]
    stats_df["null_count"] = num_df.isnull().sum()
    stats_df["null_percent"] = (num_df.isnull().mean() * 100).round(2)
    return stats_df.round(4)


# ──────────────────────────────────────────────────────────────
# Categorical Statistics
# ──────────────────────────────────────────────────────────────

def categorical_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Return frequency statistics for categorical columns."""
    cat_df = df.select_dtypes(include=["object", "category"])
    if cat_df.empty:
        return pd.DataFrame()

    records = []
    for col in cat_df.columns:
        vc = cat_df[col].value_counts()
        records.append({
            "column": col,
            "unique_values": cat_df[col].nunique(),
            "top_category": vc.index[0] if len(vc) > 0 else "N/A",
            "top_frequency": int(vc.iloc[0]) if len(vc) > 0 else 0,
            "top_percent": round(vc.iloc[0] / len(cat_df) * 100, 2) if len(vc) > 0 else 0,
            "null_count": cat_df[col].isnull().sum(),
        })
    return pd.DataFrame(records).set_index("column")


# ──────────────────────────────────────────────────────────────
# Visualizations
# ──────────────────────────────────────────────────────────────

def plot_histograms(df: pd.DataFrame, config: dict[str, Any]) -> list[str]:
    """Plot histograms + KDE for all numerical columns."""
    if not _PLOT_AVAILABLE:
        return []
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    if not num_cols:
        return []

    n_cols = 3
    n_rows = int(np.ceil(len(num_cols) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 4 * n_rows))
    fig.suptitle("Histograms & KDE – Numerical Features", fontsize=16, fontweight="bold", y=1.01)
    fig.patch.set_facecolor("#1a1a2e")

    axes_flat = axes.flatten() if hasattr(axes, "flatten") else [axes]
    for i, col in enumerate(num_cols):
        ax = axes_flat[i]
        data = df[col].dropna()
        ax.set_facecolor("#16213e")
        data.hist(ax=ax, bins=40, color=ACCENT, alpha=0.6, density=True, edgecolor="none")
        try:
            data.plot.kde(ax=ax, color="#f0a500", linewidth=2)
        except Exception:
            pass
        ax.set_title(col, color="white", fontsize=10)
        ax.tick_params(colors="white")
        ax.set_xlabel("")
        for spine in ax.spines.values():
            spine.set_edgecolor("#333355")

    # Hide unused subplots
    for j in range(len(num_cols), len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.tight_layout()
    path = save_figure(fig, "01_histograms_kde.png", config)
    logger.info("Saved histogram plot → %s", path)
    return [path]


def plot_boxplots(df: pd.DataFrame, config: dict[str, Any], suffix: str = "before") -> list[str]:
    """Plot boxplots for all numerical columns."""
    if not _PLOT_AVAILABLE:
        return []
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    if not num_cols:
        return []

    n_cols = 3
    n_rows = int(np.ceil(len(num_cols) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 4 * n_rows))
    fig.suptitle(f"Boxplots ({suffix}) – Numerical Features", fontsize=16, fontweight="bold")
    fig.patch.set_facecolor("#1a1a2e")

    axes_flat = axes.flatten() if hasattr(axes, "flatten") else [axes]
    colors = sns.color_palette(PALETTE, len(num_cols))

    for i, col in enumerate(num_cols):
        ax = axes_flat[i]
        ax.set_facecolor("#16213e")
        data = df[[col]].dropna()
        bp = ax.boxplot(data[col], patch_artist=True, notch=False,
                        boxprops=dict(facecolor=colors[i % len(colors)], alpha=0.7),
                        medianprops=dict(color="#f0a500", linewidth=2),
                        whiskerprops=dict(color="white"),
                        capprops=dict(color="white"),
                        flierprops=dict(marker="o", color="red", markersize=3, alpha=0.5))
        ax.set_title(col, color="white", fontsize=10)
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_edgecolor("#333355")

    for j in range(len(num_cols), len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.tight_layout()
    path = save_figure(fig, f"02_boxplots_{suffix}.png", config)
    logger.info("Saved boxplot (%s) → %s", suffix, path)
    return [path]


def plot_correlation_heatmap(df: pd.DataFrame, config: dict[str, Any], suffix: str = "") -> str:
    """Plot correlation heatmap for numerical features."""
    if not _PLOT_AVAILABLE:
        return ""
    num_df = df.select_dtypes(include=np.number)
    if num_df.shape[1] < 2:
        return ""

    corr = num_df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))

    fig, ax = plt.subplots(figsize=(max(10, len(corr.columns)), max(8, len(corr.columns) - 1)))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")

    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
        center=0, linewidths=0.5, linecolor="#333355",
        annot_kws={"size": 8}, ax=ax,
        cbar_kws={"shrink": 0.8},
    )
    title = f"Correlation Heatmap{' – ' + suffix if suffix else ''}"
    ax.set_title(title, color="white", fontsize=14, fontweight="bold", pad=20)
    ax.tick_params(colors="white", rotation=45)
    fig.tight_layout()

    fname = f"03_correlation_heatmap{'_' + suffix if suffix else ''}.png"
    path = save_figure(fig, fname, config)
    logger.info("Saved correlation heatmap → %s", path)
    return path


def plot_countplots(df: pd.DataFrame, config: dict[str, Any]) -> list[str]:
    """Plot count plots for categorical columns."""
    if not _PLOT_AVAILABLE:
        return []
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    if not cat_cols:
        return []

    paths = []
    for col in cat_cols:
        fig, ax = plt.subplots(figsize=(10, 5))
        fig.patch.set_facecolor("#1a1a2e")
        ax.set_facecolor("#16213e")

        order = df[col].value_counts().index
        sns.countplot(data=df, x=col, order=order, palette=PALETTE, ax=ax)
        ax.set_title(f"Count Plot – {col}", color="white", fontsize=13, fontweight="bold")
        ax.set_xlabel(col, color="white")
        ax.set_ylabel("Count", color="white")
        ax.tick_params(colors="white", rotation=30)
        for spine in ax.spines.values():
            spine.set_edgecolor("#333355")
        for p in ax.patches:
            ax.annotate(f"{int(p.get_height()):,}",
                        (p.get_x() + p.get_width() / 2, p.get_height()),
                        ha="center", va="bottom", color="white", fontsize=9)
        fig.tight_layout()
        fname = f"04_countplot_{col}.png"
        path = save_figure(fig, fname, config)
        paths.append(path)
        logger.info("Saved count plot (%s) → %s", col, path)
    return paths


def plot_pairplot(df: pd.DataFrame, config: dict[str, Any], max_cols: int = 6) -> str:
    """Plot pairplot for a subset of numerical columns."""
    if not _PLOT_AVAILABLE:
        return ""
    num_cols = df.select_dtypes(include=np.number).columns.tolist()[:max_cols]
    if len(num_cols) < 2:
        return ""

    g = sns.pairplot(df[num_cols].dropna(), diag_kind="kde",
                     plot_kws={"alpha": 0.4, "color": ACCENT},
                     diag_kws={"color": "#f0a500"})
    g.figure.suptitle("Pairplot – Numerical Features", y=1.02, fontsize=14, fontweight="bold")
    g.figure.patch.set_facecolor("#1a1a2e")
    path = save_figure(g.figure, "05_pairplot.png", config)
    logger.info("Saved pairplot → %s", path)
    return path


# ──────────────────────────────────────────────────────────────
# Report Generation
# ──────────────────────────────────────────────────────────────

def generate_eda_report(
    df: pd.DataFrame,
    overview: dict[str, Any],
    num_stats: pd.DataFrame,
    cat_stats: pd.DataFrame,
    config: dict[str, Any],
) -> str:
    """Generate and save a Markdown EDA report."""
    lines = []
    lines.append("# 📊 EDA Report – Data Science Project 1\n")
    lines.append(f"**Project:** {config['project']['name']}  \n")
    lines.append(f"**Dataset:** {config['project']['dataset']}  \n\n")

    lines.append(section("1. Dataset Overview"))
    lines.append(f"| Property | Value |\n|---|---|\n")
    lines.append(f"| Shape | {overview['shape']} |\n")
    lines.append(f"| Total Rows | {overview['total_rows']:,} |\n")
    lines.append(f"| Total Columns | {overview['total_columns']} |\n")
    lines.append(f"| Numerical Columns | {overview['numerical_columns']} |\n")
    lines.append(f"| Categorical Columns | {overview['categorical_columns']} |\n")
    lines.append(f"| Memory Usage (MB) | {overview['memory_usage_MB']} |\n")
    lines.append(f"| Duplicate Rows | {overview['duplicate_rows']} |\n\n")

    lines.append(section("2. Missing Value Summary"))
    lines.append("| Column | Null Count | Null % |\n|---|---|---|\n")
    for col, cnt in overview["null_counts"].items():
        pct = overview["null_percent"][col]
        lines.append(f"| {col} | {cnt} | {pct}% |\n")

    lines.append(section("3. Data Types"))
    lines.append("| Column | Type |\n|---|---|\n")
    for col, dtype in overview["dtypes"].items():
        lines.append(f"| {col} | {dtype} |\n")

    lines.append(section("4. Numerical Statistics"))
    if not num_stats.empty:
        lines.append(num_stats.to_markdown())
        lines.append("\n")

    lines.append(section("5. Categorical Statistics"))
    if not cat_stats.empty:
        lines.append(cat_stats.to_markdown())
        lines.append("\n")

    lines.append(section("6. Key Insights"))
    # Auto-generate insights
    if not num_stats.empty and "skewness" in num_stats.columns:
        highly_skewed = num_stats[num_stats["skewness"].abs() > 1].index.tolist()
        if highly_skewed:
            lines.append(f"- **Highly Skewed Features** (|skew| > 1): {', '.join(highly_skewed)}\n")
    high_null = [c for c, p in overview["null_percent"].items() if p > 20]
    if high_null:
        lines.append(f"- **High Missingness (>20%)**: {', '.join(high_null)}\n")
    if overview["duplicate_rows"] > 0:
        lines.append(f"- **Duplicate Rows Detected**: {overview['duplicate_rows']}\n")

    report = "".join(lines)
    path = write_markdown_report(report, "01_eda_report.md", config)
    logger.info("EDA report saved → %s", path)

    # Also save numerical stats as CSV
    if not num_stats.empty:
        write_csv_report(num_stats, "01_eda_numerical_stats.csv", config)
    if not cat_stats.empty:
        write_csv_report(cat_stats, "01_eda_categorical_stats.csv", config)

    return path


# ──────────────────────────────────────────────────────────────
# Main entry point
# ──────────────────────────────────────────────────────────────

def run_eda(df: pd.DataFrame, config: dict[str, Any]) -> dict[str, Any]:
    """Execute full EDA pipeline and return artefact paths."""
    logger.info("═" * 60)
    logger.info("STAGE 1 – EXPLORATORY DATA ANALYSIS")
    logger.info("═" * 60)

    overview = dataset_overview(df)
    num_stats = numerical_statistics(df)
    cat_stats = categorical_statistics(df)

    # Print summary to console
    logger.info("Shape: %s", overview["shape"])
    logger.info("Duplicates: %d", overview["duplicate_rows"])
    logger.info("Memory: %.4f MB", overview["memory_usage_MB"])
    logger.info("Null counts per column:\n%s",
                pd.Series(overview["null_counts"]).to_string())

    # Plots
    plot_paths = []
    plot_paths += plot_histograms(df, config)
    plot_paths += plot_boxplots(df, config, suffix="raw")
    plot_paths.append(plot_correlation_heatmap(df, config, suffix="raw"))
    plot_paths += plot_countplots(df, config)
    plot_paths.append(plot_pairplot(df, config))

    # Report
    report_path = generate_eda_report(df, overview, num_stats, cat_stats, config)

    logger.info("EDA complete. %d plots saved.", len([p for p in plot_paths if p]))
    return {
        "overview": overview,
        "numerical_stats": num_stats,
        "categorical_stats": cat_stats,
        "plot_paths": plot_paths,
        "report_path": report_path,
    }
