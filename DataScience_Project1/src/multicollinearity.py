"""
multicollinearity.py – Correlation Analysis & Multicollinearity Reduction module.

Methodology:
  1. Compute Pearson correlation matrix for all numerical features.
  2. Identify feature pairs where |corr| > 0.80.
  3. For each highly correlated pair, compare correlation with target variable.
  4. Drop the feature with LOWER absolute correlation to target.
  5. Document every decision.

Outputs:
  - Correlation heatmap (before)
  - Correlation heatmap (after)
  - Multicollinearity report (Markdown + CSV)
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

from src.utils import get_logger, save_figure, write_markdown_report, write_csv_report, section

warnings.filterwarnings("ignore")
logger = get_logger(__name__)


# ──────────────────────────────────────────────────────────────
# Correlation Analysis
# ──────────────────────────────────────────────────────────────

def compute_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Pearson correlation matrix for numerical columns."""
    num_df = df.select_dtypes(include=np.number)
    return num_df.corr(method="pearson")


def find_high_correlations(
    corr_matrix: pd.DataFrame, threshold: float = 0.80
) -> pd.DataFrame:
    """
    Find feature pairs with |correlation| > threshold.

    Returns
    -------
    DataFrame with columns: feature_a, feature_b, correlation
    """
    upper = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape, dtype=bool), k=1)
    )
    pairs = []
    for col in upper.columns:
        for row in upper.index:
            val = upper.loc[row, col]
            if pd.notna(val) and abs(val) > threshold:
                pairs.append({
                    "feature_a": row,
                    "feature_b": col,
                    "correlation": round(val, 4),
                    "abs_correlation": round(abs(val), 4),
                })
    return pd.DataFrame(pairs).sort_values("abs_correlation", ascending=False) if pairs else pd.DataFrame()


# ──────────────────────────────────────────────────────────────
# Reduction
# ──────────────────────────────────────────────────────────────

def select_features_to_drop(
    high_corr_df: pd.DataFrame,
    corr_matrix: pd.DataFrame,
    target_col: str,
) -> tuple[list[str], list[dict[str, Any]]]:
    """
    Determine which features to drop from highly-correlated pairs.

    For each pair (A, B):
      - Compare |corr(A, target)| vs |corr(B, target)|
      - Drop whichever has LOWER absolute correlation with target.

    Returns
    -------
    to_drop : list of column names to remove
    decision_log : list of dicts documenting each decision
    """
    if high_corr_df.empty or target_col not in corr_matrix.index:
        return [], []

    target_corrs = corr_matrix[target_col].abs() if target_col in corr_matrix.columns else pd.Series(dtype=float)
    to_drop: set[str] = set()
    decision_log: list[dict[str, Any]] = []

    for _, row in high_corr_df.iterrows():
        a, b = row["feature_a"], row["feature_b"]
        if a == target_col or b == target_col:
            continue
        if a in to_drop or b in to_drop:
            continue

        corr_a = target_corrs.get(a, 0.0)
        corr_b = target_corrs.get(b, 0.0)

        if corr_a >= corr_b:
            dropped, kept = b, a
        else:
            dropped, kept = a, b

        to_drop.add(dropped)
        decision_log.append({
            "feature_a": a,
            "feature_b": b,
            "pair_correlation": row["correlation"],
            "corr_a_target": round(corr_a, 4),
            "corr_b_target": round(corr_b, 4),
            "kept": kept,
            "dropped": dropped,
            "reason": (f"'{kept}' has higher absolute correlation ({max(corr_a, corr_b):.4f}) "
                       f"with target than '{dropped}' ({min(corr_a, corr_b):.4f})."),
        })
        logger.info("Multicollinearity: drop '%s', keep '%s' (pair corr=%.4f)",
                    dropped, kept, row["correlation"])

    return list(to_drop), decision_log


def drop_multicollinear_features(
    df: pd.DataFrame, to_drop: list[str]
) -> pd.DataFrame:
    """Remove identified multicollinear columns from DataFrame."""
    valid_drop = [c for c in to_drop if c in df.columns]
    if valid_drop:
        df = df.drop(columns=valid_drop)
        logger.info("Dropped %d multicollinear features: %s", len(valid_drop), valid_drop)
    return df


# ──────────────────────────────────────────────────────────────
# Visualizations
# ──────────────────────────────────────────────────────────────

def plot_heatmap(
    df: pd.DataFrame, config: dict[str, Any], suffix: str, file_num: str = "15"
) -> str:
    """Plot correlation heatmap."""
    if not _PLOT_AVAILABLE:
        return ""
    num_df = df.select_dtypes(include=np.number)
    if num_df.shape[1] < 2:
        return ""

    corr = num_df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    size = max(10, len(corr.columns))

    fig, ax = plt.subplots(figsize=(size, size - 1))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")

    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap="RdYlGn",
        center=0, linewidths=0.4, linecolor="#222244",
        annot_kws={"size": 7}, ax=ax,
        cbar_kws={"shrink": 0.7},
        vmin=-1, vmax=1,
    )
    ax.set_title(f"Correlation Heatmap – {suffix}", color="white",
                 fontsize=14, fontweight="bold", pad=20)
    ax.tick_params(colors="white", rotation=45, labelsize=8)
    fig.tight_layout()

    fname = f"{file_num}_correlation_{suffix.replace(' ', '_').lower()}.png"
    path = save_figure(fig, fname, config)
    logger.info("Saved heatmap (%s) → %s", suffix, path)
    return path


def plot_high_corr_pairs(
    high_corr_df: pd.DataFrame, config: dict[str, Any]
) -> str:
    """Horizontal bar chart of highly correlated feature pairs."""
    if not _PLOT_AVAILABLE or high_corr_df.empty:
        return ""

    fig, ax = plt.subplots(figsize=(10, max(4, len(high_corr_df) * 0.6)))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")

    labels = [f"{r.feature_a} ↔ {r.feature_b}" for r in high_corr_df.itertuples()]
    vals = high_corr_df["abs_correlation"].values
    colors = ["#e74c3c" if v > 0.9 else "#f0a500" for v in vals]

    ax.barh(labels, vals, color=colors, alpha=0.8)
    ax.axvline(0.80, color="white", linestyle="--", linewidth=1, alpha=0.5, label="Threshold (0.80)")
    ax.set_xlim(0, 1)
    ax.set_xlabel("|Pearson Correlation|", color="white")
    ax.set_title("Highly Correlated Feature Pairs (|corr| > 0.80)",
                 color="white", fontsize=12, fontweight="bold")
    ax.tick_params(colors="white")
    ax.legend(facecolor="#16213e", labelcolor="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333355")

    for i, (label, val) in enumerate(zip(labels, vals)):
        ax.text(val + 0.01, i, f"{val:.4f}", va="center", color="white", fontsize=8)

    fig.tight_layout()
    path = save_figure(fig, "16_high_corr_pairs.png", config)
    logger.info("Saved high correlation pairs chart → %s", path)
    return path


# ──────────────────────────────────────────────────────────────
# Report
# ──────────────────────────────────────────────────────────────

def generate_multicollinearity_report(
    high_corr_df: pd.DataFrame,
    decision_log: list[dict[str, Any]],
    to_drop: list[str],
    config: dict[str, Any],
) -> str:
    """Generate Markdown + CSV multicollinearity report."""
    lines = ["# 🔗 Correlation & Multicollinearity Report\n\n"]

    lines.append(section("1. Methodology"))
    lines.append("Threshold: **|Pearson correlation| > 0.80**\n\n")
    lines.append("For each highly correlated pair:\n")
    lines.append("1. Compare |correlation(A, target)| vs |correlation(B, target)|\n")
    lines.append("2. Keep the feature with higher absolute target correlation.\n")
    lines.append("3. Drop the weaker predictor.\n\n")

    lines.append(section("2. Highly Correlated Pairs Found"))
    if high_corr_df.empty:
        lines.append("✅ No pairs with |correlation| > 0.80 found.\n")
    else:
        lines.append(high_corr_df.to_markdown(index=False))
        lines.append("\n")

    lines.append(section("3. Drop Decisions"))
    if not decision_log:
        lines.append("No features dropped.\n")
    else:
        decision_df = pd.DataFrame(decision_log)
        lines.append(decision_df.to_markdown(index=False))
        lines.append("\n")
        lines.append(f"\n**Total features dropped:** {len(to_drop)}\n")
        lines.append(f"**Features dropped:** `{', '.join(to_drop)}`\n")

    report = "".join(lines)
    path = write_markdown_report(report, "06_multicollinearity_report.md", config)
    if decision_log:
        write_csv_report(pd.DataFrame(decision_log), "06_drop_decisions.csv", config)
    logger.info("Multicollinearity report saved → %s", path)
    return path


# ──────────────────────────────────────────────────────────────
# Main entry point
# ──────────────────────────────────────────────────────────────

def run_multicollinearity(
    df: pd.DataFrame, config: dict[str, Any]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Execute full multicollinearity analysis and reduction pipeline."""
    logger.info("═" * 60)
    logger.info("STAGE 6 – MULTICOLLINEARITY ANALYSIS & REDUCTION")
    logger.info("═" * 60)

    threshold = config["multicollinearity"]["correlation_threshold"]
    target_col = config["multicollinearity"]["target_column"]

    corr_before = compute_correlation_matrix(df)
    high_corr_df = find_high_correlations(corr_before, threshold)

    logger.info("High-correlation pairs found: %d", len(high_corr_df))

    to_drop, decision_log = select_features_to_drop(high_corr_df, corr_before, target_col)
    df_clean = drop_multicollinear_features(df, to_drop)

    corr_after = compute_correlation_matrix(df_clean)

    plot_paths = [
        plot_heatmap(df, config, suffix="Before Reduction", file_num="15a"),
        plot_heatmap(df_clean, config, suffix="After Reduction", file_num="15b"),
        plot_high_corr_pairs(high_corr_df, config),
    ]
    report_path = generate_multicollinearity_report(high_corr_df, decision_log, to_drop, config)

    logger.info("Shape before: %s → after: %s", df.shape, df_clean.shape)
    return df_clean, {
        "high_corr_df": high_corr_df,
        "decision_log": decision_log,
        "features_dropped": to_drop,
        "plot_paths": [p for p in plot_paths if p],
        "report_path": report_path,
    }
