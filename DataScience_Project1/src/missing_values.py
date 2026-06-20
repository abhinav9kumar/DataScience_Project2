"""
missing_values.py – Missing Value Detection & Treatment module.

Decision framework (from project requirements):
  • Missing < 5%   → Drop rows
  • Missing 5–20%  → Numerical: Median imputation | Categorical: Mode imputation
  • Missing > 20%  → KNNImputer(n_neighbors=5)

Outputs:
  - Missing value heatmap
  - Missing value report (Markdown + CSV)
  - Before/After comparison chart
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
from sklearn.impute import KNNImputer

from src.utils import get_logger, save_figure, write_csv_report, write_markdown_report, section

warnings.filterwarnings("ignore")
logger = get_logger(__name__)

PALETTE = "viridis"


# ──────────────────────────────────────────────────────────────
# Analysis
# ──────────────────────────────────────────────────────────────

def analyze_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Return a DataFrame summarising missing value statistics."""
    missing_count = df.isnull().sum()
    missing_pct = df.isnull().mean() * 100

    result = pd.DataFrame({
        "null_count": missing_count,
        "null_percent": missing_pct.round(2),
        "dtype": df.dtypes.astype(str),
        "is_numerical": [pd.api.types.is_numeric_dtype(df[c]) for c in df.columns],
    })
    result["strategy"] = result.apply(_decide_strategy, axis=1)
    return result[result["null_count"] > 0].sort_values("null_percent", ascending=False)


def _decide_strategy(row: pd.Series) -> str:
    pct = row["null_percent"]
    if pct < 5:
        return "drop_rows"
    elif pct <= 20:
        return "median_imputation" if row["is_numerical"] else "mode_imputation"
    else:
        return "knn_imputer"


# ──────────────────────────────────────────────────────────────
# Visualizations
# ──────────────────────────────────────────────────────────────

def plot_missing_heatmap(df: pd.DataFrame, config: dict[str, Any]) -> str:
    """Plot a heatmap of missing values across the dataset."""
    if not _PLOT_AVAILABLE:
        return ""
    cols_with_missing = df.columns[df.isnull().any()].tolist()
    if not cols_with_missing:
        logger.info("No missing values – skipping heatmap.")
        return ""

    sample = df[cols_with_missing].sample(min(500, len(df)), random_state=42) if len(df) > 500 else df[cols_with_missing]
    fig, ax = plt.subplots(figsize=(max(10, len(cols_with_missing) * 1.2), 8))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")

    sns.heatmap(
        sample.isnull(), cbar=False, cmap=["#16213e", "#f0a500"],
        yticklabels=False, ax=ax
    )
    ax.set_title("Missing Value Heatmap\n(yellow = missing)", color="white",
                 fontsize=14, fontweight="bold")
    ax.tick_params(colors="white", rotation=45)
    for spine in ax.spines.values():
        spine.set_edgecolor("#333355")
    fig.tight_layout()

    path = save_figure(fig, "06_missing_value_heatmap.png", config)
    logger.info("Saved missing heatmap → %s", path)
    return path


def plot_missing_bar(missing_df: pd.DataFrame, config: dict[str, Any]) -> str:
    """Plot a bar chart of missing % per column."""
    if not _PLOT_AVAILABLE:
        return ""
    if missing_df.empty:
        return ""

    fig, ax = plt.subplots(figsize=(max(10, len(missing_df) * 0.9), 6))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")

    colors = ["#e74c3c" if p > 20 else "#f0a500" if p > 5 else "#2ecc71"
              for p in missing_df["null_percent"]]

    bars = ax.bar(missing_df.index, missing_df["null_percent"], color=colors, edgecolor="none")
    ax.axhline(5, color="white", linestyle="--", linewidth=1, alpha=0.5, label="5% threshold")
    ax.axhline(20, color="#e74c3c", linestyle="--", linewidth=1, alpha=0.7, label="20% threshold")
    ax.set_title("Missing Values per Column (%)", color="white", fontsize=13, fontweight="bold")
    ax.set_ylabel("Missing %", color="white")
    ax.tick_params(colors="white", rotation=40)
    ax.legend(facecolor="#16213e", labelcolor="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333355")

    for bar, pct in zip(bars, missing_df["null_percent"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{pct:.1f}%", ha="center", va="bottom", color="white", fontsize=8)

    fig.tight_layout()
    path = save_figure(fig, "07_missing_bar_chart.png", config)
    logger.info("Saved missing bar chart → %s", path)
    return path


def plot_before_after_comparison(
    df_before: pd.DataFrame, df_after: pd.DataFrame,
    col: str, config: dict[str, Any]
) -> str:
    """Distribution comparison before vs after imputation for one column."""
    if not _PLOT_AVAILABLE:
        return ""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor("#1a1a2e")
    fig.suptitle(f"Before/After Imputation – {col}", color="white", fontsize=13, fontweight="bold")

    for ax, data, title, color in [
        (ax1, df_before[col].dropna(), "Before (raw)", "#e74c3c"),
        (ax2, df_after[col].dropna(), "After (imputed)", "#2ecc71"),
    ]:
        ax.set_facecolor("#16213e")
        if pd.api.types.is_numeric_dtype(data):
            data.hist(ax=ax, bins=30, color=color, alpha=0.7, edgecolor="none")
        else:
            vc = data.value_counts().head(10)
            ax.bar(range(len(vc)), vc.values, color=color, alpha=0.7)
            ax.set_xticks(range(len(vc)))
            ax.set_xticklabels(vc.index, rotation=30, fontsize=8)
        ax.set_title(title, color="white", fontsize=11)
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_edgecolor("#333355")

    fig.tight_layout()
    safe = col.replace("/", "_").replace(" ", "_")
    path = save_figure(fig, f"08_before_after_{safe}.png", config)
    return path


# ──────────────────────────────────────────────────────────────
# Treatment
# ──────────────────────────────────────────────────────────────

def treat_missing_values(
    df: pd.DataFrame, config: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """
    Apply the decision-framework missing-value treatment.

    Returns
    -------
    df_clean : treated DataFrame
    treatment_log : DataFrame documenting what was done
    plot_paths : list of saved plot paths
    """
    low_thresh = config["missing_values"]["low_threshold"]
    high_thresh = config["missing_values"]["high_threshold"]
    k = config["missing_values"]["knn_neighbors"]

    df_clean = df.copy()
    records = []
    plot_paths = []

    missing_df = analyze_missing(df)
    if missing_df.empty:
        logger.info("No missing values found – skipping treatment.")
        return df_clean, pd.DataFrame(), []

    # ── Visualisations BEFORE ──
    plot_paths.append(plot_missing_heatmap(df, config))
    plot_paths.append(plot_missing_bar(missing_df, config))

    # Separate columns by strategy
    drop_cols = missing_df[missing_df["strategy"] == "drop_rows"].index.tolist()
    median_cols = missing_df[missing_df["strategy"] == "median_imputation"].index.tolist()
    mode_cols = missing_df[missing_df["strategy"] == "mode_imputation"].index.tolist()
    knn_cols = missing_df[missing_df["strategy"] == "knn_imputer"].index.tolist()

    # Strategy 1: Drop rows (< 5%)
    if drop_cols:
        rows_before = len(df_clean)
        df_clean = df_clean.dropna(subset=drop_cols).reset_index(drop=True)
        rows_after = len(df_clean)
        logger.info("Drop strategy: removed %d rows for cols: %s",
                    rows_before - rows_after, drop_cols)
        for col in drop_cols:
            records.append({
                "column": col,
                "null_pct": missing_df.loc[col, "null_percent"],
                "strategy": "drop_rows",
                "rows_dropped": rows_before - rows_after,
            })

    # Strategy 2a: Median imputation (5–20%, numerical)
    for col in median_cols:
        median_val = df_clean[col].median()
        df_clean[col] = df_clean[col].fillna(median_val)
        logger.info("Median impute '%s' with %.4f", col, median_val)
        records.append({
            "column": col,
            "null_pct": missing_df.loc[col, "null_percent"],
            "strategy": "median_imputation",
            "imputation_value": round(median_val, 4),
        })
        plot_paths.append(plot_before_after_comparison(df, df_clean, col, config))

    # Strategy 2b: Mode imputation (5–20%, categorical)
    for col in mode_cols:
        mode_val = df_clean[col].mode()[0] if not df_clean[col].mode().empty else "Unknown"
        df_clean[col] = df_clean[col].fillna(mode_val)
        logger.info("Mode impute '%s' with '%s'", col, mode_val)
        records.append({
            "column": col,
            "null_pct": missing_df.loc[col, "null_percent"],
            "strategy": "mode_imputation",
            "imputation_value": str(mode_val),
        })
        plot_paths.append(plot_before_after_comparison(df, df_clean, col, config))

    # Strategy 3: KNNImputer (> 20%)
    if knn_cols:
        num_knn = [c for c in knn_cols if pd.api.types.is_numeric_dtype(df_clean[c])]
        cat_knn = [c for c in knn_cols if not pd.api.types.is_numeric_dtype(df_clean[c])]

        if num_knn:
            imputer = KNNImputer(n_neighbors=k)
            df_clean[num_knn] = imputer.fit_transform(df_clean[num_knn])
            logger.info("KNN imputed numerical cols: %s", num_knn)
            for col in num_knn:
                records.append({
                    "column": col,
                    "null_pct": missing_df.loc[col, "null_percent"],
                    "strategy": f"knn_imputer(k={k})",
                    "imputation_value": "KNN",
                })
                plot_paths.append(plot_before_after_comparison(df, df_clean, col, config))

        if cat_knn:
            for col in cat_knn:
                mode_val = df_clean[col].mode()[0] if not df_clean[col].mode().empty else "Unknown"
                df_clean[col] = df_clean[col].fillna(mode_val)
                records.append({
                    "column": col,
                    "null_pct": missing_df.loc[col, "null_percent"],
                    "strategy": "mode_imputation(fallback)",
                    "imputation_value": str(mode_val),
                })

    treatment_log = pd.DataFrame(records)
    logger.info("Missing value treatment complete. Remaining nulls: %d",
                df_clean.isnull().sum().sum())
    return df_clean, treatment_log, [p for p in plot_paths if p]


# ──────────────────────────────────────────────────────────────
# Report
# ──────────────────────────────────────────────────────────────

def generate_missing_report(
    missing_df: pd.DataFrame,
    treatment_log: pd.DataFrame,
    config: dict[str, Any],
) -> str:
    """Generate Markdown + CSV missing value report."""
    lines = ["# 🔍 Missing Value Report\n\n"]

    lines.append(section("1. Missing Value Analysis (Before Treatment)"))
    if missing_df.empty:
        lines.append("✅ No missing values detected in the dataset.\n")
    else:
        lines.append(missing_df.to_markdown())
        lines.append("\n")

    lines.append(section("2. Treatment Log"))
    if treatment_log.empty:
        lines.append("No treatment applied.\n")
    else:
        lines.append(treatment_log.to_markdown(index=False))
        lines.append("\n")

    lines.append(section("3. Strategy Rules Applied"))
    lines.append("| Condition | Strategy |\n|---|---|\n")
    lines.append("| Missing < 5% | Drop rows |\n")
    lines.append("| Missing 5–20% (numerical) | Median Imputation |\n")
    lines.append("| Missing 5–20% (categorical) | Mode Imputation |\n")
    lines.append("| Missing > 20% | KNNImputer(n_neighbors=5) |\n\n")

    report = "".join(lines)
    path = write_markdown_report(report, "02_missing_value_report.md", config)
    if not treatment_log.empty:
        write_csv_report(treatment_log, "02_missing_value_log.csv", config)
    logger.info("Missing value report saved → %s", path)
    return path


# ──────────────────────────────────────────────────────────────
# Main entry point
# ──────────────────────────────────────────────────────────────

def run_missing_values(
    df: pd.DataFrame, config: dict[str, Any]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Execute missing-value treatment pipeline."""
    logger.info("═" * 60)
    logger.info("STAGE 2 – MISSING VALUE TREATMENT")
    logger.info("═" * 60)

    missing_df = analyze_missing(df)
    df_clean, treatment_log, plot_paths = treat_missing_values(df, config)
    report_path = generate_missing_report(missing_df, treatment_log, config)

    return df_clean, {
        "missing_analysis": missing_df,
        "treatment_log": treatment_log,
        "plot_paths": plot_paths,
        "report_path": report_path,
    }
