"""
encoding.py – Categorical Encoding module.

Strategy:
  - One-Hot Encoding  → nominal categories (no natural order)
  - Label Encoding    → ordinal categories (natural rank exists)

Auto-detection logic:
  - If column is of dtype 'category' AND the categories are ordered → Label Encoding
  - Otherwise → One-Hot Encoding

Documents every decision in the encoding log.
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
from sklearn.preprocessing import LabelEncoder

from src.utils import get_logger, save_figure, write_markdown_report, write_csv_report, section

warnings.filterwarnings("ignore")
logger = get_logger(__name__)

PALETTE = "cool"


# ──────────────────────────────────────────────────────────────
# Detection helpers
# ──────────────────────────────────────────────────────────────

def _is_ordinal(series: pd.Series, ordinal_columns: list[str] | None = None) -> bool:
    """Determine if a categorical column should use Label (ordinal) encoding."""
    # Explicit ordinal list from config/knowledge
    if ordinal_columns and series.name in ordinal_columns:
        return True
    # pandas Categorical with ordered flag
    if hasattr(series, "cat") and series.cat.ordered:
        return True
    return False


def detect_encoding_strategy(
    df: pd.DataFrame, ordinal_columns: list[str] | None = None
) -> dict[str, str]:
    """
    Inspect all categorical columns and assign an encoding strategy.

    Returns
    -------
    strategy_map : dict mapping column_name → 'ohe' | 'label'
    """
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    strategy_map = {}
    for col in cat_cols:
        if _is_ordinal(df[col], ordinal_columns):
            strategy_map[col] = "label"
        else:
            strategy_map[col] = "ohe"
    return strategy_map


# ──────────────────────────────────────────────────────────────
# Encoding
# ──────────────────────────────────────────────────────────────

def apply_encoding(
    df: pd.DataFrame,
    strategy_map: dict[str, str],
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """
    Apply One-Hot or Label encoding based on strategy_map.

    Returns
    -------
    df_encoded : transformed DataFrame
    encoding_log : list of dicts documenting each encoding decision
    """
    df_encoded = df.copy()
    encoding_log = []

    # ── Label Encoding (ordinal) ──
    label_cols = [c for c, s in strategy_map.items() if s == "label"]
    for col in label_cols:
        if col not in df_encoded.columns:
            continue
        # Convert ordered category to int codes
        if hasattr(df_encoded[col], "cat") and df_encoded[col].cat.ordered:
            mapping = {cat: i for i, cat in enumerate(df_encoded[col].cat.categories)}
            df_encoded[col + "_encoded"] = df_encoded[col].map(mapping)
            df_encoded = df_encoded.drop(columns=[col])
            encoding_log.append({
                "column": col,
                "method": "Label Encoding (ordinal)",
                "new_columns": [col + "_encoded"],
                "mapping": str(mapping),
                "reason": "Ordered categorical — natural rank preserves information.",
            })
            logger.info("Label-encoded '%s' → %s", col, mapping)
        else:
            le = LabelEncoder()
            df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
            encoding_log.append({
                "column": col,
                "method": "Label Encoding",
                "new_columns": [col],
                "mapping": str(dict(zip(le.classes_, le.transform(le.classes_)))),
                "reason": "Marked as ordinal by configuration.",
            })
            logger.info("Label-encoded '%s'", col)

    # ── One-Hot Encoding (nominal) ──
    ohe_cols = [c for c, s in strategy_map.items() if s == "ohe" and c in df_encoded.columns]
    if ohe_cols:
        df_encoded = pd.get_dummies(df_encoded, columns=ohe_cols, drop_first=False, dtype=int)
        for col in ohe_cols:
            new_cols = [c for c in df_encoded.columns if c.startswith(f"{col}_")]
            encoding_log.append({
                "column": col,
                "method": "One-Hot Encoding",
                "new_columns": new_cols,
                "mapping": "binary indicator per category",
                "reason": "Nominal — no natural order; OHE prevents false ordinal assumption.",
            })
            logger.info("OHE '%s' → %d dummy columns", col, len(new_cols))

    return df_encoded, encoding_log


# ──────────────────────────────────────────────────────────────
# Visualizations
# ──────────────────────────────────────────────────────────────

def plot_encoding_summary(
    encoding_log: list[dict[str, Any]], config: dict[str, Any]
) -> str:
    """Bar chart showing OHE expansion: columns before vs after."""
    if not _PLOT_AVAILABLE or not encoding_log:
        return ""

    fig, ax = plt.subplots(figsize=(max(10, len(encoding_log) * 1.2), 6))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")

    cols = [r["column"] for r in encoding_log]
    n_new = [len(r["new_columns"]) for r in encoding_log]
    methods = [r["method"] for r in encoding_log]
    colors = ["#4C72B0" if "One-Hot" in m else "#f0a500" for m in methods]

    bars = ax.bar(cols, n_new, color=colors, alpha=0.8, edgecolor="none")
    ax.set_title("Encoding Output: New Columns Created per Original Column",
                 color="white", fontsize=12, fontweight="bold")
    ax.set_xlabel("Original Column", color="white")
    ax.set_ylabel("# New Columns", color="white")
    ax.tick_params(colors="white", rotation=30)
    for spine in ax.spines.values():
        spine.set_edgecolor("#333355")
    for bar, val in zip(bars, n_new):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                str(val), ha="center", va="bottom", color="white", fontsize=9)

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#4C72B0", label="One-Hot Encoding"),
        Patch(facecolor="#f0a500", label="Label Encoding"),
    ]
    ax.legend(handles=legend_elements, facecolor="#16213e", labelcolor="white")
    fig.tight_layout()

    path = save_figure(fig, "14_encoding_summary.png", config)
    logger.info("Saved encoding summary → %s", path)
    return path


# ──────────────────────────────────────────────────────────────
# Report
# ──────────────────────────────────────────────────────────────

def generate_encoding_report(
    encoding_log: list[dict[str, Any]], config: dict[str, Any]
) -> str:
    """Generate Markdown encoding report."""
    lines = ["# 🔠 Categorical Encoding Report\n\n"]

    lines.append(section("1. Strategy Rules"))
    lines.append("| Encoding Type | When Applied |\n|---|---|\n")
    lines.append("| One-Hot Encoding | Nominal categories — no natural order |\n")
    lines.append("| Label Encoding   | Ordinal categories — natural rank exists |\n\n")

    lines.append(section("2. Column-Level Decisions"))
    for i, entry in enumerate(encoding_log, 1):
        lines.append(f"### {i}. `{entry['column']}`\n")
        lines.append(f"- **Method:** {entry['method']}\n")
        lines.append(f"- **Reason:** {entry['reason']}\n")
        lines.append(f"- **Mapping/Output:** `{entry['mapping']}`\n")
        lines.append(f"- **New Columns:** {entry['new_columns']}\n\n")

    log_df = pd.DataFrame(encoding_log)
    lines.append(section("3. Summary Table"))
    lines.append(log_df[["column", "method", "reason"]].to_markdown(index=False))
    lines.append("\n")

    report = "".join(lines)
    path = write_markdown_report(report, "05_encoding_report.md", config)
    write_csv_report(log_df, "05_encoding_log.csv", config)
    logger.info("Encoding report saved → %s", path)
    return path


# ──────────────────────────────────────────────────────────────
# Main entry point
# ──────────────────────────────────────────────────────────────

def run_encoding(
    df: pd.DataFrame, config: dict[str, Any],
    ordinal_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Execute full encoding pipeline."""
    logger.info("═" * 60)
    logger.info("STAGE 5 – CATEGORICAL ENCODING")
    logger.info("═" * 60)

    strategy_map = detect_encoding_strategy(df, ordinal_columns)
    logger.info("Encoding strategies: %s", strategy_map)

    df_encoded, encoding_log = apply_encoding(df, strategy_map)

    logger.info("Encoding complete. Shape: %s → %s", df.shape, df_encoded.shape)

    plot_paths = [plot_encoding_summary(encoding_log, config)]
    report_path = generate_encoding_report(encoding_log, config)

    return df_encoded, {
        "strategy_map": strategy_map,
        "encoding_log": encoding_log,
        "plot_paths": [p for p in plot_paths if p],
        "report_path": report_path,
    }
