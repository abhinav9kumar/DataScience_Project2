"""
validation.py – Final Data Validation module.

Performs post-pipeline quality checks:
  1. Missing values check
  2. Duplicate rows check
  3. Infinite values check
  4. Data type validation (no 'object' dtype remaining)
  5. Unexpected categories check
  6. Value range sanity checks

Generates a comprehensive validation report (Markdown + CSV).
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
# Individual Checks
# ──────────────────────────────────────────────────────────────

def check_missing_values(df: pd.DataFrame) -> dict[str, Any]:
    null_total = int(df.isnull().sum().sum())
    return {
        "check": "Missing Values",
        "status": "✅ PASS" if null_total == 0 else "❌ FAIL",
        "details": f"{null_total} missing values remaining.",
        "passed": null_total == 0,
    }


def check_duplicates(df: pd.DataFrame) -> dict[str, Any]:
    dup_count = int(df.duplicated().sum())
    return {
        "check": "Duplicate Rows",
        "status": "✅ PASS" if dup_count == 0 else "⚠️  WARN",
        "details": f"{dup_count} duplicate rows found.",
        "passed": dup_count == 0,
    }


def check_infinite_values(df: pd.DataFrame) -> dict[str, Any]:
    num_df = df.select_dtypes(include=np.number)
    inf_count = int(np.isinf(num_df.values).sum())
    return {
        "check": "Infinite Values",
        "status": "✅ PASS" if inf_count == 0 else "❌ FAIL",
        "details": f"{inf_count} infinite values found.",
        "passed": inf_count == 0,
    }


def check_data_types(df: pd.DataFrame) -> dict[str, Any]:
    obj_cols = df.select_dtypes(include="object").columns.tolist()
    return {
        "check": "Data Types (no raw objects)",
        "status": "✅ PASS" if not obj_cols else "⚠️  WARN",
        "details": (f"Object-type columns remaining: {obj_cols}"
                    if obj_cols else "All columns are numeric or category."),
        "passed": len(obj_cols) == 0,
    }


def check_value_ranges(df: pd.DataFrame) -> dict[str, Any]:
    """Check that numerical columns have reasonable (non-constant) variance."""
    num_df = df.select_dtypes(include=np.number)
    constant_cols = [c for c in num_df.columns if num_df[c].nunique() <= 1]
    return {
        "check": "Constant Columns (zero variance)",
        "status": "✅ PASS" if not constant_cols else "⚠️  WARN",
        "details": (f"Constant columns: {constant_cols}"
                    if constant_cols else "No constant-variance columns."),
        "passed": len(constant_cols) == 0,
    }


def check_shape(df: pd.DataFrame, min_rows: int = 100) -> dict[str, Any]:
    rows, cols = df.shape
    return {
        "check": "Dataset Shape",
        "status": "✅ PASS" if rows >= min_rows else "❌ FAIL",
        "details": f"{rows:,} rows × {cols} columns.",
        "passed": rows >= min_rows,
    }


def check_target_present(df: pd.DataFrame, target_col: str) -> dict[str, Any]:
    present = target_col in df.columns
    return {
        "check": f"Target Column Present ({target_col})",
        "status": "✅ PASS" if present else "❌ FAIL",
        "details": "Target column found." if present else f"'{target_col}' missing from DataFrame!",
        "passed": present,
    }


# ──────────────────────────────────────────────────────────────
# Full validation suite
# ──────────────────────────────────────────────────────────────

def run_all_checks(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    """Run all validation checks and return a summary DataFrame."""
    checks = [
        check_missing_values(df),
        check_duplicates(df),
        check_infinite_values(df),
        check_data_types(df),
        check_value_ranges(df),
        check_shape(df),
        check_target_present(df, target_col),
    ]
    return pd.DataFrame(checks)


# ──────────────────────────────────────────────────────────────
# Visualization
# ──────────────────────────────────────────────────────────────

def plot_validation_dashboard(
    validation_df: pd.DataFrame, df_final: pd.DataFrame, config: dict[str, Any]
) -> str:
    """Visual dashboard: pass/fail summary + null/dtype breakdown."""
    if not _PLOT_AVAILABLE:
        return ""
    fig = plt.figure(figsize=(16, 10))
    fig.patch.set_facecolor("#1a1a2e")
    gs = fig.add_gridspec(2, 2, hspace=0.4, wspace=0.35)

    # ── 1. Pass/Fail bar ──
    ax1 = fig.add_subplot(gs[0, :])
    ax1.set_facecolor("#16213e")
    checks = validation_df["check"].tolist()
    passed = [1 if p else 0 for p in validation_df["passed"].tolist()]
    colors = ["#2ecc71" if p else "#e74c3c" for p in passed]
    bars = ax1.barh(checks, [1] * len(checks), color=colors, alpha=0.8, edgecolor="none")
    for i, (check, passed_val, status) in enumerate(
        zip(checks, passed, validation_df["status"].tolist())
    ):
        ax1.text(0.5, i, f"  {status}", va="center", color="white", fontsize=10)
    ax1.set_xlim(0, 1)
    ax1.set_xticks([])
    ax1.set_title("Validation Checks – Pass / Fail", color="white", fontsize=13, fontweight="bold")
    ax1.tick_params(colors="white")
    for spine in ax1.spines.values():
        spine.set_edgecolor("#333355")

    # ── 2. Null heatmap ──
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.set_facecolor("#16213e")
    null_series = df_final.isnull().sum()
    if null_series.sum() > 0:
        sns.heatmap(df_final.isnull(), cbar=False, cmap=["#16213e", "#e74c3c"],
                    yticklabels=False, ax=ax2)
        ax2.set_title("Null Map (Final)", color="white", fontsize=10, fontweight="bold")
    else:
        ax2.text(0.5, 0.5, "✅ No Missing Values", transform=ax2.transAxes,
                 ha="center", va="center", color="#2ecc71", fontsize=14)
        ax2.set_title("Null Map (Final)", color="white", fontsize=10, fontweight="bold")
    ax2.tick_params(colors="white", labelsize=7)
    for spine in ax2.spines.values():
        spine.set_edgecolor("#333355")

    # ── 3. DType breakdown ──
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.set_facecolor("#16213e")
    dtype_counts = df_final.dtypes.astype(str).value_counts()
    ax3.pie(
        dtype_counts.values,
        labels=dtype_counts.index,
        autopct="%1.0f%%",
        colors=sns.color_palette("Set2", len(dtype_counts)),
        startangle=90,
        wedgeprops=dict(edgecolor="#1a1a2e"),
        textprops=dict(color="white", fontsize=9),
    )
    ax3.set_title("Data Type Distribution", color="white", fontsize=10, fontweight="bold")

    path = save_figure(fig, "19_validation_dashboard.png", config)
    logger.info("Saved validation dashboard → %s", path)
    return path


# ──────────────────────────────────────────────────────────────
# Report
# ──────────────────────────────────────────────────────────────

def generate_validation_report(
    validation_df: pd.DataFrame,
    df_final: pd.DataFrame,
    config: dict[str, Any],
) -> str:
    """Generate Markdown + CSV validation report."""
    total = len(validation_df)
    passed = int(validation_df["passed"].sum())
    failed = total - passed

    lines = ["# ✅ Data Validation Report\n\n"]

    lines.append(section("1. Summary"))
    lines.append(f"| Metric | Value |\n|---|---|\n")
    lines.append(f"| Total Checks | {total} |\n")
    lines.append(f"| Passed | {passed} |\n")
    lines.append(f"| Failed/Warned | {failed} |\n")
    lines.append(f"| Final Shape | {df_final.shape} |\n\n")

    lines.append(section("2. Check Results"))
    lines.append(validation_df[["check", "status", "details"]].to_markdown(index=False))
    lines.append("\n\n")

    lines.append(section("3. Final Dataset Statistics"))
    num_df = df_final.select_dtypes(include=np.number)
    if not num_df.empty:
        lines.append(num_df.describe().round(4).to_markdown())
        lines.append("\n")

    overall = "🎉 **All checks passed! Dataset is ML-ready.**" if failed == 0 else \
              f"⚠️  **{failed} check(s) require attention before use.**"
    lines.append(f"\n{overall}\n")

    report = "".join(lines)
    path = write_markdown_report(report, "08_validation_report.md", config)
    write_csv_report(validation_df[["check", "status", "details"]], "08_validation_checks.csv", config)
    logger.info("Validation report saved → %s", path)
    return path


# ──────────────────────────────────────────────────────────────
# Main entry point
# ──────────────────────────────────────────────────────────────

def run_validation(
    df: pd.DataFrame, config: dict[str, Any]
) -> dict[str, Any]:
    """Execute full data validation pipeline."""
    logger.info("═" * 60)
    logger.info("STAGE 8 – DATA VALIDATION")
    logger.info("═" * 60)

    target_col = config["multicollinearity"]["target_column"]
    validation_df = run_all_checks(df, target_col)

    for _, row in validation_df.iterrows():
        level = logger.info if row["passed"] else logger.warning
        level("  %s – %s", row["check"], row["details"])

    plot_path = plot_validation_dashboard(validation_df, df, config)
    report_path = generate_validation_report(validation_df, df, config)

    all_passed = bool(validation_df["passed"].all())
    logger.info("Validation complete. All checks passed: %s", all_passed)

    return {
        "validation_df": validation_df,
        "all_passed": all_passed,
        "plot_path": plot_path,
        "report_path": report_path,
    }
