"""
feature_engineering.py – Automated Feature Engineering module.

For the California Housing dataset, creates:

  1. rooms_per_household     = total_rooms / households
     Rationale: Raw room count is meaningless without household context.
     More rooms per household → more spacious → likely higher value.

  2. bedrooms_per_room       = total_bedrooms / total_rooms
     Rationale: Ratio of bedrooms to total rooms indicates room diversity.
     Lower ratio suggests more living/common areas → premium housing.

  3. population_per_household = population / households
     Rationale: Density proxy. High population per household = crowded → lower value.

  4. income_category         = binned median_income (ordinal)
     Rationale: Income is a strong predictor; bucketing reveals tier effects.
     Bins: Low / Medium / High / Very High

  5. log_median_income       = log1p(median_income)
     Rationale: Highly skewed feature; log transform normalises distribution.

Each feature is validated for NaN/Inf and measured against target correlation.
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

PALETTE = "magma"


# ──────────────────────────────────────────────────────────────
# Feature Creation
# ──────────────────────────────────────────────────────────────

def create_features(
    df: pd.DataFrame, target_col: str = "median_house_value"
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """
    Create engineered features and return updated DataFrame + feature log.

    Parameters
    ----------
    df : input DataFrame (must have California Housing schema)
    target_col : target variable name for correlation measurement

    Returns
    -------
    df : DataFrame with new features added
    feature_log : list of dicts documenting each engineered feature
    """
    df = df.copy()
    feature_log = []

    # ── Feature 1: rooms_per_household ──
    if "total_rooms" in df.columns and "households" in df.columns:
        df["rooms_per_household"] = np.where(
            df["households"] == 0, np.nan,
            df["total_rooms"] / df["households"]
        )
        df["rooms_per_household"] = df["rooms_per_household"].replace([np.inf, -np.inf], np.nan)
        df["rooms_per_household"] = df["rooms_per_household"].fillna(df["rooms_per_household"].median())

        corr = (df["rooms_per_household"].corr(df[target_col])
                if target_col in df.columns else None)
        feature_log.append({
            "feature": "rooms_per_household",
            "formula": "total_rooms / households",
            "rationale": "Rooms per household measures spaciousness, a key price driver.",
            "target_correlation": round(corr, 4) if corr is not None else "N/A",
        })
        logger.info("Created feature: rooms_per_household (corr=%.4f)", corr or 0)

    # ── Feature 2: bedrooms_per_room ──
    if "total_bedrooms" in df.columns and "total_rooms" in df.columns:
        df["bedrooms_per_room"] = np.where(
            df["total_rooms"] == 0, np.nan,
            df["total_bedrooms"] / df["total_rooms"]
        )
        df["bedrooms_per_room"] = df["bedrooms_per_room"].replace([np.inf, -np.inf], np.nan)
        df["bedrooms_per_room"] = df["bedrooms_per_room"].fillna(df["bedrooms_per_room"].median())

        corr = (df["bedrooms_per_room"].corr(df[target_col])
                if target_col in df.columns else None)
        feature_log.append({
            "feature": "bedrooms_per_room",
            "formula": "total_bedrooms / total_rooms",
            "rationale": "Bedroom fraction: low ratio → more living area → premium homes.",
            "target_correlation": round(corr, 4) if corr is not None else "N/A",
        })
        logger.info("Created feature: bedrooms_per_room (corr=%.4f)", corr or 0)

    # ── Feature 3: population_per_household ──
    if "population" in df.columns and "households" in df.columns:
        df["population_per_household"] = np.where(
            df["households"] == 0, np.nan,
            df["population"] / df["households"]
        )
        df["population_per_household"] = df["population_per_household"].replace([np.inf, -np.inf], np.nan)
        df["population_per_household"] = df["population_per_household"].fillna(df["population_per_household"].median())

        corr = (df["population_per_household"].corr(df[target_col])
                if target_col in df.columns else None)
        feature_log.append({
            "feature": "population_per_household",
            "formula": "population / households",
            "rationale": "Density proxy: overcrowded areas tend to have lower house values.",
            "target_correlation": round(corr, 4) if corr is not None else "N/A",
        })
        logger.info("Created feature: population_per_household (corr=%.4f)", corr or 0)

    # ── Feature 4: income_category (ordinal bins) ──
    if "median_income" in df.columns:
        bins = [0, 1.5, 3.0, 4.5, np.inf]
        labels = ["Low", "Medium", "High", "Very High"]
        df["income_category"] = pd.cut(
            df["median_income"], bins=bins, labels=labels, right=True
        )
        feature_log.append({
            "feature": "income_category",
            "formula": "pd.cut(median_income, bins=[0,1.5,3,4.5,∞], labels=[Low,Medium,High,Very High])",
            "rationale": "Ordinal income tier reveals non-linear price effects more clearly than raw income.",
            "target_correlation": "ordinal – see boxplot",
        })
        logger.info("Created feature: income_category (ordinal binning)")

    # ── Feature 5: log_median_income ──
    if "median_income" in df.columns:
        df["log_median_income"] = np.log1p(df["median_income"])
        corr = (df["log_median_income"].corr(df[target_col])
                if target_col in df.columns else None)
        feature_log.append({
            "feature": "log_median_income",
            "formula": "log1p(median_income)",
            "rationale": "Normalises right-skewed income distribution; improves linear model fit.",
            "target_correlation": round(corr, 4) if corr is not None else "N/A",
        })
        logger.info("Created feature: log_median_income (corr=%.4f)", corr or 0)

    return df, feature_log


# ──────────────────────────────────────────────────────────────
# Visualizations
# ──────────────────────────────────────────────────────────────

def plot_engineered_features(
    df: pd.DataFrame, feature_log: list[dict[str, Any]], config: dict[str, Any]
) -> list[str]:
    """Visualise distributions of all engineered features."""
    if not _PLOT_AVAILABLE:
        return []
    new_features = [r["feature"] for r in feature_log if r["feature"] in df.columns]
    numerical_new = [f for f in new_features if pd.api.types.is_numeric_dtype(df[f])]
    categorical_new = [f for f in new_features if not pd.api.types.is_numeric_dtype(df[f])]

    paths = []

    if numerical_new:
        n_cols = min(3, len(numerical_new))
        n_rows = int(np.ceil(len(numerical_new) / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 4 * n_rows))
        fig.suptitle("Engineered Feature Distributions", fontsize=14,
                     fontweight="bold", color="white")
        fig.patch.set_facecolor("#1a1a2e")
        axes_flat = axes.flatten() if hasattr(axes, "flatten") else [axes]
        colors = sns.color_palette(PALETTE, len(numerical_new))

        for i, feat in enumerate(numerical_new):
            ax = axes_flat[i]
            ax.set_facecolor("#16213e")
            df[feat].dropna().hist(ax=ax, bins=40, color=colors[i % len(colors)],
                                   alpha=0.7, edgecolor="none")
            ax.set_title(feat, color="white", fontsize=10)
            ax.tick_params(colors="white")
            for spine in ax.spines.values():
                spine.set_edgecolor("#333355")

        for j in range(len(numerical_new), len(axes_flat)):
            axes_flat[j].set_visible(False)

        fig.tight_layout()
        path = save_figure(fig, "12_engineered_features_dist.png", config)
        paths.append(path)

    # Categorical: countplot(s)
    for feat in categorical_new:
        fig, ax = plt.subplots(figsize=(10, 5))
        fig.patch.set_facecolor("#1a1a2e")
        ax.set_facecolor("#16213e")
        sns.countplot(data=df, x=feat, palette=PALETTE, ax=ax,
                      order=df[feat].value_counts().index)
        ax.set_title(f"Engineered Feature: {feat}", color="white", fontsize=12, fontweight="bold")
        ax.set_xlabel(feat, color="white")
        ax.set_ylabel("Count", color="white")
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_edgecolor("#333355")
        fig.tight_layout()
        safe = feat.replace(" ", "_")
        path = save_figure(fig, f"12_engineered_{safe}.png", config)
        paths.append(path)

    logger.info("Engineered feature plots saved: %d files.", len(paths))
    return paths


def plot_feature_correlations(
    df: pd.DataFrame, feature_log: list[dict[str, Any]],
    target_col: str, config: dict[str, Any]
) -> str:
    """Bar chart of new features' correlation with target."""
    if not _PLOT_AVAILABLE:
        return ""
    feats = [r["feature"] for r in feature_log if r["feature"] in df.columns]
    num_feats = [f for f in feats if pd.api.types.is_numeric_dtype(df[f])
                 and target_col in df.columns]
    if not num_feats:
        return ""

    corrs = {f: df[f].corr(df[target_col]) for f in num_feats}
    corr_series = pd.Series(corrs).sort_values()

    fig, ax = plt.subplots(figsize=(10, max(4, len(corr_series) * 0.6)))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")

    colors = ["#e74c3c" if v < 0 else "#2ecc71" for v in corr_series]
    ax.barh(corr_series.index, corr_series.values, color=colors, alpha=0.8)
    ax.axvline(0, color="white", linewidth=0.8)
    ax.set_title(f"Engineered Features – Correlation with {target_col}",
                 color="white", fontsize=12, fontweight="bold")
    ax.set_xlabel("Pearson Correlation", color="white")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333355")
    fig.tight_layout()

    path = save_figure(fig, "13_feature_target_correlation.png", config)
    logger.info("Saved feature-target correlation chart → %s", path)
    return path


# ──────────────────────────────────────────────────────────────
# Report
# ──────────────────────────────────────────────────────────────

def generate_feature_report(
    feature_log: list[dict[str, Any]], config: dict[str, Any]
) -> str:
    """Generate Markdown + CSV feature engineering report."""
    lines = ["# ⚙️ Feature Engineering Report\n\n"]
    lines.append(f"**Total features created:** {len(feature_log)}\n\n")

    lines.append(section("1. Engineered Features"))
    for i, feat in enumerate(feature_log, 1):
        lines.append(f"### {i}. `{feat['feature']}`\n")
        lines.append(f"- **Formula:** `{feat['formula']}`\n")
        lines.append(f"- **Rationale:** {feat['rationale']}\n")
        lines.append(f"- **Target Correlation:** {feat['target_correlation']}\n\n")

    lines.append(section("2. Feature Log Table"))
    log_df = pd.DataFrame(feature_log)
    lines.append(log_df.to_markdown(index=False))
    lines.append("\n")

    report = "".join(lines)
    path = write_markdown_report(report, "04_feature_engineering_report.md", config)
    write_csv_report(log_df, "04_feature_engineering_log.csv", config)
    logger.info("Feature engineering report saved → %s", path)
    return path


# ──────────────────────────────────────────────────────────────
# Main entry point
# ──────────────────────────────────────────────────────────────

def run_feature_engineering(
    df: pd.DataFrame, config: dict[str, Any]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Execute full feature engineering pipeline."""
    logger.info("═" * 60)
    logger.info("STAGE 4 – FEATURE ENGINEERING")
    logger.info("═" * 60)

    target_col = config["multicollinearity"]["target_column"]
    df_new, feature_log = create_features(df, target_col)

    logger.info("Features created: %s", [f["feature"] for f in feature_log])
    logger.info("New DataFrame shape: %s", df_new.shape)

    plot_paths = plot_engineered_features(df_new, feature_log, config)
    plot_paths.append(plot_feature_correlations(df_new, feature_log, target_col, config))
    report_path = generate_feature_report(feature_log, config)

    return df_new, {
        "feature_log": feature_log,
        "plot_paths": [p for p in plot_paths if p],
        "report_path": report_path,
    }
