#!/usr/bin/env python3
"""
main.py – DataScience Project 1: Advanced EDA & Feature Engineering
======================================================================
Entry point that orchestrates the complete 11-stage ML data preparation
pipeline from raw dataset ingestion to final ML-ready export.

Run:
    python main.py

All outputs are written to:
    outputs/plots/         – visualizations
    outputs/reports/       – markdown and CSV reports
    outputs/final_dataset/ – cleaned CSV and XLSX
    data/processed/        – intermediate snapshots
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

# ── Ensure project root is in path ──
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing

from src.utils import get_logger, load_config, ensure_dirs, write_markdown_report
from src.eda import run_eda
from src.missing_values import run_missing_values
from src.outliers import run_outliers
from src.feature_engineering import run_feature_engineering
from src.encoding import run_encoding
from src.multicollinearity import run_multicollinearity
from src.scaling import run_scaling
from src.validation import run_validation


# ──────────────────────────────────────────────────────────────
# Dataset builder
# ──────────────────────────────────────────────────────────────

def build_raw_dataset(config: dict, logger) -> pd.DataFrame:
    """
    Load California Housing dataset from sklearn and inject realistic noise:
      - Missing values at varied rates (to exercise all 3 decision branches)
      - Outliers for Winsorization testing
      - A synthetic 'ocean_proximity' categorical column
    Saves the raw dataset to data/raw/housing_raw.csv.
    """
    logger.info("Loading California Housing dataset …")
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame.copy()

    rng = np.random.default_rng(config["random_seed"])
    n = len(df)

    # ── Inject missing values ──
    # < 5%  → housing_median_age (drop_rows strategy)
    idx_age = rng.choice(n, size=int(n * 0.03), replace=False)
    df.loc[idx_age, "HouseAge"] = np.nan

    # 5–20% → AveRooms (median imputation strategy)
    idx_rooms = rng.choice(n, size=int(n * 0.10), replace=False)
    df.loc[idx_rooms, "AveRooms"] = np.nan

    # > 20% → AveBedrms (KNN imputation strategy)
    idx_bed = rng.choice(n, size=int(n * 0.25), replace=False)
    df.loc[idx_bed, "AveBedrms"] = np.nan

    # ── Inject outliers ──
    idx_out = rng.choice(n, size=int(n * 0.02), replace=False)
    df.loc[idx_out, "AveOccup"] = rng.uniform(50, 200, size=len(idx_out))

    # ── Add categorical column ──
    prox_choices = ["NEAR BAY", "INLAND", "<1H OCEAN", "NEAR OCEAN", "ISLAND"]
    prox_probs = [0.20, 0.35, 0.25, 0.15, 0.05]
    df["ocean_proximity"] = rng.choice(prox_choices, size=n, p=prox_probs)

    # ── Rename to snake_case ──
    rename_map = {
        "MedInc": "median_income",
        "HouseAge": "housing_median_age",
        "AveRooms": "total_rooms",
        "AveBedrms": "total_bedrooms",
        "Population": "population",
        "AveOccup": "households",
        "Latitude": "latitude",
        "Longitude": "longitude",
        "MedHouseVal": "median_house_value",
    }
    df.rename(columns=rename_map, inplace=True)

    # Scale target to approximate real USD (×100,000)
    df["median_house_value"] = df["median_house_value"] * 100_000

    # Remove any negative values from injected noise
    for col in df.select_dtypes(include=np.number).columns:
        if col != "longitude":
            df[col] = df[col].clip(lower=0)

    raw_path = Path(config["paths"]["raw_data"])
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(raw_path, index=False)
    logger.info("Raw dataset saved → %s  |  Shape: %s", raw_path, df.shape)
    return df


# ──────────────────────────────────────────────────────────────
# Summary report generator
# ──────────────────────────────────────────────────────────────

def generate_final_summary(
    pipeline_log: dict,
    df_final: pd.DataFrame,
    config: dict,
    logger,
) -> str:
    """Generate the final pipeline summary report."""
    lines = [
        "# 📋 Final Pipeline Summary Report\n\n",
        f"**Project:** {config['project']['name']}  \n",
        f"**Dataset:** {config['project']['dataset']}  \n\n",
        "---\n\n",
        "## Pipeline Execution Summary\n\n",
        "| Stage | Status | Details |\n|---|---|---|\n",
    ]

    for stage, info in pipeline_log.items():
        status = info.get("status", "✅")
        details = info.get("details", "—")
        lines.append(f"| {stage} | {status} | {details} |\n")

    lines.append("\n---\n\n")
    lines.append("## Final Dataset\n\n")
    lines.append(f"- **Shape:** {df_final.shape}\n")
    lines.append(f"- **Columns:** {list(df_final.columns)}\n")
    lines.append(f"- **Memory:** {df_final.memory_usage(deep=True).sum() / 1024**2:.4f} MB\n\n")

    num_df = df_final.select_dtypes(include=np.number)
    if not num_df.empty:
        lines.append("### Numerical Column Summary\n\n")
        lines.append(num_df.describe().round(4).to_markdown())
        lines.append("\n\n")

    lines.append("---\n\n## Output Files\n\n")
    lines.append(f"- `outputs/final_dataset/housing_cleaned.csv`\n")
    lines.append(f"- `outputs/final_dataset/housing_cleaned.xlsx`\n")
    lines.append(f"- `outputs/plots/` – {len(list(Path(config['paths']['plots']).glob('*.png')))} plots\n")
    lines.append(f"- `outputs/reports/` – {len(list(Path(config['paths']['reports']).glob('*.md')))} reports\n")

    report = "".join(lines)
    path = write_markdown_report(report, "00_final_summary.md", config)
    logger.info("Final summary report saved → %s", path)
    return path


# ──────────────────────────────────────────────────────────────
# Export helpers
# ──────────────────────────────────────────────────────────────

def export_final_dataset(df: pd.DataFrame, config: dict, logger) -> None:
    """Export cleaned dataset as CSV and XLSX."""
    out_dir = Path(config["paths"]["final_dataset"])
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "housing_cleaned.csv"
    xlsx_path = out_dir / "housing_cleaned.xlsx"

    df.to_csv(csv_path, index=False)
    logger.info("Exported CSV  → %s", csv_path)

    df.to_excel(xlsx_path, index=False, engine="openpyxl")
    logger.info("Exported XLSX → %s", xlsx_path)


def save_intermediate(df: pd.DataFrame, name: str, config: dict) -> None:
    """Save an intermediate processed snapshot."""
    path = Path(config["paths"]["processed_data"]) / f"{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


# ──────────────────────────────────────────────────────────────
# Main Pipeline
# ──────────────────────────────────────────────────────────────

def main() -> None:
    t_start = time.time()
    config = load_config("config.yaml")
    logger = get_logger("main", config.get("log_level", "INFO"))

    logger.info("=" * 70)
    logger.info("  DATA SCIENCE PROJECT 1 – Advanced EDA & Feature Engineering")
    logger.info("=" * 70)

    ensure_dirs(config)
    pipeline_log: dict[str, dict] = {}

    # ──────────────────────────────
    # STAGE 0 – Load / Build Dataset
    # ──────────────────────────────
    df_raw = build_raw_dataset(config, logger)
    save_intermediate(df_raw, "00_raw", config)
    pipeline_log["0. Dataset Loading"] = {
        "status": "✅", "details": f"Shape {df_raw.shape} | synthetic noise injected"
    }

    # ──────────────────────────────
    # STAGE 1 – EDA
    # ──────────────────────────────
    eda_results = run_eda(df_raw, config)
    pipeline_log["1. EDA"] = {
        "status": "✅",
        "details": (f"{eda_results['overview']['numerical_columns']} numerical, "
                    f"{eda_results['overview']['categorical_columns']} categorical columns"),
    }

    # ──────────────────────────────
    # STAGE 2 – Missing Values
    # ──────────────────────────────
    df_mv, mv_results = run_missing_values(df_raw, config)
    save_intermediate(df_mv, "01_after_missing_treatment", config)
    pipeline_log["2. Missing Value Treatment"] = {
        "status": "✅",
        "details": f"Remaining nulls: {df_mv.isnull().sum().sum()}",
    }

    # ──────────────────────────────
    # STAGE 3 – Outliers
    # ──────────────────────────────
    df_out, out_results = run_outliers(df_mv, config)
    save_intermediate(df_out, "02_after_outlier_treatment", config)
    pipeline_log["3. Outlier Treatment"] = {
        "status": "✅",
        "details": "Winsorization applied (numpy.clip)",
    }

    # ──────────────────────────────
    # STAGE 4 – Feature Engineering
    # ──────────────────────────────
    df_feat, feat_results = run_feature_engineering(df_out, config)
    save_intermediate(df_feat, "03_after_feature_engineering", config)
    pipeline_log["4. Feature Engineering"] = {
        "status": "✅",
        "details": f"{len(feat_results['feature_log'])} features created",
    }

    # ──────────────────────────────
    # STAGE 5 – Encoding
    # ──────────────────────────────
    # Mark 'income_category' as ordinal (it's an ordered categorical)
    ordinal_cols = ["income_category"]
    df_enc, enc_results = run_encoding(df_feat, config, ordinal_columns=ordinal_cols)
    save_intermediate(df_enc, "04_after_encoding", config)
    pipeline_log["5. Categorical Encoding"] = {
        "status": "✅",
        "details": f"{len(enc_results['encoding_log'])} columns encoded",
    }

    # ──────────────────────────────
    # STAGE 6 – Multicollinearity
    # ──────────────────────────────
    df_mc, mc_results = run_multicollinearity(df_enc, config)
    save_intermediate(df_mc, "05_after_multicollinearity", config)
    pipeline_log["6. Multicollinearity Reduction"] = {
        "status": "✅",
        "details": f"{len(mc_results['features_dropped'])} features dropped: {mc_results['features_dropped']}",
    }

    # ──────────────────────────────
    # STAGE 7 – Scaling
    # ──────────────────────────────
    df_scaled, scale_results = run_scaling(df_mc, config)
    save_intermediate(df_scaled, "06_after_scaling", config)
    pipeline_log["7. Feature Scaling"] = {
        "status": "✅",
        "details": (f"{sum(1 for v in scale_results['strategy_map'].values() if v=='standard')} StandardScaler, "
                    f"{sum(1 for v in scale_results['strategy_map'].values() if v=='minmax')} MinMaxScaler"),
    }

    # ──────────────────────────────
    # STAGE 8 – Validation
    # ──────────────────────────────
    val_results = run_validation(df_scaled, config)
    pipeline_log["8. Data Validation"] = {
        "status": "✅" if val_results["all_passed"] else "⚠️",
        "details": ("All checks passed!" if val_results["all_passed"]
                    else "Some checks warned – see validation report."),
    }

    # ──────────────────────────────
    # STAGE 9 – Export
    # ──────────────────────────────
    export_final_dataset(df_scaled, config, logger)
    pipeline_log["9. Final Export"] = {
        "status": "✅",
        "details": "CSV + XLSX exported to outputs/final_dataset/",
    }

    # ──────────────────────────────
    # Final Summary Report
    # ──────────────────────────────
    generate_final_summary(pipeline_log, df_scaled, config, logger)

    elapsed = time.time() - t_start
    logger.info("=" * 70)
    logger.info("  PIPELINE COMPLETE in %.2f seconds.", elapsed)
    logger.info("  Final dataset shape: %s", df_scaled.shape)
    logger.info("  Plots  : %d files in outputs/plots/",
                len(list(Path(config["paths"]["plots"]).glob("*.png"))))
    logger.info("  Reports: %d files in outputs/reports/",
                len(list(Path(config["paths"]["reports"]).glob("*.md"))))
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
