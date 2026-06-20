# Project Summary Report

**California Housing — Automated EDA & Feature Engineering Pipeline**

*Submitted for: Data Science Internship Evaluation*

---

## 1. Objective

The objective of this project is to build a **production-quality, automated data preprocessing pipeline** that transforms raw, noisy data into a clean, validated, machine-learning-ready dataset. The project demonstrates competency in:

- Exploratory data analysis and statistical interpretation
- Missing value treatment with multiple strategies
- Outlier detection using complementary statistical methods
- Domain-driven feature engineering
- Categorical encoding decisions
- Multicollinearity analysis and feature selection
- Feature scaling for ML readiness
- Automated data quality validation

---

## 2. Methodology

### 2.1 Architecture

The project follows a **modular, config-driven architecture**:

- **8 independent Python modules** in `src/`, each handling one pipeline stage
- **Centralised configuration** via `config.yaml` — all thresholds are parameterised
- **Dual execution interface** — Streamlit dashboard for interactive use, CLI runner for batch processing
- **Automated reporting** — Markdown + CSV reports generated at every stage

### 2.2 Decision Framework

Every preprocessing decision follows explicit, documented rules:

| Decision Point | Rule | Justification |
|---|---|---|
| Missing < 5% | Drop rows | Minimal data loss; distribution preserved |
| Missing 5–20% (numeric) | Median imputation | Robust to outliers; preserves central tendency |
| Missing 5–20% (categorical) | Mode imputation | Maintains class balance |
| Missing > 20% | KNNImputer (k=5) | Leverages cross-feature correlations |
| Outlier detection | IQR + Z-Score | Complementary methods; IQR is distribution-agnostic, Z-Score assumes normality |
| Outlier treatment | Winsorization | Preserves sample size; no row deletion |
| Nominal categories | One-Hot Encoding | No natural order exists |
| Ordinal categories | Label Encoding | Preserves rank information |
| Feature correlation > 0.80 | Drop weaker feature | Reduces dimensionality; retains predictive power |
| Skewness ≤ 0.5 | StandardScaler | Data is approximately normal |
| Skewness > 0.5 | MinMaxScaler | Data is skewed; bounded scaling is more appropriate |

---

## 3. Modules

| # | Module | File | Responsibility |
|---|---|---|---|
| 1 | EDA | `src/eda.py` | Dataset overview, statistical summaries, visualisations |
| 2 | Missing Values | `src/missing_values.py` | 3-tier imputation strategy |
| 3 | Outliers | `src/outliers.py` | IQR + Z-Score detection, Winsorization |
| 4 | Feature Engineering | `src/feature_engineering.py` | 5 domain features: ratios, log transforms, bins |
| 5 | Encoding | `src/encoding.py` | OHE (nominal) + Label (ordinal) |
| 6 | Multicollinearity | `src/multicollinearity.py` | Pearson correlation, target-aware feature dropping |
| 7 | Scaling | `src/scaling.py` | Skewness-based StandardScaler vs MinMaxScaler |
| 8 | Validation | `src/validation.py` | 7 automated quality checks |
| — | Utilities | `src/utils.py` | Logger, config loader, I/O helpers |
| — | Dashboard | `app.py` | Interactive Streamlit UI with Plotly charts |
| — | CLI Runner | `main.py` | Headless pipeline execution |

---

## 4. Results

### 4.1 Data Transformation Summary

| Metric | Before Pipeline | After Pipeline |
|---|---|---|
| Total Missing Values | 7,835 | 0 |
| Outliers (IQR method) | ~2,000+ | 0 (winsorized) |
| Feature Count | 10 | 15+ |
| Data Types | Mixed (numeric + object) | All numeric |
| Multicollinear Pairs (|r| > 0.80) | Multiple | 0 |
| Validation Checks Passed | N/A | 7/7 |

### 4.2 Engineered Features

| Feature | Target Correlation | Business Interpretation |
|---|---|---|
| `rooms_per_household` | ~0.15 | Spaciousness increases property value |
| `bedrooms_per_room` | ~−0.25 | Fewer bedrooms relative to total rooms → premium property |
| `population_per_household` | ~−0.02 | Overcrowded areas slightly depress value |
| `log_median_income` | ~0.69 | Strongest predictor after log normalisation |
| `income_category` | — | Ordinal tier captures non-linear income effects |

### 4.3 Scaling Decisions

The pipeline automatically assigns the optimal scaler per feature:
- **StandardScaler**: features with |skewness| ≤ 0.5 (approximately Gaussian)
- **MinMaxScaler**: features with |skewness| > 0.5 (skewed distributions)

---

## 5. Business Impact

This pipeline provides measurable value in a data science workflow:

1. **Reproducibility**: Config-driven design ensures identical outputs given identical inputs — critical for regulatory and audit requirements
2. **Time Savings**: Automates 8 manual preprocessing stages that typically consume 60–80% of a data scientist's time
3. **Quality Assurance**: 7-point automated validation prevents unclean data from reaching model training
4. **Documentation**: Auto-generated reports create an audit trail that satisfies compliance and peer review requirements
5. **Reusability**: Modular architecture allows individual stages to be imported into other projects

---

## 6. Conclusion

This project demonstrates end-to-end competency in the data preprocessing lifecycle. The pipeline:

- Handles all common data quality issues systematically
- Documents every decision with statistical justification
- Provides both interactive (dashboard) and automated (CLI) execution modes
- Produces a validated, ML-ready dataset suitable for regression modelling
- Follows production engineering practices: modular code, type hints, config-driven parameters, and comprehensive logging

The final dataset is ready for supervised learning (regression on `median_house_value`) with any algorithm, including those sensitive to feature scale (SVM, KNN, neural networks) and those sensitive to multicollinearity (linear regression, logistic regression).

---

*Report Length: ~4 pages · Generated from the California Housing EDA Pipeline project*
