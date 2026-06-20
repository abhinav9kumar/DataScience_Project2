# California Housing — EDA & Feature Engineering Pipeline

<p align="center">
  <img src="assets/banner.png" alt="Project Banner" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white&style=for-the-badge" />
  <img src="https://img.shields.io/badge/Streamlit-1.28%2B-FF4B4B?logo=streamlit&logoColor=white&style=for-the-badge" />
  <img src="https://img.shields.io/badge/Plotly-6.x-3F4F75?logo=plotly&logoColor=white&style=for-the-badge" />
  <img src="https://img.shields.io/badge/Scikit--Learn-1.3%2B-F7931E?logo=scikitlearn&logoColor=white&style=for-the-badge" />
  <img src="https://img.shields.io/badge/License-MIT-2ecc71?style=for-the-badge" />
</p>

<p align="center">
  <b>An automated, config-driven, 8-stage data preprocessing pipeline with an interactive Streamlit dashboard.</b><br/>
  <sub>Built for Data Science internship evaluation · Portfolio showcase · Open-source contribution</sub>
</p>

---

## Overview

This project implements a **production-grade, end-to-end data preprocessing pipeline** that transforms the raw California Housing dataset into a clean, ML-ready dataset through 8 fully automated stages. Every decision — imputation strategy, outlier treatment method, encoding type, scaling algorithm — is **rule-based, documented, and reproducible**.

The entire pipeline is accessible through two interfaces:
- **Interactive Dashboard** (`app.py`) — Streamlit UI with live parameter tuning
- **CLI Pipeline** (`main.py`) — headless execution with auto-generated reports

---

## Problem Statement

Raw datasets are rarely suitable for machine learning. They contain **missing values**, **outliers**, **multicollinear features**, **unscaled distributions**, and **uncoded categories**. Manual preprocessing is error-prone, inconsistent, and non-reproducible.

This project solves that by building a **deterministic, config-driven pipeline** that:
1. Applies statistically justified treatment at each stage
2. Documents every decision with rationale
3. Generates visual evidence for each transformation
4. Exports a validated, ML-ready dataset

---

## Dataset

**California Housing Dataset** (scikit-learn built-in) augmented with synthetic noise.

| Property | Detail |
|---|---|
| Source | `sklearn.datasets.fetch_california_housing()` |
| Rows | 20,640 |
| Base Features | 8 numerical + 1 target (`median_house_value`) |
| Synthetic Additions | 1 categorical (`ocean_proximity`), 5 engineered features |
| Injected Missing | 3% `housing_median_age` · 10% `total_rooms` · 25% `total_bedrooms` |
| Injected Outliers | 2% extreme values in `households` |

The noise injection is intentional — it exercises all three imputation strategies and validates the outlier detection pipeline.

---

## Features

| Capability | Description |
|---|---|
| **8-Stage Pipeline** | EDA → Missing Values → Outliers → Feature Engineering → Encoding → Multicollinearity → Scaling → Validation |
| **Interactive Dashboard** | Streamlit UI with real-time parameter adjustment via sidebar sliders |
| **Dark-Themed Plotly Charts** | 15+ interactive visualisations with consistent dark aesthetic |
| **Auto-Generated Reports** | Markdown + CSV reports at every stage |
| **Config-Driven** | All thresholds centralised in `config.yaml` — zero hardcoded values |
| **Modular Architecture** | Each stage is an independent, importable Python module |
| **Dual Interface** | Dashboard (`app.py`) + CLI (`main.py`) |
| **Export Ready** | Final dataset exported as CSV + XLSX |

---

## Project Structure

```
DataScience_Project1/
│
├── app.py                        # Streamlit interactive dashboard
├── main.py                       # CLI pipeline runner
├── config.yaml                   # Central configuration (all thresholds)
├── requirements.txt              # Python dependencies
├── run.bat                       # Windows one-click setup + launch
├── LICENSE                       # MIT License
│
├── src/                          # Pipeline modules
│   ├── __init__.py
│   ├── eda.py                    # Stage 1: Exploratory Data Analysis
│   ├── missing_values.py         # Stage 2: Missing Value Treatment
│   ├── outliers.py               # Stage 3: Outlier Detection & Winsorization
│   ├── feature_engineering.py    # Stage 4: Feature Creation & Validation
│   ├── encoding.py               # Stage 5: One-Hot & Label Encoding
│   ├── multicollinearity.py      # Stage 6: Correlation Analysis & Reduction
│   ├── scaling.py                # Stage 7: Standard & MinMax Scaling
│   ├── validation.py             # Stage 8: 7-Point Quality Validation
│   └── utils.py                  # Shared: logger, config loader, I/O helpers
│
├── docs/                         # Project documentation
│   ├── Introduction.md
│   ├── Architecture.md
│   ├── Workflow.md
│   ├── Modules.md
│   ├── Installation.md
│   └── Usage.md
│
├── assets/                       # Screenshots & media
│   └── screenshots/
│       ├── dashboard_home.png
│       ├── eda_analysis.png
│       ├── missing_values.png
│       ├── outlier_detection.png
│       ├── feature_engineering.png
│       ├── correlation_heatmap.png
│       ├── scaling_report.png
│       └── validation_dashboard.png
│
├── notebooks/
│   └── complete_analysis.ipynb   # Jupyter walkthrough
│
└── outputs/                      # Auto-generated (gitignored)
    ├── plots/                    # PNG visualisations
    ├── reports/                  # Markdown & CSV reports
    └── final_dataset/            # housing_cleaned.csv / .xlsx
```

---

## Installation

### Prerequisites
- Python 3.11 or higher
- pip package manager

### Setup

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/DataScience_Project1.git
cd DataScience_Project1

# Install dependencies
pip install -r requirements.txt
```

### Windows One-Click Setup

```bash
# Double-click or run:
run.bat
```

This installs dependencies and launches the dashboard automatically.

---

## Usage

### Interactive Dashboard (Recommended)

```bash
python -m streamlit run app.py
```

Opens at **http://localhost:8501** with:
- Sidebar controls for every pipeline parameter
- Toggle individual stages on/off
- Live interactive Plotly charts
- CSV/XLSX export buttons

### CLI Pipeline

```bash
python main.py
```

Runs all 8 stages headlessly. Outputs:
- `outputs/plots/` — 19+ PNG visualisations
- `outputs/reports/` — 8 Markdown + CSV reports
- `outputs/final_dataset/` — cleaned CSV + XLSX

---

## Pipeline Stages

### Stage 1 — Exploratory Data Analysis
Dataset overview, numerical/categorical statistics, distributions, boxplots, correlation heatmap.

### Stage 2 — Missing Value Treatment
| Missing % | Strategy | Justification |
|---|---|---|
| < 5% | Drop rows | Minimal data loss; preserves distribution integrity |
| 5–20% (numerical) | Median Imputation | Robust to outliers; preserves central tendency |
| 5–20% (categorical) | Mode Imputation | Most frequent value maintains class balance |
| > 20% | KNNImputer (k=5) | Leverages feature correlations for accurate reconstruction |

### Stage 3 — Outlier Detection & Treatment
- **Detection**: IQR method (`Q1 − 1.5×IQR` to `Q3 + 1.5×IQR`) + Z-Score (`|z| > 3`)
- **Treatment**: Winsorization via `numpy.clip()` — caps at boundaries, zero row deletion

### Stage 4 — Feature Engineering
| Feature | Formula | Rationale |
|---|---|---|
| `rooms_per_household` | `total_rooms / households` | Spaciousness proxy |
| `bedrooms_per_room` | `total_bedrooms / total_rooms` | Room diversity indicator |
| `population_per_household` | `population / households` | Crowding/density proxy |
| `income_category` | `pd.cut(median_income, [0,1.5,3,4.5,∞])` | Ordinal income tier |
| `log_median_income` | `log1p(median_income)` | Normalise right-skewed distribution |

### Stage 5 — Categorical Encoding
- **One-Hot Encoding** → nominal categories (no natural order)
- **Label Encoding** → ordinal categories (natural rank exists)

### Stage 6 — Multicollinearity Reduction
Pearson correlation matrix → identify pairs with `|r| > 0.80` → drop feature with lower target correlation.

### Stage 7 — Feature Scaling
- `StandardScaler` when `|skewness| ≤ 0.5` (approximately normal)
- `MinMaxScaler` when `|skewness| > 0.5` (skewed distribution)
- Target column excluded from scaling

### Stage 8 — Data Validation
7 automated quality checks: missing values, duplicates, infinite values, data type integrity, constant columns, dataset shape, target presence.

---

## Screenshots

> Replace placeholder paths with actual screenshots after running the dashboard.

| Stage | Screenshot |
|---|---|
| Dashboard Home | `assets/screenshots/dashboard_home.png` |
| EDA Analysis | `assets/screenshots/eda_analysis.png` |
| Missing Values | `assets/screenshots/missing_values.png` |
| Outlier Detection | `assets/screenshots/outlier_detection.png` |
| Feature Engineering | `assets/screenshots/feature_engineering.png` |
| Correlation Heatmap | `assets/screenshots/correlation_heatmap.png` |
| Scaling Report | `assets/screenshots/scaling_report.png` |
| Validation Dashboard | `assets/screenshots/validation_dashboard.png` |

---

## Results

| Metric | Before Pipeline | After Pipeline |
|---|---|---|
| Missing Values | 7,835 | 0 |
| Outliers (IQR) | ~2,000+ | 0 (winsorized) |
| Features | 10 | 15+ (after engineering) |
| Multicollinear Pairs | Multiple > 0.80 | All < 0.80 |
| Data Types | Mixed (object + numeric) | All numeric |
| ML-Ready | No | Yes |

---

## Configuration

All parameters in [`config.yaml`](config.yaml):

```yaml
missing_values:
  low_threshold: 0.05        # < 5%  → drop rows
  high_threshold: 0.20       # > 20% → KNNImputer
  knn_neighbors: 5

outliers:
  iqr_multiplier: 1.5
  zscore_threshold: 3.0

multicollinearity:
  correlation_threshold: 0.80

scaling:
  skewness_threshold: 0.5
```

---

## Future Improvements

- [ ] Docker containerisation for reproducible deployment
- [ ] GitHub Actions CI/CD for automated testing
- [ ] MLflow experiment tracking integration
- [ ] FastAPI REST endpoint for batch preprocessing
- [ ] DVC for data versioning
- [ ] Unit tests with pytest (target 90%+ coverage)
- [ ] Cloud deployment (Streamlit Cloud / AWS)
- [ ] Additional datasets support via config swap
- [ ] Model training stage (Stage 9)
- [ ] Monitoring dashboard for data drift detection

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11+ |
| Dashboard | Streamlit 1.28+ |
| Visualisation | Plotly 6.x |
| ML / Statistics | scikit-learn, SciPy |
| Data Processing | pandas, NumPy |
| Configuration | PyYAML |
| Export | openpyxl (Excel), CSV |

---

## Author

**Your Name**
- GitHub: [@YOUR_USERNAME](https://github.com/YOUR_USERNAME)
- LinkedIn: [Your LinkedIn](https://linkedin.com/in/YOUR_PROFILE)
- Email: your.email@example.com

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

<p align="center">
  <sub>Built with precision for Data Science portfolio showcase</sub>
</p>
