# Usage Guide

## Interactive Dashboard (Streamlit)

### Launch

```bash
python -m streamlit run app.py
```

Opens at **http://localhost:8501**

### Sidebar Controls

The left sidebar provides real-time parameter adjustment:

| Control | Default | Effect |
|---|---|---|
| Drop rows below missing % | 5 | Columns with < X% missing → drop rows |
| KNN impute above missing % | 20 | Columns with > X% missing → KNNImputer |
| IQR multiplier | 1.5 | Controls outlier detection sensitivity |
| Correlation threshold | 0.80 | Pairs above this are candidates for dropping |
| Skewness → MinMax threshold | 0.5 | Features with skewness above this get MinMaxScaler |
| Random seed | 42 | Controls noise injection reproducibility |

### Stage Toggles

Each pipeline stage can be toggled on/off independently:
- **EDA** — dataset overview, distributions, correlations
- **Missing Values** — null analysis and treatment log
- **Outliers** — IQR vs Z-Score comparison, before/after boxplots
- **Feature Engineering** — new features, target correlations
- **Encoding** — OHE/Label decisions, shape change
- **Multicollinearity** — before/after heatmaps, drop decisions
- **Scaling** — scaler assignments, before/after distributions
- **Export** — download cleaned dataset as CSV or XLSX

### Navigating the Dashboard

1. All stages render vertically in order
2. Each stage has its own section with charts and data tables
3. Expandable dataframes allow sorting and searching
4. Charts are interactive — hover for values, zoom, pan
5. The final Export section provides download buttons

---

## CLI Pipeline

### Launch

```bash
python main.py
```

### What It Does

Executes all 8 stages sequentially and writes outputs:

```
outputs/
├── plots/              ← 19+ PNG charts
├── reports/            ← 8 Markdown + CSV reports
└── final_dataset/      ← housing_cleaned.csv + .xlsx
```

### Intermediate Snapshots

The CLI pipeline saves a CSV snapshot after each stage in `data/processed/`:

```
data/processed/
├── 00_raw.csv
├── 01_after_missing_treatment.csv
├── 02_after_outlier_treatment.csv
├── 03_after_feature_engineering.csv
├── 04_after_encoding.csv
├── 05_after_multicollinearity.csv
└── 06_after_scaling.csv
```

### Log Output

All stages log to stdout with timestamps:

```
[HH:MM:SS] INFO     main – STAGE 1: EDA
[HH:MM:SS] INFO     src.eda – Dataset shape: (20640, 10)
[HH:MM:SS] INFO     src.eda – Numerical columns: 9
...
[HH:MM:SS] INFO     main – PIPELINE COMPLETE in 12.34 seconds.
```

---

## Customising for Other Datasets

1. Modify `build_raw_dataset()` in `main.py` to load your own CSV
2. Update `config.yaml`:
   - Set `multicollinearity.target_column` to your target variable name
   - Adjust thresholds as needed
3. Run the pipeline — all stages adapt automatically to column names and dtypes

---

## Report Access

After running the CLI pipeline, reports are available at:

| Report | File |
|---|---|
| Final Summary | `outputs/reports/00_final_summary.md` |
| EDA | `outputs/reports/01_eda_report.md` |
| Missing Values | `outputs/reports/02_missing_value_report.md` |
| Outliers | `outputs/reports/03_outlier_report.md` |
| Feature Engineering | `outputs/reports/04_feature_engineering_report.md` |
| Encoding | `outputs/reports/05_encoding_report.md` |
| Multicollinearity | `outputs/reports/06_multicollinearity_report.md` |
| Scaling | `outputs/reports/07_scaling_report.md` |
| Validation | `outputs/reports/08_validation_report.md` |
