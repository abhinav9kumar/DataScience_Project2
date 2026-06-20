# Screenshots

Place actual screenshots of the running dashboard here. Capture each by navigating to the relevant stage in the Streamlit app and taking a screenshot.

## Required Screenshots

| # | Filename | What to Capture |
|---|---|---|
| 1 | `dashboard_home.png` | Full page view showing the title area and top metric cards |
| 2 | `eda_analysis.png` | Stage 1 — histograms tab with feature distributions |
| 3 | `missing_values.png` | Stage 2 — missing value % bar chart and treatment log table |
| 4 | `outlier_detection.png` | Stage 3 — IQR vs Z-Score comparison + before/after boxplots |
| 5 | `feature_engineering.png` | Stage 4 — engineered feature correlation chart |
| 6 | `correlation_heatmap.png` | Stage 6 — before vs after correlation heatmaps |
| 7 | `scaling_report.png` | Stage 7 — scaler distribution pie chart + before/after overlay |
| 8 | `validation_dashboard.png` | Stage 8 — pass/fail checklist table |

## How to Capture

1. Run `python -m streamlit run app.py`
2. Navigate to each stage
3. Use `Win + Shift + S` (Windows) or `Cmd + Shift + 4` (Mac) to capture
4. Save with the filenames above into this directory
5. The README will automatically display them once the files exist

## Tips for Good Screenshots

- Use a browser at **1920×1080** resolution for consistency
- Make sure the dark theme renders properly (no white flash)
- Capture the full chart area, not just a portion
- Include the stage badge and header in each screenshot
