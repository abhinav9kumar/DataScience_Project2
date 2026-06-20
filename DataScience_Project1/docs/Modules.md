# Module Reference

## `src/utils.py` — Shared Utilities

The foundation module that all other modules depend on.

| Function | Purpose |
|---|---|
| `get_logger(name, level)` | Returns a configured Python logger with timestamped output |
| `load_config(path)` | Loads and parses `config.yaml` |
| `ensure_dirs(config)` | Creates all output directories defined in config |
| `save_figure(fig, filename, config)` | Saves matplotlib figure to `outputs/plots/` |
| `write_markdown_report(content, filename, config)` | Writes `.md` report to `outputs/reports/` |
| `write_csv_report(df, filename, config)` | Writes `.csv` report to `outputs/reports/` |
| `section(title)` | Returns formatted markdown section header string |

---

## `src/eda.py` — Stage 1: Exploratory Data Analysis

**Entry point**: `run_eda(df, config) → dict`

| Function | Purpose |
|---|---|
| `dataset_overview(df)` | Shape, dtypes, memory, nulls, duplicates |
| `numerical_statistics(df)` | Mean, median, mode, variance, std, skewness, kurtosis |
| `categorical_statistics(df)` | Unique values, top categories, frequencies |
| `plot_histograms(df, config)` | Histogram grid for all numerical features |
| `plot_boxplots(df, config)` | Boxplot grid for outlier visualisation |
| `plot_correlation_heatmap(df, config)` | Annotated Pearson correlation heatmap |
| `plot_countplots(df, config)` | Bar charts for categorical distributions |
| `generate_eda_report(...)` | Compiles full EDA Markdown report |

**Outputs**: `01_eda_report.md`, histograms, boxplots, heatmap, countplots

---

## `src/missing_values.py` — Stage 2: Missing Value Treatment

**Entry point**: `run_missing_values(df, config) → (DataFrame, dict)`

| Function | Purpose |
|---|---|
| `analyze_missing(df)` | Computes null counts and percentages per column |
| `classify_strategy(pct, config)` | Returns "drop" / "impute_median" / "impute_mode" / "knn" |
| `apply_treatments(df, config)` | Executes the tiered imputation strategy |
| `plot_missing_heatmap(df, config)` | Visualises null patterns |
| `plot_distribution_comparison(before, after, config)` | Before/after distribution overlay |
| `generate_missing_report(...)` | Treatment decisions Markdown report |

**Outputs**: `02_missing_value_report.md`, null heatmap, distribution comparisons

---

## `src/outliers.py` — Stage 3: Outlier Detection & Treatment

**Entry point**: `run_outliers(df, config) → (DataFrame, dict)`

| Function | Purpose |
|---|---|
| `detect_outliers_iqr(df, multiplier)` | IQR-based outlier detection per column |
| `detect_outliers_zscore(df, threshold)` | Z-Score-based outlier detection per column |
| `winsorize(df, iqr_results)` | Applies `numpy.clip()` at IQR boundaries |
| `build_outlier_comparison(iqr, zscore)` | Combines both methods into comparison table |
| `plot_outlier_boxplots_comparison(...)` | Before/after boxplots |
| `plot_distribution_comparison(...)` | KDE overlay before vs after |
| `plot_outlier_summary(...)` | IQR vs Z-Score bar chart |
| `generate_outlier_report(...)` | Detection and treatment Markdown report |

**Outputs**: `03_outlier_report.md`, boxplot comparisons, distribution overlay, summary chart

---

## `src/feature_engineering.py` — Stage 4: Feature Creation

**Entry point**: `run_feature_engineering(df, config) → (DataFrame, dict)`

| Function | Purpose |
|---|---|
| `create_features(df, target_col)` | Creates 5 engineered features with validation |
| `plot_engineered_features(df, log, config)` | Distribution histograms for new features |
| `plot_feature_correlations(df, log, target, config)` | Target correlation bar chart |
| `generate_feature_report(log, config)` | Feature rationale Markdown report |

**Outputs**: `04_feature_engineering_report.md`, distribution plots, correlation chart

---

## `src/encoding.py` — Stage 5: Categorical Encoding

**Entry point**: `run_encoding(df, config, ordinal_columns) → (DataFrame, dict)`

| Function | Purpose |
|---|---|
| `detect_encoding_strategy(df, ordinal_columns)` | Auto-assigns OHE or Label per column |
| `apply_encoding(df, strategy_map)` | Executes encoding transformations |
| `plot_encoding_summary(log, config)` | Bar chart of new columns created |
| `generate_encoding_report(log, config)` | Encoding decisions Markdown report |

**Outputs**: `05_encoding_report.md`, encoding summary chart

---

## `src/multicollinearity.py` — Stage 6: Correlation Reduction

**Entry point**: `run_multicollinearity(df, config) → (DataFrame, dict)`

| Function | Purpose |
|---|---|
| `compute_correlation_matrix(df)` | Full Pearson correlation matrix |
| `find_high_correlations(corr, threshold)` | Pairs with `|r|` > threshold |
| `select_features_to_drop(pairs, corr, target)` | Decides which feature to keep/drop |
| `drop_multicollinear_features(df, to_drop)` | Removes selected columns |
| `plot_heatmap(df, config, suffix)` | Before/after correlation heatmaps |
| `plot_high_corr_pairs(pairs, config)` | Horizontal bar chart of correlated pairs |
| `generate_multicollinearity_report(...)` | Drop decisions Markdown report |

**Outputs**: `06_multicollinearity_report.md`, before/after heatmaps, pair chart

---

## `src/scaling.py` — Stage 7: Feature Scaling

**Entry point**: `run_scaling(df, config) → (DataFrame, dict)`

| Function | Purpose |
|---|---|
| `assign_scaling_strategy(df, target, threshold)` | Standard vs MinMax per column |
| `apply_scaling(df, strategy_map)` | Fits and transforms scalers |
| `plot_before_after_scaling(before, after, log, config)` | KDE before/after overlay |
| `plot_scaler_assignment(strategy, config)` | Pie chart of scaler distribution |
| `generate_scaling_report(log, strategy, config)` | Scaler decisions Markdown report |

**Outputs**: `07_scaling_report.md`, before/after distributions, pie chart

---

## `src/validation.py` — Stage 8: Data Validation

**Entry point**: `run_validation(df, config) → dict`

| Function | Purpose |
|---|---|
| `check_missing_values(df)` | Null count check |
| `check_duplicates(df)` | Duplicate row check |
| `check_infinite_values(df)` | Inf value check |
| `check_data_types(df)` | No object dtype remaining |
| `check_value_ranges(df)` | No constant columns |
| `check_shape(df, min_rows)` | Minimum row count |
| `check_target_present(df, target)` | Target column exists |
| `run_all_checks(df, target)` | Executes all 7 checks |
| `plot_validation_dashboard(...)` | Pass/fail visual dashboard |
| `generate_validation_report(...)` | Quality check Markdown report |

**Outputs**: `08_validation_report.md`, validation dashboard chart
