# Workflow

## End-to-End Pipeline Workflow

### Stage 0 — Dataset Loading

The pipeline starts by loading the California Housing dataset from scikit-learn and injecting synthetic noise:

- **3% missing** in `housing_median_age` — tests the "drop rows" branch
- **10% missing** in `total_rooms` — tests median imputation
- **25% missing** in `total_bedrooms` — tests KNNImputer
- **2% outliers** injected in `households` — tests Winsorization
- **1 categorical column** added (`ocean_proximity`) — tests encoding

This ensures every branch of the pipeline is exercised during execution.

### Stage 1 — Exploratory Data Analysis

**Purpose**: Understand the dataset before any transformation.

**What it produces**:
- Dataset shape, dtypes, memory usage
- Null counts and percentages per column
- Duplicate row count
- Numerical statistics: mean, median, std, skewness, kurtosis
- Categorical statistics: unique values, top categories
- Visualisations: histograms, boxplots, KDE plots, correlation heatmap, count plots

**Key insight**: EDA is read-only — it never modifies the DataFrame.

### Stage 2 — Missing Value Treatment

**Purpose**: Eliminate all null values using statistically appropriate methods.

**Decision framework** (configured via `config.yaml`):

```
if missing_pct < 5%:
    drop rows containing null in this column
elif missing_pct <= 20%:
    if numerical: fill with column median
    if categorical: fill with column mode
else:
    apply KNNImputer(n_neighbors=5) on all numerical columns
```

**Why this tiered approach?**
- < 5%: so few missing that dropping rows has negligible impact
- 5–20%: median/mode is robust and preserves distribution shape
- > 20%: KNN leverages correlations between features to reconstruct missing values more accurately than simple statistics

### Stage 3 — Outlier Detection & Treatment

**Detection** uses two complementary methods:
1. **IQR**: `lower = Q1 − 1.5×IQR`, `upper = Q3 + 1.5×IQR`
2. **Z-Score**: `|z| > 3` (> 3 standard deviations from mean)

**Treatment**: Winsorization — `numpy.clip(values, lower_bound, upper_bound)`

Values beyond IQR boundaries are capped (not deleted), preserving the full dataset size.

### Stage 4 — Feature Engineering

**Purpose**: Create new features that capture domain knowledge.

Five features are created:
1. `rooms_per_household` — spaciousness proxy
2. `bedrooms_per_room` — room diversity indicator
3. `population_per_household` — crowding/density proxy
4. `income_category` — ordinal binning of income
5. `log_median_income` — log transform to normalise skewed distribution

Each feature is validated for NaN/Inf and its correlation with the target is measured.

### Stage 5 — Categorical Encoding

**Purpose**: Convert all non-numeric columns to numbers.

- **One-Hot Encoding**: for nominal categories (e.g., `ocean_proximity` — no natural rank)
- **Label Encoding**: for ordinal categories (e.g., `income_category` — Low < Medium < High < Very High)

### Stage 6 — Multicollinearity Reduction

**Purpose**: Remove redundant features that add noise without information.

**Method**:
1. Compute full Pearson correlation matrix
2. Find all pairs where `|correlation| > 0.80`
3. For each pair, compare `|corr(feature, target)|`
4. Drop the feature with lower target correlation

### Stage 7 — Feature Scaling

**Purpose**: Normalise feature magnitudes for ML algorithms.

**Rule**:
- `|skewness| ≤ 0.5` → `StandardScaler` (data is approximately normal)
- `|skewness| > 0.5` → `MinMaxScaler` (data is skewed)

The target column is always excluded from scaling.

### Stage 8 — Data Validation

**Purpose**: Confirm the pipeline output is ML-ready.

**7 automated checks**:
1. No missing values remain
2. No duplicate rows
3. No infinite values
4. No `object` dtype columns remaining
5. No constant (zero-variance) columns
6. Dataset has sufficient rows (> 100)
7. Target column is present

All checks must pass for the dataset to be exported.

---

## Execution Order

```
config.yaml → Dataset Loading → EDA → Missing Values → Outliers →
Feature Engineering → Encoding → Multicollinearity → Scaling → Validation → Export
```

Every stage reads the DataFrame from the previous stage and outputs a modified copy. No stage mutates the input in-place.
