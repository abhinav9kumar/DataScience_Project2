# 5-Minute Project Presentation Script

**Title:** California Housing — Automated EDA & Feature Engineering Pipeline

---

## [0:00 – 0:30] Introduction

> "Hi, I'm [Your Name], and today I'll walk you through my Data Science project — an automated, 8-stage data preprocessing pipeline built with Python and Streamlit.
>
> The core question this project answers is: **how do you take a raw, messy dataset and systematically transform it into something ready for machine learning — with every decision documented and reproducible?**
>
> Let me show you."

---

## [0:30 – 1:15] The Dataset

> "I'm using the **California Housing dataset** — 20,640 records of housing data from the 1990 US Census. It has 8 numerical features like median income, house age, and population, plus one target variable: median house value.
>
> To make the project realistic, I **injected synthetic noise** — 3% missing values in one column, 10% in another, 25% in a third, plus 2% extreme outliers. I also added a categorical column, `ocean_proximity`, with 5 categories.
>
> This is intentional. It ensures every branch of my preprocessing pipeline gets tested."

---

## [1:15 – 3:00] The Pipeline

> "The pipeline has **8 stages**, each implemented as an independent Python module.
>
> **Stage 1 — EDA.** I start with exploratory analysis. The dashboard shows dataset shape, null counts, distributions, boxplots, and a full correlation heatmap. This is read-only — no data is modified.
>
> **Stage 2 — Missing Values.** I use a tiered strategy. Columns with less than 5% missing — I drop those rows. Between 5 and 20% — median imputation for numbers, mode for categories. Above 20% — I use scikit-learn's KNNImputer, which leverages correlations between features to reconstruct missing values. After this stage, zero nulls remain.
>
> **Stage 3 — Outliers.** I detect outliers using two methods — IQR and Z-Score. Then I treat them with Winsorization, which caps extreme values at statistical boundaries using numpy.clip. Crucially, **no rows are deleted** — the full dataset size is preserved.
>
> **Stage 4 — Feature Engineering.** I create 5 new features. Ratios like rooms-per-household and bedrooms-per-room capture domain knowledge. I bin income into ordinal categories and apply a log transform to normalise the skewed income distribution.
>
> **Stage 5 — Encoding.** Nominal categories like ocean_proximity get One-Hot Encoded. Ordinal categories like income_category get Label Encoded to preserve their rank.
>
> **Stage 6 — Multicollinearity.** I compute the full correlation matrix, find pairs above 0.80, and drop the feature with lower correlation to the target. This reduces noise without losing predictive power.
>
> **Stage 7 — Scaling.** Features with low skewness get StandardScaler. Skewed features get MinMaxScaler. The target column is excluded.
>
> **Stage 8 — Validation.** Seven automated checks confirm the dataset is ML-ready: no nulls, no duplicates, no infinities, no object columns, no constant features, sufficient rows, and target column present."

---

## [3:00 – 4:00] The Dashboard

> "Everything I just described is accessible through this **interactive Streamlit dashboard**.
>
> The sidebar lets you adjust every parameter — missing value thresholds, IQR multiplier, correlation cutoff, skewness threshold — and the results update live.
>
> You can toggle individual stages on and off. Every chart is interactive — built with Plotly — so you can hover, zoom, and explore.
>
> The architecture is **config-driven**. All thresholds live in a single YAML file. You could adapt this pipeline to a completely different dataset by changing that one file — no code modifications required.
>
> There's also a CLI runner — `python main.py` — that executes the full pipeline headlessly and generates 8 Markdown reports, 19+ visualisations, and a cleaned CSV + Excel export."

---

## [4:00 – 4:30] Results

> "The results speak for themselves:
> - **7,835 missing values → zero**
> - **All outliers winsorized** with zero row deletion
> - **10 features grew to 15+** after engineering
> - **All multicollinear pairs eliminated**
> - **7 out of 7 validation checks passed**
>
> The final dataset is ready for any supervised learning algorithm."

---

## [4:30 – 5:00] Future Scope & Closing

> "If I were to take this further, I'd add **Docker containerisation** for reproducible deployment, **pytest unit tests** for every module, **GitHub Actions CI/CD**, and potentially a **model training stage** as Stage 9.
>
> The key takeaway: the difference between a student project and a production pipeline isn't complexity — it's **reproducibility, documentation, and config-driven design**.
>
> Thank you."

---

*Total time: ~5 minutes*
