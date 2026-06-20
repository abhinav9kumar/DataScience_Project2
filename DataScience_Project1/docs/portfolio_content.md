# Portfolio Content

---

## LinkedIn Project Post

---

### 🔬 Built a Complete Data Preprocessing Pipeline — From Raw Data to ML-Ready

Excited to share my latest project: an **end-to-end, 8-stage automated data preprocessing pipeline** with an interactive Streamlit dashboard.

**The Problem:**
Raw datasets are messy. They have missing values, outliers, unscaled features, and redundant columns. Manual cleaning is error-prone, inconsistent, and impossible to reproduce.

**My Approach:**
I built a config-driven pipeline that automates every step:
→ 3-tier missing value strategy (drop / impute / KNN)
→ Dual outlier detection (IQR + Z-Score) with Winsorization
→ 5 engineered features with domain rationale
→ Intelligent encoding (OHE for nominal, Label for ordinal)
→ Correlation-based multicollinearity reduction
→ Skewness-aware scaling (StandardScaler vs MinMaxScaler)
→ 7-point automated validation

**Tech Stack:**
Python · Streamlit · Plotly · scikit-learn · pandas · NumPy · SciPy

**Results:**
✔ 7,835 missing values → 0
✔ All outliers winsorized (zero row deletion)
✔ 10 features → 15+ after engineering
✔ 7/7 validation checks passed
✔ Clean dataset exported as CSV + XLSX

**Key Takeaway:**
The difference between a student project and a production pipeline is *documentation and reproducibility*. Every decision in this pipeline is config-driven and auto-documented.

🔗 GitHub: [link]
🖥️ Live Demo: [link]

#DataScience #MachineLearning #Python #Streamlit #DataEngineering #Portfolio

---

## Resume Project Description

---

**California Housing — Automated EDA & Feature Engineering Pipeline**

- Architected a modular, 8-stage data preprocessing pipeline processing 20,640 samples through EDA, imputation, outlier treatment, feature engineering, encoding, multicollinearity reduction, scaling, and validation
- Built an interactive Streamlit dashboard with 15+ Plotly visualisations and real-time parameter tuning via sidebar controls, enabling non-technical stakeholders to explore data quality metrics
- Implemented a 3-tier missing value strategy (row dropping, median/mode imputation, KNNImputer) that reduced null count from 7,835 to 0 while preserving distribution integrity
- Engineered 5 domain-specific features (rooms_per_household, bedrooms_per_room, log_income) that improved target correlation by up to 0.15, validated through automated correlation analysis
- Designed a config-driven architecture (YAML) with automated Markdown/CSV reporting at every stage, ensuring full reproducibility and audit trail for the complete preprocessing pipeline

---
