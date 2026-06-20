# Introduction

## California Housing — EDA & Feature Engineering Pipeline

### What This Project Does

This project implements a **complete, automated data preprocessing pipeline** for the California Housing dataset. It transforms raw, noisy data into a clean, validated, machine-learning-ready dataset through 8 sequential stages.

### Why It Exists

In real-world data science, raw datasets are never clean. They contain:
- Missing values requiring different imputation strategies based on severity
- Outliers that skew statistical measures and model training
- Categorical variables that need numeric encoding
- Redundant features with high multicollinearity
- Features at different scales that bias distance-based algorithms

This project solves all of these problems with a **rule-based, config-driven approach** where every decision is justified and documented.

### Key Design Principles

1. **Reproducibility** — every parameter lives in `config.yaml`, not scattered across code
2. **Modularity** — each stage is an independent Python module, testable in isolation
3. **Documentation** — auto-generated Markdown + CSV reports at every stage
4. **Dual Interface** — interactive Streamlit dashboard + headless CLI runner
5. **No Row Deletion** — outliers are winsorized (capped), not removed

### Target Audience

- Data Science students building portfolio projects
- Intern candidates demonstrating preprocessing competency
- Teams looking for a reusable preprocessing template

---

## Quick Links

| Resource | Path |
|---|---|
| Interactive Dashboard | `python -m streamlit run app.py` |
| CLI Pipeline | `python main.py` |
| Configuration | [`config.yaml`](../config.yaml) |
| Architecture | [`Architecture.md`](Architecture.md) |
| Module Reference | [`Modules.md`](Modules.md) |
