# Advanced Feature Upgrade Roadmap

## 10 Professional Upgrades — Implementation Guide

---

### 1. Docker Containerisation

**Priority**: High · **Effort**: 2–3 hours

**Why**: Eliminates "works on my machine" — anyone can run the project with one command.

**Implementation**:
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8501
CMD ["python", "-m", "streamlit", "run", "app.py", "--server.port=8501", "--server.headless=true"]
```

Add `docker-compose.yml` for one-command startup:
```yaml
services:
  dashboard:
    build: .
    ports:
      - "8501:8501"
```

---

### 2. GitHub Actions CI/CD

**Priority**: High · **Effort**: 1–2 hours

**Why**: Automated testing on every push/PR ensures code quality.

**Implementation** — `.github/workflows/ci.yml`:
```yaml
name: CI
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: '3.11' }
      - run: pip install -r requirements.txt
      - run: pip install pytest pytest-cov
      - run: pytest tests/ -v --cov=src --cov-report=xml
      - uses: codecov/codecov-action@v4
```

---

### 3. Unit Testing with pytest

**Priority**: High · **Effort**: 4–6 hours

**Why**: Proves every module works correctly; target 90%+ coverage.

**Implementation** — create `tests/` directory:
```
tests/
├── conftest.py          # shared fixtures (sample DataFrame)
├── test_eda.py
├── test_missing_values.py
├── test_outliers.py
├── test_feature_engineering.py
├── test_encoding.py
├── test_multicollinearity.py
├── test_scaling.py
└── test_validation.py
```

Example test:
```python
def test_missing_values_fills_all_nulls(sample_df):
    result, log = run_missing_values(sample_df, config)
    assert result.isnull().sum().sum() == 0
```

---

### 4. FastAPI REST Endpoint

**Priority**: Medium · **Effort**: 3–4 hours

**Why**: Enables batch preprocessing via HTTP — useful for production integration.

**Implementation**:
```python
# api.py
from fastapi import FastAPI, UploadFile
app = FastAPI(title="EDA Pipeline API")

@app.post("/preprocess")
async def preprocess(file: UploadFile):
    df = pd.read_csv(file.file)
    # Run pipeline stages...
    return {"shape": df_clean.shape, "nulls": 0}
```

---

### 5. MLflow Experiment Tracking

**Priority**: Medium · **Effort**: 2–3 hours

**Why**: Tracks pipeline parameters and metrics across runs.

**Implementation**:
```python
import mlflow
mlflow.set_experiment("housing-pipeline")
with mlflow.start_run():
    mlflow.log_params(config["missing_values"])
    mlflow.log_metric("null_count_before", 7835)
    mlflow.log_metric("null_count_after", 0)
    mlflow.log_artifact("outputs/reports/00_final_summary.md")
```

---

### 6. DVC — Data Version Control

**Priority**: Medium · **Effort**: 1–2 hours

**Why**: Tracks dataset versions alongside code versions.

**Implementation**:
```bash
pip install dvc
dvc init
dvc add data/raw/housing_raw.csv
git add data/raw/housing_raw.csv.dvc .gitignore
git commit -m "Track raw dataset with DVC"
```

---

### 7. Cloud Deployment (Streamlit Cloud)

**Priority**: Medium · **Effort**: 30 minutes

**Why**: Makes the dashboard publicly accessible — shareable link for portfolio.

**Implementation**:
1. Push to GitHub
2. Go to https://share.streamlit.io
3. Connect your repo → select `app.py`
4. Deploy — public URL generated automatically

---

### 8. Pre-commit Hooks

**Priority**: Low · **Effort**: 30 minutes

**Why**: Enforces code quality on every commit.

**Implementation**:
```yaml
# .pre-commit-config.yaml
repos:
  - repo: https://github.com/psf/black
    rev: 24.1.0
    hooks: [{ id: black }]
  - repo: https://github.com/PyCQA/flake8
    rev: 7.0.0
    hooks: [{ id: flake8, args: [--max-line-length=120] }]
  - repo: https://github.com/pre-commit/mirrors-mypy
    rev: v1.8.0
    hooks: [{ id: mypy }]
```

---

### 9. Monitoring Dashboard (Data Drift)

**Priority**: Low · **Effort**: 4–6 hours

**Why**: Detects when new data distributions deviate from training data.

**Implementation**: Use `evidently` library:
```python
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset

report = Report(metrics=[DataDriftPreset()])
report.run(reference_data=df_train, current_data=df_new)
report.save_html("outputs/reports/data_drift.html")
```

---

### 10. Model Training Stage (Stage 9)

**Priority**: Low · **Effort**: 6–8 hours

**Why**: Completes the pipeline from preprocessing to prediction.

**Implementation** — add `src/model_training.py`:
```python
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import GradientBoostingRegressor

def run_model_training(df, config):
    X = df.drop(columns=[config["target"]])
    y = df[config["target"]]
    model = GradientBoostingRegressor()
    scores = cross_val_score(model, X, y, cv=5, scoring="r2")
    return {"mean_r2": scores.mean(), "std_r2": scores.std()}
```

---

## Recommended Implementation Order

```
Phase 1 (Weekend)  → pytest + GitHub Actions CI
Phase 2 (Week 2)   → Docker + Streamlit Cloud deployment
Phase 3 (Week 3)   → MLflow + FastAPI
Phase 4 (Month 2)  → DVC + Data Drift Monitoring + Model Training
```
