# Installation

## System Requirements

| Requirement | Minimum |
|---|---|
| Python | 3.11 or higher |
| pip | 21.0+ |
| OS | Windows / macOS / Linux |
| RAM | 4 GB (8 GB recommended) |
| Disk | ~200 MB (including dependencies) |

## Step-by-Step Installation

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/DataScience_Project1.git
cd DataScience_Project1
```

### 2. Create a Virtual Environment (Recommended)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### Dependencies Breakdown

| Package | Version | Purpose |
|---|---|---|
| `pandas` | ≥ 2.0.0 | DataFrame operations |
| `numpy` | ≥ 1.24.0 | Numerical computations |
| `scikit-learn` | ≥ 1.3.0 | KNNImputer, scalers, encoders, dataset |
| `scipy` | ≥ 1.11.0 | Z-score computation |
| `openpyxl` | ≥ 3.1.0 | Excel export |
| `pyyaml` | ≥ 6.0 | Config file parsing |
| `tabulate` | ≥ 0.9.0 | Markdown table formatting |
| `streamlit` | ≥ 1.28.0 | Interactive dashboard |
| `plotly` | ≥ 5.18.0 | Interactive visualisations |

### Optional Dependencies

| Package | Purpose |
|---|---|
| `matplotlib` | Static PNG plot generation (CLI mode) |
| `seaborn` | Statistical plot styling (CLI mode) |

> **Note:** The Streamlit dashboard uses Plotly exclusively and does not require matplotlib/seaborn.

### 4. Verify Installation

```bash
python -c "import streamlit; import plotly; import sklearn; print('All dependencies OK')"
```

## Windows One-Click Setup

For Windows users, simply double-click `run.bat`:

```
run.bat
```

This automatically:
1. Installs all dependencies via pip
2. Launches the Streamlit dashboard
3. Opens at http://localhost:8501

## Troubleshooting

### `streamlit` command not found
Use the module syntax instead:
```bash
python -m streamlit run app.py
```

### Port 8501 already in use
```bash
python -m streamlit run app.py --server.port 8502
```

### matplotlib installation fails (Python 3.14)
Not required — the dashboard works without it. Only affects `main.py` static plot generation.
