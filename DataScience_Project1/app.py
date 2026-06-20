"""
app.py – DataScience Project 1: Streamlit Web Dashboard
=========================================================
Interactive localhost dashboard that:
  1. Runs the complete ML data-preparation pipeline
  2. Displays all EDA charts, reports, and statistics live
  3. Lets you download the cleaned CSV/XLSX

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import io
import sys
import time
import warnings
from pathlib import Path

# ── project root on path ──
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
except ImportError:
    pass  # Not needed – dashboard uses Plotly exclusively

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.datasets import fetch_california_housing

# ──────────────────────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="California Housing — EDA Pipeline",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────
# Custom CSS
# ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

  .main { background: #0a0a14; }

  /* ── Metric cards ── */
  .metric-card {
    background: #12121f;
    border: 1px solid #1e1e3a;
    border-top: 2px solid #f0a500;
    border-radius: 8px;
    padding: 16px 20px;
    text-align: center;
  }
  .metric-card .label {
    font-size: 0.7rem;
    color: #666688;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 6px;
  }
  .metric-card .value {
    font-size: 1.55rem;
    font-weight: 700;
    color: #f0f0ff;
  }

  /* ── Stage badge ── */
  .stage-badge {
    display: inline-block;
    background: #1e1e3a;
    color: #7a8fff;
    font-size: 0.68rem;
    font-weight: 600;
    padding: 3px 10px;
    border-radius: 4px;
    border: 1px solid #2a2a55;
    margin-bottom: 8px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
  }

  /* ── Section header ── */
  .section-header {
    border-left: 3px solid #4C72B0;
    padding: 6px 14px;
    margin: 20px 0 10px 0;
    font-weight: 600;
    font-size: 0.95rem;
    color: #c8c8e8;
    background: transparent;
  }

  /* ── Page title area ── */
  .page-title {
    padding: 28px 0 24px 0;
    margin-bottom: 8px;
    border-bottom: 1px solid #1e1e3a;
  }
  .page-title h1 {
    font-size: 1.65rem;
    font-weight: 700;
    color: #f0f0ff;
    margin: 0 0 4px 0;
    letter-spacing: -0.02em;
  }
  .page-title p {
    font-size: 0.85rem;
    color: #555577;
    margin: 0;
  }

  /* ── Misc ── */
  .stDataFrame { border-radius: 6px; overflow: hidden; }
  .stAlert { border-radius: 6px; }

  div[data-testid="stSidebarContent"] {
    background: #0d0d1c;
  }

  .stProgress > div > div { background: linear-gradient(90deg, #4C72B0, #f0a500); }

  /* Tone down default st.header color */
  h2 { color: #d8d8f0 !important; }
  h3 { color: #b0b0d0 !important; }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
# Helper utilities
# ──────────────────────────────────────────────────────────────

def metric_card(label: str, value: str) -> str:
    return f"""
    <div class="metric-card">
      <div class="label">{label}</div>
      <div class="value">{value}</div>
    </div>"""


def section_header(title: str) -> None:
    st.markdown(f'<div class="section-header">{title}</div>', unsafe_allow_html=True)


# Plotly 6.x: px.* functions don't accept paper_bgcolor/plot_bgcolor directly.
# Use _PX for px calls, DARK_TEMPLATE for update_layout calls.
_BGCOLOR = dict(paper_bgcolor="#1a1a2e", plot_bgcolor="#16213e")
DARK_TEMPLATE = dict(template="plotly_dark", **_BGCOLOR)
_PX = dict(template="plotly_dark")  # safe for px.histogram, px.bar, px.pie, etc.


def plotly_hist(df: pd.DataFrame, col: str, title: str = "") -> go.Figure:
    fig = px.histogram(df, x=col, nbins=50, title=title or col,
                       color_discrete_sequence=["#4C72B0"], **_PX)
    fig.update_layout(bargap=0.05, **_BGCOLOR)
    return fig


def plotly_box(df: pd.DataFrame, cols: list[str], title: str = "") -> go.Figure:
    fig = go.Figure()
    palette = px.colors.qualitative.Vivid
    for i, col in enumerate(cols):
        fig.add_trace(go.Box(
            y=df[col].dropna(), name=col,
            marker_color=palette[i % len(palette)],
            boxmean=True,
        ))
    fig.update_layout(title=title, showlegend=False, **DARK_TEMPLATE)
    return fig


def plotly_corr(df: pd.DataFrame, title: str = "Correlation Heatmap") -> go.Figure:
    num_df = df.select_dtypes(include=np.number)
    corr = num_df.corr().round(2)
    fig = go.Figure(go.Heatmap(
        z=corr.values,
        x=corr.columns.tolist(),
        y=corr.columns.tolist(),
        colorscale="RdYlGn",
        zmin=-1, zmax=1,
        text=corr.values.round(2),
        texttemplate="%{text}",
        showscale=True,
    ))
    fig.update_layout(title=title, **DARK_TEMPLATE,
                      height=max(400, len(corr.columns) * 45))
    return fig


# ──────────────────────────────────────────────────────────────
# Dataset builder (inline – no file dependency)
# ──────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def build_dataset(seed: int = 42) -> pd.DataFrame:
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame.copy()
    rng = np.random.default_rng(seed)
    n = len(df)

    # Inject missing values
    df.loc[rng.choice(n, int(n * 0.03), replace=False), "HouseAge"] = np.nan       # 3%
    df.loc[rng.choice(n, int(n * 0.10), replace=False), "AveRooms"] = np.nan       # 10%
    df.loc[rng.choice(n, int(n * 0.25), replace=False), "AveBedrms"] = np.nan      # 25%

    # Inject outliers
    idx_out = rng.choice(n, int(n * 0.02), replace=False)
    df.loc[idx_out, "AveOccup"] = rng.uniform(50, 200, len(idx_out))

    # Categorical
    df["ocean_proximity"] = rng.choice(
        ["NEAR BAY", "INLAND", "<1H OCEAN", "NEAR OCEAN", "ISLAND"],
        size=n, p=[0.20, 0.35, 0.25, 0.15, 0.05]
    )

    df.rename(columns={
        "MedInc": "median_income", "HouseAge": "housing_median_age",
        "AveRooms": "total_rooms", "AveBedrms": "total_bedrooms",
        "Population": "population", "AveOccup": "households",
        "Latitude": "latitude", "Longitude": "longitude",
        "MedHouseVal": "median_house_value",
    }, inplace=True)

    df["median_house_value"] *= 100_000
    for col in df.select_dtypes(include=np.number).columns:
        if col != "longitude":
            df[col] = df[col].clip(lower=0)
    return df


# ──────────────────────────────────────────────────────────────
# Pipeline stages (streamlined, self-contained)
# ──────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def stage_missing(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the 3-tier missing value strategy and return (clean_df, log)."""
    df = df.copy()
    records = []
    for col in df.columns:
        pct = df[col].isna().mean() * 100
        if pct == 0:
            continue
        is_num = pd.api.types.is_numeric_dtype(df[col])
        if pct < 5:
            before = len(df)
            df = df.dropna(subset=[col]).reset_index(drop=True)
            records.append({"Column": col, "Missing %": f"{pct:.1f}%",
                            "Strategy": "Drop rows", "Detail": f"{before - len(df)} rows removed"})
        elif pct <= 20:
            if is_num:
                val = df[col].median()
                df[col] = df[col].fillna(val)
                records.append({"Column": col, "Missing %": f"{pct:.1f}%",
                                "Strategy": "Median Imputation", "Detail": f"Filled with {val:.4f}"})
            else:
                val = df[col].mode()[0]
                df[col] = df[col].fillna(val)
                records.append({"Column": col, "Missing %": f"{pct:.1f}%",
                                "Strategy": "Mode Imputation", "Detail": f"Filled with '{val}'"})
        else:
            from sklearn.impute import KNNImputer
            if is_num:
                num_cols = df.select_dtypes(include=np.number).columns.tolist()
                imp = KNNImputer(n_neighbors=5)
                df[num_cols] = imp.fit_transform(df[num_cols])
                records.append({"Column": col, "Missing %": f"{pct:.1f}%",
                                "Strategy": "KNNImputer(k=5)", "Detail": "KNN fitted on all numerical cols"})
    return df, pd.DataFrame(records)


@st.cache_data(show_spinner=False)
def stage_outliers(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """IQR + Z-Score detection, then Winsorization."""
    from scipy import stats as sp_stats
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    records = []
    df_clean = df.copy()
    for col in num_cols:
        s = df[col].dropna()
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_iqr = int(((s < lo) | (s > hi)).sum())
        z = np.abs(sp_stats.zscore(s))
        n_z = int((z > 3).sum())
        df_clean[col] = np.clip(df_clean[col], lo, hi)
        records.append({
            "Column": col,
            "IQR Outliers": n_iqr, "IQR %": f"{n_iqr/len(s)*100:.2f}%",
            "Z-Score Outliers": n_z, "Z-Score %": f"{n_z/len(s)*100:.2f}%",
            "Lower Bound": round(lo, 4), "Upper Bound": round(hi, 4),
        })
    return df_clean, pd.DataFrame(records)


@st.cache_data(show_spinner=False)
def stage_feature_engineering(df: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    df = df.copy()
    log = []
    if "total_rooms" in df.columns and "households" in df.columns:
        df["rooms_per_household"] = np.where(df["households"] == 0, np.nan, df["total_rooms"] / df["households"])
        df["rooms_per_household"] = df["rooms_per_household"].replace([np.inf, -np.inf], np.nan).fillna(df["rooms_per_household"].median())
        log.append({"Feature": "rooms_per_household", "Formula": "total_rooms / households",
                    "Rationale": "Spaciousness proxy — more rooms per household → higher value."})
    if "total_bedrooms" in df.columns and "total_rooms" in df.columns:
        df["bedrooms_per_room"] = np.where(df["total_rooms"] == 0, np.nan, df["total_bedrooms"] / df["total_rooms"])
        df["bedrooms_per_room"] = df["bedrooms_per_room"].replace([np.inf, -np.inf], np.nan).fillna(df["bedrooms_per_room"].median())
        log.append({"Feature": "bedrooms_per_room", "Formula": "total_bedrooms / total_rooms",
                    "Rationale": "Room diversity: low ratio → more common areas → premium homes."})
    if "population" in df.columns and "households" in df.columns:
        df["population_per_household"] = np.where(df["households"] == 0, np.nan, df["population"] / df["households"])
        df["population_per_household"] = df["population_per_household"].replace([np.inf, -np.inf], np.nan).fillna(df["population_per_household"].median())
        log.append({"Feature": "population_per_household", "Formula": "population / households",
                    "Rationale": "Density proxy: overcrowded areas → lower value."})
    if "median_income" in df.columns:
        df["income_category"] = pd.cut(df["median_income"], bins=[0, 1.5, 3.0, 4.5, np.inf],
                                       labels=["Low", "Medium", "High", "Very High"])
        df["log_median_income"] = np.log1p(df["median_income"])
        log.append({"Feature": "income_category", "Formula": "pd.cut(median_income, [0,1.5,3,4.5,∞])",
                    "Rationale": "Ordinal income tier reveals non-linear price effects."})
        log.append({"Feature": "log_median_income", "Formula": "log1p(median_income)",
                    "Rationale": "Normalises right-skewed income distribution."})
    return df, log


@st.cache_data(show_spinner=False)
def stage_encoding(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df.copy()
    log_rows = []
    # Label encode ordered category
    if "income_category" in df.columns:
        mapping = {"Low": 0, "Medium": 1, "High": 2, "Very High": 3}
        df["income_category_encoded"] = df["income_category"].map(mapping)
        df = df.drop(columns=["income_category"])
        log_rows.append({"Column": "income_category", "Method": "Label Encoding",
                         "Reason": "Ordinal — natural rank Low→Very High",
                         "Output": "income_category_encoded"})
    # OHE nominal
    ohe_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    for col in ohe_cols:
        dummies = pd.get_dummies(df[col], prefix=col, drop_first=False, dtype=int)
        df = pd.concat([df.drop(columns=[col]), dummies], axis=1)
        log_rows.append({"Column": col, "Method": "One-Hot Encoding",
                         "Reason": "Nominal — no natural order",
                         "Output": ", ".join(dummies.columns.tolist())})
    return df, pd.DataFrame(log_rows)


@st.cache_data(show_spinner=False)
def stage_multicollinearity(df: pd.DataFrame, target: str = "median_house_value",
                             threshold: float = 0.80) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    num_df = df.select_dtypes(include=np.number)
    corr = num_df.corr()
    upper = corr.where(np.triu(np.ones_like(corr, dtype=bool), k=1))
    pairs, to_drop, decisions = [], set(), []
    target_corr = corr[target].abs() if target in corr.columns else pd.Series(dtype=float)

    for col in upper.columns:
        for row in upper.index:
            val = upper.loc[row, col]
            if pd.notna(val) and abs(val) > threshold:
                pairs.append({"Feature A": row, "Feature B": col, "|Correlation|": round(abs(val), 4)})
                if row != target and col != target and row not in to_drop and col not in to_drop:
                    ca = target_corr.get(row, 0)
                    cb = target_corr.get(col, 0)
                    drop = col if ca >= cb else row
                    keep = row if ca >= cb else col
                    to_drop.add(drop)
                    decisions.append({"Kept": keep, "Dropped": drop,
                                      "Reason": f"|corr({keep},target)|={max(ca,cb):.4f} > |corr({drop},target)|={min(ca,cb):.4f}"})

    df_clean = df.drop(columns=[c for c in to_drop if c in df.columns])
    return df_clean, pd.DataFrame(pairs), decisions


@st.cache_data(show_spinner=False)
def stage_scaling(df: pd.DataFrame, target: str = "median_house_value",
                  skew_thresh: float = 0.5) -> tuple[pd.DataFrame, pd.DataFrame]:
    from sklearn.preprocessing import StandardScaler, MinMaxScaler
    df_scaled = df.copy()
    log_rows = []
    num_cols = [c for c in df.select_dtypes(include=np.number).columns if c != target]
    std_cols = [c for c in num_cols if abs(df[c].dropna().skew()) <= skew_thresh]
    mm_cols  = [c for c in num_cols if abs(df[c].dropna().skew()) > skew_thresh]

    if std_cols:
        df_scaled[std_cols] = StandardScaler().fit_transform(df_scaled[std_cols])
        for c in std_cols:
            log_rows.append({"Column": c, "Scaler": "StandardScaler",
                             "|Skewness|": f"{abs(df[c].dropna().skew()):.4f}"})
    if mm_cols:
        df_scaled[mm_cols] = MinMaxScaler().fit_transform(df_scaled[mm_cols])
        for c in mm_cols:
            log_rows.append({"Column": c, "Scaler": "MinMaxScaler",
                             "|Skewness|": f"{abs(df[c].dropna().skew()):.4f}"})
    return df_scaled, pd.DataFrame(log_rows)


# ──────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### Pipeline Controls")
    st.markdown("---")

    st.markdown("**Configuration**")
    missing_low  = st.slider("Drop rows below missing %", 1, 10, 5)
    missing_high = st.slider("KNN impute above missing %", 10, 40, 20)
    iqr_mult     = st.slider("IQR multiplier", 1.0, 3.0, 1.5, 0.1)
    corr_thresh  = st.slider("Correlation threshold", 0.5, 0.99, 0.80, 0.01)
    skew_thresh  = st.slider("Skewness → MinMax threshold", 0.1, 1.5, 0.5, 0.1)
    random_seed  = st.number_input("Random seed", 0, 9999, 42)

    st.markdown("---")
    st.markdown("**Stages**")
    show_eda      = st.checkbox("EDA",                  value=True)
    show_missing  = st.checkbox("Missing Values",       value=True)
    show_outliers = st.checkbox("Outliers",             value=True)
    show_feat_eng = st.checkbox("Feature Engineering",  value=True)
    show_encoding = st.checkbox("Encoding",             value=True)
    show_multicol = st.checkbox("Multicollinearity",    value=True)
    show_scaling  = st.checkbox("Scaling",              value=True)
    show_download = st.checkbox("Export",               value=True)

    st.markdown("---")
    st.caption("California Housing · EDA Pipeline · v1.0")


# ──────────────────────────────────────────────────────────────
# Header
# ──────────────────────────────────────────────────────────────

st.markdown("""
<div class="page-title">
  <h1>California Housing — EDA &amp; Feature Engineering Pipeline</h1>
  <p>Automated 8-stage preprocessing pipeline · California Housing Dataset · 20,640 samples</p>
</div>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
# Load raw data
# ──────────────────────────────────────────────────────────────

with st.spinner("Loading California Housing dataset…"):
    df_raw = build_dataset(int(random_seed))

st.success(f"✅ Dataset loaded: **{df_raw.shape[0]:,} rows × {df_raw.shape[1]} columns**")


# ──────────────────────────────────────────────────────────────
# STAGE 1 – EDA
# ──────────────────────────────────────────────────────────────

if show_eda:
    st.markdown('<span class="stage-badge">Stage 1</span>', unsafe_allow_html=True)
    st.header("Exploratory Data Analysis")

    # Top metrics
    num_cols = df_raw.select_dtypes(include=np.number).columns.tolist()
    cat_cols = df_raw.select_dtypes(include=["object", "category"]).columns.tolist()
    null_total = df_raw.isnull().sum().sum()
    dupes = df_raw.duplicated().sum()
    mem_mb = df_raw.memory_usage(deep=True).sum() / 1024**2

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1: st.markdown(metric_card("Rows", f"{df_raw.shape[0]:,}"), unsafe_allow_html=True)
    with c2: st.markdown(metric_card("Columns", str(df_raw.shape[1])), unsafe_allow_html=True)
    with c3: st.markdown(metric_card("Numerical", str(len(num_cols))), unsafe_allow_html=True)
    with c4: st.markdown(metric_card("Total Nulls", f"{null_total:,}"), unsafe_allow_html=True)
    with c5: st.markdown(metric_card("Memory (MB)", f"{mem_mb:.2f}"), unsafe_allow_html=True)

    tab1, tab2, tab3, tab4, tab5 = st.tabs(["📋 Statistics", "📈 Distributions", "📦 Boxplots", "🌡️ Heatmap", "🔢 Categories"])

    with tab1:
        section_header("Numerical Statistics")
        stats = df_raw.select_dtypes(include=np.number).describe().T
        stats["skewness"] = df_raw.select_dtypes(include=np.number).skew()
        stats["kurtosis"] = df_raw.select_dtypes(include=np.number).kurtosis()
        stats["null_%"] = (df_raw.isnull().mean() * 100).round(2)
        st.dataframe(stats.round(4), use_container_width=True)

        if cat_cols:
            section_header("Categorical Statistics")
            cat_stats = []
            for col in cat_cols:
                vc = df_raw[col].value_counts()
                cat_stats.append({"Column": col, "Unique Values": df_raw[col].nunique(),
                                  "Top Category": vc.index[0], "Top Count": int(vc.iloc[0]),
                                  "Top %": f"{vc.iloc[0]/len(df_raw)*100:.1f}%",
                                  "Null Count": int(df_raw[col].isna().sum())})
            st.dataframe(pd.DataFrame(cat_stats), use_container_width=True)

    with tab2:
        section_header("Feature Distributions (Histogram + KDE)")
        sel_col = st.selectbox("Select feature", num_cols, key="hist_col")
        fig = px.histogram(df_raw, x=sel_col, nbins=60, marginal="violin",
                           color_discrete_sequence=["#4C72B0"],
                           title=f"Distribution of {sel_col}", **_PX)
        fig.update_layout(**_BGCOLOR)
        st.plotly_chart(fig, use_container_width=True)

        section_header("All Numerical Histograms")
        n_per_row = 3
        rows_needed = int(np.ceil(len(num_cols) / n_per_row))
        fig_grid = make_subplots(rows=rows_needed, cols=n_per_row,
                                 subplot_titles=num_cols)
        palette = px.colors.qualitative.Vivid
        for i, col in enumerate(num_cols):
            r = i // n_per_row + 1
            c = i % n_per_row + 1
            vals = df_raw[col].dropna()
            fig_grid.add_trace(go.Histogram(x=vals, name=col, showlegend=False,
                                            marker_color=palette[i % len(palette)], opacity=0.8), row=r, col=c)
        fig_grid.update_layout(height=280 * rows_needed, title_text="All Feature Histograms",
                               **DARK_TEMPLATE)
        st.plotly_chart(fig_grid, use_container_width=True)

    with tab3:
        section_header("Boxplots – All Numerical Features")
        fig_box = plotly_box(df_raw, num_cols, "Boxplots – Raw Data")
        st.plotly_chart(fig_box, use_container_width=True)

    with tab4:
        section_header("Correlation Heatmap")
        fig_hm = plotly_corr(df_raw, "Correlation Heatmap – Raw Data")
        st.plotly_chart(fig_hm, use_container_width=True)

    with tab5:
        if cat_cols:
            for col in cat_cols:
                section_header(f"Count Plot – {col}")
                vc = df_raw[col].value_counts().reset_index()
                vc.columns = [col, "count"]
                fig_c = px.bar(vc, x=col, y="count", text="count",
                               color="count", color_continuous_scale="Viridis",
                               title=f"Count Plot – {col}", **_PX)
                fig_c.update_layout(**_BGCOLOR)
                fig_c.update_traces(textposition="outside")
                st.plotly_chart(fig_c, use_container_width=True)
        else:
            st.info("No categorical columns in raw data.")

    st.markdown("---")


# ──────────────────────────────────────────────────────────────
# STAGE 2 – Missing Values
# ──────────────────────────────────────────────────────────────

if show_missing:
    st.markdown('<span class="stage-badge">Stage 2</span>', unsafe_allow_html=True)
    st.header("Missing Value Treatment")

    null_df = pd.DataFrame({
        "Column": df_raw.columns,
        "Null Count": df_raw.isnull().sum().values,
        "Null %": (df_raw.isnull().mean() * 100).round(2).values,
        "Strategy": ["Drop rows" if p < missing_low
                     else "KNNImputer" if p > missing_high
                     else "Median/Mode Imputation"
                     for p in (df_raw.isnull().mean() * 100).values]
    }).query("`Null Count` > 0")

    col1, col2 = st.columns([1, 1])
    with col1:
        section_header("Missing Value Analysis")
        st.dataframe(null_df, use_container_width=True)

    with col2:
        section_header("Missing % by Column")
        if not null_df.empty:
            fig_null = px.bar(null_df, x="Column", y="Null %", color="Strategy",
                              text="Null %", title="Missing Value % per Column",
                              color_discrete_sequence=["#2ecc71", "#f0a500", "#e74c3c"],
                              **_PX)
            fig_null.update_layout(**_BGCOLOR)
            fig_null.add_hline(y=missing_low, line_dash="dash", line_color="white",
                               annotation_text=f"{missing_low}% threshold")
            fig_null.add_hline(y=missing_high, line_dash="dash", line_color="#e74c3c",
                               annotation_text=f"{missing_high}% threshold")
            st.plotly_chart(fig_null, use_container_width=True)
        else:
            st.info("✅ No missing values in dataset!")

    with st.spinner("Applying missing value treatment…"):
        df_mv, mv_log = stage_missing(df_raw)

    st.success(f"✅ Treatment complete. Remaining nulls: **{df_mv.isnull().sum().sum()}**")
    if not mv_log.empty:
        section_header("Treatment Log")
        st.dataframe(mv_log, use_container_width=True)
    st.markdown("---")


# ──────────────────────────────────────────────────────────────
# STAGE 3 – Outliers
# ──────────────────────────────────────────────────────────────

if show_outliers:
    st.markdown('<span class="stage-badge">Stage 3</span>', unsafe_allow_html=True)
    st.header("Outlier Detection & Treatment")

    with st.spinner("Detecting and treating outliers…"):
        df_out, outlier_log = stage_outliers(df_mv)

    section_header("Detection Report: IQR vs Z-Score")
    st.dataframe(outlier_log, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        section_header("Outlier Count Comparison")
        fig_oc = go.Figure()
        fig_oc.add_trace(go.Bar(x=outlier_log["Column"], y=outlier_log["IQR Outliers"],
                                name="IQR", marker_color="#4C72B0"))
        fig_oc.add_trace(go.Bar(x=outlier_log["Column"], y=outlier_log["Z-Score Outliers"],
                                name="Z-Score", marker_color="#f0a500"))
        fig_oc.update_layout(barmode="group", title="IQR vs Z-Score Outlier Counts",
                             xaxis_tickangle=-40, **DARK_TEMPLATE)
        st.plotly_chart(fig_oc, use_container_width=True)

    with col2:
        section_header("Before vs After Winsorization")
        sel_out_col = st.selectbox("Select column", df_mv.select_dtypes(include=np.number).columns.tolist(), key="out_col")
        fig_bef_aft = go.Figure()
        fig_bef_aft.add_trace(go.Box(y=df_mv[sel_out_col].dropna(), name="Before",
                                     marker_color="#e74c3c", boxmean=True))
        fig_bef_aft.add_trace(go.Box(y=df_out[sel_out_col].dropna(), name="After (Winsorized)",
                                     marker_color="#2ecc71", boxmean=True))
        fig_bef_aft.update_layout(title=f"{sel_out_col} – Before vs After", **DARK_TEMPLATE)
        st.plotly_chart(fig_bef_aft, use_container_width=True)

    st.success("✅ Winsorization applied via `numpy.clip()`. No rows deleted.")
    st.markdown("---")


# ──────────────────────────────────────────────────────────────
# STAGE 4 – Feature Engineering
# ──────────────────────────────────────────────────────────────

if show_feat_eng:
    st.markdown('<span class="stage-badge">Stage 4</span>', unsafe_allow_html=True)
    st.header("Feature Engineering")

    with st.spinner("Creating engineered features…"):
        df_feat, feat_log = stage_feature_engineering(df_out)

    c1, c2 = st.columns([1, 2])
    with c1:
        section_header("Features Created")
        st.dataframe(pd.DataFrame(feat_log), use_container_width=True)

    with c2:
        section_header("Engineered Feature Distributions")
        target = "median_house_value"
        new_num_feats = [r["Feature"] for r in feat_log
                         if r["Feature"] in df_feat.columns
                         and pd.api.types.is_numeric_dtype(df_feat[r["Feature"]])]
        if new_num_feats:
            corrs = {f: round(df_feat[f].corr(df_feat[target]), 4)
                     for f in new_num_feats if target in df_feat.columns}
            corr_df = pd.DataFrame(list(corrs.items()), columns=["Feature", "Target Correlation"])
            fig_corr_feats = px.bar(corr_df, x="Feature", y="Target Correlation",
                                    color="Target Correlation",
                                    color_continuous_scale="RdYlGn",
                                    title="Engineered Features – Correlation with Target",
                                    **_PX)
            fig_corr_feats.update_layout(**_BGCOLOR)
            st.plotly_chart(fig_corr_feats, use_container_width=True)

    section_header("Engineered Feature Histograms")
    if new_num_feats:
        cols_feats = st.columns(min(3, len(new_num_feats)))
        for i, feat in enumerate(new_num_feats[:6]):
            with cols_feats[i % len(cols_feats)]:
                fig_f = px.histogram(df_feat, x=feat, nbins=40, title=feat,
                                     color_discrete_sequence=["#9b59b6"], **_PX)
                fig_f.update_layout(**_BGCOLOR)
                st.plotly_chart(fig_f, use_container_width=True)

    st.success(f"✅ {len(feat_log)} new features created.")
    st.markdown("---")


# ──────────────────────────────────────────────────────────────
# STAGE 5 – Encoding
# ──────────────────────────────────────────────────────────────

if show_encoding:
    st.markdown('<span class="stage-badge">Stage 5</span>', unsafe_allow_html=True)
    st.header("Categorical Encoding")

    with st.spinner("Encoding categorical columns…"):
        df_enc, enc_log = stage_encoding(df_feat)

    c1, c2 = st.columns([1, 2])
    with c1:
        section_header("Encoding Decisions")
        st.dataframe(enc_log, use_container_width=True)
    with c2:
        section_header("Shape Change")
        shape_data = pd.DataFrame({
            "Stage": ["Before Encoding", "After Encoding"],
            "Columns": [df_feat.shape[1], df_enc.shape[1]],
        })
        fig_shape = px.bar(shape_data, x="Stage", y="Columns", text="Columns",
                           color="Stage",
                           color_discrete_sequence=["#4C72B0", "#2ecc71"],
                           title="Column Count Before vs After Encoding", **_PX)
        fig_shape.update_layout(**_BGCOLOR)
        fig_shape.update_traces(textposition="outside")
        st.plotly_chart(fig_shape, use_container_width=True)

    st.success(f"✅ Encoding complete. Shape: {df_feat.shape} → {df_enc.shape}")
    st.markdown("---")


# ──────────────────────────────────────────────────────────────
# STAGE 6 – Multicollinearity
# ──────────────────────────────────────────────────────────────

if show_multicol:
    st.markdown('<span class="stage-badge">Stage 6</span>', unsafe_allow_html=True)
    st.header("Multicollinearity Reduction")

    with st.spinner("Analysing correlations…"):
        df_mc, high_corr_pairs, decisions = stage_multicollinearity(df_enc, threshold=corr_thresh)

    col1, col2 = st.columns(2)
    with col1:
        section_header(f"Correlation Heatmap – Before (threshold {corr_thresh})")
        st.plotly_chart(plotly_corr(df_enc, "Before Reduction"), use_container_width=True)
    with col2:
        section_header("Correlation Heatmap – After")
        st.plotly_chart(plotly_corr(df_mc, "After Reduction"), use_container_width=True)

    if not high_corr_pairs.empty:
        section_header(f"High Correlation Pairs (|r| > {corr_thresh})")
        st.dataframe(high_corr_pairs, use_container_width=True)

    if decisions:
        section_header("Drop Decisions")
        st.dataframe(pd.DataFrame(decisions), use_container_width=True)

    dropped_count = df_enc.shape[1] - df_mc.shape[1]
    st.success(f"✅ {dropped_count} feature(s) dropped. Shape: {df_enc.shape} → {df_mc.shape}")
    st.markdown("---")


# ──────────────────────────────────────────────────────────────
# STAGE 7 – Scaling
# ──────────────────────────────────────────────────────────────

if show_scaling:
    st.markdown('<span class="stage-badge">Stage 7</span>', unsafe_allow_html=True)
    st.header("Feature Scaling")

    with st.spinner("Scaling features…"):
        df_scaled, scale_log = stage_scaling(df_mc, skew_thresh=skew_thresh)

    c1, c2 = st.columns([1, 2])
    with c1:
        section_header("Scaling Assignments")
        st.dataframe(scale_log, use_container_width=True)
        if not scale_log.empty:
            scaler_counts = scale_log["Scaler"].value_counts().reset_index()
            scaler_counts.columns = ["Scaler", "Count"]
            fig_pie = px.pie(scaler_counts, names="Scaler", values="Count",
                             color_discrete_sequence=["#4C72B0", "#f0a500"],
                             title="Scaler Distribution", **_PX)
            fig_pie.update_layout(**_BGCOLOR)
            st.plotly_chart(fig_pie, use_container_width=True)

    with c2:
        section_header("Before vs After Scaling")
        scaled_cols = scale_log["Column"].tolist() if not scale_log.empty else []
        if scaled_cols:
            sel_scale = st.selectbox("Select column", scaled_cols[:min(10, len(scaled_cols))], key="scale_col")
            fig_scale = go.Figure()
            fig_scale.add_trace(go.Histogram(x=df_mc[sel_scale].dropna(), name="Before",
                                              marker_color="#e74c3c", opacity=0.7, nbinsx=50))
            fig_scale.add_trace(go.Histogram(x=df_scaled[sel_scale].dropna(), name="After",
                                              marker_color="#2ecc71", opacity=0.7, nbinsx=50))
            fig_scale.update_layout(barmode="overlay", title=f"{sel_scale} – Before vs After Scaling",
                                    **DARK_TEMPLATE)
            st.plotly_chart(fig_scale, use_container_width=True)

    st.success("✅ Scaling complete. Target column excluded.")
    st.markdown("---")


# ──────────────────────────────────────────────────────────────
# STAGE 8 – Validation
# ──────────────────────────────────────────────────────────────

st.markdown('<span class="stage-badge">Stage 8</span>', unsafe_allow_html=True)
st.header("Data Validation")

final_df = df_scaled if show_scaling else (df_mc if show_multicol else df_enc)

checks = [
    {"Check": "Missing Values",        "Status": "✅ PASS" if final_df.isnull().sum().sum() == 0 else "❌ FAIL",
     "Detail": f"{final_df.isnull().sum().sum()} missing values"},
    {"Check": "Duplicate Rows",        "Status": "✅ PASS" if final_df.duplicated().sum() == 0 else "⚠️ WARN",
     "Detail": f"{final_df.duplicated().sum()} duplicates"},
    {"Check": "Infinite Values",       "Status": "✅ PASS" if not np.isinf(final_df.select_dtypes(include=np.number).values).any() else "❌ FAIL",
     "Detail": f"{int(np.isinf(final_df.select_dtypes(include=np.number).values).sum())} inf values"},
    {"Check": "Object-type Columns",   "Status": "✅ PASS" if len(final_df.select_dtypes(include='object').columns) == 0 else "⚠️ WARN",
     "Detail": f"Object cols: {final_df.select_dtypes(include='object').columns.tolist()}"},
    {"Check": "Dataset Shape",         "Status": "✅ PASS" if final_df.shape[0] > 1000 else "❌ FAIL",
     "Detail": f"{final_df.shape[0]:,} rows × {final_df.shape[1]} cols"},
    {"Check": "Target Column Present", "Status": "✅ PASS" if "median_house_value" in final_df.columns else "❌ FAIL",
     "Detail": "median_house_value found" if "median_house_value" in final_df.columns else "TARGET MISSING!"},
]
checks_df = pd.DataFrame(checks)

col1, col2 = st.columns([1, 2])
with col1:
    section_header("Validation Results")
    st.dataframe(checks_df, use_container_width=True)
    passed = sum(1 for c in checks if "PASS" in c["Status"])
    st.metric("Checks Passed", f"{passed} / {len(checks)}")

with col2:
    section_header("Final Dataset Preview")
    st.dataframe(final_df.head(20), use_container_width=True)

st.markdown("---")


# ──────────────────────────────────────────────────────────────
# STAGE 9 – Download
# ──────────────────────────────────────────────────────────────

if show_download:
    st.markdown('<span class="stage-badge">STAGE 9</span>', unsafe_allow_html=True)
    st.header("💾 Download Final Dataset")

    c1, c2, c3 = st.columns(3)
    with c1:
        csv_buf = io.StringIO()
        final_df.to_csv(csv_buf, index=False)
        st.download_button(
            "⬇️ Download CSV",
            data=csv_buf.getvalue(),
            file_name="housing_cleaned.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with c2:
        xlsx_buf = io.BytesIO()
        with pd.ExcelWriter(xlsx_buf, engine="openpyxl") as writer:
            final_df.to_excel(writer, index=False)
        st.download_button(
            "⬇️ Download XLSX",
            data=xlsx_buf.getvalue(),
            file_name="housing_cleaned.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )
    with c3:
        raw_buf = io.StringIO()
        df_raw.to_csv(raw_buf, index=False)
        st.download_button(
            "⬇️ Download Raw CSV",
            data=raw_buf.getvalue(),
            file_name="housing_raw.csv",
            mime="text/csv",
            use_container_width=True,
        )

    st.markdown(f"""
    <div style="background:linear-gradient(135deg,#1a1a2e,#16213e);
                border:1px solid #2ecc71;border-radius:12px;padding:24px;margin-top:16px;">
      <h3 style="color:#2ecc71;margin:0 0 12px;">🎉 Pipeline Complete!</h3>
      <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px;">
        <div><b style="color:#f0a500;">Raw Shape</b><br><span style="color:white;">{df_raw.shape[0]:,} × {df_raw.shape[1]}</span></div>
        <div><b style="color:#f0a500;">Final Shape</b><br><span style="color:white;">{final_df.shape[0]:,} × {final_df.shape[1]}</span></div>
        <div><b style="color:#f0a500;">Features Engineered</b><br><span style="color:white;">5 new features</span></div>
      </div>
    </div>
    """, unsafe_allow_html=True)
