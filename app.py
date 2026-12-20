"""
AI Data Analyst Pro
-------------------
Production-ready, executive SaaS analytics platform built with Streamlit,
Plotly, scikit-learn, statsmodels, and Google Gemini.

Features:
  1. Data Studio       - Live health score, audit log, one-click auto-clean & governance tools
  2. Auto-EDA          - Schema profiling, descriptive stats, distributions, time trends & correlations
  3. Forecasting Studio - Holt-Winters Exponential Smoothing & Random Forest Regressor with
                          holdout validation (MAE, RMSE, MAPE), confidence bands & CSV export
  4. What-If Simulator - Interactive financial growth & margin-improvement scenario modeling
  5. AI Analyst        - One-click Executive Strategy Report & safe Text-to-Chart Gemini chat (BYOK)

Author: Mohamed Gomaa
"""

from __future__ import annotations

import html
import io
import json
import os
import re
import warnings
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from google import genai

try:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_absolute_error

    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

try:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False


# =============================================================================
# 1. CONFIGURATION & EXECUTIVE DESIGN SYSTEM (Obsidian Navy & Champagne Gold)
# =============================================================================
st.set_page_config(
    page_title="AI Data Analyst Pro",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Color tokens shared across CSS and Plotly visualizations
PALETTE = {
    "bg_canvas": "#060b16",
    "bg_surface": "#0c1425",
    "bg_surface_elevated": "#111c33",
    "border": "rgba(148, 163, 184, 0.16)",
    "border_gold": "rgba(229, 193, 88, 0.42)",
    "gold": "#e5c158",
    "gold_deep": "#c9a227",
    "cyan": "#38bdf8",
    "emerald": "#10b981",
    "rose": "#f43f5e",
    "indigo": "#818cf8",
    "amber": "#f59e0b",
    "teal": "#14b8a6",
    "text_primary": "#f1f5f9",
    "text_secondary": "#94a3b8",
    "text_muted": "#64748b",
    "grid": "rgba(148, 163, 184, 0.12)",
}

CHART_COLORS = [
    PALETTE["gold"],
    PALETTE["cyan"],
    PALETTE["emerald"],
    PALETTE["indigo"],
    PALETTE["amber"],
    PALETTE["teal"],
    PALETTE["rose"],
]

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Cairo:wght@400;600;700&display=swap');

:root {
    --bg-canvas: #060b16;
    --bg-surface: #0c1425;
    --bg-elevated: #111c33;
    --border-subtle: rgba(148, 163, 184, 0.16);
    --border-gold: rgba(229, 193, 88, 0.45);
    --gold: #e5c158;
    --gold-deep: #c9a227;
    --cyan: #38bdf8;
    --emerald: #10b981;
    --rose: #f43f5e;
    --text-main: #f1f5f9;
    --text-muted: #94a3b8;
}

html, body, [class*="css"] {
    font-family: 'Inter', 'Cairo', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse 80% 45% at 50% -10%, rgba(201, 162, 39, 0.11), transparent 60%),
        radial-gradient(ellipse 60% 40% at 95% 15%, rgba(56, 189, 248, 0.06), transparent 55%),
        var(--bg-canvas);
    color: var(--text-main);
}

/* Main container spacing */
.block-container {
    padding-top: 1.4rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1400px;
}

/* Hide default footer chrome while keeping header toggle usable */
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] {
    background: transparent !important;
}

/* Sidebar Styling */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #09101f 0%, #070d19 100%);
    border-right: 1px solid var(--border-subtle);
}
section[data-testid="stSidebar"] hr {
    border-color: rgba(148, 163, 184, 0.14);
    margin: 1rem 0;
}

.sidebar-brand {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 0.35rem 0 0.85rem 0;
}
.sidebar-logo {
    width: 38px;
    height: 38px;
    border-radius: 10px;
    display: flex;
    align-items: center;
    justify-content: center;
    background: linear-gradient(135deg, rgba(229, 193, 88, 0.22), rgba(201, 162, 39, 0.08));
    border: 1px solid var(--border-gold);
    font-size: 1.15rem;
    flex-shrink: 0;
}
.sidebar-brand-title {
    font-size: 1.05rem;
    font-weight: 800;
    color: #f8fafc;
    line-height: 1.15;
    letter-spacing: -0.02em;
}
.sidebar-brand-sub {
    font-size: 0.72rem;
    color: var(--text-muted);
    font-weight: 500;
}

.sidebar-section-label {
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: var(--gold);
    margin: 0.4rem 0 0.45rem 0;
}

.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 0.73rem;
    font-weight: 600;
    border: 1px solid var(--border-subtle);
    background: rgba(15, 23, 42, 0.75);
    color: #cbd5e1;
    margin-top: 0.25rem;
}
.status-pill.active-gold {
    border-color: rgba(229, 193, 88, 0.45);
    background: rgba(229, 193, 88, 0.1);
    color: #f3d57b;
}
.status-pill.active-green {
    border-color: rgba(16, 185, 129, 0.45);
    background: rgba(16, 185, 129, 0.1);
    color: #6ee7b7;
}
.status-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    display: inline-block;
}

/* Compact Hero Header */
.hero-wrapper {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 1rem;
    background: linear-gradient(135deg, rgba(12, 20, 37, 0.92), rgba(17, 28, 51, 0.65));
    border: 1px solid var(--border-subtle);
    border-left: 3px solid var(--gold);
    border-radius: 16px;
    padding: 1.25rem 1.6rem;
    margin-bottom: 1.15rem;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.32);
}
.hero-eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--gold);
    background: rgba(229, 193, 88, 0.1);
    border: 1px solid rgba(229, 193, 88, 0.3);
    padding: 3px 10px;
    border-radius: 999px;
    margin-bottom: 0.5rem;
}
.hero-title {
    margin: 0;
    font-size: 1.85rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    line-height: 1.15;
    background: linear-gradient(90deg, #ffffff 0%, #e5c158 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero-subtitle {
    margin: 0.35rem 0 0 0;
    font-size: 0.92rem;
    color: var(--text-muted);
    max-width: 680px;
    line-height: 1.45;
}
.hero-meta-group {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    align-items: center;
}
.hero-chip {
    background: rgba(6, 11, 22, 0.72);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: 0.42rem 0.78rem;
    font-size: 0.78rem;
    color: #cbd5e1;
    font-weight: 500;
}
.hero-chip strong {
    color: var(--gold);
    font-weight: 700;
}

/* KPI Cards with subtle hover elevation */
.kpi-card {
    background: linear-gradient(160deg, #0d1629 0%, #0a1120 100%);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 1rem 1.15rem;
    transition: transform 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.25);
    height: 100%;
}
.kpi-card:hover {
    transform: translateY(-2px);
    border-color: var(--border-gold);
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.4), 0 0 0 1px rgba(229, 193, 88, 0.12);
}
.kpi-card.accent-gold { border-top: 2px solid var(--gold); }
.kpi-card.accent-cyan { border-top: 2px solid var(--cyan); }
.kpi-card.accent-emerald { border-top: 2px solid var(--emerald); }
.kpi-card.accent-rose { border-top: 2px solid var(--rose); }
.kpi-card.accent-indigo { border-top: 2px solid #818cf8; }

.kpi-label {
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 0.35rem;
}
.kpi-value {
    font-size: 1.55rem;
    font-weight: 800;
    color: #f8fafc;
    letter-spacing: -0.02em;
    font-variant-numeric: tabular-nums;
    line-height: 1.2;
}
.kpi-value.gold { color: var(--gold); }
.kpi-delta {
    display: inline-block;
    margin-top: 0.32rem;
    font-size: 0.75rem;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 999px;
}
.kpi-delta.pos {
    color: #6ee7b7;
    background: rgba(16, 185, 129, 0.12);
}
.kpi-delta.neg {
    color: #fda4af;
    background: rgba(244, 63, 94, 0.12);
}
.kpi-delta.neutral {
    color: #cbd5e1;
    background: rgba(148, 163, 184, 0.12);
}

/* Section Headers */
.section-header {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 1.08rem;
    font-weight: 700;
    color: #f8fafc;
    letter-spacing: -0.01em;
    border-left: 3px solid var(--gold);
    padding-left: 11px;
    margin: 1.15rem 0 0.65rem 0;
}

.callout-banner {
    background: rgba(12, 20, 37, 0.85);
    border: 1px solid rgba(229, 193, 88, 0.32);
    border-left: 3px solid var(--gold);
    border-radius: 10px;
    padding: 0.78rem 1rem;
    color: #e2e8f0;
    font-size: 0.88rem;
    line-height: 1.5;
    margin: 0.65rem 0 0.9rem 0;
}
.callout-banner strong { color: var(--gold); }

/* Landing Screen Cards */
.landing-hero {
    background: linear-gradient(145deg, rgba(12, 20, 37, 0.96), rgba(9, 15, 29, 0.92));
    border: 1px dashed rgba(229, 193, 88, 0.42);
    border-radius: 18px;
    padding: 2.2rem 2rem;
    text-align: center;
    margin: 0.75rem 0 1.35rem 0;
}
.landing-hero h2 {
    margin: 0 0 0.55rem 0;
    font-size: 1.45rem;
    font-weight: 800;
    color: #f8fafc;
}
.landing-hero p {
    color: var(--text-muted);
    font-size: 0.95rem;
    max-width: 620px;
    margin: 0 auto;
    line-height: 1.55;
}
.feature-card {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 1.15rem 1.2rem;
    height: 100%;
    transition: border-color 0.2s ease, transform 0.2s ease;
}
.feature-card:hover {
    border-color: var(--border-gold);
    transform: translateY(-2px);
}
.feature-icon {
    font-size: 1.35rem;
    margin-bottom: 0.45rem;
}
.feature-title {
    font-size: 0.95rem;
    font-weight: 700;
    color: #f8fafc;
    margin-bottom: 0.25rem;
}
.feature-desc {
    font-size: 0.82rem;
    color: var(--text-muted);
    line-height: 1.45;
}

/* Tabs Polish */
.stTabs [data-baseweb="tab-list"] {
    gap: 6px;
    background: rgba(12, 20, 37, 0.78);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 5px;
}
.stTabs [data-baseweb="tab"] {
    height: 40px;
    border-radius: 8px;
    padding: 0 16px;
    color: var(--text-muted);
    font-weight: 600;
    font-size: 0.86rem;
    background: transparent;
    border: none;
    transition: all 0.15s ease;
}
.stTabs [data-baseweb="tab"]:hover {
    color: #f8fafc;
    background: rgba(148, 163, 184, 0.08);
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(90deg, rgba(229, 193, 88, 0.18), rgba(201, 162, 39, 0.08)) !important;
    color: var(--gold) !important;
    border: 1px solid rgba(229, 193, 88, 0.36) !important;
}
.stTabs [data-baseweb="tab-highlight"] {
    display: none;
}

/* Buttons */
div.stButton > button,
div.stDownloadButton > button {
    border-radius: 9px;
    font-weight: 600;
    font-size: 0.84rem;
    border: 1px solid var(--border-subtle);
    background-color: var(--bg-elevated);
    color: #e2e8f0;
    transition: all 0.16s ease;
}
div.stButton > button:hover,
div.stDownloadButton > button:hover {
    border-color: var(--border-gold);
    color: var(--gold);
    background-color: #15223d;
}
div.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #c9a227 0%, #e5c158 100%);
    color: #060b16 !important;
    font-weight: 700;
    border: none;
    box-shadow: 0 4px 14px rgba(201, 162, 39, 0.25);
}
div.stButton > button[kind="primary"]:hover {
    background: linear-gradient(90deg, #d8b238 0%, #f1d478 100%);
    color: #060b16 !important;
    box-shadow: 0 6px 20px rgba(229, 193, 88, 0.35);
}

/* Expanders & Dataframes */
div[data-testid="stExpander"] {
    background: rgba(12, 20, 37, 0.65);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
}
div[data-testid="stFileUploader"] section {
    background: rgba(12, 20, 37, 0.72);
    border: 1px dashed rgba(148, 163, 184, 0.32);
    border-radius: 12px;
}
div[data-testid="stFileUploader"] section:hover {
    border-color: var(--border-gold);
}

/* AI Response Card & Bordered Containers */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: linear-gradient(155deg, rgba(13, 22, 41, 0.92) 0%, rgba(9, 16, 31, 0.88) 100%);
    border: 1px solid rgba(229, 193, 88, 0.28) !important;
    border-radius: 14px !important;
    padding: 0.35rem 0.65rem;
}
.ai-query-tag {
    display: inline-block;
    font-size: 0.76rem;
    font-weight: 700;
    color: var(--cyan);
    background: rgba(56, 189, 248, 0.1);
    border: 1px solid rgba(56, 189, 248, 0.3);
    border-radius: 999px;
    padding: 2px 10px;
    margin-bottom: 0.5rem;
}

.footer-credit {
    text-align: center;
    font-size: 0.78rem;
    color: var(--text-muted);
    padding-top: 0.5rem;
    line-height: 1.5;
}
.footer-credit strong {
    color: var(--gold);
}
.footer-github-link {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    margin-top: 6px;
    padding: 3px 10px;
    border-radius: 999px;
    border: 1px solid rgba(229, 193, 88, 0.25);
    background: rgba(12, 20, 37, 0.65);
    color: #cbd5e1 !important;
    font-size: 0.72rem;
    font-weight: 600;
    text-decoration: none !important;
    transition: all 0.16s ease;
}
.footer-github-link:hover {
    border-color: var(--gold);
    color: var(--gold) !important;
    background: rgba(229, 193, 88, 0.1);
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# =============================================================================
# 2. VISUAL & UI HELPER COMPONENTS
# =============================================================================
def style_plotly_fig(
    fig: go.Figure,
    title: str = "",
    height: int = 420,
    hovermode: str = "closest",
) -> go.Figure:
    """Apply consistent transparent dark-navy & gold executive theme to Plotly figures."""
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(color=PALETTE["text_primary"], size=15, family="Inter, Cairo, sans-serif"),
            x=0.01,
            xanchor="left",
        ),
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#cbd5e1", family="Inter, Cairo, sans-serif", size=12),
        hovermode=hovermode,
        hoverlabel=dict(
            bgcolor="#0f172a",
            bordercolor="rgba(229, 193, 88, 0.5)",
            font=dict(color="#f8fafc", family="Inter, Cairo, sans-serif", size=12),
        ),
        legend=dict(
            font=dict(color="#e2e8f0", size=11.5),
            bgcolor="rgba(12, 20, 37, 0.72)",
            bordercolor="rgba(148, 163, 184, 0.18)",
            borderwidth=1,
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
        xaxis=dict(
            gridcolor=PALETTE["grid"],
            zerolinecolor="rgba(148, 163, 184, 0.22)",
            tickfont=dict(color="#94a3b8", size=11),
            title_font=dict(color="#cbd5e1", size=12),
            showline=True,
            linecolor="rgba(148, 163, 184, 0.16)",
        ),
        yaxis=dict(
            gridcolor=PALETTE["grid"],
            zerolinecolor="rgba(148, 163, 184, 0.22)",
            tickfont=dict(color="#94a3b8", size=11),
            title_font=dict(color="#cbd5e1", size=12),
            showline=False,
        ),
        margin=dict(l=28, r=24, t=64, b=36),
    )
    return fig


def render_kpi_card(
    label: str,
    value: str,
    accent: str = "gold",
    delta: str | None = None,
    delta_kind: str = "neutral",
    value_gold: bool = False,
) -> None:
    """Render a styled HTML KPI card with optional delta pill."""
    val_cls = "kpi-value gold" if value_gold else "kpi-value"
    delta_html = (
        f'<div class="kpi-delta {delta_kind}">{html.escape(delta)}</div>'
        if delta
        else ""
    )
    st.markdown(
        f'<div class="kpi-card accent-{accent}">'
        f'<div class="kpi-label">{html.escape(label)}</div>'
        f'<div class="{val_cls}">{html.escape(value)}</div>'
        f"{delta_html}"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_section_header(title: str) -> None:
    """Render a consistent executive section heading."""
    st.markdown(
        f'<div class="section-header">{html.escape(title)}</div>',
        unsafe_allow_html=True,
    )


def render_callout(message_html: str) -> None:
    """Render a subtle highlighted insight callout banner."""
    st.markdown(
        f'<div class="callout-banner">{message_html}</div>',
        unsafe_allow_html=True,
    )


# =============================================================================
# 3. DATA LOADING & SYNTHETIC SAMPLE DATASET GENERATOR
# =============================================================================
@st.cache_data(show_spinner=False)
def generate_sample_data() -> pd.DataFrame:
    """
    Generate a realistic 18-month retail/SaaS sales time-series dataset in memory.
    Includes trend, weekly & annual seasonality, duplicate dates across regions,
    and a handful of real-world quality issues so visitors can test both
    Auto-Clean and Forecasting Studio immediately.
    """
    rng = np.random.default_rng(42)
    dates = pd.date_range("2025-07-01", periods=540, freq="D")

    regions = ["Cairo", "Alexandria", "Mansoura", "Aswan"]
    categories = ["Electronics", "Home Appliances", "Software & SaaS", "Accessories"]
    channels = ["Online", "Retail Store", "B2B Direct"]
    payments = ["Credit Card", "InstaPay", "Cash"]

    base_prices = {
        "Electronics": 420.0,
        "Home Appliances": 680.0,
        "Software & SaaS": 240.0,
        "Accessories": 85.0,
    }
    margin_ranges = {
        "Electronics": (0.18, 0.28),
        "Home Appliances": (0.20, 0.30),
        "Software & SaaS": (0.55, 0.72),
        "Accessories": (0.38, 0.52),
    }

    rows: list[dict[str, Any]] = []
    order_seq = 10001

    for idx, dt in enumerate(dates):
        # Smooth organic growth + gentle annual seasonality + crisp Thu-Sat retail peak
        trend = 1.0 + 0.34 * (idx / len(dates))
        annual_wave = 1.0 + 0.14 * np.sin(2 * np.pi * (dt.dayofyear - 230) / 365.25)
        weekly_boost = 1.18 if dt.dayofweek in (3, 4, 5) else 0.94
        demand_factor = trend * annual_wave * weekly_boost

        # Balanced daily category mix (4 records/day) across rotating regions
        for slot, cat in enumerate(categories):
            region = regions[(idx + slot) % len(regions)]
            channel = channels[(idx * 2 + slot) % len(channels)]
            payment = str(rng.choice(payments, p=[0.45, 0.35, 0.20]))

            qty = max(1, int(np.round((3.8 + rng.normal(0, 0.42)) * demand_factor)))
            unit_price = round(base_prices[cat] * (1.0 + rng.normal(0, 0.035)), 2)
            revenue = round(qty * unit_price, 2)

            low_m, high_m = margin_ranges[cat]
            margin_pct = float(rng.uniform(low_m, high_m))
            profit = round(revenue * margin_pct, 2)
            cost = round(revenue - profit, 2)

            rows.append(
                {
                    "order_id": f"ORD-{order_seq}",
                    "order_date": dt,
                    "region": region,
                    "category": cat,
                    "channel": channel,
                    "payment_method": payment,
                    "quantity": qty,
                    "unit_price": unit_price,
                    "total_sales": revenue,
                    "cost": cost,
                    "profit": profit,
                    "margin_pct": round(margin_pct * 100, 1),
                }
            )
            order_seq += 1

    df = pd.DataFrame(rows)

    # Inject light, realistic imperfections so visitors see ~98% Health Score -> 100% after Auto-Clean
    null_indices = rng.choice(df.index, size=84, replace=False)
    df.loc[null_indices[:44], "unit_price"] = np.nan
    df.loc[null_indices[44:66], "region"] = np.nan
    df.loc[null_indices[66:76], "channel"] = "N/A"
    df.loc[null_indices[76:], "payment_method"] = "  InstaPay  "
    dup_sample = df.sample(n=42, random_state=42)
    df = pd.concat([df, dup_sample], ignore_index=True)

    return df


@st.cache_data(show_spinner=False)
def load_uploaded_file(file_bytes: bytes, file_name: str) -> pd.DataFrame:
    """Cached CSV/Excel loader from raw bytes."""
    buffer = io.BytesIO(file_bytes)
    lower = file_name.lower()
    if lower.endswith(".csv"):
        # Handle UTF-8 (with or without BOM) gracefully, falling back to latin-1
        try:
            return pd.read_csv(buffer, encoding="utf-8-sig")
        except UnicodeDecodeError:
            buffer.seek(0)
            return pd.read_csv(buffer, encoding="latin-1")
    return pd.read_excel(buffer)


@st.cache_data(show_spinner=False)
def compute_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Compute rounded Pearson correlation matrix for numeric columns."""
    num_df = df.select_dtypes(include=np.number)
    return num_df.corr(numeric_only=True).round(2)


def load_demo_into_session() -> None:
    """Load synthetic sample dataset into session state without losing cleaning showcase."""
    demo = generate_sample_data()
    st.session_state.raw_df = demo.copy()
    st.session_state.df = demo.copy()
    st.session_state.clean_logs = [
        f"Loaded synthetic multi-region sales dataset ({len(demo):,} rows, 18 months). "
        "Includes minor nulls & duplicates so you can test Auto-Clean."
    ]
    st.session_state.file_signature = "demo_sales_v2"
    st.session_state.dataset_label = "Sample Sales (18M)"
    st.session_state.exec_report = None
    st.session_state.ai_history = []


# =============================================================================
# 4. DATA QUALITY, AUTO-CLEANING & COLUMN DETECTION UTILITIES
# =============================================================================
ID_KEYWORDS = ("id", "sku", "phone", "tel", "mobile", "zip", "postal", "code", "iban")
DATE_KEYWORDS = ("date", "time", "timestamp", "day", "month", "order_dt", "created", "updated", "تاريخ", "وقت")
TARGET_KEYWORDS = ("total_sales", "sales", "revenue", "amount", "profit", "income", "gmv", "price", "mrr", "arr")


def get_text_columns(df: pd.DataFrame) -> list[str]:
    """Return object, string, or category columns safely across pandas 2.x/3.x."""
    return df.select_dtypes(include=["object", "string", "category"]).columns.tolist()


def get_datetime_columns(df: pd.DataFrame) -> list[str]:
    """Return native datetime columns (including tz-aware)."""
    return df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()


def detect_date_columns(df: pd.DataFrame) -> list[str]:
    """
    Auto-detect native datetime columns AND parseable string/object date columns.
    Avoids false positives on plain numeric IDs/years.
    """
    detected: list[str] = []
    for col in df.columns:
        series = df[col]
        if pd.api.types.is_datetime64_any_dtype(series):
            detected.append(col)
            continue

        if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            continue

        non_null = series.dropna()
        if non_null.empty:
            continue

        sample = non_null.head(60).astype(str).str.strip()
        # Skip strings that look purely numeric (e.g., postal codes, IDs, integers)
        numeric_ratio = sample.str.match(r"^-?\d+(\.\d+)?$").mean()
        if numeric_ratio > 0.7:
            continue

        col_hint = any(k in col.lower() for k in DATE_KEYWORDS)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = pd.to_datetime(sample, errors="coerce")
        parse_rate = parsed.notna().mean()

        if parse_rate >= 0.8 or (col_hint and parse_rate >= 0.6):
            detected.append(col)

    return detected


def pick_default_target(num_cols: list[str]) -> int:
    """Pick the most intuitive numeric forecasting target (e.g., total_sales/revenue)."""
    if not num_cols:
        return 0
    for kw in TARGET_KEYWORDS:
        for idx, col in enumerate(num_cols):
            if kw in col.lower():
                return idx
    return len(num_cols) - 1


def calculate_health_score(df: pd.DataFrame) -> tuple[int, int, int]:
    """Compute a 0-100 data quality score based on completeness and uniqueness."""
    total_cells = max(df.shape[0] * df.shape[1], 1)
    nulls = int(df.isna().sum().sum())
    dups = int(df.duplicated().sum())
    null_penalty = (nulls / total_cells) * 60
    dup_penalty = (dups / max(len(df), 1)) * 40
    score = int(max(0, min(100, round(100 - null_penalty - dup_penalty))))
    return score, dups, nulls


def auto_clean_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Deterministic cleaning pipeline:
      - snake_case column header normalization
      - Exact duplicate removal
      - Whitespace trimming & hidden null token replacement
      - Safe date & numeric type inference (protects ID/SKU/code/leading-zero strings)
      - Missing value imputation (median for numeric, ffill/bfill for datetime, mode for text)
    """
    cleaned = df.copy()
    logs: list[str] = []

    # 1. Standardize column headers
    old_cols = list(cleaned.columns)
    new_cols = [re.sub(r"[^\w]+", "_", str(c).strip().lower()).strip("_") or f"col_{i}" for i, c in enumerate(old_cols)]
    # Ensure uniqueness after normalization
    seen: dict[str, int] = {}
    unique_cols: list[str] = []
    for c in new_cols:
        if c in seen:
            seen[c] += 1
            unique_cols.append(f"{c}_{seen[c]}")
        else:
            seen[c] = 0
            unique_cols.append(c)
    cleaned.columns = unique_cols
    if list(cleaned.columns) != old_cols:
        logs.append("Standardized column names to snake_case.")

    # 2. Trim whitespace & normalize hidden null tokens on text columns
    null_tokens = {"", "nan", "none", "null", "n/a", "na", "-", "?", "<na>"}
    trimmed_cols = 0
    for col in get_text_columns(cleaned):
        series = cleaned[col]
        is_missing = series.isna()
        str_vals = series.astype(str).str.strip()
        lower_vals = str_vals.str.lower()
        str_vals = str_vals.mask(is_missing | lower_vals.isin(null_tokens), np.nan)
        if not str_vals.equals(series):
            trimmed_cols += 1
        cleaned[col] = str_vals
    if trimmed_cols > 0:
        logs.append(f"Trimmed whitespace & normalized hidden nulls across {trimmed_cols} text column(s).")

    # 3. Drop exact duplicates
    dup_count = int(cleaned.duplicated().sum())
    if dup_count > 0:
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
        logs.append(f"Removed {dup_count:,} exact duplicate row(s).")

    # 4. Safe type inference (dates & numbers) with ID protection
    for col in cleaned.columns:
        series = cleaned[col]
        if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_datetime64_any_dtype(series):
            continue
        non_null = series.dropna()
        if non_null.empty:
            continue

        col_lower = col.lower()
        is_protected_id = any(tok in col_lower.split("_") or tok == col_lower for tok in ID_KEYWORDS)
        sample = non_null.head(80).astype(str).str.strip()
        has_leading_zeros = sample.str.match(r"^0\d+").any()

        # Try date parsing first when column looks date-like
        looks_numeric = sample.str.match(r"^-?\d+(\.\d+)?$").mean() > 0.7
        if not is_protected_id and not looks_numeric:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                parsed_dt = pd.to_datetime(series, errors="coerce")
            if parsed_dt.notna().sum() >= max(1, int(non_null.shape[0] * 0.8)):
                cleaned[col] = parsed_dt
                logs.append(f"Converted `{col}` to datetime.")
                continue

        # Try numeric parsing (skip protected IDs & leading-zero codes)
        if not is_protected_id and not has_leading_zeros:
            cleaned_num_str = series.astype(str).str.replace(",", "", regex=False).str.replace("$", "", regex=False)
            cleaned_num_str = cleaned_num_str.mask(series.isna(), np.nan)
            parsed_num = pd.to_numeric(cleaned_num_str, errors="coerce")
            if parsed_num.notna().sum() >= max(1, int(non_null.shape[0] * 0.85)):
                cleaned[col] = parsed_num
                logs.append(f"Converted `{col}` to numeric.")

    # 5. Impute remaining missing values
    null_before = int(cleaned.isna().sum().sum())
    if null_before > 0:
        for col in cleaned.columns:
            if cleaned[col].isna().sum() == 0:
                continue
            if pd.api.types.is_numeric_dtype(cleaned[col]):
                median_val = cleaned[col].median()
                cleaned[col] = cleaned[col].fillna(0 if pd.isna(median_val) else median_val)
            elif pd.api.types.is_datetime64_any_dtype(cleaned[col]):
                cleaned[col] = cleaned[col].ffill().bfill()
            else:
                mode_series = cleaned[col].mode()
                fill_val = mode_series.iloc[0] if not mode_series.empty else "Unknown"
                cleaned[col] = cleaned[col].fillna(fill_val)
        logs.append(f"Imputed {null_before:,} missing value(s) (median / mode / forward-fill).")

    if not logs:
        logs.append("Dataset is already spotless — no transformations required.")

    return cleaned, logs


# =============================================================================
# 5. FORECASTING STUDIO ENGINE (Holt-Winters & Random Forest Regressor)
# =============================================================================
def resolve_frequency(unique_dates: int, selection: str) -> tuple[str, str, int]:
    """Return (pandas resample rule, human unit label, seasonal period)."""
    if selection == "Auto":
        if unique_dates > 240:
            return "W", "week", 4
        if unique_dates > 60:
            return "D", "day", 7
        return "D", "day", 7
    if selection.startswith("Daily"):
        return "D", "day", 7
    if selection.startswith("Weekly"):
        return "W", "week", 52 if unique_dates >= 104 else 4
    return "ME", "month", 12


def prepare_time_series(
    df: pd.DataFrame,
    date_col: str,
    target_col: str,
    freq_selection: str,
    agg_method: str,
) -> tuple[pd.Series, str, str, int, dict[str, Any]]:
    """
    Aggregate duplicate timestamps, enforce a regular frequency grid,
    and cleanly impute missing intervals so ML/statistical models remain stable.
    """
    raw = df[[date_col, target_col]].copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw[date_col] = pd.to_datetime(raw[date_col], errors="coerce")
    raw[target_col] = pd.to_numeric(raw[target_col], errors="coerce")

    dropped_rows = int(raw.isna().any(axis=1).sum())
    raw = raw.dropna().sort_values(date_col)
    if raw.empty:
        raise ValueError("No valid date/numeric pairs remain after parsing the selected columns.")

    raw_rows = len(raw)
    unique_raw_dates = int(raw[date_col].dt.normalize().nunique())
    freq_rule, unit_label, seasonal_periods = resolve_frequency(unique_raw_dates, freq_selection)

    # Aggregate duplicate timestamps first, then resample onto regular grid
    indexed = raw.set_index(date_col)[target_col]
    if agg_method == "Mean":
        series = indexed.resample(freq_rule).mean()
    else:
        series = indexed.resample(freq_rule).sum(min_count=1)

    # Derive seasonal period from resampled period count (not raw day count)
    if freq_rule == "W":
        seasonal_periods = 52 if len(series) >= 104 else 4

    imputed_gaps = int(series.isna().sum())
    if imputed_gaps > 0:
        series = series.interpolate(method="linear").bfill().ffill()

    # Guard against trailing partial period that sums to zero
    trimmed_trailing = False
    if agg_method == "Sum" and len(series) > 8 and series.iloc[-1] == 0:
        series = series.iloc[:-1]
        trimmed_trailing = True

    meta = {
        "raw_rows": raw_rows,
        "dropped_rows": dropped_rows,
        "aggregated_periods": len(series),
        "duplicate_rows_collapsed": max(0, raw_rows - len(series)),
        "imputed_gaps": imputed_gaps,
        "trimmed_trailing_zero": trimmed_trailing,
        "freq_rule": freq_rule,
        "unit_label": unit_label,
        "seasonal_periods": seasonal_periods,
    }
    return series.astype(float), freq_rule, unit_label, seasonal_periods, meta


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | None]:
    """Compute MAE, RMSE, and zero-safe MAPE."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = float(mean_absolute_error(y_true, y_pred)) if SKLEARN_AVAILABLE else float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

    non_zero_mask = np.abs(y_true) > 1e-8
    if non_zero_mask.any():
        mape = float(np.mean(np.abs((y_true[non_zero_mask] - y_pred[non_zero_mask]) / y_true[non_zero_mask])) * 100.0)
    else:
        mape = None
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape}


def _fit_predict_holt_winters(
    train: pd.Series,
    steps: int,
    seasonal_periods: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Fit Holt-Winters Exponential Smoothing with graceful seasonal/additive fallbacks."""
    if not STATSMODELS_AVAILABLE:
        raise ImportError("statsmodels is not installed. Run `pip install statsmodels`.")

    y_train = train.values.astype(float)
    allow_nonneg = bool(np.all(y_train >= 0))
    use_seasonal = seasonal_periods >= 2 and len(train) >= max(2 * seasonal_periods, 8)
    seasonal_mode = "add" if use_seasonal else None
    trend_mode = "add" if len(train) >= 6 else None

    config_desc = f"trend={trend_mode or 'none'}, seasonal={seasonal_mode or 'none'}"
    if use_seasonal:
        config_desc += f" (period={seasonal_periods})"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model = ExponentialSmoothing(
                train,
                trend=trend_mode,
                seasonal=seasonal_mode,
                seasonal_periods=seasonal_periods if use_seasonal else None,
                damped_trend=bool(trend_mode),
                initialization_method="estimated",
            ).fit(optimized=True)
        except Exception:
            # Fallback to simpler additive trend without seasonality
            model = ExponentialSmoothing(
                train,
                trend=trend_mode,
                seasonal=None,
                initialization_method="estimated",
            ).fit(optimized=True)
            config_desc = f"trend={trend_mode or 'none'}, seasonal=none (fallback)"

        preds = np.asarray(model.forecast(steps), dtype=float)
        resid = np.asarray(model.resid, dtype=float)

    sigma = float(np.nanstd(resid, ddof=1)) if len(resid) > 2 else float(np.std(y_train) * 0.1)
    if not np.isfinite(sigma) or sigma == 0:
        sigma = max(float(np.std(y_train)) * 0.08, 1e-6)

    horizon_scale = np.sqrt(np.arange(1, steps + 1, dtype=float))
    margin = 1.96 * sigma * horizon_scale
    lower = preds - margin
    upper = preds + margin

    if allow_nonneg:
        preds = np.maximum(0.0, preds)
        lower = np.maximum(0.0, lower)

    return preds, lower, upper, config_desc


def _build_rf_feature_frame(series: pd.Series, max_lag: int) -> pd.DataFrame:
    """Create leak-free lag, rolling, and calendar features for Random Forest."""
    df_feat = pd.DataFrame({"y": series.values.astype(float)}, index=series.index)
    df_feat["time_idx"] = np.arange(len(series), dtype=float)
    df_feat["day_of_week"] = df_feat.index.dayofweek
    df_feat["day_of_month"] = df_feat.index.day
    df_feat["month"] = df_feat.index.month
    df_feat["quarter"] = df_feat.index.quarter
    df_feat["year"] = df_feat.index.year
    df_feat["is_weekend"] = (df_feat.index.dayofweek >= 5).astype(int)

    lag_candidates = sorted({l for l in (1, 2, 3, max_lag) if 1 <= l <= max_lag})
    for lag in lag_candidates:
        df_feat[f"lag_{lag}"] = df_feat["y"].shift(lag)

    shifted = df_feat["y"].shift(1)
    roll_win = min(max(3, max_lag), 7)
    df_feat[f"roll_mean_{roll_win}"] = shifted.rolling(roll_win, min_periods=1).mean()
    df_feat[f"roll_std_{roll_win}"] = shifted.rolling(roll_win, min_periods=1).std().fillna(0.0)

    return df_feat


def _fit_predict_random_forest(
    train: pd.Series,
    future_dates: pd.DatetimeIndex,
    resid_floor: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float], str]:
    """Fit Random Forest Regressor with engineered time features & recursive forecasting."""
    if not SKLEARN_AVAILABLE:
        raise ImportError("scikit-learn is not installed. Run `pip install scikit-learn`.")

    y_train = train.values.astype(float)
    allow_nonneg = bool(np.all(y_train >= 0))

    max_lag = 7 if len(train) >= 28 else (4 if len(train) >= 16 else 3)
    roll_win = min(max(3, max_lag), 7)
    lag_list = sorted({l for l in (1, 2, 3, max_lag) if 1 <= l <= max_lag})

    feat_df = _build_rf_feature_frame(train, max_lag=max_lag).dropna()
    feature_cols = [c for c in feat_df.columns if c != "y"]
    X_train = feat_df[feature_cols].values
    y_fit = feat_df["y"].values

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=1,
    )
    model.fit(X_train, y_fit)

    # In-sample residual std used as baseline uncertainty floor alongside tree spread
    in_sample_pred = model.predict(X_train)
    in_sample_std = float(np.std(y_fit - in_sample_pred, ddof=1)) if len(y_fit) > 3 else 0.0
    base_resid_std = max(in_sample_std, resid_floor or 0.0)

    # Recursive multi-step forecast
    history = list(y_train)
    base_idx = len(train)
    preds: list[float] = []
    lowers: list[float] = []
    uppers: list[float] = []

    for step, dt in enumerate(future_dates):
        row_map: dict[str, float] = {
            "time_idx": float(base_idx + step),
            "day_of_week": float(dt.dayofweek),
            "day_of_month": float(dt.day),
            "month": float(dt.month),
            "quarter": float(dt.quarter),
            "year": float(dt.year),
            "is_weekend": float(1 if dt.dayofweek >= 5 else 0),
        }
        for lag in lag_list:
            row_map[f"lag_{lag}"] = history[-lag] if len(history) >= lag else history[-1]

        recent_slice = history[-roll_win:]
        row_map[f"roll_mean_{roll_win}"] = float(np.mean(recent_slice))
        row_map[f"roll_std_{roll_win}"] = float(np.std(recent_slice)) if len(recent_slice) > 1 else 0.0

        x_step = np.array([[row_map[c] for c in feature_cols]], dtype=float)
        tree_preds = np.array([tree.predict(x_step)[0] for tree in model.estimators_], dtype=float)
        point = float(np.mean(tree_preds))
        tree_std = float(np.std(tree_preds, ddof=1)) if len(tree_preds) > 1 else 0.0

        # Combine tree ensemble dispersion with horizon-widening residual uncertainty
        combined_sigma = float(np.sqrt(tree_std**2 + (base_resid_std**2) * (1.0 + 0.08 * step)))
        margin = 1.96 * combined_sigma

        if allow_nonneg:
            point = max(0.0, point)
            lo = max(0.0, point - margin)
        else:
            lo = point - margin
        hi = point + margin

        preds.append(point)
        lowers.append(lo)
        uppers.append(hi)
        history.append(point)

    importances = {col: round(float(imp), 4) for col, imp in zip(feature_cols, model.feature_importances_)}
    config_desc = f"n_estimators=200, lags={lag_list}, rolling_window={roll_win}"
    return np.array(preds), np.array(lowers), np.array(uppers), importances, config_desc


@st.cache_data(show_spinner=False)
def run_forecast_pipeline(
    df: pd.DataFrame,
    date_col: str,
    target_col: str,
    freq_selection: str,
    agg_method: str,
    model_name: str,
    horizon: int,
) -> dict[str, Any]:
    """End-to-end cached forecasting pipeline with holdout validation & final refit."""
    series, freq_rule, unit_label, seasonal_periods, meta = prepare_time_series(
        df=df,
        date_col=date_col,
        target_col=target_col,
        freq_selection=freq_selection,
        agg_method=agg_method,
    )

    n = len(series)
    if n < 10:
        raise ValueError(
            f"Only {n} aggregated time period(s) were found. Please provide at least 10 periods "
            "(or switch to a finer frequency like Daily)."
        )

    # Determine holdout split (approx 20%, strictly bounded so training remains reliable)
    test_size = min(max(3, int(round(n * 0.2))), max(3, min(30, n // 3)))
    train_s = series.iloc[:-test_size]
    test_s = series.iloc[-test_size:]

    is_hw = "Holt-Winters" in model_name

    # 1. Holdout evaluation
    if is_hw:
        val_pred, _, _, _ = _fit_predict_holt_winters(train_s, steps=test_size, seasonal_periods=seasonal_periods)
    else:
        val_pred, _, _, _, _ = _fit_predict_random_forest(train_s, future_dates=test_s.index)

    metrics = compute_metrics(test_s.values, val_pred)
    holdout_resid_std = float(np.std(test_s.values - val_pred, ddof=1)) if len(val_pred) > 1 else 0.0

    # 2. Final refit on 100% of available history
    future_dates = pd.date_range(start=series.index[-1], periods=horizon + 1, freq=freq_rule)[1:]
    feature_importances: dict[str, float] = {}

    if is_hw:
        fc_vals, fc_low, fc_high, model_desc = _fit_predict_holt_winters(
            series, steps=horizon, seasonal_periods=seasonal_periods
        )
    else:
        fc_vals, fc_low, fc_high, feature_importances, model_desc = _fit_predict_random_forest(
            series, future_dates=future_dates, resid_floor=holdout_resid_std
        )

    forecast_df = pd.DataFrame(
        {
            "date": future_dates,
            "horizon_step": np.arange(1, horizon + 1),
            "forecast": np.round(fc_vals, 2),
            "lower_95": np.round(fc_low, 2),
            "upper_95": np.round(fc_high, 2),
            "model": model_name,
        }
    )

    holdout_df = pd.DataFrame(
        {
            "date": test_s.index,
            "actual": np.round(test_s.values, 2),
            "predicted": np.round(val_pred, 2),
            "error": np.round(test_s.values - val_pred, 2),
        }
    )

    # Prior equivalent-length window summary for delta pill
    prior_window = series.iloc[-min(len(series), horizon):]
    if agg_method == "Mean":
        fc_summary = float(np.mean(fc_vals))
        prior_summary = float(prior_window.mean())
    else:
        fc_summary = float(np.sum(fc_vals))
        prior_summary = float(prior_window.sum())

    pct_delta = ((fc_summary - prior_summary) / abs(prior_summary) * 100.0) if abs(prior_summary) > 1e-8 else 0.0

    return {
        "history": series,
        "holdout": holdout_df,
        "forecast": forecast_df,
        "metrics": metrics,
        "unit_label": unit_label,
        "meta": meta,
        "model_desc": model_desc,
        "feature_importances": feature_importances,
        "fc_summary": fc_summary,
        "prior_summary": prior_summary,
        "pct_delta": pct_delta,
        "split_date": test_s.index[0],
        "train_size": len(train_s),
        "test_size": test_size,
    }


# =============================================================================
# 6. GEMINI AI SERVICE LAYER (BYOK + Host Secret Fallback + Friendly Errors)
# =============================================================================
def resolve_api_key(byok_key: str) -> tuple[str | None, str]:
    """
    Resolve Gemini API key in priority order without ever exposing the value:
      1. User-supplied BYOK key from sidebar
      2. st.secrets["GEMINI_API_KEY"]
      3. Environment variable GEMINI_API_KEY
    """
    if byok_key and byok_key.strip():
        return byok_key.strip(), "byok"

    try:
        secret_val = st.secrets.get("GEMINI_API_KEY")
        if secret_val and str(secret_val).strip():
            return str(secret_val).strip(), "secret"
    except Exception:
        pass

    env_val = os.environ.get("GEMINI_API_KEY")
    if env_val and env_val.strip():
        return env_val.strip(), "env"

    return None, "none"


def classify_gemini_error(err_text: str) -> tuple[str, str]:
    """Map raw API exceptions into friendly, actionable UI messages."""
    low = err_text.lower()
    if any(tok in low for tok in ("429", "resource_exhausted", "quota", "rate limit", "too many requests")):
        return (
            "warning",
            "Gemini API rate limit reached (429). Please wait a moment and retry, or enter your own "
            "Gemini API key in the sidebar (BYOK) for uninterrupted access.",
        )
    if any(tok in low for tok in ("401", "403", "api_key_invalid", "invalid api key", "permission_denied")):
        return (
            "warning",
            "The provided Gemini API key was rejected or lacks permission. Please double-check your key "
            "in the sidebar and try again.",
        )
    if any(tok in low for tok in ("404", "not_found", "no longer available", "not found")):
        return (
            "warning",
            "The configured Gemini model was not found or has been deprecated (404). "
            "Please update the model list or try again with a supported Gemini model.",
        )
    if any(tok in low for tok in ("timeout", "connection", "network", "unreachable")):
        return (
            "warning",
            "Unable to reach the Gemini API due to a temporary network issue. Please try again shortly.",
        )
    return (
        "warning",
        "The AI service is temporarily unavailable. Please retry in a few seconds or switch to your own API key.",
    )


def ask_gemini(prompt: str, byok_key: str) -> tuple[str | None, str | None, str]:
    """
    Call Gemini with resilient multi-model fallback.
    Returns (response_text, error_message, severity_level).
    """
    api_key, _ = resolve_api_key(byok_key)
    if not api_key:
        return (
            None,
            "No Gemini API key detected. Add your own key in the sidebar under **AI Engine (BYOK)** "
            "to unlock Executive Reports and conversational Text-to-Chart.",
            "info",
        )

    # Verified active Gemini 3.x models ordered for low latency + resilient fallback
    models = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.5-flash", "gemini-3.8-flash"]
    last_err = ""
    try:
        client = genai.Client(api_key=api_key)
    except Exception as exc:
        sev, msg = classify_gemini_error(str(exc))
        return None, msg, sev

    for model_name in models:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
            )
            if response and getattr(response, "text", None):
                return response.text, None, "ok"
        except Exception as exc:
            last_err = str(exc)
            # Fail fast on authentication errors rather than retrying all models
            if any(k in last_err.lower() for k in ("401", "api_key_invalid", "invalid api key")):
                break
            continue

    sev, msg = classify_gemini_error(last_err)
    return None, msg, sev


def build_safe_ai_chart(df: pd.DataFrame, spec: dict[str, Any]) -> go.Figure | None:
    """Safely render a Plotly figure from a validated JSON chart specification (no exec)."""
    ctype = str(spec.get("chart_type", "bar")).lower().strip()
    x_col = spec.get("x")
    y_col = spec.get("y")
    color_col = spec.get("color")
    agg = str(spec.get("agg", "sum")).lower().strip()
    title = str(spec.get("title", "AI Generated Insight"))
    top_n = spec.get("top_n")

    if not x_col or x_col not in df.columns:
        return None
    if color_col and color_col not in df.columns:
        color_col = None

    if ctype == "histogram":
        fig = px.histogram(df, x=x_col, color=color_col, color_discrete_sequence=CHART_COLORS, nbins=30)
        return style_plotly_fig(fig, title)

    if ctype == "box":
        if y_col and y_col in df.columns:
            fig = px.box(df, x=x_col, y=y_col, color=color_col, color_discrete_sequence=CHART_COLORS)
        else:
            fig = px.box(df, x=x_col, color_discrete_sequence=CHART_COLORS)
        return style_plotly_fig(fig, title)

    if ctype == "scatter":
        if not y_col or y_col not in df.columns:
            return None
        fig = px.scatter(
            df.head(2000),
            x=x_col,
            y=y_col,
            color=color_col,
            color_discrete_sequence=CHART_COLORS,
            opacity=0.82,
        )
        return style_plotly_fig(fig, title)

    # Aggregated charts: bar, line, area, pie
    if not y_col or y_col not in df.columns:
        return None

    group_cols = [x_col] + ([color_col] if color_col and color_col != x_col else [])
    if agg == "mean" and pd.api.types.is_numeric_dtype(df[y_col]):
        plot_df = df.groupby(group_cols, as_index=False, dropna=False)[y_col].mean()
    elif agg == "count" or not pd.api.types.is_numeric_dtype(df[y_col]):
        plot_df = df.groupby(group_cols, as_index=False, dropna=False)[y_col].count()
    else:
        plot_df = df.groupby(group_cols, as_index=False, dropna=False)[y_col].sum()

    # Keep categorical charts crisp and readable
    if ctype in ("bar", "pie") and isinstance(top_n, int) and 2 <= top_n <= 30:
        plot_df = plot_df.sort_values(y_col, ascending=False).head(top_n)
    elif ctype in ("bar", "pie") and plot_df[x_col].nunique() > 15 and not pd.api.types.is_datetime64_any_dtype(plot_df[x_col]):
        plot_df = plot_df.sort_values(y_col, ascending=False).head(15)
    elif ctype == "bar" and not pd.api.types.is_datetime64_any_dtype(plot_df[x_col]):
        plot_df = plot_df.sort_values(y_col, ascending=False)
    elif ctype in ("line", "area"):
        plot_df = plot_df.sort_values(x_col)

    if ctype == "line":
        fig = px.line(plot_df, x=x_col, y=y_col, color=color_col, markers=True, color_discrete_sequence=CHART_COLORS)
        fig.update_traces(line=dict(width=2.6), marker=dict(size=5))
        return style_plotly_fig(fig, title, hovermode="x unified")

    if ctype == "area":
        fig = px.area(plot_df, x=x_col, y=y_col, color=color_col, color_discrete_sequence=CHART_COLORS)
        return style_plotly_fig(fig, title, hovermode="x unified")

    if ctype == "pie":
        fig = px.pie(plot_df, names=x_col, values=y_col, hole=0.45, color_discrete_sequence=CHART_COLORS)
        fig.update_traces(textposition="inside", textinfo="percent+label", textfont=dict(color="#ffffff"))
        return style_plotly_fig(fig, title)

    fig = px.bar(plot_df, x=x_col, y=y_col, color=color_col, color_discrete_sequence=CHART_COLORS)
    fig.update_traces(marker_line_width=0)
    return style_plotly_fig(fig, title)


def build_html_report(markdown_text: str, dataset_label: str) -> bytes:
    """Wrap the executive report safely in an escaped, dark-themed HTML document."""
    safe_title = html.escape(dataset_label)
    safe_body = html.escape(markdown_text)
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Executive Report — AI Data Analyst Pro</title>
<style>
  body {{ font-family: Inter, Cairo, -apple-system, sans-serif; background:#060b16; color:#e2e8f0; padding:40px; max-width:920px; margin:0 auto; line-height:1.7; }}
  h1 {{ color:#e5c158; border-bottom:1px solid rgba(229,193,88,0.35); padding-bottom:12px; }}
  .meta {{ color:#94a3b8; font-size:0.9rem; margin-bottom:24px; }}
  pre {{ white-space:pre-wrap; font-family:inherit; background:#0c1425; border:1px solid rgba(148,163,184,0.18); border-radius:12px; padding:24px; }}
</style>
</head>
<body>
  <h1>AI Data Analyst Pro — Executive Strategy Report</h1>
  <div class="meta">Dataset: {safe_title}</div>
  <pre>{safe_body}</pre>
</body>
</html>"""
    return doc.encode("utf-8")


# =============================================================================
# 7. SESSION STATE INITIALIZATION
# =============================================================================
_defaults: dict[str, Any] = {
    "raw_df": None,
    "df": None,
    "clean_logs": [],
    "file_signature": None,
    "dataset_label": "",
    "exec_report": None,
    "ai_history": [],
    "user_gemini_key": "",
    "pending_ai_prompt": "",
}
for _k, _v in _defaults.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v


# =============================================================================
# 8. SIDEBAR CONTROLS
# =============================================================================
with st.sidebar:
    st.markdown(
        '<div class="sidebar-brand">'
        '<div class="sidebar-logo">⚡</div>'
        '<div><div class="sidebar-brand-title">AI Data Analyst Pro</div>'
        '<div class="sidebar-brand-sub">Executive BI & Forecasting Suite</div></div>'
        "</div>",
        unsafe_allow_html=True,
    )
    st.markdown("---")

    st.markdown('<div class="sidebar-section-label">📂 Data Source</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Upload CSV or Excel file",
        type=["csv", "xlsx", "xls"],
        help="Supports UTF-8/Latin-1 CSV and Excel spreadsheets up to 200 MB.",
        label_visibility="collapsed",
    )

    if uploaded_file is not None:
        sig = f"{uploaded_file.name}_{uploaded_file.size}"
        if st.session_state.file_signature != sig:
            try:
                loaded = load_uploaded_file(uploaded_file.getvalue(), uploaded_file.name)
                if loaded.empty:
                    st.warning("The uploaded file appears to be empty. Please upload a dataset with rows.")
                else:
                    st.session_state.raw_df = loaded.copy()
                    cleaned_df, logs = auto_clean_dataframe(loaded)
                    st.session_state.df = cleaned_df
                    st.session_state.clean_logs = logs
                    st.session_state.file_signature = sig
                    st.session_state.dataset_label = uploaded_file.name
                    st.session_state.exec_report = None
                    st.session_state.ai_history = []
            except Exception as exc:
                st.warning(f"Could not read `{uploaded_file.name}`. Please verify the file format ({type(exc).__name__}).")

    if st.button("🚀 Try with Sample Data", key="btn_sample_sidebar", width="stretch", type="primary"):
        load_demo_into_session()
        st.rerun()

    st.markdown("---")
    st.markdown('<div class="sidebar-section-label">🔑 AI Engine (BYOK)</div>', unsafe_allow_html=True)
    byok_input = st.text_input(
        "Gemini API Key (Optional)",
        type="password",
        value=st.session_state.user_gemini_key,
        placeholder="Paste your key (AIza...)",
        help="Stored only in your current browser session. Leave blank to fall back to host secrets.",
    )
    st.session_state.user_gemini_key = byok_input

    _, key_source = resolve_api_key(byok_input)
    if key_source == "byok":
        st.markdown(
            '<div class="status-pill active-green"><span class="status-dot" style="background:#10b981;"></span>'
            "BYOK Key Active</div>",
            unsafe_allow_html=True,
        )
    elif key_source in ("secret", "env"):
        st.markdown(
            '<div class="status-pill active-gold"><span class="status-dot" style="background:#e5c158;"></span>'
            "Host Gemini Secret Active</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="status-pill"><span class="status-dot" style="background:#64748b;"></span>'
            "AI Offline · Add Key Above</div>",
            unsafe_allow_html=True,
        )

    if st.session_state.clean_logs:
        st.markdown("---")
        with st.expander(f"📜 Audit Log ({len(st.session_state.clean_logs)})", expanded=False):
            for entry in reversed(st.session_state.clean_logs[-12:]):
                st.caption(f"• {entry}")

    st.markdown("---")
    st.markdown(
        '<div class="footer-credit">'
        "Engineered &amp; Designed by <strong>Mohamed Gomaa</strong><br>"
        "Data Scientist · ML &amp; BI Engineer<br>"
        '<a class="footer-github-link" href="https://github.com/MohamedGomaa11111" target="_blank" rel="noopener noreferrer">'
        '<svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">'
        '<path d="M12 .5C5.65.5.5 5.65.5 12c0 5.08 3.29 9.39 7.86 10.91.58.11.79-.25.79-.56 0-.28-.01-1.02-.02-2-3.2.7-3.88-1.54-3.88-1.54-.52-1.33-1.28-1.69-1.28-1.69-1.05-.72.08-.7.08-.7 1.16.08 1.77 1.19 1.77 1.19 1.03 1.77 2.7 1.26 3.36.96.1-.75.4-1.26.73-1.55-2.56-.29-5.25-1.28-5.25-5.69 0-1.26.45-2.29 1.19-3.09-.12-.29-.52-1.46.11-3.05 0 0 .97-.31 3.18 1.18a11.06 11.06 0 0 1 5.79 0c2.2-1.49 3.17-1.18 3.17-1.18.63 1.59.23 2.76.11 3.05.74.8 1.19 1.83 1.19 3.09 0 4.42-2.7 5.39-5.27 5.68.41.36.78 1.06.78 2.13 0 1.54-.01 2.78-.01 3.16 0 .31.21.68.8.56A11.51 11.51 0 0 0 23.5 12C23.5 5.65 18.35.5 12 .5Z"/>'
        "</svg>"
        "GitHub"
        "</a>"
        "</div>",
        unsafe_allow_html=True,
    )


# =============================================================================
# 9. COMPACT HERO HEADER
# =============================================================================
_ai_chip = "BYOK" if key_source == "byok" else ("Gemini Ready" if key_source in ("secret", "env") else "BYOK Optional")
_data_chip = (
    f'<div class="hero-chip">Dataset: <strong>{html.escape(st.session_state.dataset_label)}</strong></div>'
    if st.session_state.df is not None
    else '<div class="hero-chip">Status: <strong>Ready to Load</strong></div>'
)

st.markdown(
    '<div class="hero-wrapper">'
    "<div>"
    '<div class="hero-eyebrow">⚡ Executive Analytics Workspace</div>'
    '<h1 class="hero-title">AI Data Analyst Pro</h1>'
    '<p class="hero-subtitle">Automated data governance, exploratory profiling, ML time-series forecasting, financial simulation, and conversational Gemini insights — in one cohesive studio.</p>'
    "</div>"
    f'<div class="hero-meta-group">{_data_chip}'
    f'<div class="hero-chip">AI Mode: <strong>{_ai_chip}</strong></div>'
    "</div></div>",
    unsafe_allow_html=True,
)


# =============================================================================
# 10. LANDING SCREEN (Zero-friction LinkedIn Visitor Experience)
# =============================================================================
if st.session_state.df is None:
    st.markdown(
        '<div class="landing-hero">'
        "<h2>Explore Every Feature in One Click</h2>"
        "<p>Upload any CSV or Excel dataset from the sidebar, or launch instantly with our realistic "
        "<strong>18-month synthetic sales time-series dataset</strong> featuring trend, weekly &amp; annual "
        "seasonality, and multi-region transactions.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    _, mid_col, _ = st.columns([1.2, 1.3, 1.2])
    with mid_col:
        if st.button("🚀 Try with Sample Data", key="btn_sample_landing", type="primary", width="stretch"):
            load_demo_into_session()
            st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)
    f1, f2, f3, f4 = st.columns(4)
    features = [
        ("🧹", "Automated Cleaning", "One-click header normalization, duplicate removal, type inference & IQR outlier handling."),
        ("📊", "Auto-EDA Suite", "Instant schema audit, statistical summaries, distributions, time trends & correlations."),
        ("📈", "Forecasting Studio", "Holt-Winters & Random Forest models with holdout MAE/RMSE/MAPE and 95% confidence bands."),
        ("🤖", "Gemini AI Analyst", "Executive strategy reports & conversational Text-to-Chart supporting English and Arabic."),
    ]
    for col, (icon, title, desc) in zip((f1, f2, f3, f4), features):
        with col:
            st.markdown(
                f'<div class="feature-card">'
                f'<div class="feature-icon">{icon}</div>'
                f'<div class="feature-title">{title}</div>'
                f'<div class="feature-desc">{desc}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )
    st.stop()


# =============================================================================
# 11. TOP KPI STRIP (Active Dataset Overview)
# =============================================================================
df = st.session_state.df
health_score, dup_rows, missing_vals = calculate_health_score(df)
num_cols_all = df.select_dtypes(include=np.number).columns.tolist()
cat_cols_all = get_text_columns(df)
date_cols_detected = detect_date_columns(df)

k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    render_kpi_card("Total Rows", f"{len(df):,}", accent="cyan")
with k2:
    render_kpi_card("Columns", f"{df.shape[1]}", accent="indigo")
with k3:
    render_kpi_card(
        "Missing Values",
        f"{missing_vals:,}",
        accent="emerald" if missing_vals == 0 else "rose",
    )
with k4:
    render_kpi_card(
        "Duplicate Rows",
        f"{dup_rows:,}",
        accent="emerald" if dup_rows == 0 else "rose",
    )
with k5:
    health_delta = "Excellent" if health_score >= 99 else ("Good" if health_score >= 90 else "Needs Cleaning")
    health_kind = "pos" if health_score >= 95 else ("neutral" if health_score >= 85 else "neg")
    render_kpi_card("Health Score", f"{health_score}%", accent="gold", delta=health_delta, delta_kind=health_kind, value_gold=True)

st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)


# =============================================================================
# 12. MAIN WORKSPACE TABS
# =============================================================================
tab_clean, tab_eda, tab_forecast, tab_sim, tab_ai = st.tabs(
    [
        "🧹 Data Studio",
        "📊 Auto-EDA",
        "📈 Forecasting Studio",
        "🎛️ What-If Simulator",
        "🤖 AI Analyst",
    ]
)


# -----------------------------------------------------------------------------
# TAB 1: DATA STUDIO (Preview, Quality Audit & Automated Cleaning)
# -----------------------------------------------------------------------------
with tab_clean:
    if st.session_state.clean_logs:
        render_callout(f"<strong>Latest Pipeline Event:</strong> {html.escape(st.session_state.clean_logs[-1])}")

    render_section_header("Automated Cleaning Pipeline")
    action_col1, action_col2 = st.columns([2.2, 1])
    with action_col1:
        if st.button("⚡ Auto-Clean All", type="primary", width="stretch"):
            cleaned_df, logs = auto_clean_dataframe(st.session_state.df)
            st.session_state.df = cleaned_df
            st.session_state.clean_logs.extend(logs)
            st.rerun()
    with action_col2:
        if st.button("↩️ Restore Original Data", width="stretch"):
            if st.session_state.raw_df is not None:
                st.session_state.df = st.session_state.raw_df.copy()
                st.session_state.clean_logs.append("Restored original unmodified dataset.")
                st.rerun()

    q1, q2, q3, q4 = st.columns(4)
    with q1:
        if st.button("🗑️ Drop Duplicates", width="stretch"):
            before = len(st.session_state.df)
            st.session_state.df = st.session_state.df.drop_duplicates().reset_index(drop=True)
            removed = before - len(st.session_state.df)
            st.session_state.clean_logs.append(f"Dropped {removed:,} duplicate row(s).")
            st.rerun()
    with q2:
        if st.button("✨ Trim Text Fields", width="stretch"):
            text_c = get_text_columns(st.session_state.df)
            for c in text_c:
                s = st.session_state.df[c]
                st.session_state.df[c] = s.astype(str).str.strip().mask(s.isna(), np.nan)
            st.session_state.clean_logs.append(f"Trimmed whitespace across {len(text_c)} text column(s).")
            st.rerun()
    with q3:
        if st.button("🔢 Infer Data Types", width="stretch"):
            cleaned_df, logs = auto_clean_dataframe(st.session_state.df)
            st.session_state.df = cleaned_df
            st.session_state.clean_logs.append("Ran domain-safe type inference & normalization.")
            st.rerun()
    with q4:
        if st.button("🏷️ Normalize Headers", width="stretch"):
            st.session_state.df.columns = [
                re.sub(r"[^\w]+", "_", str(c).strip().lower()).strip("_") or f"col_{i}"
                for i, c in enumerate(st.session_state.df.columns)
            ]
            st.session_state.clean_logs.append("Normalized column names to snake_case.")
            st.rerun()

    exp_l, exp_r = st.columns(2)
    with exp_l:
        with st.expander("🩹 Handle Missing Values"):
            null_cols = [c for c in df.columns if df[c].isna().sum() > 0]
            if not null_cols:
                st.success("No missing values detected in the active dataset.")
            else:
                target_null_col = st.selectbox("Select column:", null_cols, key="clean_null_col")
                null_method = st.radio(
                    "Strategy:",
                    ["Impute (Median / Mode)", "Drop Rows"],
                    horizontal=True,
                    key="clean_null_method",
                )
                if st.button("Apply Missing-Value Fix", key="btn_apply_null"):
                    if null_method == "Drop Rows":
                        st.session_state.df = st.session_state.df.dropna(subset=[target_null_col]).reset_index(drop=True)
                    elif pd.api.types.is_numeric_dtype(st.session_state.df[target_null_col]):
                        st.session_state.df[target_null_col] = st.session_state.df[target_null_col].fillna(
                            st.session_state.df[target_null_col].median()
                        )
                    elif pd.api.types.is_datetime64_any_dtype(st.session_state.df[target_null_col]):
                        st.session_state.df[target_null_col] = st.session_state.df[target_null_col].ffill().bfill()
                    else:
                        modes = st.session_state.df[target_null_col].mode()
                        st.session_state.df[target_null_col] = st.session_state.df[target_null_col].fillna(
                            modes.iloc[0] if not modes.empty else "Unknown"
                        )
                    st.session_state.clean_logs.append(f"Handled missing values in `{target_null_col}` ({null_method}).")
                    st.rerun()

        with st.expander("🎯 Outlier Management (IQR Winsorization)"):
            if not num_cols_all:
                st.info("No numeric columns available.")
            else:
                out_col = st.selectbox("Numeric column:", num_cols_all, key="iqr_col")
                q1_val = df[out_col].quantile(0.25)
                q3_val = df[out_col].quantile(0.75)
                iqr_val = q3_val - q1_val
                lo_bound, hi_bound = q1_val - 1.5 * iqr_val, q3_val + 1.5 * iqr_val
                out_count = int(((df[out_col] < lo_bound) | (df[out_col] > hi_bound)).sum())
                st.caption(f"Detected **{out_count}** outlier(s) outside [{lo_bound:,.2f}, {hi_bound:,.2f}].")
                if st.button("Cap Outliers (IQR Winsorize)", key="btn_apply_iqr"):
                    st.session_state.df[out_col] = np.clip(st.session_state.df[out_col], lo_bound, hi_bound)
                    st.session_state.clean_logs.append(f"Winsorized {out_count} outlier(s) in `{out_col}` via 1.5×IQR.")
                    st.rerun()

    with exp_r:
        with st.expander("✂️ Drop Columns"):
            cols_to_drop = st.multiselect("Select columns to remove:", df.columns.tolist(), key="drop_cols_sel")
            if st.button("Remove Selected Columns", key="btn_drop_cols") and cols_to_drop:
                st.session_state.df = st.session_state.df.drop(columns=cols_to_drop)
                st.session_state.clean_logs.append(f"Dropped column(s): {', '.join(cols_to_drop)}.")
                st.rerun()

        with st.expander("🔍 Find & Replace"):
            rep_col = st.selectbox("Target column:", df.columns.tolist(), key="rep_col")
            old_val = st.text_input("Find value:", key="rep_old")
            new_val = st.text_input("Replace with:", key="rep_new")
            if st.button("Execute Replacement", key="btn_replace") and old_val:
                target_s = st.session_state.df[rep_col]
                replaced = target_s.astype(str).replace(old_val, new_val).mask(target_s.isna(), np.nan)
                st.session_state.df[rep_col] = replaced
                st.session_state.clean_logs.append(f"Replaced `{old_val}` → `{new_val}` in `{rep_col}`.")
                st.rerun()

    head_l, head_r = st.columns([3, 1])
    with head_l:
        render_section_header("Active Dataset Preview")
    with head_r:
        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
        st.download_button(
            label="📥 Export Cleaned CSV",
            data=df.to_csv(index=False).encode("utf-8-sig"),
            file_name="cleaned_dataset.csv",
            mime="text/csv",
            width="stretch",
        )

    st.dataframe(df, width="stretch", height=360)


# -----------------------------------------------------------------------------
# TAB 2: AUTO-EDA (Schema, Statistics, Distributions, Trends & Correlations)
# -----------------------------------------------------------------------------
with tab_eda:
    render_section_header("Schema & Cardinality Profile")
    schema_df = pd.DataFrame(
        {
            "Column": df.columns,
            "Data Type": [str(dtype) for dtype in df.dtypes],
            "Unique Values": [int(df[c].nunique(dropna=True)) for c in df.columns],
            "Missing": [int(df[c].isna().sum()) for c in df.columns],
            "Completeness %": [round((1 - df[c].isna().mean()) * 100, 1) for c in df.columns],
        }
    )
    st.dataframe(schema_df, width="stretch", hide_index=True)

    render_section_header("Descriptive Statistics")
    num_df = df.select_dtypes(include=np.number)
    cat_df = df[cat_cols_all] if cat_cols_all else pd.DataFrame()

    stat_l, stat_r = st.columns(2)
    with stat_l:
        st.caption("Numeric Metrics")
        if not num_df.empty:
            st.dataframe(num_df.describe().T.round(2), width="stretch")
        else:
            st.info("No numeric columns detected.")
    with stat_r:
        st.caption("Categorical Dimensions")
        if not cat_df.empty:
            st.dataframe(cat_df.astype(str).describe().T, width="stretch")
        else:
            st.info("No categorical columns detected.")

    render_section_header("Distributions & Category Breakdown")
    d1, d2 = st.columns(2)
    with d1:
        if not num_df.empty:
            sel_num = st.selectbox("Numeric distribution:", num_df.columns.tolist(), index=pick_default_target(num_df.columns.tolist()), key="eda_num")
            fig_dist = px.histogram(
                df,
                x=sel_num,
                marginal="box",
                nbins=32,
                color_discrete_sequence=[PALETTE["gold"]],
            )
            fig_dist.update_traces(marker_line_color="rgba(6, 11, 22, 0.5)", marker_line_width=0.6)
            st.plotly_chart(style_plotly_fig(fig_dist, f"Distribution of {sel_num}", height=390), width="stretch")

    with d2:
        if not cat_df.empty:
            sel_cat = st.selectbox("Categorical breakdown:", cat_df.columns.tolist(), key="eda_cat")
            top_counts = df[sel_cat].dropna().value_counts().head(10).reset_index()
            top_counts.columns = [sel_cat, "Count"]
            top_counts = top_counts.sort_values("Count", ascending=True)
            fig_bar = px.bar(
                top_counts,
                x="Count",
                y=sel_cat,
                orientation="h",
                color_discrete_sequence=[PALETTE["cyan"]],
                text_auto=True,
            )
            fig_bar.update_traces(textfont=dict(color="#e2e8f0", size=11), textposition="outside")
            st.plotly_chart(style_plotly_fig(fig_bar, f"Top Categories — {sel_cat}", height=390), width="stretch")

    if date_cols_detected and not num_df.empty:
        render_section_header("Historical Time-Series Explorer")
        tc1, tc2, tc3 = st.columns(3)
        with tc1:
            eda_date = st.selectbox("Date column:", date_cols_detected, key="eda_ts_date")
        with tc2:
            eda_val = st.selectbox(
                "Metric:",
                num_df.columns.tolist(),
                index=pick_default_target(num_df.columns.tolist()),
                key="eda_ts_val",
            )
        with tc3:
            eda_freq = st.selectbox("Aggregation:", ["Auto", "Daily", "Weekly", "Monthly"], key="eda_ts_freq")

        try:
            ts_series, _, unit_lbl, _, _ = prepare_time_series(df, eda_date, eda_val, eda_freq, "Sum")
            ts_plot = ts_series.reset_index()
            ts_plot.columns = [eda_date, eda_val]
            fig_ts = go.Figure()
            fig_ts.add_trace(
                go.Scatter(
                    x=ts_plot[eda_date],
                    y=ts_plot[eda_val],
                    mode="lines",
                    name=f"{eda_val} ({unit_lbl}ly)",
                    line=dict(color=PALETTE["emerald"], width=2.4),
                    fill="tozeroy",
                    fillcolor="rgba(16, 185, 129, 0.10)",
                )
            )
            st.plotly_chart(
                style_plotly_fig(fig_ts, f"{eda_val} Trend ({unit_lbl.title()}ly Sum)", height=380, hovermode="x unified"),
                width="stretch",
            )
        except Exception as exc:
            st.warning(f"Could not render time-series trend: {exc}")

    if num_df.shape[1] >= 2:
        render_section_header("Correlation Matrix (Pearson)")
        corr = compute_correlation_matrix(df)
        fig_corr = px.imshow(
            corr,
            text_auto=".2f",
            zmin=-1,
            zmax=1,
            color_continuous_scale=[
                [0.0, PALETTE["rose"]],
                [0.5, "#0f172a"],
                [1.0, PALETTE["gold"]],
            ],
            aspect="auto",
        )
        fig_corr.update_layout(coloraxis_colorbar=dict(tickfont=dict(color="#94a3b8")))
        st.plotly_chart(style_plotly_fig(fig_corr, "Pairwise Linear Correlations", height=430), width="stretch")


# -----------------------------------------------------------------------------
# TAB 3: FORECASTING STUDIO (Holt-Winters & Random Forest Regressor)
# -----------------------------------------------------------------------------
with tab_forecast:
    render_section_header("Forecasting Studio — ML & Statistical Models")
    st.caption(
        "Automatic duplicate-date aggregation, gap handling, leak-free lag engineering, "
        "holdout validation metrics, and 95% uncertainty bands."
    )

    if not date_cols_detected or not num_cols_all:
        st.info(
            "Forecasting Studio requires at least one date/time column and one numeric column. "
            "Try clicking **Try with Sample Data** in the sidebar to explore a live multi-season time series."
        )
    else:
        # Clean control deck
        ctrl_row1 = st.columns([1.2, 1.2, 1.0, 1.0])
        with ctrl_row1[0]:
            fc_date = st.selectbox("Date / Time Column", date_cols_detected, key="fc_date_col")
        with ctrl_row1[1]:
            fc_target = st.selectbox(
                "Target Numeric Column",
                num_cols_all,
                index=pick_default_target(num_cols_all),
                key="fc_target_col",
            )
        with ctrl_row1[2]:
            fc_agg = st.selectbox("Duplicate-Date Aggregation", ["Sum", "Mean"], key="fc_agg_method")
        with ctrl_row1[3]:
            fc_freq = st.selectbox("Granularity", ["Auto", "Daily", "Weekly", "Monthly"], key="fc_freq_sel")

        # Determine dynamic slider range matching selected granularity
        if fc_freq.startswith("Monthly"):
            h_min, h_max, h_def, h_unit = 3, 18, 6, "months"
        elif fc_freq.startswith("Weekly"):
            h_min, h_max, h_def, h_unit = 4, 26, 12, "weeks"
        elif fc_freq.startswith("Daily"):
            h_min, h_max, h_def, h_unit = 7, 90, 30, "days"
        else:
            # Preview resolved unit dynamically for Auto
            try:
                approx_unique = pd.to_datetime(df[fc_date], errors="coerce").dt.normalize().nunique()
            except Exception:
                approx_unique = 0
            _, resolved_u, _ = resolve_frequency(int(approx_unique), "Auto")
            if resolved_u == "week":
                h_min, h_max, h_def, h_unit = 4, 26, 12, "weeks"
            else:
                h_min, h_max, h_def, h_unit = 7, 90, 30, "days"

        ctrl_row2 = st.columns([1.6, 1.6, 1.0])
        with ctrl_row2[0]:
            model_options = [
                "Holt-Winters Exponential Smoothing (statsmodels)",
                "Random Forest Regressor (scikit-learn)",
            ]
            fc_model = st.selectbox("Forecasting Model", model_options, key="fc_model_sel")
        with ctrl_row2[1]:
            fc_horizon = st.slider(
                f"Forecast Horizon ({h_unit} ahead)",
                min_value=h_min,
                max_value=h_max,
                value=h_def,
                key=f"fc_horizon_{h_unit}",
            )
        with ctrl_row2[2]:
            st.markdown("<div style='height: 26px;'></div>", unsafe_allow_html=True)
            show_holdout = st.checkbox("Show Holdout Validation", value=True, key="fc_show_holdout")

        try:
            with st.spinner("Training model, evaluating holdout split, and generating forecast..."):
                res = run_forecast_pipeline(
                    df=df,
                    date_col=fc_date,
                    target_col=fc_target,
                    freq_selection=fc_freq,
                    agg_method=fc_agg,
                    model_name=fc_model,
                    horizon=fc_horizon,
                )

            metrics = res["metrics"]
            unit_lbl = res["unit_label"]
            meta = res["meta"]
            hist_s: pd.Series = res["history"]
            holdout_df: pd.DataFrame = res["holdout"]
            forecast_df: pd.DataFrame = res["forecast"]

            # Evaluation Metrics KPI Row
            st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)
            mk1, mk2, mk3, mk4 = st.columns(4)
            with mk1:
                render_kpi_card(
                    "MAE (Holdout)",
                    f"{metrics['MAE']:,.2f}",
                    accent="cyan",
                    delta=f"Test: {res['test_size']} {unit_lbl}s",
                    delta_kind="neutral",
                )
            with mk2:
                render_kpi_card(
                    "RMSE (Holdout)",
                    f"{metrics['RMSE']:,.2f}",
                    accent="indigo",
                    delta=f"Train: {res['train_size']} {unit_lbl}s",
                    delta_kind="neutral",
                )
            with mk3:
                mape_str = f"{metrics['MAPE']:.2f}%" if metrics["MAPE"] is not None else "N/A"
                if metrics["MAPE"] is not None:
                    mape_q = "High Accuracy" if metrics["MAPE"] < 12 else ("Moderate Fit" if metrics["MAPE"] < 25 else "High Variance")
                    mape_k = "pos" if metrics["MAPE"] < 12 else ("neutral" if metrics["MAPE"] < 25 else "neg")
                else:
                    mape_q, mape_k = "Zero Actuals", "neutral"
                render_kpi_card("MAPE (Holdout)", mape_str, accent="emerald", delta=mape_q, delta_kind=mape_k)
            with mk4:
                agg_word = "Avg" if fc_agg == "Mean" else "Total"
                pct_d = res["pct_delta"]
                render_kpi_card(
                    f"Forecasted {agg_word} ({fc_horizon} {unit_lbl}s)",
                    f"{res['fc_summary']:,.2f}",
                    accent="gold",
                    delta=f"{pct_d:+.1f}% vs prior {fc_horizon} {unit_lbl}s",
                    delta_kind="pos" if pct_d >= 0 else "neg",
                    value_gold=True,
                )

            # Build Interactive Plotly Forecast Figure
            last_dt = hist_s.index[-1]
            last_val = float(hist_s.iloc[-1])

            conn_dates = [last_dt] + list(forecast_df["date"])
            conn_fc = [last_val] + list(forecast_df["forecast"])
            conn_lo = [last_val] + list(forecast_df["lower_95"])
            conn_hi = [last_val] + list(forecast_df["upper_95"])

            fig_fc = go.Figure()

            # Shaded 95% confidence/uncertainty ribbon
            fig_fc.add_trace(
                go.Scatter(
                    x=conn_dates,
                    y=conn_hi,
                    mode="lines",
                    line=dict(width=0),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
            fig_fc.add_trace(
                go.Scatter(
                    x=conn_dates,
                    y=conn_lo,
                    mode="lines",
                    line=dict(width=0),
                    fill="tonexty",
                    fillcolor="rgba(229, 193, 88, 0.16)",
                    name="95% Uncertainty Band",
                    hoverinfo="skip",
                )
            )

            # Historical actuals (solid line)
            fig_fc.add_trace(
                go.Scatter(
                    x=hist_s.index,
                    y=hist_s.values,
                    mode="lines",
                    name="Historical Actuals",
                    line=dict(color=PALETTE["cyan"], width=2.4),
                )
            )

            # Optional Holdout Validation curve
            if show_holdout:
                fig_fc.add_trace(
                    go.Scatter(
                        x=holdout_df["date"],
                        y=holdout_df["predicted"],
                        mode="lines+markers",
                        name="Holdout Backtest",
                        line=dict(color=PALETTE["emerald"], width=2.0, dash="dot"),
                        marker=dict(size=4.5, color=PALETTE["emerald"]),
                    )
                )
                split_dt = res["split_date"]
                fig_fc.add_shape(
                    type="line",
                    x0=split_dt,
                    x1=split_dt,
                    y0=0,
                    y1=1,
                    yref="paper",
                    line=dict(color="rgba(16, 185, 129, 0.45)", width=1.4, dash="dash"),
                )
                fig_fc.add_annotation(
                    x=split_dt,
                    y=1.01,
                    yref="paper",
                    text="Holdout Split",
                    showarrow=False,
                    font=dict(color="#6ee7b7", size=10.5),
                    bgcolor="rgba(6, 11, 22, 0.75)",
                )

            # Forecasted values (distinct dashed line)
            fig_fc.add_trace(
                go.Scatter(
                    x=conn_dates,
                    y=conn_fc,
                    mode="lines+markers",
                    name=f"Forecast ({fc_horizon} {unit_lbl}s)",
                    line=dict(color=PALETTE["gold"], width=3.0, dash="dash"),
                    marker=dict(size=5.5, color=PALETTE["gold"], symbol="diamond"),
                    customdata=np.column_stack([conn_lo, conn_hi]),
                    hovertemplate=(
                        "<b>%{x|%Y-%m-%d}</b><br>"
                        "Forecast: <b>%{y:,.2f}</b><br>"
                        "95% Range: [%{customdata[0]:,.2f}, %{customdata[1]:,.2f}]<extra></extra>"
                    ),
                )
            )

            short_model = "Holt-Winters" if "Holt-Winters" in fc_model else "Random Forest"
            st.plotly_chart(
                style_plotly_fig(
                    fig_fc,
                    f"{fc_target} Forecast — {short_model} ({unit_lbl.title()}ly {fc_agg})",
                    height=460,
                    hovermode="x unified",
                ),
                width="stretch",
            )

            # Transparency callout + CSV export
            gap_note = f" Imputed <strong>{meta['imputed_gaps']}</strong> missing period(s)." if meta["imputed_gaps"] > 0 else ""
            dup_note = (
                f" Aggregated <strong>{meta['raw_rows']:,}</strong> raw rows into "
                f"<strong>{meta['aggregated_periods']:,}</strong> {unit_lbl}ly periods."
            )
            render_callout(
                f"<strong>Model:</strong> {html.escape(short_model)} ({html.escape(res['model_desc'])}) ·"
                f"{dup_note}{gap_note}"
            )

            dl_c1, dl_c2 = st.columns([2.2, 1])
            with dl_c1:
                with st.expander("📋 View Forecast Table", expanded=False):
                    st.dataframe(forecast_df, width="stretch", hide_index=True)
            with dl_c2:
                safe_fname = re.sub(r"[^a-zA-Z0-9_-]+", "_", f"forecast_{fc_target}_{short_model.lower()}")
                st.download_button(
                    label="📥 Download Forecast CSV",
                    data=forecast_df.to_csv(index=False).encode("utf-8-sig"),
                    file_name=f"{safe_fname}.csv",
                    mime="text/csv",
                    width="stretch",
                )

            # Diagnostics & Feature Importance
            with st.expander("🔬 Model Diagnostics & Holdout Details", expanded=False):
                diag_l, diag_r = st.columns([1.15, 1])
                with diag_l:
                    st.caption("Holdout Validation: Actual vs. Predicted")
                    st.dataframe(holdout_df, width="stretch", hide_index=True, height=250)
                with diag_r:
                    if res["feature_importances"]:
                        fi_df = (
                            pd.DataFrame(
                                list(res["feature_importances"].items()),
                                columns=["Feature", "Importance"],
                            )
                            .sort_values("Importance", ascending=True)
                            .tail(10)
                        )
                        fig_fi = px.bar(
                            fi_df,
                            x="Importance",
                            y="Feature",
                            orientation="h",
                            color_discrete_sequence=[PALETTE["gold"]],
                        )
                        st.plotly_chart(style_plotly_fig(fig_fi, "Random Forest Feature Importances", height=270), width="stretch")
                    else:
                        st.caption("Holt-Winters Summary")
                        st.markdown(
                            f"- **Aggregation:** `{fc_agg}` at `{meta['freq_rule']}` frequency\n"
                            f"- **Seasonal Period:** `{meta['seasonal_periods']}` {unit_lbl}(s)\n"
                            f"- **Configuration:** `{res['model_desc']}`\n"
                            f"- **Train / Holdout Split:** `{res['train_size']}` / `{res['test_size']}` periods\n"
                            f"- **Uncertainty Band:** Expanding 95% residual prediction interval"
                        )

        except ImportError as exc:
            st.warning(str(exc))
        except ValueError as exc:
            st.warning(f"Forecasting notice: {exc}")
        except Exception:
            st.warning(
                "Could not fit the selected forecasting model on this column combination. "
                "Try switching the **Granularity** (e.g., Weekly or Daily) or picking another numeric column."
            )


# -----------------------------------------------------------------------------
# TAB 4: WHAT-IF FINANCIAL SIMULATOR
# -----------------------------------------------------------------------------
with tab_sim:
    render_section_header("What-If Financial Decision Simulator")
    st.caption(
        "Model the revenue and net-margin impact of growth initiatives and operational cost savings in real time."
    )

    if not num_cols_all:
        st.info("Upload a dataset with at least one numeric column to run financial simulations.")
    else:
        s1, s2, s3 = st.columns(3)
        with s1:
            sim_metric = st.selectbox(
                "Primary Financial Metric",
                num_cols_all,
                index=pick_default_target(num_cols_all),
                key="sim_metric_sel",
            )
        with s2:
            growth_pct = st.slider("Projected Revenue / Volume Growth (%)", -50, 100, 20, step=5)
        with s3:
            margin_save_pct = st.slider("Cost Reduction / Margin Efficiency (%)", 0, 50, 15, step=5)

        base_margin_pct = st.slider("Baseline Net Margin Assumption (%)", 5, 90, 75, step=5)
        base_m = base_margin_pct / 100.0

        current_total = float(df[sim_metric].sum())
        projected_total = current_total * (1.0 + growth_pct / 100.0)
        current_net = current_total * base_m
        improved_margin = min(0.98, base_m + (margin_save_pct / 100.0) * (1.0 - base_m))
        projected_net = projected_total * improved_margin
        net_diff = projected_net - current_net
        net_pct = (net_diff / abs(current_net) * 100.0) if abs(current_net) > 1e-8 else 0.0

        sk1, sk2, sk3, sk4 = st.columns(4)
        with sk1:
            render_kpi_card("Current Gross Total", f"{current_total:,.2f}", accent="cyan")
        with sk2:
            render_kpi_card(
                "Projected Gross Total",
                f"{projected_total:,.2f}",
                accent="gold",
                delta=f"{growth_pct:+d}% growth",
                delta_kind="pos" if growth_pct >= 0 else "neg",
                value_gold=True,
            )
        with sk3:
            render_kpi_card(
                "Current Net Return",
                f"{current_net:,.2f}",
                accent="indigo",
                delta=f"{base_margin_pct}% margin",
                delta_kind="neutral",
            )
        with sk4:
            render_kpi_card(
                "Projected Net Return",
                f"{projected_net:,.2f}",
                accent="emerald" if net_diff >= 0 else "rose",
                delta=f"{net_diff:+,.2f} ({net_pct:+.1f}%)",
                delta_kind="pos" if net_diff >= 0 else "neg",
            )

        fig_sim = go.Figure(
            data=[
                go.Bar(
                    name="Gross Total",
                    x=["Current Baseline", "Simulated Scenario"],
                    y=[current_total, projected_total],
                    marker_color=PALETTE["gold"],
                    text=[f"{current_total:,.0f}", f"{projected_total:,.0f}"],
                    textposition="outside",
                    textfont=dict(color="#e2e8f0"),
                ),
                go.Bar(
                    name="Net Return",
                    x=["Current Baseline", "Simulated Scenario"],
                    y=[current_net, projected_net],
                    marker_color=PALETTE["emerald"],
                    text=[f"{current_net:,.0f}", f"{projected_net:,.0f}"],
                    textposition="outside",
                    textfont=dict(color="#e2e8f0"),
                ),
            ]
        )
        fig_sim.update_layout(barmode="group")
        st.plotly_chart(
            style_plotly_fig(fig_sim, f"Scenario Comparison — {sim_metric}", height=410),
            width="stretch",
        )


# -----------------------------------------------------------------------------
# TAB 5: AI ANALYST (Executive Strategy Report & Conversational Text-to-Chart)
# -----------------------------------------------------------------------------
with tab_ai:
    render_section_header("One-Click Executive Strategy Report")
    rep_l, rep_r = st.columns([2.2, 1])
    with rep_l:
        st.caption("Synthesize statistics, risks, anomalies, and prioritized business recommendations via Gemini.")
    with rep_r:
        report_lang = st.selectbox("Report Language", ["English", "Arabic"], key="rep_lang", label_visibility="collapsed")

    if st.button("🪄 Generate Executive Strategy Report", type="primary", width="stretch"):
        with st.spinner("Analyzing dataset profile and drafting executive strategy report..."):
            summary_stats = df.describe(include="all").fillna("").to_string()
            sample_rows = df.head(6).to_string()
            lang_instruction = (
                "Write the report in crisp executive English with bullet points and quantified findings."
                if report_lang == "English"
                else "Write the report in professional executive Arabic (including key English technical terms in parentheses)."
            )
            exec_prompt = f"""
You are a Principal BI & Strategy Consultant.
Analyze the dataset summary below and produce a structured executive report with these 4 sections:
1. Executive Summary
2. Key Insights & Patterns
3. Risks, Gaps & Anomalies
4. Actionable Strategic Recommendations

{lang_instruction}

Dataset: {st.session_state.dataset_label}
Shape: {df.shape[0]:,} rows × {df.shape[1]} columns
Missing Values: {missing_vals:,} | Duplicate Rows: {dup_rows:,}

Statistical Summary:
{summary_stats[:3600]}

Sample Rows:
{sample_rows[:1200]}
"""
            report_text, err_msg, err_sev = ask_gemini(exec_prompt, st.session_state.user_gemini_key)
            if err_msg:
                (st.warning if err_sev == "warning" else st.info)(err_msg)
            elif report_text:
                st.session_state.exec_report = report_text

    if st.session_state.exec_report:
        with st.container(border=True):
            st.markdown(st.session_state.exec_report)

        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                "📥 Download Report (Markdown)",
                data=st.session_state.exec_report.encode("utf-8"),
                file_name="executive_strategy_report.md",
                mime="text/markdown",
                width="stretch",
            )
        with dl2:
            st.download_button(
                "🌐 Download Report (HTML)",
                data=build_html_report(st.session_state.exec_report, st.session_state.dataset_label),
                file_name="executive_strategy_report.html",
                mime="text/html",
                width="stretch",
            )

    st.markdown("---")
    render_section_header("Conversational AI Analyst (Text-to-Chart)")
    st.caption("Ask questions in English or Arabic — Gemini responds with an executive takeaway and an interactive chart.")

    # Quick-start example prompt chips
    sample_prompts: list[str] = []
    if cat_cols_all and num_cols_all:
        c0 = cat_cols_all[0]
        # Prefer human-friendly dimension over ID columns
        for c in cat_cols_all:
            if not any(tok in c.lower() for tok in ID_KEYWORDS):
                c0 = c
                break
        n0 = num_cols_all[pick_default_target(num_cols_all)]
        sample_prompts.append(f"Compare total {n0} by {c0}")
    if date_cols_detected and num_cols_all:
        sample_prompts.append(f"Show {num_cols_all[pick_default_target(num_cols_all)]} trend over {date_cols_detected[0]}")
    if len(cat_cols_all) >= 2 and num_cols_all:
        dim2 = [c for c in cat_cols_all if not any(tok in c.lower() for tok in ID_KEYWORDS)]
        if len(dim2) >= 2:
            sample_prompts.append(f"Pie chart of {num_cols_all[pick_default_target(num_cols_all)]} share by {dim2[1]}")
    if num_cols_all:
        sample_prompts.append(f"Distribution of {num_cols_all[0]}")

    if sample_prompts:
        chip_cols = st.columns(len(sample_prompts))
        for i, p_text in enumerate(sample_prompts):
            with chip_cols[i]:
                if st.button(f"💡 {p_text}", key=f"chip_{i}", width="stretch"):
                    st.session_state.pending_ai_prompt = p_text

    # Input bar
    default_q = st.session_state.pending_ai_prompt
    if default_q:
        st.session_state.pending_ai_prompt = ""

    with st.form("ai_chat_form", clear_on_submit=False):
        q_col, btn_col = st.columns([4.5, 1])
        with q_col:
            user_q = st.text_input(
                "Ask a question about your data",
                value=default_q,
                placeholder="e.g., Compare total sales by region using a bar chart",
                label_visibility="collapsed",
            )
        with btn_col:
            submitted = st.form_submit_button("✨ Analyze", type="primary", width="stretch")

    # Trigger automatically if a quick-prompt chip was clicked OR form submitted
    active_query = user_q.strip() if (submitted and user_q.strip()) else (default_q.strip() if default_q else "")

    if active_query:
        with st.spinner("Generating insight and interactive chart..."):
            cols_info = {c: str(df[c].dtype) for c in df.columns}
            sample_stats = df.head(3).to_dict(orient="records")
            chat_prompt = f"""
You are an expert AI Data Analyst. Answer the user's question concisely using the SAME language as the user's question (English or Arabic).
Available DataFrame columns and dtypes: {json.dumps(cols_info, ensure_ascii=False)}
Sample rows (context only): {json.dumps(sample_stats, default=str, ensure_ascii=False)[:1000]}

If a visualization strengthens the answer, append ONE JSON block at the very end wrapped in ```json ... ``` using strictly valid column names from above:
{{"chart_type": "bar|line|area|pie|scatter|box|histogram", "x": "col_name", "y": "col_name_or_null", "color": "optional_col_or_null", "agg": "sum|mean|count", "top_n": 10, "title": "Concise Chart Title"}}

User question: {active_query}
"""
            ans, err_msg, err_sev = ask_gemini(chat_prompt, st.session_state.user_gemini_key)
            if err_msg:
                (st.warning if err_sev == "warning" else st.info)(err_msg)
            elif ans:
                json_match = re.search(r"```json\s*(\{.*?\})\s*```", ans, re.DOTALL)
                clean_text = re.sub(r"```json.*?```", "", ans, flags=re.DOTALL).strip()
                chart_spec = None
                if json_match:
                    try:
                        chart_spec = json.loads(json_match.group(1))
                    except Exception:
                        chart_spec = None
                st.session_state.ai_history.insert(
                    0,
                    {"query": active_query, "text": clean_text, "spec": chart_spec},
                )
                # Keep the most recent 6 Q&A turns for speed & clarity
                st.session_state.ai_history = st.session_state.ai_history[:6]

    if st.session_state.ai_history:
        if st.button("🗑️ Clear Conversation History", key="clear_ai_hist"):
            st.session_state.ai_history = []
            st.rerun()

        for idx, turn in enumerate(st.session_state.ai_history):
            with st.container(border=True):
                st.markdown(
                    f'<div class="ai-query-tag">Q: {html.escape(turn["query"])}</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(turn["text"])
                if turn.get("spec"):
                    fig_ai = build_safe_ai_chart(df, turn["spec"])
                    if fig_ai is not None:
                        st.plotly_chart(fig_ai, width="stretch", key=f"ai_chart_{idx}")
