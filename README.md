<div align="center">

# ⚡ AI Data Analyst Pro

### Executive BI, Automated Data Governance, ML Forecasting & Conversational Analytics

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.49%2B-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Google Gemini](https://img.shields.io/badge/Google_Gemini-3.x_Powered-4285F4?style=for-the-badge&logo=google&logoColor=white)](https://ai.google.dev/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive_Charts-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)](https://plotly.com/)

[Features](#-core-modules) · [Architecture](#-under-the-hood) · [Tech Stack](#-tech-stack) · [Quick Start](#-quick-start) · [Author](#-author)

</div>

---

**AI Data Analyst Pro** is a production-ready, SaaS-inspired analytics workspace built with Streamlit. It turns raw CSV and Excel files into cleaned datasets, interactive exploratory visuals, validated time-series forecasts, financial scenario simulations, and executive-ready AI reports — all in one Obsidian Navy & Champagne Gold interface with full **English & Arabic** data and prompt support.

> **No dataset handy?** Launch instantly using the built-in **1-click `Try with Sample Data`** button featuring a realistic **18-month synthetic multi-region sales dataset** (trend, weekly & annual seasonality, duplicate dates, and light quality issues ready for Auto-Clean).

---

## 🧩 Core Modules

| Module | Icon | Key Capabilities |
| :--- | :---: | :--- |
| **Data Studio** | 🧹 | Live **Health Score (`0–100%`)**, audit log, one-click **Auto-Clean All** (`snake_case` headers, hidden nulls, duplicates, whitespace, safe type inference protecting IDs/SKUs/leading zeros), IQR outlier winsorization, column dropping, find & replace, rollback, and UTF-8 CSV export. |
| **Auto-EDA Suite** | 📊 | Schema & completeness profiling, separate numeric and categorical descriptive statistics, histogram + marginal box plots, top-N category breakdowns, interactive time-series trend explorer, and Pearson correlation heatmaps. |
| **Forecasting Studio** | 📈 | Dedicated ML & statistical forecasting workspace with auto-detected date columns, duplicate-date aggregation (`Sum` / `Mean`), gap interpolation, holdout validation (**MAE**, **RMSE**, zero-safe **MAPE**), **95% uncertainty bands**, model diagnostics, and CSV forecast export. |
| **What-If Simulator** | 🎛️ | Real-time financial decision modeling across projected growth rate (`-50%` to `+100%`), cost/margin efficiency gains, and baseline net margin assumptions — with KPI delta cards and grouped baseline vs. scenario charts. |
| **AI Analyst** | 🤖 | One-click **Executive Strategy Report** (English or Arabic, downloadable as Markdown & XSS-escaped HTML) plus conversational **Text-to-Chart** with quick-start prompt chips and safe, validated JSON-to-Plotly rendering (no `exec()`). |

---

## 🔬 Under the Hood

<details>
<summary><strong>📈 Dual Forecasting Engines (Holt-Winters &amp; Random Forest)</strong></summary>

<br>

Every forecasting run follows a disciplined, cached (`@st.cache_data`) pipeline:

1. **Preprocessing & Regularization:** Auto-parses native datetime and string date columns, aggregates duplicate timestamps (`Sum` or `Mean`), reindexes onto a uniform `Daily`, `Weekly`, or `Monthly` grid, and linearly interpolates missing periods.
2. **Chronological Holdout Evaluation:** Reserves the final ~20% of periods (bounded between `3` and `30`) to compute out-of-sample **MAE**, **RMSE**, and zero-safe **MAPE** before refitting on **100% of available history** for the final forecast.
3. **Engine Options:**
   - **Holt-Winters Exponential Smoothing (`statsmodels`):** Damped additive trend with automatic seasonal-period detection derived from the resampled series length (falling back cleanly to additive non-seasonal smoothing on shorter series) and expanding 95% residual prediction intervals.
   - **Random Forest Regressor (`scikit-learn`):** 200-tree ensemble (`max_depth=10`, `min_samples_leaf=2`) trained on leak-free lagged targets (`lag_1`, `lag_2`, `lag_3`, `max_lag`), shifted rolling mean/std, and calendar features (`day_of_week`, `day_of_month`, `month`, `quarter`, `year`, `is_weekend`, `time_idx`). Forecasts multi-step horizons recursively, reports feature importances, and computes 95% uncertainty bands by combining tree-ensemble dispersion with horizon-scaled residual error.
4. **Visualization & Export:** Renders transparent Plotly charts pairing solid historical actuals, optional dotted holdout backtest curves, a dashed gold forecast line, shaded 95% confidence ribbons, and unified hover tooltips — downloadable as `utf-8-sig` CSV.

</details>

<details>
<summary><strong>🤖 Resilient Gemini 3.x Multi-Model Fallback &amp; BYOK Architecture</strong></summary>

<br>

- **Priority Key Resolution (BYOK-first):**
  1. Optional password-masked **Bring Your Own Key (BYOK)** input in the sidebar (held strictly in the active browser session; never logged or displayed).
  2. Host-configured `st.secrets["GEMINI_API_KEY"]`.
  3. Environment variable `GEMINI_API_KEY`.
- **Multi-Model Fallback Chain:** Requests automatically cascade across verified Gemini 3.x models ordered for low latency and reliability:
  ```text
  gemini-3.5-flash-lite → gemini-3.1-flash-lite → gemini-3.5-flash → gemini-3.8-flash
  ```
- **Safe Text-to-Chart Execution:** Gemini returns a structured JSON chart specification validated strictly against active DataFrame column names before rendering `bar`, `line`, `area`, `pie`, `scatter`, `box`, or `histogram` Plotly figures — avoiding arbitrary code execution (`exec()`).
- **Graceful Error Handling:** Auth failures (`401`/`403`) fail fast without unnecessary retries; rate limits (`429`), deprecated models (`404`), network timeouts, and missing keys surface clear, friendly `st.warning` / `st.info` guidance instead of raw Python tracebacks.

</details>

---

## 🛠️ Tech Stack

| Layer | Technology | Role |
| :--- | :--- | :--- |
| **UI & App Framework** | `streamlit>=1.49.0` | Executive workspace, caching (`@st.cache_data`), session state & sidebar controls |
| **Data Engineering** | `pandas>=2.2.0`, `numpy>=1.26.0`, `openpyxl>=3.1.0` | Ingestion (CSV/Excel), cleaning pipeline, resampling & numeric profiling |
| **Visualization** | `plotly>=5.20.0` | Transparent dark-navy & gold interactive charts across all 5 modules |
| **Forecasting & ML** | `statsmodels>=0.14.0`, `scikit-learn>=1.4.0` | Holt-Winters Exponential Smoothing, Random Forest Regressor & error metrics |
| **Generative AI** | `google-genai>=1.0.0` | Gemini 3.x Executive Strategy Reports & Text-to-Chart synthesis |

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/MohamedGomaa11111/ai-data-analyst.git
cd ai-data-analyst
```

### 2. Create a virtual environment & install dependencies
```bash
python -m venv venv

# Windows (PowerShell)
.\venv\Scripts\Activate.ps1

# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure Gemini AI *(optional)*
You can either paste your own Gemini API key directly into the sidebar **AI Engine (BYOK)** field at runtime, **or** store it locally in `.streamlit/secrets.toml` *(excluded from Git)*:

```toml
GEMINI_API_KEY = "YOUR_GEMINI_API_KEY_HERE"
```

> **Note:** Data Studio, Auto-EDA, Forecasting Studio, and the What-If Simulator work completely offline without an API key.

### 4. Launch the app
```bash
streamlit run app.py
```

### 5. Explore immediately with the built-in sample dataset
Click **`🚀 Try with Sample Data`** on the landing screen or sidebar to load the **18-month synthetic multi-region sales dataset** (`2,202` rows across `Cairo`, `Alexandria`, `Mansoura`, and `Aswan`). It includes realistic growth trends, weekly & annual seasonality, duplicate dates, and light imperfections (`Health Score: 99% → 100%` after clicking **Auto-Clean All**) so you can test every feature right away without uploading a file.

---

## 📁 Project Structure

```text
ai-data-analyst/
├── .streamlit/
│   └── secrets.toml        # Optional local API key (never committed)
├── app.py                  # Complete Streamlit application & ML/AI engines
├── requirements.txt        # Lightweight Streamlit Cloud-compatible dependencies
├── .gitignore              # Git exclusion rules
└── README.md               # Project documentation
```

---

## 👤 Author

**Engineered & Designed by Mohamed Gomaa**  
*Data Scientist · ML & BI Engineer*

[![GitHub](https://img.shields.io/badge/GitHub-MohamedGomaa11111-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/MohamedGomaa11111)
