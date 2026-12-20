<div align="center">

# ⚡ AI Data Analyst Pro
### Executive BI, ML Time-Series Forecasting & Conversational AI Analytics Suite

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Google Gemini](https://img.shields.io/badge/Google%20Gemini-3.x%20Powered-4285F4?style=for-the-badge&logo=google&logoColor=white)](https://ai.google.dev/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML%20Forecasting-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Charts-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)](https://plotly.com/)

*An end-to-end, SaaS-grade data analytics workspace featuring automated data governance, exploratory profiling, machine learning forecasting, financial scenario simulation, and resilient Gemini-powered insights — all in one cohesive studio.*

</div>

---

## ✨ Key Features

### 1. 🧹 Data Studio (Automated Governance & Cleaning)
* **One-Click Auto-Clean Pipeline:** Instant header normalization, duplicate removal, missing value handling, and text trimming.
* **Live Data Health Score:** Real-time quality scoring (`Total Rows`, `Columns`, `Missing Values`, `Duplicate Rows`, `Health Score`).
* **Audit Log & Rollback:** Tracks every transformation step in the sidebar and allows one-click restoration of the original dataset.
* **Flexible Input:** Upload any **CSV, XLSX, or XLS** file (up to 200MB), or launch instantly with the built-in 18-month synthetic multi-region sales dataset.

### 2. 📊 Auto-EDA Suite (Exploratory Data Analysis)
* Instant schema audit and statistical summaries.
* Interactive **Plotly** visualizations for distributions, time trends, categorical breakdowns, and correlation heatmaps styled for the Dark Navy & Gold workspace.

### 3. 📈 Forecasting Studio (ML & Statistical Models)
* Dual forecasting engines with automatic duplicate-date aggregation and gap handling:
  * **Holt-Winters Exponential Smoothing (`statsmodels`):** Captures trend and seasonality.
  * **Random Forest Regressor (`scikit-learn`):** Leak-free lag engineering for robust time-series predictions.
* **Holdout Validation:** Automatic train/test split with **MAE**, **RMSE**, and **MAPE** metrics.
* **Interactive Visualization:** Plots historical actuals, holdout backtest, future forecast horizon, and **95% uncertainty bands**.

### 4. 🧮 What-If Financial Decision Simulator
* Real-time scenario modeling without modifying underlying data.
* Adjust **Revenue/Volume Growth (%)**, **Cost Reduction/Margin Efficiency (%)**, and **Baseline Net Margin (%)** sliders to compare **Current vs. Projected Gross Total & Net Return**.

### 5. 🤖 AI Analyst (Gemini 3.x & BYOK Architecture)
* **One-Click Executive Strategy Report:** Synthesizes statistics, risks, anomalies, and prioritized business recommendations.
* **Conversational Text-to-Chart:** Ask questions in **English or Arabic** and receive executive takeaways paired with interactive charts.
* **Resilient Multi-Model Fallback:** Configured with active **Gemini 3.x** models (`gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`, `gemini-3.5-flash`, `gemini-3.8-flash`) with explicit error classification.
* **Bring Your Own Key (BYOK):** Seamless support for user-supplied Gemini API keys via the sidebar, plus secure host secret fallback.

---

## 🎨 UI/UX Design
* Custom **Dark Navy & Gold** executive dashboard aesthetic.
* Clean SaaS layout with persistent sidebar controls, status badges (`Dataset Loaded`, `AI Mode: Gemini Ready`), and audit logging.

---

## 🛠️ Tech Stack
* **Frontend & App Framework:** Streamlit
* **Data Manipulation & Stats:** Python, Pandas, NumPy, Statsmodels
* **Machine Learning:** scikit-learn (`RandomForestRegressor`)
* **Visualization:** Plotly
* **Generative AI:** Google GenAI SDK (`google-genai>=1.0.0`)

---

## 🚀 Run Locally

1. **Clone the repository**
   ```bash
   git clone [https://github.com/MohamedGomaa11111/ai-data-analyst-pro.git](https://github.com/MohamedGomaa11111/ai-data-analyst-pro.git)
   cd ai-data-analyst-pro
