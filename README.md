<div align="center">

<!-- Header -->
<h1>⚡ AI Data Analyst Pro</h1>
<p><strong>Executive BI, ML Time-Series Forecasting & Conversational AI Analytics Suite</strong></p>

<p>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"></a>
  <a href="https://streamlit.io/"><img src="https://img.shields.io/badge/Streamlit-1.35%2B-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit"></a>
  <a href="https://ai.google.dev/"><img src="https://img.shields.io/badge/Google%20Gemini-3.x%20Powered-4285F4?style=for-the-badge&logo=google&logoColor=white" alt="Gemini AI"></a>
  <a href="https://scikit-learn.org/"><img src="https://img.shields.io/badge/scikit--learn-Forecasting-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="scikit-learn"></a>
  <a href="https://plotly.com/"><img src="https://img.shields.io/badge/Plotly-Interactive-3F4F75?style=for-the-badge&logo=plotly&logoColor=white" alt="Plotly"></a>
</p>

<p>
  <a href="#-core-modules">Modules</a> •
  <a href="#-architecture--stack">Architecture</a> •
  <a href="#-quick-start">Quick Start</a> •
  <a href="#-author">Author</a>
</p>

---

*A SaaS-grade, end-to-end analytics workspace unifying automated data governance, exploratory profiling, machine learning forecasting, financial scenario modeling, and resilient Gemini-powered insights.*

</div>

<br/>

## 🧭 Core Modules

| Module | Purpose | Key Capabilities |
| :--- | :--- | :--- |
| **🧹 Data Studio** | Automated Governance | One-click cleaning pipeline, header normalization, duplicate removal, live **Health Score**, **Audit Log**, and one-click rollback. |
| **📊 Auto-EDA Suite** | Exploratory Profiling | Instant schema audit, statistical summaries, distributions, time trends, and correlation heatmaps. |
| **📈 Forecasting Studio** | ML & Statistical Forecasting | Dual engines (**Holt-Winters** & **Random Forest**), holdout validation (**MAE / RMSE / MAPE**), and **95% uncertainty bands**. |
| **🧮 What-If Simulator** | Decision Support | Real-time sliders for revenue growth, cost reduction, and baseline net margin to model **Gross Total** vs **Net Return**. |
| **🤖 AI Analyst** | Conversational BI | **One-Click Executive Strategy Report** and bilingual **Text-to-Chart** (English & Arabic) powered by **Gemini 3.x**. |

<br/>

## 🔮 Forecasting & AI Resilience

<details>
<summary><b>📌 Click to expand: Time-Series Forecasting Engines</b></summary>
<br/>

* **Holt-Winters Exponential Smoothing (`statsmodels`):** Statistical model optimized for capturing trend and seasonality across weekly/monthly series.
* **Random Forest Regressor (`scikit-learn`):** Leak-free lag engineering for robust, stable forecasts that resist edge-period anomalies.
* **Automated Holdout Validation:** Automatically splits historical data into train/test sets to report transparent **MAE**, **RMSE**, and **MAPE** metrics alongside interactive Plotly confidence bands.

</details>

<details>
<summary><b>🛡️ Click to expand: Gemini 3.x Multi-Model Fallback & BYOK</b></summary>
<br/>

* **Active Model Fallback Chain:** Automatically routes through active **Gemini 3.x** models (`gemini-3.5-flash-lite` → `gemini-3.1-flash-lite` → `gemini-3.5-flash` → `gemini-3.8-flash`) for maximum uptime.
* **Explicit Error Classification:** Clean handling for `404 NOT_FOUND` deprecations, rate limits, and authentication issues — zero raw stack traces exposed to users.
* **Bring Your Own Key (BYOK):** Users can securely supply their own Gemini API key directly from the sidebar, with optional host secret fallback via `.streamlit/secrets.toml`.

</details>

<br/>

## 🏗️ Architecture & Stack

| Layer | Technologies |
| :--- | :--- |
| **UI & Theme** | Streamlit · Custom **Dark Navy & Gold** Executive CSS |
| **Data Engineering** | Python · Pandas · NumPy |
| **Forecasting & Stats** | Statsmodels (`ExponentialSmoothing`) · scikit-learn (`RandomForestRegressor`) |
| **Visualization** | Plotly Express & Graph Objects |
| **Generative AI** | Google GenAI SDK (`google-genai>=1.0.0`) |

<br/>

## 🚀 Quick Start

```bash
# 1. Clone the repository
git clone [https://github.com/MohamedGomaa11111/ai-data-analyst-pro.git](https://github.com/MohamedGomaa11111/ai-data-analyst-pro.git)
cd ai-data-analyst-pro

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Configure your Gemini API key securely
mkdir .streamlit
echo 'GEMINI_API_KEY = "YOUR_API_KEY"' > .streamlit/secrets.toml

# 4. Run the application
streamlit run app.py
