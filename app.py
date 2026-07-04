"""
Sales & Demand Forecasting - Interactive Dashboard (Original Version)
----------------------------------------------------
Run with:  streamlit run app.py
Make sure you've run `python src/forecast_pipeline.py` at least once first,
so outputs/ has the charts + forecast CSV + metrics this app displays.
"""

import os
import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "daily_sales.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

st.set_page_config(page_title="Sales & Demand Forecasting", layout="wide", page_icon="📈")

st.title("📈 Sales & Demand Forecasting Dashboard")
st.caption("Rossmann Store Sales — Time-Series Forecasting with Prophet")

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
if not os.path.exists(DATA_PATH):
    st.error("data/daily_sales.csv not found. Please add it to the data/ folder.")
    st.stop()

daily = pd.read_csv(DATA_PATH, parse_dates=["Date"])

metrics_path = os.path.join(OUTPUT_DIR, "evaluation_metrics.csv")
forecast_path = os.path.join(OUTPUT_DIR, "sales_forecast_next_8_weeks.csv")

pipeline_has_run = os.path.exists(metrics_path) and os.path.exists(forecast_path)

if not pipeline_has_run:
    st.warning(
        "⚠️ Forecast outputs not found yet. Run `python src/forecast_pipeline.py` "
        "in your terminal first, then refresh this page."
    )

# ---------------------------------------------------------------------------
# KPI row
# ---------------------------------------------------------------------------
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Historical Days", f"{len(daily):,}")
col2.metric("Avg Daily Sales", f"€{daily['Sales'].mean():,.0f}")
col3.metric("Peak Daily Sales", f"€{daily['Sales'].max():,.0f}")
col4.metric("Date Range", f"{daily['Date'].min().date()} → {daily['Date'].max().date()}")

if pipeline_has_run:
    metrics = pd.read_csv(metrics_path, index_col=0).squeeze("columns")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("MAE", f"€{metrics['MAE']:,.0f}")
    m2.metric("RMSE", f"€{metrics['RMSE']:,.0f}")
    m3.metric("MAPE (all days)", f"{metrics['MAPE_all']:.2f}%")
    m4.metric("MAPE (trading days)", f"{metrics['MAPE_open_days']:.2f}%",
              help="Excludes Sunday-closure distortion for a cleaner accuracy read.")

st.divider()

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Historical Trend", "🔍 Seasonality & Promo Effect", "🎯 Forecast Accuracy", "🔮 Future Forecast"]
)

with tab1:
    st.subheader("Company-Wide Daily Sales Trend")
    img_path = os.path.join(OUTPUT_DIR, "01_sales_trend.png")
    if os.path.exists(img_path):
        st.image(img_path, use_container_width=True)
    st.line_chart(daily.set_index("Date")["Sales"])

with tab2:
    st.subheader("Weekly & Monthly Seasonality")
    img_path = os.path.join(OUTPUT_DIR, "02_seasonality.png")
    if os.path.exists(img_path):
        st.image(img_path, use_container_width=True)
    else:
        st.info("Run the pipeline script to generate this chart.")

with tab3:
    st.subheader("Actual vs Forecast — Holdout Test Period")
    img_path = os.path.join(OUTPUT_DIR, "03_actual_vs_forecast.png")
    if os.path.exists(img_path):
        st.image(img_path, use_container_width=True)
    else:
        st.info("Run the pipeline script to generate this chart.")

with tab4:
    st.subheader("8-Week Sales Forecast")
    img_path = os.path.join(OUTPUT_DIR, "04_future_forecast.png")
    if os.path.exists(img_path):
        st.image(img_path, use_container_width=True)

    comp_path = os.path.join(OUTPUT_DIR, "05_forecast_components.png")
    if os.path.exists(comp_path):
        st.subheader("Forecast Components (Trend / Weekly / Yearly)")
        st.image(comp_path, use_container_width=True)

    if os.path.exists(forecast_path):
        st.subheader("Forecast Table")
        forecast_df = pd.read_csv(forecast_path)
        st.dataframe(forecast_df, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Download Forecast CSV",
            data=forecast_df.to_csv(index=False),
            file_name="sales_forecast_next_8_weeks.csv",
            mime="text/csv",
        )

st.divider()
st.subheader("💡 Business Insights & Recommendations")
st.markdown("""
- **Strong weekly seasonality**: sales peak mid-week/weekend and drop sharply on Sundays
  (most stores closed).
- **Promotions reliably lift sales** — visible in the seasonality tab; useful for
  planning promo timing and budgeting expected uplift.
- **Model accuracy**: ~7% MAPE on normal trading days is accurate enough for
  inventory, staffing, and cash-flow planning.
- **Recommendation**: use the 8-week forecast for short-term planning, concentrate
  promos in forecasted low-sales weeks to smooth revenue, and retrain monthly as
  new actuals come in.
""")
