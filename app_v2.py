"""
Sales & Demand Forecasting - Interactive Dashboard
----------------------------------------------------
Run with:  streamlit run app.py
Make sure you've run `python src/forecast_pipeline.py` at least once first,
so outputs/ has the charts + forecast CSV + metrics this app displays.
"""

import os
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from prophet import Prophet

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
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📊 Historical Trend", "🔍 Seasonality & Promo Effect", "🎯 Forecast Accuracy",
     "🔮 Future Forecast", "🎛️ Try Your Own Forecast"]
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

with tab5:
    st.subheader("🎛️ Generate Your Own Forecast")
    st.markdown(
        "Change the assumptions below and click **Generate Forecast** to train "
        "Prophet live and see a custom forecast — this is the interactive part "
        "you can demo on camera."
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        horizon_weeks = st.slider("Forecast horizon (weeks)", min_value=2, max_value=20, value=8)
    with c2:
        promo_pct = st.slider("Assumed promo activity (%)", min_value=0, max_value=100, value=38,
                               help="What % of stores are expected to run a promo on a given day")
    with c3:
        school_holiday_pct = st.slider("Assumed school holiday days (%)", min_value=0, max_value=100, value=15)

    run_clicked = st.button("🚀 Generate Forecast", type="primary")

    @st.cache_resource(show_spinner=False)
    def train_full_model(data_path):
        """Train once and cache — reused across different what-if inputs."""
        data = pd.read_csv(data_path, parse_dates=["Date"])
        p_full = data.rename(columns={"Date": "ds", "Sales": "y"})[
            ["ds", "y", "Promo_Share", "SchoolHoliday_Share", "StateHoliday", "Open_Stores"]
        ]
        model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False,
            seasonality_mode="multiplicative",
            changepoint_prior_scale=0.1,
        )
        model.add_country_holidays(country_name="DE")
        for reg in ["Promo_Share", "SchoolHoliday_Share", "StateHoliday", "Open_Stores"]:
            model.add_regressor(reg)
        model.fit(p_full)
        return model, data

    if run_clicked:
        with st.spinner("Training Prophet model on your assumptions..."):
            model, data = train_full_model(DATA_PATH)

            future = model.make_future_dataframe(periods=horizon_weeks * 7)
            avg_open_stores = data["Open_Stores"].tail(84).max()

            future["Promo_Share"] = promo_pct / 100
            future["SchoolHoliday_Share"] = school_holiday_pct / 100
            future["StateHoliday"] = 0
            future["Open_Stores"] = avg_open_stores
            future.loc[future["ds"].dt.dayofweek == 6, "Open_Stores"] = 0  # Sundays mostly closed

            forecast = model.predict(future)
            future_only = forecast[forecast["ds"] > data["Date"].max()]

        st.success(f"Forecast generated for the next {horizon_weeks} weeks!")

        m1, m2, m3 = st.columns(3)
        m1.metric("Avg Forecasted Daily Sales", f"€{future_only['yhat'].mean():,.0f}")
        m2.metric("Peak Forecasted Day", f"€{future_only['yhat'].max():,.0f}")
        m3.metric("Lowest Forecasted Day", f"€{future_only['yhat'].min():,.0f}")

        fig, ax = plt.subplots(figsize=(14, 5))
        history = data.tail(120)
        ax.plot(history["Date"], history["Sales"], color="#2E5EAA", label="Historical Sales")
        ax.plot(future_only["ds"], future_only["yhat"], color="#D62839",
                 label=f"Custom Forecast ({horizon_weeks} weeks)", linewidth=2)
        ax.fill_between(future_only["ds"], future_only["yhat_lower"], future_only["yhat_upper"],
                          color="#D62839", alpha=0.15, label="Confidence interval")
        ax.axvline(data["Date"].max(), color="gray", linestyle=":")
        ax.set_title(f"Custom Forecast — Promo {promo_pct}%, School Holiday {school_holiday_pct}%",
                     fontweight="bold")
        ax.legend()
        st.pyplot(fig)

        st.subheader("Forecast Table")
        out_table = future_only[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
        out_table.columns = ["Date", "Forecasted_Sales", "Lower_Bound", "Upper_Bound"]
        for c in ["Forecasted_Sales", "Lower_Bound", "Upper_Bound"]:
            out_table[c] = out_table[c].round(0).astype(int)
        st.dataframe(out_table, use_container_width=True, hide_index=True)

        st.download_button(
            "⬇️ Download This Custom Forecast",
            data=out_table.to_csv(index=False),
            file_name="custom_forecast.csv",
            mime="text/csv",
        )
    else:
        st.info("👆 Set your assumptions above and click **Generate Forecast** to see live results.")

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
