"""
Sales & Demand Forecasting for Businesses
------------------------------------------
Run this file directly in VS Code (Run > Run Python File, or `python src/forecast_pipeline.py`
from the project root). It reads data/daily_sales.csv, engineers features, trains a Prophet
model, evaluates it, and saves all charts + the forecast CSV into outputs/.

Requirements: pip install -r requirements.txt
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "daily_sales.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.rcParams["figure.figsize"] = (12, 5)
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3


# ---------------------------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------------------------
def load_data():
    daily = pd.read_csv(DATA_PATH, parse_dates=["Date"])
    print(f"Loaded {len(daily)} daily records from {daily['Date'].min().date()} "
          f"to {daily['Date'].max().date()}")
    return daily


# ---------------------------------------------------------------------------
# 2. TIME-BASED FEATURE ENGINEERING
# ---------------------------------------------------------------------------
def engineer_features(daily):
    daily["Year"] = daily["Date"].dt.year
    daily["Month"] = daily["Date"].dt.month
    daily["DayOfWeek"] = daily["Date"].dt.dayofweek
    daily["IsWeekend"] = daily["DayOfWeek"].isin([5, 6]).astype(int)
    daily["Sales_Lag_7"] = daily["Sales"].shift(7)
    daily["Sales_Lag_14"] = daily["Sales"].shift(14)
    daily["Sales_RollMean_7"] = daily["Sales"].rolling(7).mean()
    daily["Sales_RollMean_30"] = daily["Sales"].rolling(30).mean()
    return daily


# ---------------------------------------------------------------------------
# 3. EXPLORATORY VISUALS
# ---------------------------------------------------------------------------
def plot_eda(daily):
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(daily["Date"], daily["Sales"], color="#2E5EAA", linewidth=0.8)
    ax.plot(daily["Date"], daily["Sales_RollMean_30"], color="#D62839", linewidth=2,
            label="30-day rolling mean")
    ax.set_title("Company-Wide Daily Sales (2013-2015)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Date"); ax.set_ylabel("Total Sales"); ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "01_sales_trend.png"), dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    dow_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    dow_avg = daily.groupby("DayOfWeek")["Sales"].mean()
    axes[0].bar(dow_labels, dow_avg.values, color="#2E5EAA")
    axes[0].set_title("Average Sales by Day of Week")
    month_avg = daily.groupby("Month")["Sales"].mean()
    axes[1].bar(month_avg.index, month_avg.values, color="#3C9D6E")
    axes[1].set_title("Average Sales by Month")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "02_seasonality.png"), dpi=150)
    plt.close()
    print("Saved EDA charts.")


# ---------------------------------------------------------------------------
# 4. TRAIN / TEST SPLIT + PROPHET MODEL
# ---------------------------------------------------------------------------
def to_prophet_df(frame):
    return frame.rename(columns={"Date": "ds", "Sales": "y"})[
        ["ds", "y", "Promo_Share", "SchoolHoliday_Share", "StateHoliday", "Open_Stores"]
    ].copy()


def build_model():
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
    return model


def train_and_evaluate(daily, holdout_days=42):
    train_df = daily.iloc[:-holdout_days].copy()
    test_df = daily.iloc[-holdout_days:].copy()

    p_train, p_test = to_prophet_df(train_df), to_prophet_df(test_df)

    model = build_model()
    model.fit(p_train)

    forecast_test = model.predict(p_test)
    y_true, y_pred = p_test["y"].values, forecast_test["yhat"].values

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100

    open_mask = p_test["Open_Stores"].values > (p_test["Open_Stores"].values.max() * 0.5)
    mape_open = np.mean(np.abs((y_true[open_mask] - y_pred[open_mask]) / y_true[open_mask])) * 100

    print(f"MAE  : {mae:,.0f}")
    print(f"RMSE : {rmse:,.0f}")
    print(f"MAPE (all days)        : {mape:.2f}%")
    print(f"MAPE (normal trading)  : {mape_open:.2f}%")

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(p_test["ds"], y_true, label="Actual", color="#2E5EAA", marker="o", markersize=3)
    ax.plot(p_test["ds"], y_pred, label="Forecast", color="#D62839", linestyle="--",
            marker="x", markersize=3)
    ax.fill_between(p_test["ds"], forecast_test["yhat_lower"], forecast_test["yhat_upper"],
                     color="#D62839", alpha=0.15, label="Confidence interval")
    ax.set_title(f"Actual vs Forecast - Holdout Test (MAPE {mape:.1f}%)", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "03_actual_vs_forecast.png"), dpi=150)
    plt.close()

    metrics = {"MAE": mae, "RMSE": rmse, "MAPE_all": mape, "MAPE_open_days": mape_open}
    pd.Series(metrics).to_csv(os.path.join(OUTPUT_DIR, "evaluation_metrics.csv"))
    return metrics


# ---------------------------------------------------------------------------
# 5. FINAL MODEL + FUTURE FORECAST
# ---------------------------------------------------------------------------
def forecast_future(daily, future_days=56):
    p_full = to_prophet_df(daily)
    model = build_model()
    model.fit(p_full)

    future = model.make_future_dataframe(periods=future_days)
    recent = daily.tail(84)
    future["Promo_Share"] = recent["Promo_Share"].mean()
    future["SchoolHoliday_Share"] = recent["SchoolHoliday_Share"].mean()
    future["StateHoliday"] = 0
    future["Open_Stores"] = recent["Open_Stores"].max()
    future.loc[future["ds"].dt.dayofweek == 6, "Open_Stores"] = 0

    forecast = model.predict(future)
    future_only = forecast[forecast["ds"] > daily["Date"].max()]

    fig, ax = plt.subplots(figsize=(14, 5.5))
    history = daily.tail(180)
    ax.plot(history["Date"], history["Sales"], color="#2E5EAA", label="Historical Sales")
    ax.plot(future_only["ds"], future_only["yhat"], color="#D62839",
            label=f"Forecast (next {future_days // 7} weeks)", linewidth=2)
    ax.fill_between(future_only["ds"], future_only["yhat_lower"], future_only["yhat_upper"],
                     color="#D62839", alpha=0.15, label="Confidence interval")
    ax.axvline(daily["Date"].max(), color="gray", linestyle=":")
    ax.set_title("Sales Forecast - Next 8 Weeks", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "04_future_forecast.png"), dpi=150)
    plt.close()

    fig = model.plot_components(forecast)
    fig.set_size_inches(12, 9)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "05_forecast_components.png"), dpi=150)
    plt.close()

    export = future_only[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
    export.columns = ["Date", "Forecasted_Sales", "Lower_Bound", "Upper_Bound"]
    for c in ["Forecasted_Sales", "Lower_Bound", "Upper_Bound"]:
        export[c] = export[c].round(0).astype(int)
    export.to_csv(os.path.join(OUTPUT_DIR, "sales_forecast_next_8_weeks.csv"), index=False)
    print(f"Saved future forecast -> outputs/sales_forecast_next_8_weeks.csv")
    return export


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    daily = load_data()
    daily = engineer_features(daily)
    plot_eda(daily)
    metrics = train_and_evaluate(daily)
    forecast = forecast_future(daily)
    print("\nDone. All charts + forecast CSV saved in outputs/")
