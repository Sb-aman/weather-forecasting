"""Optional web UI:  streamlit run app.py"""
import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import streamlit as st
from forecast import forecast_from_date, get_forecast, get_recent_history, pretty

st.set_page_config(page_title="Weather Forecaster", page_icon="🌦️", layout="centered")
st.title("🌦️ Weather Forecasting ML")

days = st.slider("Forecast for how many days?", 1, 14, 7)
out, last, warn = get_forecast(days)
hist = get_recent_history(14)

st.caption(f"Based on data up to {last} (Direct Multi-Horizon ML Forecasting)")
if warn:
    st.warning(warn)

first = out.iloc[0]
prev_temp = float(hist["temp"].iloc[-1])
temp_delta = float(first["temp"]) - prev_temp

c1, c2, c3, c4 = st.columns(4)
c1.metric(f"{first['date']} Temp", f"{first['temp']:.1f} °C", f"{temp_delta:+.1f} °C")
c2.metric("Rain Chance", f"{first['rain_prob']*100:.0f}%")
c3.metric("Humidity", f"{first['humidity']:.0f}%")
c4.metric("Pressure", f"{first['pressure']:.0f} hPa")

st.subheader("Forecast")
st.dataframe(pretty(out), hide_index=True, use_container_width=True)

# Seamless History + Forecast Temperature Chart (zoomed cleanly to real range)
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.plot(hist["date"], hist["temp"], marker="o", markersize=4, linewidth=2, label="Recent Actual", color="#3b82f6")
# Connect last actual point to first forecast point for continuity
conn_dates = [hist["date"].iloc[-1]] + list(out["date"])
conn_temps = [float(hist["temp"].iloc[-1])] + list(out["temp"])
ax.plot(conn_dates, conn_temps, marker="o", markersize=4, linewidth=2, linestyle="--", label="ML Forecast", color="#f97316")
ax.axvline(hist["date"].iloc[-1], color="#94a3b8", linestyle=":", linewidth=1.2)
ax.set_title("Recent Temperature & Multi-Day Forecast")
ax.set_ylabel("Temperature (°C)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
fig.autofmt_xdate(rotation=25)
ax.grid(alpha=0.25)
ax.legend()
plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

# Rain Probability Bar Chart
fig_rain, ax_r = plt.subplots(figsize=(9, 2.4))
rain_pcts = (out["rain_prob"] * 100).round(1)
ax_r.bar([str(d)[5:] for d in out["date"]], rain_pcts, color="#38bdf8")
ax_r.axhline(50, color="#ef4444", linestyle="--", linewidth=1, label="50% Rain Threshold")
ax_r.set_ylim(0, 100)
ax_r.set_ylabel("Rain %")
ax_r.set_title("Daily Rain Probability (%)")
ax_r.grid(axis="y", alpha=0.25)
ax_r.legend()
plt.tight_layout()
st.pyplot(fig_rain)
plt.close(fig_rain)

st.caption("Pehle 2-3 din ka forecast sabse zyada reliable hota hai.")

out_dir = Path(__file__).parent / "outputs"
metrics_path = out_dir / "metrics.json"
if metrics_path.exists():
    with open(metrics_path) as f:
        m = json.load(f)
    st.subheader("Model performance")
    best_t = m.get("best_temp", "")
    best_r = m.get("best_rain", "")
    t_info = m.get("temperature", {}).get(best_t, {})
    r_info = m.get("rain", {}).get(best_r, {})
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Best Temp Model", best_t)
    m2.metric("Next-Day MAE", f"{t_info.get('MAE', 0):.2f} °C")
    m3.metric("R² Score", f"{t_info.get('R2', 0):.3f}")
    m4.metric("Rain Accuracy", f"{r_info.get('Accuracy', 0)*100:.1f}%")

if (out_dir / "temp_actual_vs_pred.png").exists():
    st.image(str(out_dir / "temp_actual_vs_pred.png"), use_container_width=True)

st.divider()
st.subheader("🌧️ Monsoon & Historical Explorer (Test Any Date)")
st.caption("July–August (Monsoon) ya kisi bhi purani date ko select karke dekhein ki model rainfall aur temperature kaise predict karta hai vs Actual.")

selected_date = st.date_input(
    "Select a historical base date (e.g., Monsoon 2026-07-06):",
    value=dt.date(2026, 7, 6),
    min_value=dt.date(2020, 1, 1),
    max_value=last - dt.timedelta(days=1),
)
bt = forecast_from_date(selected_date, days=7)
if not bt.empty:
    st.dataframe(bt, hide_index=True, use_container_width=True)
    fig_bt, ax_bt = plt.subplots(figsize=(9, 2.5))
    ax_bt.bar(bt["date"].str.slice(5), bt["Rain chance %"], color="#0284c7", label="Predicted Rain Chance %")
    ax_bt.axhline(50, color="#ef4444", linestyle="--", linewidth=1, label="50% Rain Threshold")
    ax_bt.set_ylim(0, 100)
    ax_bt.set_ylabel("Rain %")
    ax_bt.set_title(f"7-Day Rain Chance Forecast starting after {selected_date}")
    ax_bt.grid(axis="y", alpha=0.25)
    ax_bt.legend()
    plt.tight_layout()
    st.pyplot(fig_bt)
    plt.close(fig_bt)
