"""Optional web UI:  streamlit run app.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))
import streamlit as st, pandas as pd
from predict import forecast

st.set_page_config(page_title="Weather Forecaster", page_icon="🌦️")
st.title("🌦️ Weather Forecasting ML")
date, temp, rain, prob = forecast()
st.caption(f"Based on data up to {date}")
c1, c2 = st.columns(2)
c1.metric("Tomorrow's temperature", f"{temp:.1f} °C")
c2.metric("Rain chance", f"{prob*100:.0f}%" if prob is not None else ("Yes" if rain else "No"))
st.subheader("Recent data")
df = pd.read_csv(Path(__file__).parent / "data" / "weather.csv", parse_dates=["date"]).tail(60)
st.line_chart(df.set_index("date")[["temp", "humidity"]])
out = Path(__file__).parent / "outputs"
if (out / "temp_actual_vs_pred.png").exists():
    st.subheader("Model performance"); st.image(str(out / "temp_actual_vs_pred.png"))
