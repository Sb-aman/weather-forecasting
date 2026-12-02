"""Synthetic daily weather data generator (10 saal ka data).
Agar aapke paas real dataset hai (Kaggle etc.), data/weather.csv khud rakh do.
Required columns: date, temp, humidity, pressure, wind, rain_mm
"""
import numpy as np
import pandas as pd
from pathlib import Path

def generate(years=10, seed=42):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2015-01-01", periods=365 * years, freq="D")
    doy = dates.dayofyear.values
    season = np.sin(2 * np.pi * (doy - 80) / 365)

    temp = 25 + 8 * season + rng.normal(0, 1.5, len(dates))
    for i in range(1, len(temp)):          # din-ba-din continuity
        temp[i] = 0.6 * temp[i - 1] + 0.4 * temp[i]
    # humidity/pressure din-ba-din juDe hote hain (AR(1)), isliye kal ki baarish predict ho sakti hai
    h_noise, p_noise = rng.normal(0, 8, len(dates)), rng.normal(0, 3, len(dates))
    h, pr = np.zeros(len(dates)), np.zeros(len(dates))
    for i in range(1, len(dates)):
        h[i] = 0.85 * h[i - 1] + h_noise[i]
        pr[i] = 0.85 * pr[i - 1] + p_noise[i]
    humidity = np.clip(60 - 15 * season + h, 15, 100)
    pressure = 1012 - 4 * season + pr
    wind = np.clip(10 + 3 * rng.standard_normal(len(dates)), 0, None)

    rain_prob = 1 / (1 + np.exp(-(0.12 * (humidity - 65) - 0.35 * (pressure - 1010))))
    rain = rng.random(len(dates)) < rain_prob
    rain_mm = np.where(rain, rng.gamma(2.0, 4.0, len(dates)), 0.0)
    temp = temp - 0.15 * np.clip(rain_mm, None, 15)

    return pd.DataFrame({
        "date": dates, "temp": temp.round(2), "humidity": humidity.round(1),
        "pressure": pressure.round(1), "wind": wind.round(1), "rain_mm": rain_mm.round(1),
    })

if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "data" / "weather.csv"
    generate().to_csv(out, index=False)
    print(f"Saved {out}")
