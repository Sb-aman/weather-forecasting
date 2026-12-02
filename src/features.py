import numpy as np
import pandas as pd

BASE = ["temp", "humidity", "pressure", "wind", "rain_mm"]
LAGS = [1, 2, 3, 7]   # kitne din pehle ki values


def load(path):
    df = pd.read_csv(path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    return df.ffill().bfill()


def make_features(df):
    """Sirf aaj tak ka data use hota hai (future leakage nahi)."""
    d = df.copy()
    for col in BASE:
        for l in LAGS:
            d[f"{col}_lag{l}"] = d[col].shift(l)

    # Rolling averages & short-term momentum
    d["temp_roll3"] = d["temp"].rolling(3).mean()
    d["temp_roll7"] = d["temp"].rolling(7).mean()
    d["temp_roll14"] = d["temp"].rolling(14).mean()
    d["temp_std7"] = d["temp"].rolling(7).std()
    d["temp_diff1"] = d["temp"].diff(1)
    d["temp_diff3"] = d["temp"].diff(3)

    d["humidity_roll3"] = d["humidity"].rolling(3).mean()
    d["humidity_roll7"] = d["humidity"].rolling(7).mean()
    d["humidity_diff1"] = d["humidity"].diff(1)

    d["pressure_roll7"] = d["pressure"].rolling(7).mean()
    d["pressure_change"] = d["pressure"].diff(1)
    d["pressure_diff3"] = d["pressure"].diff(3)

    # Meteorological dew-point proxy (closely linked to rain/fog)
    d["dew_point"] = d["temp"] - (100.0 - d["humidity"]) / 5.0
    d["dew_spread"] = (100.0 - d["humidity"]) / 5.0

    # Annual & semi-annual seasonality
    doy = d["date"].dt.dayofyear
    d["doy_sin"] = np.sin(2 * np.pi * doy / 365.0)
    d["doy_cos"] = np.cos(2 * np.pi * doy / 365.0)
    d["doy_sin2"] = np.sin(4 * np.pi * doy / 365.0)
    d["doy_cos2"] = np.cos(4 * np.pi * doy / 365.0)
    return d


def build_dataset(df):
    d = make_features(df)
    d["target_temp"] = d["temp"].shift(-1)                          # kal ka temperature
    d["target_rain"] = (d["rain_mm"].shift(-1) > 0.5).astype(int)   # kal baarish?
    X_cols = [c for c in d.columns if c not in ("date", "target_temp", "target_rain")]
    return d, X_cols
