"""Multi-day FUTURE forecast.   python src/forecast.py --days 7
Direct Multi-Horizon Forecasting: har future day (h = 1..14) ke liye dedicated trained model
use hota hai taaki recursive error na badhe aur prediction realistic rahe.
"""
import argparse
import datetime as dt
from pathlib import Path
import joblib
import pandas as pd

from features import BASE, load, make_features

ROOT = Path(__file__).resolve().parent.parent


def recursive_forecast(df, n_steps):
    """Fallback recursive forecaster if horizon_models.pkl is not present."""
    mm = joblib.load(ROOT / "models" / "multi_model.pkl")
    rc = joblib.load(ROOT / "models" / "rain_model.pkl")
    hist = df[["date"] + BASE].tail(60).reset_index(drop=True)
    rows = []
    for _ in range(n_steps):
        feats = make_features(hist).iloc[[-1]]
        vals = dict(zip(BASE, mm["model"].predict(feats[mm["cols"]])[0]))
        vals["rain_mm"] = max(0.0, vals["rain_mm"])
        vals["humidity"] = min(100.0, max(0.0, vals["humidity"]))
        vals["wind"] = max(0.0, vals["wind"])
        prob = float(rc["model"].predict_proba(feats[rc["cols"]])[0][1])
        nxt = hist["date"].iloc[-1] + pd.Timedelta(days=1)
        rows.append({"date": nxt.date(), **vals, "rain_prob": prob})
        hist = pd.concat([hist, pd.DataFrame([{"date": nxt, **vals}])], ignore_index=True)
    return pd.DataFrame(rows)


def direct_forecast(df, n_steps):
    """Direct multi-horizon forecast using dedicated models for h = 1..14 days."""
    hm_path = ROOT / "models" / "horizon_models.pkl"
    if not hm_path.exists():
        return recursive_forecast(df, n_steps)

    bundle = joblib.load(hm_path)
    horizons = bundle["horizons"]
    cols = bundle["cols"]
    max_h = int(bundle["max_horizon"])

    feats = make_features(df).dropna().iloc[[-1]][cols]
    last_date = df["date"].iloc[-1].date()
    rows = []

    for h in range(1, min(n_steps, max_h) + 1):
        m = horizons[h]
        temp = float(m["temp"].predict(feats)[0])
        humidity = min(100.0, max(0.0, float(m["humidity"].predict(feats)[0])))
        pressure = float(m["pressure"].predict(feats)[0])
        wind = max(0.0, float(m["wind"].predict(feats)[0]))
        prob = float(m["rain_clf"].predict_proba(feats)[0][1])

        rows.append({
            "date": last_date + dt.timedelta(days=h),
            "temp": temp,
            "humidity": humidity,
            "pressure": pressure,
            "wind": wind,
            "rain_prob": prob,
        })
    return pd.DataFrame(rows)


def get_recent_history(days=14, csv_path=ROOT / "data" / "weather.csv"):
    """Return recent actual rows so charts can connect history -> forecast seamlessly."""
    df = load(csv_path)
    hist = df[["date", "temp", "humidity", "pressure", "rain_mm"]].tail(days).copy()
    hist["date"] = hist["date"].dt.date
    return hist


def forecast_from_date(start_date, days=7, csv_path=ROOT / "data" / "weather.csv"):
    """Backtest/simulate forecast from any historical date and compare with actual weather."""
    df = load(csv_path)
    hist_df = df[df["date"].dt.date <= start_date].reset_index(drop=True)
    if len(hist_df) < 30:
        return pd.DataFrame()

    pred = direct_forecast(hist_df, days)
    actual_map = df.set_index(df["date"].dt.date)

    rows = []
    for _, r in pred.iterrows():
        d = r["date"]
        act_temp = float(actual_map.loc[d, "temp"]) if d in actual_map.index else None
        act_rain = float(actual_map.loc[d, "rain_mm"]) if d in actual_map.index else None
        rows.append({
            "date": str(d),
            "Pred Temp (C)": round(float(r["temp"]), 1),
            "Actual Temp (C)": round(act_temp, 1) if act_temp is not None else None,
            "Rain chance %": int(round(float(r["rain_prob"]) * 100)),
            "Rain?": "Yes" if r["rain_prob"] >= 0.5 else "No",
            "Actual Rain (mm)": round(act_rain, 1) if act_rain is not None else None,
        })
    return pd.DataFrame(rows)


def get_forecast(days=7, csv_path=ROOT / "data" / "weather.csv", today=None):
    """Returns (forecast_df, last_data_date, warning_or_None)."""
    today = today or dt.date.today()
    df = load(csv_path)
    last = df["date"].iloc[-1].date()
    warning = None
    if (today - last).days > 14:
        warning = (
            f"Data {last} tak ka hi hai (aaj {today}). Real future forecast ke liye pehle "
            f"'python src/fetch_real_data.py --city <naam>' chalao, phir train karo. "
            f"Abhi {last} ke baad ke {days} din dikha raha hoon."
        )
        n_steps, show_from = days, last + dt.timedelta(days=1)
    elif last >= today:
        n_steps, show_from = days, last + dt.timedelta(days=1)
    else:
        n_steps, show_from = (today + dt.timedelta(days=days - 1) - last).days, today

    out = direct_forecast(df, n_steps)
    out = out[out["date"] >= show_from].reset_index(drop=True)
    return out, last, warning


def pretty(out):
    t = out.copy()
    t["date"] = t["date"].astype(str)
    t["Temp (C)"] = t["temp"].round(1)
    t["Humidity %"] = t["humidity"].round(0).astype(int)
    t["Pressure"] = t["pressure"].round(0).astype(int)
    t["Rain chance %"] = (t["rain_prob"] * 100).round(0).astype(int)
    t["Rain?"] = t["rain_prob"].apply(lambda p: "Yes" if p >= 0.5 else "No")
    return t[["date", "Temp (C)", "Humidity %", "Pressure", "Rain chance %", "Rain?"]]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--today", help="testing ke liye: YYYY-MM-DD")
    a = ap.parse_args()
    today = dt.date.fromisoformat(a.today) if a.today else None
    out, last, warn = get_forecast(a.days, today=today)
    print(f"Last data date: {last}")
    if warn:
        print("\nWARNING:", warn)
    print("\n" + pretty(out).to_string(index=False))
    print("\nNote: pehle 2-3 din ka forecast zyada reliable hota hai; baad me accuracy girti jaati hai.")
