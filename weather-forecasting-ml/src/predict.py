"""Forecast for the next day based on the data from the last day."""
from pathlib import Path
import joblib
from features import load, make_features

ROOT = Path(__file__).resolve().parent.parent

def forecast(csv_path=ROOT / "data" / "weather.csv"):
    df = load(csv_path)
    d = make_features(df).dropna()
    row = d.iloc[[-1]]
    t = joblib.load(ROOT / "models" / "temp_model.pkl")
    r = joblib.load(ROOT / "models" / "rain_model.pkl")
    temp = float(t["model"].predict(row[t["cols"]])[0])
    rain = int(r["model"].predict(row[r["cols"]])[0])
    prob = float(r["model"].predict_proba(row[r["cols"]])[0][1]) if hasattr(r["model"], "predict_proba") else None
    return row["date"].iloc[0].date(), temp, rain, prob

if __name__ == "__main__":
    date, temp, rain, prob = forecast()
    print(f"Last data date : {date}")
    print(f"Tomorrow's temp: {temp:.1f} °C")
    print(f"Rain tomorrow  : {'Yes' if rain else 'No'}" + (f" ({prob*100:.0f}% chance)" if prob is not None else ""))
