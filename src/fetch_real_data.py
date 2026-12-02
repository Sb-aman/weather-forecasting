"""REAL weather data (free Open-Meteo API, key nahi chahiye) -> data/weather.csv
   python src/fetch_real_data.py --city Delhi
Internet chahiye. Purana synthetic data data/weather_synthetic.csv me backup ho jata hai.
"""
import argparse, json, shutil, datetime as dt, urllib.request, urllib.parse
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
VARS = "temperature_2m_mean,relative_humidity_2m_mean,surface_pressure_mean,wind_speed_10m_mean,precipitation_sum"
COLS = {"temperature_2m_mean": "temp", "relative_humidity_2m_mean": "humidity",
        "surface_pressure_mean": "pressure", "wind_speed_10m_mean": "wind", "precipitation_sum": "rain_mm"}

def get(url, params):
    with urllib.request.urlopen(f"{url}?{urllib.parse.urlencode(params)}", timeout=60) as r:
        return json.load(r)

def to_df(js):
    d = js["daily"]
    df = pd.DataFrame({"date": pd.to_datetime(d["time"])})
    for api_name, col in COLS.items():
        df[col] = d[api_name]
    return df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", required=True)
    ap.add_argument("--years", type=int, default=10)
    a = ap.parse_args()
    today = dt.date.today()

    g = get("https://geocoding-api.open-meteo.com/v1/search", {"name": a.city, "count": 1})
    if not g.get("results"):
        raise SystemExit(f"City '{a.city}' nahi mili, spelling check karo.")
    place = g["results"][0]
    lat, lon = place["latitude"], place["longitude"]
    print(f"Location: {place['name']}, {place.get('country', '')} ({lat:.2f}, {lon:.2f})")

    start = today - dt.timedelta(days=365 * a.years)
    end = today - dt.timedelta(days=7)
    parts = [to_df(get("https://archive-api.open-meteo.com/v1/archive", {
        "latitude": lat, "longitude": lon, "start_date": start.isoformat(), "end_date": end.isoformat(),
        "daily": VARS, "timezone": "auto"}))]
    try:   # pichle ~7 din ka gap bharna (best effort)
        parts.append(to_df(get("https://api.open-meteo.com/v1/forecast", {
            "latitude": lat, "longitude": lon, "past_days": 10, "forecast_days": 1,
            "daily": VARS, "timezone": "auto"})))
    except Exception as e:
        print("Recent-days gap fill nahi hua (", e, ") - sirf archive data use hoga.")

    df = pd.concat(parts).drop_duplicates("date", keep="first").sort_values("date")
    df = df[df["date"].dt.date < today].reset_index(drop=True)   # aaj tak ka poora data hi rakho
    df = df.ffill().bfill()

    out = ROOT / "data" / "weather.csv"
    backup = ROOT / "data" / "weather_synthetic.csv"
    if out.exists() and not backup.exists():
        shutil.copy(out, backup)
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} days: {df['date'].iloc[0].date()} -> {df['date'].iloc[-1].date()}  ({out})")
    print("Ab chalao: python src/train.py  phir  python src/forecast.py --days 7")

if __name__ == "__main__":
    main()
