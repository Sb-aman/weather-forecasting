# Weather Forecasting ML Project

Kal ka **temperature** (regression) aur kal **baarish hogi ya nahi** (classification) predict karta hai.

## Structure
```
data/weather.csv        dataset (synthetic, 10 saal daily)
src/generate_data.py    dataset banata hai
src/features.py         lag / rolling / seasonal features
src/train.py            models train + compare + plots
src/predict.py          next-day forecast (CLI)
app.py                  Streamlit web app (optional)
models/  outputs/       saved models, metrics.json, graphs
```

## Run karne ke steps
```bash
python -m venv venv
venv\Scripts\activate        # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt

python src/generate_data.py  # (optional) naya data
python src/train.py          # training
python src/predict.py        # forecast
streamlit run app.py         # web app
```

## Real data use karna
Kaggle se daily weather CSV lo, columns rename karke ye banao:
`date, temp, humidity, pressure, wind, rain_mm` -> `data/weather.csv` me rakho -> `python src/train.py`.

## Approach
- Lag features (1,2,3,7 din), 7-day rolling mean, pressure change, seasonal sin/cos
- Time-based 80/20 split (random split nahi, warna future leakage)
- Models: Linear/Logistic Regression, Random Forest, Gradient Boosting; best auto-select
- Baseline: "kal = aaj" ke against compare

## Viva / resume points
- Temperature MAE ~0.7 °C (baseline 0.86 °C), R2 ~0.97
- Rain accuracy ~72%
- Future scope: LSTM, real API data (OpenWeather), multi-day forecast
