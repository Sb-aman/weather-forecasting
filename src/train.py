"""Train: kal ka temperature (regression) + kal baarish hogi ya nahi (classification)
+ Direct 1..14 day multi-horizon weather forecasting models."""
import json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import BASE, build_dataset, load, make_features

ROOT = Path(__file__).resolve().parent.parent
MAX_HORIZON = 14

df = load(ROOT / "data" / "weather.csv")
d, X_cols = build_dataset(df)
for c in BASE:
    d[f"next_{c}"] = d[c].shift(-1)
d = d.dropna().reset_index(drop=True)

# Time-series split: purane data pe train, naye (latest 2025-2026) pe test
split = int(len(d) * 0.8)
train, test = d.iloc[:split], d.iloc[split:]
Xtr, Xte = train[X_cols], test[X_cols]

# ---------- Regression: next-day temperature ----------
reg_models = {
    "LinearRegression": make_pipeline(StandardScaler(), LinearRegression()),
    "RandomForest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
    "GradientBoosting": GradientBoostingRegressor(random_state=42),
    "HistGradientBoosting": HistGradientBoostingRegressor(
        max_iter=150, max_depth=5, learning_rate=0.05, random_state=42
    ),
}
print("== Temperature (next day) ==")
base_mae = mean_absolute_error(test["target_temp"], test["temp"])
print(f"Baseline (kal = aaj) MAE: {base_mae:.3f}")
best_reg, best_mae, reg_res = None, 1e9, {}
for name, m in reg_models.items():
    m.fit(Xtr, train["target_temp"])
    p = m.predict(Xte)
    mae = mean_absolute_error(test["target_temp"], p)
    rmse = mean_squared_error(test["target_temp"], p) ** 0.5
    r2 = r2_score(test["target_temp"], p)
    reg_res[name] = {"MAE": mae, "RMSE": rmse, "R2": r2}
    print(f"{name:22s} MAE={mae:.3f} RMSE={rmse:.3f} R2={r2:.3f}")
    if mae < best_mae:
        best_reg, best_mae, best_name, best_pred = m, mae, name, p

# ---------- Classification: rain tomorrow ----------
clf_models = {
    "LogisticRegression": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")
    ),
    "RandomForest": RandomForestClassifier(
        n_estimators=200, random_state=42, n_jobs=-1, class_weight="balanced"
    ),
    "HistGradientBoosting": HistGradientBoostingClassifier(
        max_iter=150, max_depth=4, learning_rate=0.05, class_weight="balanced", random_state=42
    ),
}
print("\n== Rain tomorrow ==")
best_clf, best_f1, clf_res = None, -1, {}
for name, m in clf_models.items():
    m.fit(Xtr, train["target_rain"])
    p = m.predict(Xte)
    acc, f1 = accuracy_score(test["target_rain"], p), f1_score(test["target_rain"], p)
    clf_res[name] = {"Accuracy": acc, "F1": f1}
    print(f"{name:22s} Acc={acc:.3f} F1={f1:.3f}")
    if f1 > best_f1:
        best_clf, best_f1, best_cname, best_cpred = m, f1, name, p

# ---------- Multi-output model (backward compatibility) ----------
Y_cols = [f"next_{c}" for c in BASE]
multi = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
multi.fit(Xtr, train[Y_cols])

# ---------- Direct Multi-Horizon Models (1..14 days) ----------
print(f"\n== Training Direct Multi-Horizon Models (1..{MAX_HORIZON} days) ==")
df_feat = make_features(df)
horizon_models = {}
horizon_temp_maes = {}

for h in range(1, MAX_HORIZON + 1):
    dh = df_feat.copy()
    for c in ("temp", "humidity", "pressure", "wind"):
        dh[f"h_{c}"] = dh[c].shift(-h)
    dh["h_rain"] = (dh["rain_mm"].shift(-h) > 0.5).astype(int)
    dh = dh.dropna().reset_index(drop=True)

    sp = int(len(dh) * 0.8)
    tr_h, te_h = dh.iloc[:sp], dh.iloc[sp:]

    models_h = {}
    for c in ("temp", "humidity", "pressure", "wind"):
        reg = HistGradientBoostingRegressor(
            max_iter=150, max_depth=5, learning_rate=0.05, random_state=42
        )
        reg.fit(tr_h[X_cols], tr_h[f"h_{c}"])
        if c == "temp":
            mae_h = mean_absolute_error(te_h[f"h_{c}"], reg.predict(te_h[X_cols]))
            horizon_temp_maes[h] = round(float(mae_h), 3)
        models_h[c] = reg

    clf_h = HistGradientBoostingClassifier(
        max_iter=150, max_depth=4, learning_rate=0.05, class_weight="balanced", random_state=42
    )
    clf_h.fit(tr_h[X_cols], tr_h["h_rain"])
    models_h["rain_clf"] = clf_h
    horizon_models[h] = models_h

print("Temp MAE by horizon (days 1, 3, 7, 14):",
      {k: horizon_temp_maes[k] for k in (1, 3, 7, 14) if k in horizon_temp_maes})

# ---------- Save ----------
(ROOT / "models").mkdir(exist_ok=True)
(ROOT / "outputs").mkdir(exist_ok=True)
joblib.dump({"model": best_reg, "cols": X_cols}, ROOT / "models" / "temp_model.pkl")
joblib.dump({"model": best_clf, "cols": X_cols}, ROOT / "models" / "rain_model.pkl")
joblib.dump({"model": multi, "cols": X_cols}, ROOT / "models" / "multi_model.pkl")
joblib.dump(
    {"horizons": horizon_models, "cols": X_cols, "max_horizon": MAX_HORIZON},
    ROOT / "models" / "horizon_models.pkl",
)

last_date_str = str(df["date"].iloc[-1].date())
with open(ROOT / "outputs" / "metrics.json", "w") as f:
    json.dump(
        {
            "last_data_date": last_date_str,
            "baseline_MAE": base_mae,
            "temperature": reg_res,
            "rain": clf_res,
            "best_temp": best_name,
            "best_rain": best_cname,
            "horizon_temp_MAE": horizon_temp_maes,
        },
        f,
        indent=2,
    )

# ---------- Plots (LATEST 90 days up to latest date, NOT old 2024-2025 slice!) ----------
n = min(90, len(test))
fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(test["date"].values[-n:], test["target_temp"].values[-n:], label="Actual", linewidth=1.8)
ax.plot(test["date"].values[-n:], best_pred[-n:], label=f"Predicted ({best_name})", linewidth=1.8, linestyle="--")
ax.set_title(f"Next-day Temperature: Actual vs Predicted (Latest {n} Days up to {last_date_str})")
ax.set_ylabel("°C")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
fig.autofmt_xdate(rotation=25)
ax.grid(alpha=0.25)
ax.legend()
plt.tight_layout()
plt.savefig(ROOT / "outputs" / "temp_actual_vs_pred.png", dpi=120)
plt.close()

cm = confusion_matrix(test["target_rain"], best_cpred)
plt.figure(figsize=(4, 4))
plt.imshow(cm, cmap="Blues")
for (i, j), v in np.ndenumerate(cm):
    plt.text(j, i, v, ha="center", va="center")
plt.xticks([0, 1], ["No rain", "Rain"])
plt.yticks([0, 1], ["No rain", "Rain"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Rain Confusion Matrix")
plt.tight_layout()
plt.savefig(ROOT / "outputs" / "rain_confusion_matrix.png", dpi=120)
plt.close()
print("\nModels saved in models/, latest plots + metrics in outputs/")
