"""Train: Tommorow temperature (regression) + Tommorow rainfall or not! (classification)."""
import json
from pathlib import Path
import joblib, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             accuracy_score, f1_score, confusion_matrix)
from features import load, build_dataset

ROOT = Path(__file__).resolve().parent.parent
df = load(ROOT / "data" / "weather.csv")
d, X_cols = build_dataset(df)
d = d.dropna().reset_index(drop=True)

# Time-series split: purane data pe train, naye pe test (random split galat hota hai)
split = int(len(d) * 0.8)
train, test = d.iloc[:split], d.iloc[split:]
Xtr, Xte = train[X_cols], test[X_cols]

# ---------- Regression: temperature ----------
reg_models = {
    "LinearRegression": make_pipeline(StandardScaler(), LinearRegression()),
    "RandomForest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
    "GradientBoosting": GradientBoostingRegressor(random_state=42),
}
print("== Temperature (next day) ==")
base_mae = mean_absolute_error(test["target_temp"], test["temp"])  # baseline: "kal = aaj"
print(f"Baseline (kal = aaj) MAE: {base_mae:.3f}")
best_reg, best_mae, reg_res = None, 1e9, {}
for name, m in reg_models.items():
    m.fit(Xtr, train["target_temp"])
    p = m.predict(Xte)
    mae = mean_absolute_error(test["target_temp"], p)
    rmse = mean_squared_error(test["target_temp"], p) ** 0.5
    r2 = r2_score(test["target_temp"], p)
    reg_res[name] = {"MAE": mae, "RMSE": rmse, "R2": r2}
    print(f"{name:18s} MAE={mae:.3f} RMSE={rmse:.3f} R2={r2:.3f}")
    if mae < best_mae:
        best_reg, best_mae, best_name, best_pred = m, mae, name, p

# ---------- Classification: rain ----------
clf_models = {
    "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
    "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1, class_weight="balanced"),
}
print("\n== Rain tomorrow ==")
best_clf, best_f1, clf_res = None, -1, {}
for name, m in clf_models.items():
    m.fit(Xtr, train["target_rain"])
    p = m.predict(Xte)
    acc, f1 = accuracy_score(test["target_rain"], p), f1_score(test["target_rain"], p)
    clf_res[name] = {"Accuracy": acc, "F1": f1}
    print(f"{name:18s} Acc={acc:.3f} F1={f1:.3f}")
    if f1 > best_f1:
        best_clf, best_f1, best_cname, best_cpred = m, f1, name, p

# ---------- Save ----------
(ROOT / "models").mkdir(exist_ok=True); (ROOT / "outputs").mkdir(exist_ok=True)
joblib.dump({"model": best_reg, "cols": X_cols}, ROOT / "models" / "temp_model.pkl")
joblib.dump({"model": best_clf, "cols": X_cols}, ROOT / "models" / "rain_model.pkl")
with open(ROOT / "outputs" / "metrics.json", "w") as f:
    json.dump({"baseline_MAE": base_mae, "temperature": reg_res, "rain": clf_res,
               "best_temp": best_name, "best_rain": best_cname}, f, indent=2)

# ---------- Plots ----------
n = 90
plt.figure(figsize=(11, 4))
plt.plot(test["date"].values[:n], test["target_temp"].values[:n], label="Actual")
plt.plot(test["date"].values[:n], best_pred[:n], label=f"Predicted ({best_name})")
plt.title("Next-day Temperature: Actual vs Predicted"); plt.ylabel("°C"); plt.legend(); plt.tight_layout()
plt.savefig(ROOT / "outputs" / "temp_actual_vs_pred.png", dpi=120); plt.close()

if hasattr(best_reg, "feature_importances_"):
    imp = sorted(zip(X_cols, best_reg.feature_importances_), key=lambda x: -x[1])[:10]
    plt.figure(figsize=(7, 4))
    plt.barh([a for a, _ in imp][::-1], [b for _, b in imp][::-1])
    plt.title("Top 10 Feature Importances"); plt.tight_layout()
    plt.savefig(ROOT / "outputs" / "feature_importance.png", dpi=120); plt.close()

cm = confusion_matrix(test["target_rain"], best_cpred)
plt.figure(figsize=(4, 4)); plt.imshow(cm, cmap="Blues")
for (i, j), v in np.ndenumerate(cm): plt.text(j, i, v, ha="center", va="center")
plt.xticks([0, 1], ["No rain", "Rain"]); plt.yticks([0, 1], ["No rain", "Rain"])
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("Rain Confusion Matrix"); plt.tight_layout()
plt.savefig(ROOT / "outputs" / "rain_confusion_matrix.png", dpi=120); plt.close()
print("\nModels saved in models/, plots + metrics in outputs/")
