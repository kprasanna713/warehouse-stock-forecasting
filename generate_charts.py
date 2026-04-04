"""
Generate charts and stats images for the warehouse stock forecasting project.
"""
import os, math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ---- Re-run the pipeline (same as warehouse_forecast.py) ----
PATH        = "Dissertation_Data_Export_Stock_Overview.xlsx"
SHEET       = "Data"
LEAD_TIME   = 2
TEST_SPLIT  = 0.80

COL_DATE = "Goods Receipt Date"
COL_SKU  = "Product"
COL_BIN  = "Storage Bin"
COL_OUT  = "Outgoing Quantity"
COL_IN   = "Incoming Quantity"
COL_ONH  = "Available Qty BUoM"
USE_COLS = [COL_DATE, COL_SKU, COL_BIN, COL_OUT, COL_IN, COL_ONH]

raw = pd.read_excel(PATH, sheet_name=SHEET, usecols=USE_COLS)
raw.columns = [str(c).strip() for c in raw.columns]
raw[COL_DATE] = pd.to_datetime(raw[COL_DATE], errors="coerce")
for c in [COL_OUT, COL_IN, COL_ONH]:
    raw[c] = pd.to_numeric(raw[c], errors="coerce")
raw = raw.dropna(subset=[COL_DATE, COL_SKU]).copy()
raw[COL_SKU] = raw[COL_SKU].astype(str).str.strip()
raw[COL_BIN] = raw[COL_BIN].astype(str).str.strip()
raw = raw.drop_duplicates(subset=USE_COLS)
raw["WeekStart"] = raw[COL_DATE].dt.to_period("W-MON").dt.start_time

def last_nonnull(s):
    s = s.dropna()
    return s.iloc[-1] if not s.empty else np.nan

weekly_sku = raw.sort_values([COL_SKU, "WeekStart", COL_DATE]).groupby(
    [COL_SKU, "WeekStart"]
).agg(out=(COL_OUT, "sum"), inc=(COL_IN, "sum"), onhand_last=(COL_ONH, last_nonnull)).reset_index()

def target_values(wdf, L=2):
    rows = []
    for sku, g in wdf.groupby(COL_SKU):
        g = g.sort_values("WeekStart").copy()
        for lag in [1, 2, 4, 8]:
            g[f"lag_{lag}"] = g["out"].shift(lag)
        for w in [3, 6, 12]:
            g[f"roll_mean_{w}"] = g["out"].shift(1).rolling(w, min_periods=1).mean()
            g[f"roll_std_{w}"]  = g["out"].shift(1).rolling(w, min_periods=1).std(ddof=0)
        run = 0; zero_run = []
        for v in g["out"].values:
            zero_run.append(run)
            run = 0 if (v and v > 0) else run + 1
        g["zero_run"] = zero_run
        g["nz_12"] = (g["out"].shift(1).fillna(0) > 0).rolling(12, min_periods=1).sum()
        g["onhand_start"] = g["onhand_last"].shift(1)
        g["target_LT"] = g["out"].shift(-1).rolling(L, min_periods=L).sum()
        rows.append(g)
    feat = pd.concat(rows, ignore_index=True)
    feat = feat.dropna(subset=["target_LT"]).reset_index(drop=True)
    return feat

feat = target_values(weekly_sku, L=LEAD_TIME)

dates = np.sort(feat["WeekStart"].unique())
cut = dates[int(len(dates) * TEST_SPLIT)] if len(dates) > 0 else None
train = feat[feat["WeekStart"] <= cut].copy()
test  = feat[feat["WeekStart"] >  cut].copy()

drop_cols = [COL_SKU, "WeekStart", "target_LT", "out", "inc", "onhand_last"]
Xtr = train.drop(columns=[c for c in drop_cols if c in train.columns]).fillna(0.0)
ytr = train["target_LT"].values
Xte = test.drop(columns=[c for c in drop_cols if c in test.columns]).fillna(0.0)
yte = test["target_LT"].values

def croston_sba_L(series, L=2, alpha=0.1):
    z = np.asarray(series, dtype=float)
    if len(z) == 0: return 0.0
    q, p, a, first = 0.0, 1.0, 1.0, True
    for v in z:
        if v > 0:
            if first: q, p, a, first = v, 1.0, 1.0, False
            else: q = q + alpha*(v-q); p = p + alpha*(a-p); a = 1.0
        else:
            if not first: a += 1.0
    if first or p == 0: return 0.0
    return L * (1 - alpha/2.0) * (q/p)

feat_sorted = feat.sort_values([COL_SKU, "WeekStart"]).copy()

def baseline_preds(test_block, all_feat, cutoff, L=2):
    preds = {"Naive_L": [], "SMA4_L": [], "SMA12_L": [], "Croston_SBA_L": []}
    for _, row in test_block.iterrows():
        sku = row[COL_SKU]
        hist = all_feat[(all_feat[COL_SKU]==sku) & (all_feat["WeekStart"]<=cutoff)].sort_values("WeekStart")
        h = hist["out"].values.astype(float)
        if len(h)==0:
            for k in preds: preds[k].append(0.0)
        else:
            preds["Naive_L"].append(LEAD_TIME * h[-1])
            preds["SMA4_L"].append(LEAD_TIME * h[-4:].mean())
            preds["SMA12_L"].append(LEAD_TIME * h[-12:].mean())
            preds["Croston_SBA_L"].append(croston_sba_L(h, L=LEAD_TIME))
    return preds

base = baseline_preds(test, feat_sorted, cut, L=LEAD_TIME)

gbr = GradientBoostingRegressor(random_state=42).fit(Xtr, ytr)
rfr = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1).fit(Xtr, ytr)
yhat_gbr = gbr.predict(Xte)
yhat_rfr = rfr.predict(Xte)

def smape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.abs(y_true) + np.abs(y_pred)
    denom[denom==0] = 1.0
    return float(np.mean(2*np.abs(y_pred - y_true)/denom))

def overall_metrics(y_true, y_pred, insample):
    denom = np.mean(np.abs(np.diff(np.asarray(insample, dtype=float)))) if len(insample)>1 else np.nan
    mase = float(mean_absolute_error(y_true, y_pred)/denom) if denom and denom>0 else np.nan
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": math.sqrt(mean_squared_error(y_true, y_pred)),
        "MASE": mase,
        "sMAPE": smape(y_true, y_pred),
    }

def nonzero_metrics(y_true, y_pred):
    mask = (y_true > 0)
    if mask.sum()==0: return {"MAE": np.nan, "RMSE": np.nan, "sMAPE": np.nan}
    yt = y_true[mask]; yp = np.asarray(y_pred)[mask]
    return {"MAE": mean_absolute_error(yt, yp), "RMSE": math.sqrt(mean_squared_error(yt, yp)), "sMAPE": smape(yt, yp)}

preds_dict = {
    "Naive": base["Naive_L"],
    "SMA (k=4)": base["SMA4_L"],
    "SMA (k=12)": base["SMA12_L"],
    "Croston/SBA": base["Croston_SBA_L"],
    "Gradient\nBoosting": yhat_gbr,
    "Random\nForest": yhat_rfr,
}

# ======================== GENERATE CHARTS ========================
os.makedirs("images", exist_ok=True)

COLORS = {
    "Naive": "#95a5a6",
    "SMA (k=4)": "#7f8c8d",
    "SMA (k=12)": "#bdc3c7",
    "Croston/SBA": "#e67e22",
    "Gradient\nBoosting": "#2ecc71",
    "Random\nForest": "#3498db",
}

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#fafafa",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 12,
})

# ----- CHART 1: Model Comparison Bar Chart (All Test Rows) -----
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Model Comparison — All Test Rows", fontsize=16, fontweight="bold", y=1.02)

metrics_all = {}
for name, yhat in preds_dict.items():
    metrics_all[name] = overall_metrics(yte, yhat, train["target_LT"].values)

names = list(preds_dict.keys())
colors = [COLORS[n] for n in names]

for ax, metric, title in zip(axes, ["MAE", "RMSE", "sMAPE"], ["MAE (lower is better)", "RMSE (lower is better)", "sMAPE (lower is better)"]):
    vals = [metrics_all[n][metric] for n in names]
    bars = ax.bar(names, vals, color=colors, edgecolor="white", linewidth=1.5, width=0.6)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_ylabel(metric)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(vals)*0.02,
                f"{v:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.tick_params(axis='x', labelsize=9)

plt.tight_layout()
plt.savefig("images/model_comparison_all.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: images/model_comparison_all.png")

# ----- CHART 2: Non-Zero Targets Comparison -----
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Model Comparison — Non-Zero Targets Only", fontsize=16, fontweight="bold", y=1.02)

metrics_nz = {}
for name, yhat in preds_dict.items():
    metrics_nz[name] = nonzero_metrics(yte, yhat)

for ax, metric, title in zip(axes, ["MAE", "RMSE", "sMAPE"], ["MAE (lower is better)", "RMSE (lower is better)", "sMAPE (lower is better)"]):
    vals = [metrics_nz[n][metric] for n in names]
    bars = ax.bar(names, vals, color=colors, edgecolor="white", linewidth=1.5, width=0.6)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_ylabel(metric)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(vals)*0.02,
                f"{v:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.tick_params(axis='x', labelsize=9)

plt.tight_layout()
plt.savefig("images/model_comparison_nonzero.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: images/model_comparison_nonzero.png")

# ----- CHART 3: Feature Importance (Gradient Boosting) -----
fig, ax = plt.subplots(figsize=(10, 6))
feat_names = Xtr.columns
importances = gbr.feature_importances_
sorted_idx = np.argsort(importances)
top_n = min(15, len(sorted_idx))
top_idx = sorted_idx[-top_n:]

ax.barh(range(top_n), importances[top_idx], color="#2ecc71", edgecolor="white")
ax.set_yticks(range(top_n))
ax.set_yticklabels([feat_names[i] for i in top_idx])
ax.set_xlabel("Feature Importance")
ax.set_title("Top Features — Gradient Boosting Regressor", fontsize=14, fontweight="bold")

for i, idx in enumerate(top_idx):
    ax.text(importances[idx] + max(importances)*0.01, i, f"{importances[idx]:.3f}", va="center", fontsize=9)

plt.tight_layout()
plt.savefig("images/feature_importance_gbr.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: images/feature_importance_gbr.png")

# ----- CHART 4: Feature Importance (Random Forest) -----
fig, ax = plt.subplots(figsize=(10, 6))
importances_rf = rfr.feature_importances_
sorted_idx_rf = np.argsort(importances_rf)
top_idx_rf = sorted_idx_rf[-top_n:]

ax.barh(range(top_n), importances_rf[top_idx_rf], color="#3498db", edgecolor="white")
ax.set_yticks(range(top_n))
ax.set_yticklabels([feat_names[i] for i in top_idx_rf])
ax.set_xlabel("Feature Importance")
ax.set_title("Top Features — Random Forest Regressor", fontsize=14, fontweight="bold")

for i, idx in enumerate(top_idx_rf):
    ax.text(importances_rf[idx] + max(importances_rf)*0.01, i, f"{importances_rf[idx]:.3f}", va="center", fontsize=9)

plt.tight_layout()
plt.savefig("images/feature_importance_rf.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: images/feature_importance_rf.png")

# ----- CHART 5: Actual vs Predicted scatter (ML models) -----
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Actual vs Predicted — ML Models (Non-Zero Targets)", fontsize=16, fontweight="bold", y=1.02)

mask_nz = yte > 0
for ax, yhat, name, color in zip(axes, [yhat_gbr, yhat_rfr], ["Gradient Boosting", "Random Forest"], ["#2ecc71", "#3498db"]):
    yt_nz = yte[mask_nz]
    yp_nz = yhat[mask_nz]
    ax.scatter(yt_nz, yp_nz, alpha=0.5, color=color, edgecolors="white", s=60)
    lims = [0, max(yt_nz.max(), yp_nz.max()) * 1.1]
    ax.plot(lims, lims, "--", color="#e74c3c", linewidth=2, label="Perfect prediction")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Actual Lead-Time Demand")
    ax.set_ylabel("Predicted Lead-Time Demand")
    ax.set_title(name, fontsize=13, fontweight="bold")
    ax.legend()

plt.tight_layout()
plt.savefig("images/actual_vs_predicted.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: images/actual_vs_predicted.png")

# ----- CHART 6: Weekly demand distribution -----
fig, ax = plt.subplots(figsize=(10, 5))
weekly_total = weekly_sku.groupby("WeekStart")["out"].sum().sort_index()
ax.fill_between(weekly_total.index, weekly_total.values, alpha=0.3, color="#3498db")
ax.plot(weekly_total.index, weekly_total.values, color="#2c3e50", linewidth=1.5)
ax.axvline(x=cut, color="#e74c3c", linestyle="--", linewidth=2, label=f"Train/Test Split ({str(cut)[:10]})")
ax.set_title("Total Weekly Outgoing Quantity Over Time", fontsize=14, fontweight="bold")
ax.set_xlabel("Week")
ax.set_ylabel("Total Outgoing Quantity")
ax.legend()
plt.tight_layout()
plt.savefig("images/weekly_demand.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: images/weekly_demand.png")

# ----- CHART 7: Data overview stats -----
fig, ax = plt.subplots(figsize=(8, 4))
ax.axis("off")
stats_data = [
    ["Total Raw Records", f"{len(pd.read_excel(PATH, sheet_name=SHEET)):,}"],
    ["Unique SKUs", f"{weekly_sku[COL_SKU].nunique():,}"],
    ["Date Range", f"{raw[COL_DATE].min().strftime('%Y-%m-%d')} to {raw[COL_DATE].max().strftime('%Y-%m-%d')}"],
    ["Total Weeks", f"{len(dates)}"],
    ["Train Rows", f"{len(train):,}"],
    ["Test Rows", f"{len(test):,}"],
    ["Train/Test Split", f"{TEST_SPLIT*100:.0f}% / {(1-TEST_SPLIT)*100:.0f}%"],
    ["Lead Time (L)", f"{LEAD_TIME} weeks"],
    ["Non-Zero Test Targets", f"{int(mask_nz.sum())} / {len(yte)} ({mask_nz.sum()/len(yte)*100:.1f}%)"],
]
table = ax.table(cellText=stats_data, colLabels=["Metric", "Value"], loc="center",
                 cellLoc="left", colColours=["#2c3e50", "#2c3e50"])
table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1.2, 1.8)
for (row, col), cell in table.get_celld().items():
    if row == 0:
        cell.set_text_props(color="white", fontweight="bold")
    cell.set_edgecolor("#ddd")
ax.set_title("Dataset Overview", fontsize=14, fontweight="bold", pad=20)
plt.tight_layout()
plt.savefig("images/data_overview.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: images/data_overview.png")

print("\nAll charts generated successfully!")
