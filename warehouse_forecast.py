"""
Optimising Warehouse Stock using Machine Learning Algorithms
=============================================================
MSc Dissertation - Prasanna Kumar Vechha
University of Exeter | MSc Engineering Business Management

This script forecasts lead-time demand for warehouse SKUs using
traditional forecasting models (Naive, SMA, Croston/SBA) and
machine learning models (Gradient Boosting, Random Forest).
"""

import os, math
import numpy as np
import pandas as pd

from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ==================== CONFIGURATION OF DATA ====================

PATH        = "Dissertation_Data_Export_Stock_Overview.xlsx"
SHEET       = "Data"
LEAD_TIME   = 2        # L-week lead-time demand
TEST_SPLIT  = 0.80     # chronological split: 80% train, 20% test


####----------DATA MANIPULATION TECHNIQUES-----------------------

COL_DATE = "Goods Receipt Date"
COL_SKU  = "Product"
COL_BIN  = "Storage Bin"
COL_OUT  = "Outgoing Quantity"
COL_IN   = "Incoming Quantity"
COL_ONH  = "Available Qty BUoM"
USE_COLS = [COL_DATE, COL_SKU, COL_BIN, COL_OUT, COL_IN, COL_ONH]

# ----------- A) CLEANING AND AGGREGATING TO WEEKLY SKU -----------

raw = pd.read_excel(PATH, sheet_name=SHEET, usecols=USE_COLS)
raw.columns = [str(c).strip() for c in raw.columns]

# CHANGING THE DATA TYPES IN RAW FORMAT
raw[COL_DATE] = pd.to_datetime(raw[COL_DATE], errors="coerce")
for c in [COL_OUT, COL_IN, COL_ONH]:
    raw[c] = pd.to_numeric(raw[c], errors="coerce")

# FILTERING THE UNUSABLE ROWS
raw = raw.dropna(subset=[COL_DATE, COL_SKU]).copy()

# TRIMMING THE COLUMNS TO MAKE SURE THERE ARE NO SPACES LEFT IN THE SUBSTR
raw[COL_SKU] = raw[COL_SKU].astype(str).str.strip()
raw[COL_BIN] = raw[COL_BIN].astype(str).str.strip()

# DEDUPLICATING EXACT ROWS
before = len(raw)
raw = raw.drop_duplicates(subset=USE_COLS)
dups_removed = before - len(raw)

# ADDING NEW COLUMN WEEKLY START FOR THE COLUMNS (Monday)
raw["WeekStart"] = raw[COL_DATE].dt.to_period("W-MON").dt.start_time


# AGGREGATE TO WEEKLY SKU
def last_nonnull(s: pd.Series):
    s = s.dropna()
    return s.iloc[-1] if not s.empty else np.nan

weekly_sku = raw.sort_values([COL_SKU, "WeekStart", COL_DATE]).groupby(
    [COL_SKU, "WeekStart"]
).agg(
    out=(COL_OUT, "sum"),
    inc=(COL_IN, "sum"),
    onhand_last=(COL_ONH, last_nonnull)
).reset_index()


# ----------------BUILDING TARGET VALUES FUNCTION--------------------

def target_values(wdf: pd.DataFrame, L=2):
    rows = []
    for sku, g in wdf.groupby(COL_SKU):
        g = g.sort_values("WeekStart").copy()

        # Lags
        for lag in [1, 2, 4, 8]:
            g[f"lag_{lag}"] = g["out"].shift(lag)

        # Rolling stats (past-only)
        for w in [3, 6, 12]:
            g[f"roll_mean_{w}"] = g["out"].shift(1).rolling(w, min_periods=1).mean()
            g[f"roll_std_{w}"]  = g["out"].shift(1).rolling(w, min_periods=1).std(ddof=0)

        # Intermittency features
        run = 0; zero_run = []
        for v in g["out"].values:
            zero_run.append(run)
            run = 0 if (v and v > 0) else run + 1
        g["zero_run"] = zero_run
        g["nz_12"]    = (g["out"].shift(1).fillna(0) > 0).rolling(12, min_periods=1).sum()

        # On-hand at start (lagged)
        g["onhand_start"] = g["onhand_last"].shift(1)

        # Lead-time demand target: sum of next L weeks
        g["target_LT"] = g["out"].shift(-1).rolling(L, min_periods=L).sum()

        rows.append(g)

    feat = pd.concat(rows, ignore_index=True)
    feat = feat.dropna(subset=["target_LT"]).reset_index(drop=True)
    return feat

feat = target_values(weekly_sku, L=LEAD_TIME)


# ----------------------- TRAIN / TEST SPLIT ----------------------------

dates = np.sort(feat["WeekStart"].unique())
if len(dates) < 5:
    print("\n[WARN] Very few weeks available; results may be unstable.")
cut = dates[int(len(dates) * TEST_SPLIT)] if len(dates) > 0 else None
train = feat[feat["WeekStart"] <= cut].copy()
test  = feat[feat["WeekStart"] >  cut].copy()

drop_cols = [COL_SKU, "WeekStart", "target_LT", "out", "inc", "onhand_last"]
Xtr = train.drop(columns=[c for c in drop_cols if c in train.columns]).fillna(0.0)
ytr = train["target_LT"].values
Xte = test.drop(columns=[c for c in drop_cols if c in test.columns]).fillna(0.0)
yte = test["target_LT"].values

print("\n------ DATA SPLIT ------")
print("Train weeks up to:", str(cut), "| Train rows:", len(train))
print("Test  weeks after:", str(cut), "| Test rows:", len(test))


# ------------------TRADITIONAL FORECASTING MODELS---------------------

def croston_sba_L(series, L=2, alpha=0.1):
    z = np.asarray(series, dtype=float)
    if len(z) == 0: return 0.0
    q, p, a, first = 0.0, 1.0, 1.0, True
    for v in z:
        if v > 0:
            if first:
                q, p, a, first = v, 1.0, 1.0, False
            else:
                q = q + alpha * (v - q)
                p = p + alpha * (a - p)
                a = 1.0
        else:
            if not first: a += 1.0
    if first or p == 0: return 0.0
    croston = q / p
    sba = (1 - alpha / 2.0) * croston
    return L * sba

feat_sorted = feat.sort_values([COL_SKU, "WeekStart"]).copy()

def baseline_preds(test_block, all_feat, cutoff, L=2):
    preds = {"Naive_L": [], "SMA4_L": [], "SMA12_L": [], "Croston_SBA_L": []}
    for _, row in test_block.iterrows():
        sku = row[COL_SKU]
        hist = all_feat[(all_feat[COL_SKU] == sku) &
                        (all_feat["WeekStart"] <= cutoff)].sort_values("WeekStart")
        h = hist["out"].values.astype(float)
        if len(h) == 0:
            preds["Naive_L"].append(0.0)
            preds["SMA4_L"].append(0.0)
            preds["SMA12_L"].append(0.0)
            preds["Croston_SBA_L"].append(0.0)
        else:
            preds["Naive_L"].append(LEAD_TIME * h[-1])
            preds["SMA4_L"].append(LEAD_TIME * (h[-4:].mean() if len(h) >= 1 else 0.0))
            preds["SMA12_L"].append(LEAD_TIME * (h[-12:].mean() if len(h) >= 1 else 0.0))
            preds["Croston_SBA_L"].append(croston_sba_L(h, L=LEAD_TIME))
    return preds

base = baseline_preds(test, feat_sorted, cut, L=LEAD_TIME)


# ---------------------- E) MACHINE LEARNING MODELS ----------------------

gbr = GradientBoostingRegressor(random_state=42).fit(Xtr, ytr)
rfr = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1).fit(Xtr, ytr)
yhat_gbr = gbr.predict(Xte)
yhat_rfr = rfr.predict(Xte)


# ------------------- EXTRA HELPER FUNCTIONS FOR ANALYSIS -----------------

def smape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.abs(y_true) + np.abs(y_pred)
    denom[denom == 0] = 1.0
    return float(np.mean(2 * np.abs(y_pred - y_true) / denom))

def mase_metric(y_true, y_pred, insample):
    insample = np.asarray(insample, dtype=float)
    denom = np.mean(np.abs(np.diff(insample))) if len(insample) > 1 else np.nan
    if denom is None or (isinstance(denom, float) and (math.isnan(denom) or denom == 0)):
        return np.nan
    return float(mean_absolute_error(y_true, y_pred) / denom)

def overall_metrics(y_true, y_pred, insample):
    return {
        "MAE":   mean_absolute_error(y_true, y_pred),
        "RMSE":  math.sqrt(mean_squared_error(y_true, y_pred)),
        "MASE":  mase_metric(y_true, y_pred, insample),
        "sMAPE": smape(y_true, y_pred),
        "N":     len(y_true)
    }

def nonzero_metrics(y_true, y_pred):
    mask = (y_true > 0)
    if mask.sum() == 0:
        return {"MAE": np.nan, "RMSE": np.nan, "sMAPE": np.nan, "N_nonzero": 0}
    yt = y_true[mask]; yp = np.asarray(y_pred)[mask]
    return {
        "MAE":  mean_absolute_error(yt, yp),
        "RMSE": math.sqrt(mean_squared_error(yt, yp)),
        "sMAPE": smape(yt, yp),
        "N_nonzero": int(mask.sum())
    }


# ---------------------- ACCURACY OF ALL TEST ROWS --------------------------

preds_dict = {
    "Naive (last)":      base["Naive_L"],
    "SMA (k=4)":         base["SMA4_L"],
    "SMA (k=12)":        base["SMA12_L"],
    "Croston/SBA":       base["Croston_SBA_L"],
    "Gradient Boosting": yhat_gbr,
    "Random Forest":     yhat_rfr,
}

# ALL ROWS TABLE
rows_all = []
for name, yhat in preds_dict.items():
    rows_all.append({"Model": name, **overall_metrics(yte, yhat, train["target_LT"].values)})
tbl_all = pd.DataFrame(rows_all).sort_values("RMSE").reset_index(drop=True)

print("\n------------------ FORECAST ACCURACY (ALL TEST ROWS) --------------------")
print(tbl_all.round(3).to_string(index=False))


# ---------------------- NON-ZERO TARGETS ONLY ---------------------------------

rows_nz = []
for name, yhat in preds_dict.items():
    rows_nz.append({"Model": name, **nonzero_metrics(yte, yhat)})
tbl_nz = pd.DataFrame(rows_nz).sort_values("RMSE").reset_index(drop=True)

print("\n=== FORECAST ACCURACY (NON-ZERO TARGETS ONLY) ===")
print(tbl_nz.round(3).to_string(index=False))


# ---------------------- PER-SKU MEDIAN METRICS --------------------------------

def per_sku_metrics(test_df, y_pred, y_true):
    dfm = test_df[[COL_SKU]].copy()
    dfm["y_true"] = y_true
    dfm["y_pred"] = np.asarray(y_pred)
    recs = []
    for sku, d in dfm.groupby(COL_SKU):
        yt = d["y_true"].values
        yp = d["y_pred"].values
        recs.append({
            COL_SKU: sku,
            "MAE":   mean_absolute_error(yt, yp),
            "RMSE":  math.sqrt(mean_squared_error(yt, yp)),
            "sMAPE": smape(yt, yp)
        })
    return pd.DataFrame(recs)

per_model = []
for name, yhat in preds_dict.items():
    dfm = per_sku_metrics(test, yhat, yte)
    dfm["Model"] = name
    per_model.append(dfm)
per_sku_all = pd.concat(per_model, ignore_index=True)

medians = per_sku_all.groupby("Model")[["MAE", "RMSE", "sMAPE"]].median().sort_values("RMSE")
print("\n=== PER-SKU MEDIAN METRICS (TEST WINDOW) ===")
print(medians.round(3).to_string())
