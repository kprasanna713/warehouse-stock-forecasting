# Optimising Warehouse Stock using Machine Learning Algorithms

MSc Dissertation project — University of Exeter, MSc Engineering Business Management.

## Overview

This project forecasts **lead-time demand** for warehouse SKUs by comparing traditional forecasting methods against machine learning models.

### Models Implemented

**Traditional Forecasting:**
- Naive (last observation)
- Simple Moving Average (k=4, k=12)
- Croston/SBA (for intermittent demand)

**Machine Learning:**
- Gradient Boosting Regressor
- Random Forest Regressor

### Features Engineered
- Lag features (1, 2, 4, 8 weeks)
- Rolling statistics (mean, std over 3, 6, 12 weeks)
- Intermittency features (zero-run length, non-zero count)
- On-hand inventory at period start

## Dataset Overview

![Dataset Overview](images/data_overview.png)

## Weekly Demand Distribution

![Weekly Demand](images/weekly_demand.png)

## Results

### Model Comparison — All Test Rows

![Model Comparison All](images/model_comparison_all.png)

| Model | MAE | RMSE | MASE | sMAPE |
|-------|-----|------|------|-------|
| Naive (last) | 8.17 | 34.34 | 1.90 | 0.28 |
| SMA (k=4) | 8.17 | 34.34 | 1.90 | 0.28 |
| SMA (k=12) | 8.17 | 34.34 | 1.90 | 0.28 |
| Croston/SBA | 8.17 | 34.34 | 1.90 | 0.28 |
| **Random Forest** | **10.64** | **35.01** | **2.47** | **1.09** |
| **Gradient Boosting** | **10.67** | **35.10** | **2.48** | **1.96** |

### Model Comparison — Non-Zero Targets Only

![Model Comparison Non-Zero](images/model_comparison_nonzero.png)

| Model | MAE | RMSE | sMAPE |
|-------|-----|------|-------|
| **Random Forest** | **55.44** | **90.17** | **1.74** |
| **Gradient Boosting** | **55.74** | **90.50** | **1.75** |
| Naive (last) | 58.27 | 91.67 | 2.00 |
| SMA (k=4) | 58.27 | 91.67 | 2.00 |
| Croston/SBA | 58.27 | 91.67 | 2.00 |
| SMA (k=12) | 58.27 | 91.67 | 2.00 |

> ML models outperform traditional methods on non-zero demand targets, achieving lower MAE, RMSE, and sMAPE.

### Actual vs Predicted — ML Models

![Actual vs Predicted](images/actual_vs_predicted.png)

### Feature Importance

**Gradient Boosting Regressor**

![Feature Importance GBR](images/feature_importance_gbr.png)

**Random Forest Regressor**

![Feature Importance RF](images/feature_importance_rf.png)

> Top features: `onhand_start` (on-hand inventory) and `zero_run` (consecutive zero-demand weeks) dominate both models, highlighting the importance of inventory state and demand intermittency.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

1. Place your data file (`Dissertation_Data_Export_Stock_Overview.xlsx`) in the project root
2. Run the forecast:

```bash
python warehouse_forecast.py
```

3. Generate charts:

```bash
python generate_charts.py
```

## Configuration

Edit the constants at the top of `warehouse_forecast.py`:

| Parameter    | Default | Description                          |
|-------------|---------|--------------------------------------|
| `PATH`      | `Dissertation_Data_Export_Stock_Overview.xlsx` | Path to data file |
| `LEAD_TIME` | `2`     | Lead-time in weeks                   |
| `TEST_SPLIT`| `0.80`  | Train/test chronological split ratio |

## Evaluation Metrics

- **MAE** — Mean Absolute Error
- **RMSE** — Root Mean Squared Error
- **MASE** — Mean Absolute Scaled Error
- **sMAPE** — Symmetric Mean Absolute Percentage Error
- Per-SKU median metrics for robustness
