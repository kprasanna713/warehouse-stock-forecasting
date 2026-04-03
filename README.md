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
