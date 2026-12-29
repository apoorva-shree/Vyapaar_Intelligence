# Vyapaar Intelligence

Retail demand forecasting and inventory planning. It predicts daily unit sales for the next 28 days for each product in each store, and turns the forecast into reorder suggestions.

## The problem

Order too little and shelves run empty. Order too much and money is stuck in stock. A demand forecast helps decide what to reorder and how much.

## Data

[Kaggle M5 Forecasting – Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy) (Walmart sales).

This project uses a subset of **600 series** (60 products × 10 stores), with 1,001,129 daily rows from 2011-01-29 to 2016-05-22. In each category, 10 top sellers and 10 slow movers were picked using training data only.

## How it works

```
M5 CSVs → data pipeline → features → LightGBM → 28-day forecast
                                                  ↓
                            evaluation, SHAP, inventory → Streamlit dashboard
```

- **Features:** lags (1, 7, 14, 28 days), rolling means, calendar, events, SNAP, price and product/store identifiers.
- **Model:** one LightGBM model for all series, with a Tweedie objective because many days have zero sales.
- **Forecasting:** recursive. Each day's prediction becomes input for the next day.
- **Validation:** time-based. Training ends on 2016-04-24 and the model is tested on the next 28 days.

## Results

| Model | MAE | RMSE | RMSSE |
|---|---|---|---|
| Naive | 3.60 | 7.17 | 1.11 |
| Seasonal naive | 3.21 | 6.25 | 1.10 |
| **LightGBM** | **2.60** | **4.92** | **0.86** |

LightGBM has about 19% lower MAE than the seasonal naive baseline.

| Category (LightGBM) | MAE | RMSSE |
|---|---|---|
| Foods | 3.70 | 0.97 |
| Hobbies | 2.04 | 0.74 |
| Household | 2.05 | 0.87 |

The most influential features by SHAP are the 28-day average, the 7-day average and the product itself.

## Inventory logic

```
reorder = max(0, forecast demand (lead time + review period) + safety stock − on hand − incoming)
```

M5 has no stock data. Upload your own stock CSV in the dashboard. Without one, stock is an assumed value for demonstration only.

## Run it

Put `sales_train_evaluation.csv`, `calendar.csv` and `sell_prices.csv` in `data/raw/`, then:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python -m src.data_pipeline
python -m src.forecasting
python -m src.evaluation
python -m src.explainability
python -m src.inventory
python -m pytest

streamlit run app/dashboard.py
```

## Project structure

```
app/         Streamlit dashboard
src/         pipeline, features, model, evaluation, inventory, SHAP
notebooks/   data exploration and results
tests/       leakage test
reports/     metric tables
```

## Limitations

- Results come from one 28-day window on 600 series, not the full M5 data.
- RMSSE here is a simple average across series, not the competition's weighted score.
- Forecasts are single estimates without prediction intervals.
- Calendar, events and prices for the forecast period are taken as known in advance.
- SHAP explains model behaviour, not causes.
- This is not a live Walmart system.