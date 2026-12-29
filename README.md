# Vyapaar Intelligence

**Retail demand forecasting and inventory decision support.**

It forecasts daily unit sales for the next 28 days for each product in each store, explains the predictions, suggests reorder quantities, and answers questions through a dashboard, a REST API and an LLM assistant.

> Historical demo built on M5 Walmart data (2011 to 2016). It is not a live system.

---

## 1. Capabilities

- **28-day forecasting** with one LightGBM model across 600 product-store series.
- **Leakage-safe features:** lags, rolling means, calendar, events, SNAP and price.
- **Honest benchmarking** against naive and seasonal-naive baselines.
- **Explainability** with SHAP values, overall and per product.
- **Inventory planning:** reorder quantity and stockout risk with adjustable lead time and safety stock.
- **Streamlit dashboard** with a chat page.
- **FastAPI service** with interactive documentation.
- **Gemini assistant** that uses function calling to answer from the project's own results.
- **Docker** support.

## 2. Screenshots

### Dashboard
![Dashboard](reports/figures/dashboard.png)

### Demand forecast
![Demand forecast](reports/figures/forecast.png)

### Inventory recommendations
![Inventory](reports/figures/inventory.png)

### Assistant
![Assistant](reports/figures/assistant.png)

### API documentation
![API docs](reports/figures/api_docs.png)

## 3. Architecture

```mermaid
flowchart LR
    A[M5 CSV files] --> B[Data pipeline]
    B --> C[Feature engineering]
    C --> D[LightGBM<br>recursive forecast]
    D --> E[Evaluation and SHAP]
    D --> F[Inventory rules]
    E --> G[Saved results]
    F --> G
    G --> H[Streamlit dashboard]
    G --> I[FastAPI]
    I --> J[Gemini assistant]
    J --> H
```

The dashboard and API read saved results, so they never retrain the model on a request.

## 4. Data

Source: [Kaggle M5 Forecasting – Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy).

| Item | Value |
|---|---|
| Series | 600 (60 products × 10 stores) |
| Daily rows | 1,001,129 |
| Date range | 2011-01-29 to 2016-05-22 |
| Training ends | 2016-04-24 |
| Validation | 2016-04-25 to 2016-05-22 (28 days) |

In each of the three categories, 10 top sellers and 10 slow movers were selected using training data only. Rows before a product was first priced in a store are removed.

## 5. Modelling approach

- **Global model:** one model learns from all series.
- **Objective:** Tweedie, which suits sales with many zeros.
- **Recursive forecasting:** each day is predicted in turn, and the prediction becomes input for the following day. Actual validation sales are hidden.
- **Known in advance:** calendar, events and prices for the forecast period.

## 6. Results

| Model | MAE | RMSE | RMSSE |
|---|---|---|---|
| Naive | 3.60 | 7.17 | 1.11 |
| Seasonal naive | 3.21 | 6.25 | 1.10 |
| **LightGBM** | **2.60** | **4.92** | **0.86** |

LightGBM lowers MAE by about 19% and RMSE by about 21% compared with seasonal naive.

| Category (LightGBM) | MAE | RMSE | RMSSE |
|---|---|---|---|
| Foods | 3.70 | 6.61 | 0.97 |
| Hobbies | 2.04 | 3.88 | 0.74 |
| Household | 2.05 | 3.72 | 0.87 |

**Most influential features (SHAP):** 28-day average sales, 7-day average sales, and the product itself.

## 7. Inventory logic

```
reorder = max(0, demand over lead time and review period + safety stock − on hand − incoming)
```

| Risk | Meaning |
|---|---|
| High | Available stock is below demand during the lead time |
| Medium | A reorder is needed |
| Low | No reorder needed |

M5 has no stock data. Upload a CSV with `item_id, store_id, on_hand, incoming` in the dashboard. Without it, stock is **assumed** for demonstration.

## 8. Repository structure

```
Vyapaar-Intelligence/
├── api/
│   ├── main.py               # FastAPI endpoints
│   └── assistant.py          # Gemini function calling
├── app/
│   ├── dashboard.py          # Overview page
│   ├── common.py             # Shared loading and filters
│   └── pages/                # Forecast, inventory, insights, assistant
├── src/
│   ├── config.py             # Paths, dates, settings
│   ├── data_pipeline.py      # Load, select, reshape, merge
│   ├── feature_engineering.py
│   ├── forecasting.py        # Baselines, training, recursive forecast
│   ├── evaluation.py         # MAE, RMSE, RMSSE
│   ├── explainability.py     # SHAP values
│   └── inventory.py          # Reorder and risk
├── notebooks/                # Exploration and results
├── tests/                    # Leakage and API tests
├── reports/                  # Metrics and figures
├── Dockerfile
└── requirements.txt
```

## 9. Getting started

**Prerequisites:** Python 3.12 or newer, Git, the M5 dataset, and Docker Desktop (optional).

```
git clone https://github.com/apoorva-shree/Vyapaar_Intelligence.git
cd Vyapaar_Intelligence
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Put `sales_train_evaluation.csv`, `calendar.csv` and `sell_prices.csv` in `data/raw/`, then build the results:

```
python -m src.data_pipeline
python -m src.forecasting
python -m src.evaluation
python -m src.explainability
python -m src.inventory
```

## 10. Running the services

| Service | Command | URL |
|---|---|---|
| Dashboard | `streamlit run app/dashboard.py` | http://localhost:8501 |
| API | `uvicorn api.main:app --reload` | http://localhost:8000/docs |
| Assistant (terminal) | `python -m api.assistant` | |

For the assistant, copy `.env.example` to `.env` and add your key:

```
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

Example questions:
- Which products in CA_1 are high risk?
- What is the 28-day demand for FOODS_3_090 in CA_1?

## 11. API reference

| Method | Endpoint | Returns |
|---|---|---|
| GET | `/health` | Service status |
| GET | `/forecast/{store_id}/{item_id}` | 28 daily forecasts |
| GET | `/reorder?store_id=&risk=&limit=` | Reorder suggestions |
| GET | `/metrics` | Model and baseline scores |

```
curl http://localhost:8000/forecast/CA_1/FOODS_3_090
```

## 12. Docker

Build the results (section 9) first, because they are copied into the image.

```
docker build -t vyapaar .
docker run -p 8000:8000 vyapaar
```

Dashboard from the same image:

```
docker run -p 8501:8501 --env-file .env vyapaar streamlit run app/dashboard.py --server.address 0.0.0.0
```

## 13. Testing

```
python -m pytest
```

Four tests check that features do not use current or future sales, and that the API handles health checks, unknown products and result limits.

## 14. Troubleshooting

| Problem | Fix |
|---|---|
| `docker` is not recognized | Restart the terminal or IDE after installing Docker Desktop |
| Browser cannot open `0.0.0.0:8000` | Use `http://localhost:8000/docs` |
| `FileNotFoundError` for a data file | Run the steps in section 9 |
| Assistant is not available | Check the key in `.env` and your API limits |

## 15. Limitations and roadmap

**Limitations**
- Results come from a single 28-day window on a subset of M5.
- RMSSE is a simple average across series, not the competition's weighted score.
- No prediction intervals.
- Stock values are assumed unless uploaded.
- The assistant does not remember earlier questions.
- SHAP explains model behaviour, not causes.

**Roadmap**
- [ ] Upload recent sales data and forecast from it
- [ ] Backtesting over several windows and tuning
- [ ] Improved UI
- [ ] Public deployment

---

**Author:** [Apoorva Shree](https://github.com/apoorva-shree)