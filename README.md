<div align="center">

# 🛒 Vyapaar Intelligence

### ML-Powered Retail Demand Forecasting & Inventory Decision Support

*Turning historical retail sales data into demand forecasts and actionable inventory decisions.*

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-Tweedie-2E7D32?style=for-the-badge)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-Pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)

| 📦 Series | 📅 Horizon | 🎯 MAE | 📈 vs Seasonal Naive |
|:---:|:---:|:---:|:---:|
| **600** | **28 days** | **2.60** | **~19% lower MAE** |

[📸 Preview](#3-application-preview) • [🏗️ Architecture](#4-system-architecture) • [📊 Results](#7-model-performance--results) • [🚀 Get Started](#11-getting-started)

</div>

---

Vyapaar Intelligence is a machine learning-powered retail analytics platform that forecasts product-level demand, explains model predictions, identifies potential stockout risks, and generates inventory replenishment recommendations.

Built using the **M5 Walmart Sales Dataset**, the platform combines time-series forecasting, model explainability, inventory optimization logic, and an LLM-powered assistant into a unified application.

> **Project scope:** A historical forecasting and decision-support demonstration using Walmart sales data from 2011–2016. It is not a live retail forecasting system.

---

## Table of Contents

1. [The Problem](#1-the-problem)
2. [What Does Vyapaar Intelligence Do?](#2-what-does-vyapaar-intelligence-do)
3. [Application Preview](#3-application-preview)
4. [System Architecture](#4-system-architecture)
5. [Dataset & Data Processing](#5-dataset--data-processing)
6. [Machine Learning Methodology](#6-machine-learning-methodology)
7. [Model Performance & Results](#7-model-performance--results)
8. [Inventory Decision Support](#8-inventory-decision-support)
9. [Technology Stack](#9-technology-stack)
10. [Repository Structure](#10-repository-structure)
11. [Getting Started](#11-getting-started)
12. [Running the Application](#12-running-the-application)
13. [REST API Reference](#13-rest-api-reference)
14. [Docker](#14-docker)
15. [Testing](#15-testing)
16. [Limitations & Future Scope](#16-limitations--future-scope)
17. [Author](#17-author)

---

## 1. The Problem

Retail businesses must continuously answer two important questions:

- How much demand should we expect for each product?
- How much inventory should we maintain to avoid stockouts and unnecessary overstocking?

Poor demand estimates can result in lost sales, excess inventory, and inefficient replenishment decisions.

Vyapaar Intelligence addresses this problem by combining historical sales patterns, machine learning predictions, and inventory planning logic to support better retail decisions.

## 2. What Does Vyapaar Intelligence Do?

The platform provides four interconnected capabilities:

| Capability | What it does |
|---|---|
| Demand Forecasting | Predicts daily unit sales for the next 28 days across 600 product-store combinations. |
| Model Explainability | Uses SHAP to identify the features influencing demand predictions. |
| Inventory Intelligence | Calculates reorder quantities and highlights potential stockout risks. |
| AI Assistant | Answers natural-language questions using the project's saved forecasting and inventory results. |

### Key Features

- **Global forecasting model:** One LightGBM model trained across multiple product-store combinations.
- **Leakage-safe feature engineering:** Historical sales lags, rolling averages, calendar information, events, SNAP indicators, and prices.
- **Baseline benchmarking:** Evaluates ML performance against naive and seasonal-naive forecasting approaches.
- **Prediction explainability:** Provides global and product-level SHAP explanations.
- **Inventory recommendations:** Supports configurable lead times, review periods, and safety stock.
- **REST API:** Exposes forecasting, inventory, and evaluation results through FastAPI.
- **LLM-powered assistant:** Uses Gemini function calling to retrieve and explain actual project results rather than generating unsupported numerical answers.
- **Containerization:** Docker support for running the API and dashboard.

---

## 3. Application Preview

### Dashboard

Actual vs predicted total demand across the validation window, with model and baseline scores.

![Dashboard](screenshots/dashboard.png)

### Demand Forecast

Last 90 days of sales and the 28-day forecast for any product and store.

![Demand Forecast](screenshots/forecast.png)

### Inventory Recommendations

Adjustable lead time, review period and safety stock, with CSV upload and download.

![Inventory Recommendations](screenshots/inventory.png)

### Model Insights

Category-level scores and SHAP feature contributions.

![Model Insights](screenshots/insights.png)

The **AI Assistant** page answers natural-language questions, and the API is documented at `/docs`.

---

## 4. System Architecture

Vyapaar Intelligence follows a modular architecture that separates data processing, model training, prediction generation, business logic, and application interfaces.

```mermaid
flowchart TD
    A[M5 sales, calendar, prices] --> B[Data pipeline]
    B --> C[Feature engineering]
    C --> D[LightGBM forecasting]
    D --> E[Evaluation]
    D --> F[SHAP explanations]
    D --> G[(Saved forecasts)]
    E --> H[(Saved reports)]
    F --> H
    G --> I[Inventory engine]
    I --> J[Streamlit dashboard]
    I --> K[FastAPI]
    G --> J
    G --> K
    H --> J
    H --> K
    K -. functions reused by .-> L[Gemini assistant]
    L --> J
```

### Architectural Design Decisions

- Model training and evaluation are separated from application requests.
- Forecasts, metrics, and explainability results are generated and saved before the application is served.
- The dashboard and API consume saved results instead of retraining models on every request.
- Forecasting, evaluation, explainability, and inventory logic are maintained as separate modules.
- The assistant retrieves project data through defined functions rather than independently calculating or inventing business metrics.

This design keeps the application modular, easier to test, and more efficient to operate.

---

## 5. Dataset & Data Processing

**Dataset:** [M5 Forecasting – Accuracy (Kaggle)](https://www.kaggle.com/competitions/m5-forecasting-accuracy)

The M5 dataset contains Walmart historical unit sales, product information, store information, calendar events, and selling prices.

### Dataset Overview

| Metric | Value |
|---|---:|
| Original dataset | M5 Walmart Sales |
| Selected products | 60 |
| Stores | 10 |
| Product-store series | 600 |
| Daily observations | 1,001,129 |
| Historical period | Jan 29, 2011 – May 22, 2016 |
| Training end date | Apr 24, 2016 |
| Validation period | Apr 25 – May 22, 2016 |
| Forecast horizon | 28 days |

### Product Selection

To include different demand behaviours, the dataset was reduced to 60 products across three categories:

- Foods
- Hobbies
- Household

Within each category, 10 top-selling and 10 slow-moving products were selected using training-period sales data only.

Rows preceding the first recorded selling price for a product-store combination were excluded.

**Why this matters:** The selection process uses training-period information rather than validation outcomes, avoiding information leakage during product selection.

### Exploratory Analysis

About **50% of daily observations have zero sales**, which shaped the choice of objective and baselines.

| Total demand over time | Weekday pattern |
|---|---|
| ![Total demand](reports/figures/total_demand.png) | ![Weekday pattern](reports/figures/weekday_pattern.png) |
| ![Intermittency](reports/figures/intermittency.png) | ![Price vs sales](reports/figures/price_vs_sales.png) |

---

## 6. Machine Learning Methodology

### Forecasting Approach

Vyapaar Intelligence uses a **global LightGBM regression model** to forecast daily product demand across multiple stores.

Instead of training an independent model for every product-store combination, a single model learns shared demand patterns across all 600 series.

### Feature Engineering

The model uses several categories of predictive features:

| Feature Group | Features |
|---|---|
| Historical Demand | Sales lags: 1, 7, 14, 28 days |
| Rolling Statistics | 7-day and 28-day rolling averages |
| Calendar | Day, date, weekday, month-related information |
| Events | Special events and holidays |
| Promotions | SNAP indicators |
| Pricing | Product selling prices |
| Product Context | Product, department, category, and store identifiers |

### Model Configuration

- Algorithm: LightGBM
- Objective: Tweedie
- Forecast horizon: 28 days
- Forecasting strategy: Recursive multi-step forecasting
- 600 trees, learning rate 0.05, 63 leaves, seed 42

**Why Tweedie?**

Retail sales data is often sparse, with many zero-sales observations and a positively skewed distribution. The Tweedie objective is suitable for modelling this type of non-negative demand data.

### Recursive Forecasting

The model predicts one day at a time.

For each subsequent day:

1. The model generates a demand prediction.
2. That prediction becomes part of the historical input for the next day.
3. The process continues until all 28 forecast days are generated.

Actual sales from the validation period are never used as inputs during forecasting.

Calendar information, known events, SNAP indicators, and available future prices are used as known-ahead features.

### Benchmarking

The LightGBM model is compared against two forecasting baselines:

- **Naive:** Uses the most recent available sales observation.
- **Seasonal Naive:** Uses sales from the corresponding weekday in the previous week.

This comparison helps establish whether machine learning provides meaningful improvements over simpler forecasting methods.

---

## 7. Model Performance & Results

The model was evaluated on a held-out 28-day validation period.

### Overall Performance

| Model | MAE | RMSE | RMSSE |
|---|---:|---:|---:|
| Naive | 3.60 | 7.17 | 1.11 |
| Seasonal Naive | 3.21 | 6.25 | 1.10 |
| **LightGBM** | **2.60** | **4.92** | **0.86** |

<details>
<summary>Understanding the evaluation metrics</summary>

- **MAE:** Average absolute difference between actual and predicted sales.
- **RMSE:** Penalizes larger prediction errors more heavily.
- **RMSSE:** Scales forecasting errors relative to historical changes in demand.

Lower values indicate better forecasting performance.

</details>

### Improvement Over Seasonal Naive

| Metric | Improvement |
|---|---:|
| MAE | ~19% |
| RMSE | ~21% |

The LightGBM model reduces MAE by approximately 19% and RMSE by approximately 21% compared with the seasonal-naive baseline.

### Category-Level Performance

| Category | MAE | RMSE | RMSSE |
|---|---:|---:|---:|
| Foods | 3.70 | 6.61 | 0.97 |
| Hobbies | 2.04 | 3.88 | 0.74 |
| Household | 2.05 | 3.72 | 0.87 |

### Store-Level Performance

LightGBM has a lower MAE than both baselines in all 10 stores.

| Store | Seasonal Naive MAE | LightGBM MAE |
|---|---:|---:|
| CA_1 | 3.30 | 2.77 |
| CA_2 | 2.95 | 2.27 |
| CA_3 | 4.20 | 3.58 |
| CA_4 | 2.45 | 1.79 |
| TX_1 | 3.14 | 2.53 |
| TX_2 | 3.49 | 2.81 |
| TX_3 | 3.68 | 2.90 |
| WI_1 | 2.46 | 2.04 |
| WI_2 | 3.29 | 2.67 |
| WI_3 | 3.14 | 2.59 |

Across all series, total forecast demand was 114,134 units against 111,575 actual (about 2.3% higher).

> RMSSE here is the unweighted mean across series on this subset. It is not the official M5 WRMSSE, so it should not be compared with Kaggle leaderboard scores.

### Model Explainability

SHAP (SHapley Additive exPlanations) is used to understand how different features contribute to the model's predictions.

The most influential features include:

1. 28-day average sales
2. 7-day average sales
3. Product identity

Both global feature importance and product-level explanations are available.

*SHAP explanations describe model behaviour and feature contributions; they do not establish causal relationships.*

---

## 8. Inventory Decision Support

Demand forecasts become more useful when translated into inventory decisions.

Vyapaar Intelligence uses predicted demand to calculate recommended replenishment quantities and classify stockout risk.

### Reorder Quantity

The inventory engine uses the following logic:

$$Q = \left\lceil \max(0,\; D + SS - H - I) \right\rceil$$

| Symbol | Meaning |
|---|---|
| $Q$ | Recommended reorder quantity |
| $D$ | Forecast demand over lead time + review period (default 7 + 7 days) |
| $SS$ | Safety stock (default 3 days of average forecast demand) |
| $H$ | Current on-hand inventory |
| $I$ | Incoming inventory |

### Stockout Risk Classification

| Risk Level | Interpretation |
|---|---|
| High | Available stock is insufficient to cover forecast demand during lead time. |
| Medium | Replenishment is required, but immediate lead-time coverage is not breached. |
| Low | Current and incoming inventory are sufficient under the configured planning assumptions. |

### Inventory Data

The M5 dataset does not contain actual inventory or warehouse stock levels.

To support realistic inventory calculations, users can upload a CSV containing:

```csv
item_id,store_id,on_hand,incoming
FOODS_3_090,CA_1,120,30
HOUSEHOLD_1_001,CA_2,80,10
```

When no file is uploaded, on-hand stock is assumed to be 7 days of average forecast demand (rounded down) with nothing incoming. Under the default settings this yields 348 high-risk and 252 medium-risk series and 41,045 units to reorder. No series is low risk, because the assumed stock is smaller than the 17 days being covered. The API and assistant always use these assumed values.

**Important:** Inventory recommendations are decision-support estimates, not verified purchase orders or real-world stock commitments.

---

## 9. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | LightGBM, Scikit-learn |
| Explainable AI | SHAP |
| Visualization | Plotly |
| Frontend | Streamlit |
| Backend | FastAPI |
| API Documentation | Swagger / OpenAPI |
| LLM Integration | Google Gemini API |
| LLM Interaction | Function Calling |
| Testing | Pytest |
| Containerization | Docker |
| Version Control | Git, GitHub |

---

## 10. Repository Structure

```text
Vyapaar-Intelligence/
│
├── api/
│   ├── main.py
│   └── assistant.py
│
├── app/
│   ├── dashboard.py
│   ├── common.py
│   └── pages/
│       ├── 1_demand_forecast.py
│       ├── 2_inventory.py
│       ├── 3_model_insights.py
│       └── 4_assistant.py
│
├── src/
│   ├── config.py
│   ├── data_pipeline.py
│   ├── feature_engineering.py
│   ├── forecasting.py
│   ├── evaluation.py
│   ├── explainability.py
│   └── inventory.py
│
├── notebooks/
├── tests/
├── reports/
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
├── Dockerfile
└── requirements.txt
```

Raw dataset files and generated artifacts are kept separate from the application source code.

---

## 11. Getting Started

### Prerequisites

- Python 3.12+
- Git
- M5 Forecasting dataset
- Docker Desktop (optional)

### Clone the Repository

```bash
git clone https://github.com/apoorva-shree/Vyapaar_Intelligence.git

cd Vyapaar_Intelligence
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

**Windows**

```bash
.venv\Scripts\activate
```

**macOS / Linux**

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Prepare the Dataset

Download the M5 dataset from Kaggle and place the following files inside `data/raw/`:

- `sales_train_evaluation.csv`
- `calendar.csv`
- `sell_prices.csv`

### Generate Project Results

Execute the modules in the following order:

```bash
python -m src.data_pipeline
python -m src.forecasting
python -m src.evaluation
python -m src.explainability
python -m src.inventory
```

These steps generate the processed data, forecasts, evaluation metrics, SHAP explanations, and inventory recommendations consumed by the application.

---

## 12. Running the Application

### Streamlit Dashboard

```bash
streamlit run app/dashboard.py
```

Open: http://localhost:8501

### FastAPI Backend

```bash
uvicorn api.main:app --reload
```

Open API documentation: http://localhost:8000/docs

### Gemini Assistant

Create a `.env` file using `.env.example` as a reference:

```env
GEMINI_API_KEY=your_api_key
GEMINI_MODEL=your_model_name
```

Run:

```bash
python -m api.assistant
```

Example questions:

- Which products in CA_1 are classified as high risk?
- What is the 28-day predicted demand for FOODS_3_090 in CA_1?
- Which products require replenishment?
- What are the most influential features in the forecasting model?

---

## 13. REST API Reference

The FastAPI backend exposes the project's saved results through the following endpoints.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Checks service availability. |
| GET | `/forecast/{store_id}/{item_id}` | Retrieves 28-day demand forecasts. |
| GET | `/reorder?store_id=&risk=&limit=` | Retrieves filtered inventory recommendations. |
| GET | `/metrics` | Returns model and baseline evaluation metrics. |

### Example Request

```bash
curl http://localhost:8000/forecast/CA_1/FOODS_3_090
```

Interactive API documentation is available through FastAPI's Swagger UI at `/docs`.

---

## 14. Docker

The project supports containerized execution through Docker.

First, generate the required model results and artifacts.

### Build the Docker Image

```bash
docker build -t vyapaar .
```

### Run the API

```bash
docker run -p 8000:8000 vyapaar
```

### Run the Dashboard

```bash
docker run -p 8501:8501 --env-file .env vyapaar streamlit run app/dashboard.py --server.address 0.0.0.0
```

---

## 15. Testing

The project uses Pytest to validate important application behaviours.

Run:

```bash
python -m pytest
```

The current test suite covers:

- Prevention of current-day and future-sales leakage in feature engineering.
- API health-check functionality.
- Handling of unknown product-store combinations.
- Reorder endpoint result limits.

---

## 16. Limitations & Future Scope

### Current Limitations

| Limitation | Impact |
|---|---|
| No separate test window | Only one 28-day holdout is used. |
| Unpinned dependencies | A newer library version may not load the saved model or may change results. |
| Single validation window | Results may not generalize across different seasonal periods. |
| Subset of 600 series | Does not represent the complete M5 dataset. |
| No prediction intervals | Forecast uncertainty is not explicitly quantified. |
| No native inventory data | Inventory recommendations require uploaded stock data or demonstration assumptions. |
| Historical dataset | The system does not ingest live retail transactions. |
| Stateless assistant | Previous conversations are not retained. |
| SHAP explainability | Feature contributions should not be interpreted as causal effects. |

### Future Scope

- Implement rolling-window backtesting across multiple forecasting periods.
- Introduce prediction intervals and demand uncertainty estimation.
- Support automated ingestion of recent sales and inventory data.
- Experiment with hierarchical forecasting across products, categories, and stores.
- Improve inventory optimization using service-level constraints and holding/stockout costs.
- Introduce persistent storage for forecasts, inventory records, and user activity.
- Add authentication and role-based access.
- Deploy the complete application to a public cloud environment.

---

## 17. Author

**Apoorva Shree**

B.Tech — Artificial Intelligence & Data Engineering

IIIT Kota

[GitHub](https://github.com/apoorva-shree) · [LinkedIn](https://www.linkedin.com/in/apoorvashree)

---

*Vyapaar Intelligence — From demand prediction to inventory decisions.*