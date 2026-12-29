import pandas as pd
from fastapi import FastAPI, HTTPException

from src import config
from src.forecasting import FORECAST_FILE
from src.inventory import recommend

app = FastAPI(title="Vyapaar Intelligence API")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/forecast/{store_id}/{item_id}")
def get_forecast(store_id: str, item_id: str):
    df = pd.read_parquet(FORECAST_FILE)
    rows = df[(df["store_id"] == store_id) & (df["item_id"] == item_id)]
    if rows.empty:
        raise HTTPException(status_code=404, detail="Product not found in this store")

    return [
        {"date": str(row.date.date()), "units": round(float(row.lightgbm), 2)}
        for row in rows.itertuples()
    ]


@app.get("/reorder")
def get_reorder(store_id: str | None = None, risk: str | None = None, limit: int = 20):
    table = recommend(pd.read_parquet(FORECAST_FILE))
    if store_id:
        table = table[table["store_id"] == store_id]
    if risk:
        table = table[table["risk"] == risk]

    table = table.sort_values("reorder_qty", ascending=False)
    return {
        "note": "Stock levels are assumed, not real data",
        "total_matches": len(table),
        "items": table.head(limit).round(2).to_dict("records"),
    }


@app.get("/metrics")
def get_metrics():
    return pd.read_csv(config.REPORT_DIR / "metrics_overall.csv").to_dict("records")