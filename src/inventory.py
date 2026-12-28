import numpy as np
import pandas as pd

from src import config
from src.feature_engineering import SERIES
from src.forecasting import FORECAST_FILE

REORDER_FILE = config.PROCESSED_DIR / "reorder.csv"


def demand_over(forecast, days):
    """Total predicted units for the first `days` days of each series."""
    ordered = forecast.sort_values("date")
    first_days = ordered.groupby(SERIES).head(days)
    return first_days.groupby(SERIES)["lightgbm"].sum()


def recommend(forecast, stock=None, lead_time=7, review_days=7, safety_days=3):
    coverage = lead_time + review_days
    if coverage > config.HORIZON:
        raise ValueError("lead_time + review_days cannot exceed the forecast horizon")

    table = pd.DataFrame({
        "lead_demand": demand_over(forecast, lead_time),
        "coverage_demand": demand_over(forecast, coverage),
    })
    daily = table["coverage_demand"] / coverage
    table["safety_stock"] = daily * safety_days

    if stock is None:
        # M5 has no inventory data, so this is only a demo assumption
        table["on_hand"] = np.floor(daily * 7)
        table["incoming"] = 0
        table["stock_source"] = "assumed"
    else:
        table = table.join(stock.set_index(SERIES)[["on_hand", "incoming"]], how="inner")
        table["stock_source"] = "user"

    available = table["on_hand"] + table["incoming"]
    shortfall = table["coverage_demand"] + table["safety_stock"] - available
    # round first, so float noise like 5.0000000001 does not become 6
    table["reorder_qty"] = np.ceil(shortfall.clip(lower=0).round(6)).astype(int)

    table["risk"] = np.select(
        [available < table["lead_demand"], table["reorder_qty"] > 0],
        ["high", "medium"],
        default="low",
    )
    return table.reset_index()


if __name__ == "__main__":
    forecast = pd.read_parquet(FORECAST_FILE)
    result = recommend(forecast)
    result.to_csv(REORDER_FILE, index=False)
    print(result["risk"].value_counts())
    print("Total units to reorder:", result["reorder_qty"].sum())
