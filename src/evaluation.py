import numpy as np
import pandas as pd

from src import config
from src.feature_engineering import SERIES
from src.forecasting import FORECAST_FILE

MODELS = ["naive", "seasonal_naive", "lightgbm"]


def rmsse_scale(df):
    """How much each series moves from one day to the next in training."""
    train = df[df["day_number"] <= config.TRAIN_END_DAY]
    train = train.sort_values(SERIES + ["date"])

    # ignore the days before the first sale
    sold_so_far = train.groupby(SERIES)["sales"].cumsum()
    train = train[sold_so_far > 0]

    change = train.groupby(SERIES)["sales"].diff()
    scale = (change ** 2).groupby([train[c] for c in SERIES]).mean()
    return scale.rename("scale")


def score(forecast, scale, model):
    error = forecast["actual"] - forecast[model]
    errors = forecast[SERIES].assign(squared=error ** 2)

    per_series = errors.groupby(SERIES)["squared"].mean().to_frame().join(scale)
    per_series = per_series[per_series["scale"] > 0]
    rmsse = np.sqrt(per_series["squared"] / per_series["scale"])

    return {
        "model": model,
        "MAE": error.abs().mean(),
        "RMSE": np.sqrt((error ** 2).mean()),
        "RMSSE": rmsse.mean(),
    }


def score_table(forecast, scale):
    return pd.DataFrame([score(forecast, scale, m) for m in MODELS])


def score_by(forecast, scale, column):
    tables = []
    for value, group in forecast.groupby(column):
        table = score_table(group, scale)
        table.insert(0, column, value)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def run():
    df = pd.read_parquet(config.DATASET_FILE)
    forecast = pd.read_parquet(FORECAST_FILE)
    scale = rmsse_scale(df)

    categories = df[SERIES + ["cat_id"]].drop_duplicates()
    forecast = forecast.merge(categories, on=SERIES, how="left")

    overall = score_table(forecast, scale)
    by_category = score_by(forecast, scale, "cat_id")
    by_store = score_by(forecast, scale, "store_id")

    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    overall.to_csv(config.REPORT_DIR / "metrics_overall.csv", index=False)
    by_category.to_csv(config.REPORT_DIR / "metrics_by_category.csv", index=False)
    by_store.to_csv(config.REPORT_DIR / "metrics_by_store.csv", index=False)
    return overall, by_category


if __name__ == "__main__":
    overall, by_category = run()
    print(overall.to_string(index=False))
    print()
    print(by_category.to_string(index=False))
