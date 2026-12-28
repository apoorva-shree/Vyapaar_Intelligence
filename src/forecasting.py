import joblib
import lightgbm as lgb
import pandas as pd

from src import config
from src.feature_engineering import FEATURES, SERIES, add_features

MODEL_FILE = config.MODEL_DIR / "lightgbm.joblib"
FORECAST_FILE = config.PROCESSED_DIR / "forecasts.parquet"


def train_model(df):
    data = add_features(df[df["day_number"] <= config.TRAIN_END_DAY])
    data = data.dropna(subset=["lag_28", "rolling_mean_28"])

    model = lgb.LGBMRegressor(
        objective="tweedie",  # suits sales data with many zeros
        n_estimators=600,
        learning_rate=0.05,
        num_leaves=63,
        random_state=config.SEED,
        verbose=-1,
    )
    model.fit(data[FEATURES], data["sales"])
    return model


def predict_recursive(model, df):
    history = df.copy()
    history["sales"] = history["sales"].astype("float")
    # hide the actual validation sales from the model
    history.loc[history["day_number"] > config.TRAIN_END_DAY, "sales"] = float("nan")

    for day in range(config.TRAIN_END_DAY + 1, config.LAST_DAY + 1):
        features = add_features(history)
        today = features[features["day_number"] == day]
        preds = model.predict(today[FEATURES]).clip(min=0)

        # today's prediction becomes tomorrow's lag_1
        lookup = today[SERIES].astype(str).assign(pred=preds).set_index(SERIES)["pred"]
        rows = history["day_number"] == day
        keys = pd.MultiIndex.from_frame(history.loc[rows, SERIES])
        history.loc[rows, "sales"] = lookup.reindex(keys).to_numpy()

    result = history[history["day_number"] > config.TRAIN_END_DAY]
    return result[SERIES + ["date", "sales"]].rename(columns={"sales": "lightgbm"})


def add_baselines(forecast, df):
    train = df[df["day_number"] <= config.TRAIN_END_DAY]

    # naive: repeat the last known day
    last_day = train[train["day_number"] == config.TRAIN_END_DAY]
    naive = last_day[SERIES + ["sales"]].rename(columns={"sales": "naive"})
    forecast = forecast.merge(naive, on=SERIES, how="left")

    # seasonal naive: repeat the last known week
    last_week = train[train["day_number"] > config.TRAIN_END_DAY - 7]
    week = last_week.assign(weekday=last_week["date"].dt.day_of_week)
    week = week[SERIES + ["weekday", "sales"]].rename(columns={"sales": "seasonal_naive"})
    forecast["weekday"] = forecast["date"].dt.day_of_week
    forecast = forecast.merge(week, on=SERIES + ["weekday"], how="left")

    return forecast.drop(columns="weekday")


def run():
    df = pd.read_parquet(config.DATASET_FILE)

    model = train_model(df)
    forecast = predict_recursive(model, df)
    forecast = add_baselines(forecast, df)

    actual = df[SERIES + ["date", "sales"]].rename(columns={"sales": "actual"})
    forecast = forecast.merge(actual, on=SERIES + ["date"], how="left")

    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_FILE)
    forecast.to_parquet(FORECAST_FILE, index=False)
    return forecast


if __name__ == "__main__":
    result = run()
    print("Forecast rows:", len(result))
    for name in ["naive", "seasonal_naive", "lightgbm"]:
        error = (result["actual"] - result[name]).abs().mean()
        print(f"{name} MAE: {error:.4f}")