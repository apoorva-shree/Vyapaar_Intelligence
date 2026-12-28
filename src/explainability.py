import joblib
import pandas as pd

from src import config
from src.feature_engineering import FEATURES, SERIES, add_features
from src.forecasting import FORECAST_FILE, MODEL_FILE


def forecast_features(df, forecast):
    """Rebuild the inputs the model saw for the 28 forecast days."""
    history = df.copy()
    history["sales"] = history["sales"].astype("float")

    keys = SERIES + ["date"]
    preds = forecast.set_index(keys)["lightgbm"]
    future = history["day_number"] > config.TRAIN_END_DAY
    index = pd.MultiIndex.from_frame(history.loc[future, keys])
    history.loc[future, "sales"] = preds.reindex(index).to_numpy()

    features = add_features(history)
    return features[features["day_number"] > config.TRAIN_END_DAY]


def shap_values(model, rows):
    # LightGBM calculates SHAP values itself; the last column is the base value
    contrib = model.predict(rows[FEATURES], pred_contrib=True)
    return pd.DataFrame(contrib[:, :-1], columns=FEATURES, index=rows.index)


def run():
    df = pd.read_parquet(config.DATASET_FILE)
    forecast = pd.read_parquet(FORECAST_FILE)
    model = joblib.load(MODEL_FILE)

    rows = forecast_features(df, forecast)
    values = shap_values(model, rows)

    importance = values.abs().mean().sort_values(ascending=False)
    importance = importance.rename_axis("feature").reset_index(name="mean_abs_shap")

    # one row per forecast day, used for single-product explanations
    local = rows[SERIES + ["date"]].astype({c: str for c in SERIES}).join(values.add_prefix("shap_"))

    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    importance.to_csv(config.REPORT_DIR / "shap_importance.csv", index=False)
    local.to_parquet(config.PROCESSED_DIR / "shap_values.parquet", index=False)
    return importance


if __name__ == "__main__":
    print(run().head(10).to_string(index=False))
