import pandas as pd

from src import config

SERIES = ["item_id", "store_id"]

CATEGORY_COLS = [
    "item_id", "store_id", "dept_id", "cat_id", "state_id",
    "event_name_1", "event_type_1", "event_name_2", "event_type_2",
]

FEATURES = (
    CATEGORY_COLS
    + [f"lag_{n}" for n in config.LAGS]
    + [f"rolling_mean_{n}" for n in config.ROLL_WINDOWS]
    + ["wday", "month", "year", "day_of_month", "week_of_year", "is_weekend",
       "snap", "sell_price", "price_change", "relative_price"]
)


def add_sales_history(df):
    sales = df.groupby(SERIES)["sales"]

    for n in config.LAGS:
        df[f"lag_{n}"] = sales.shift(n)

    for n in config.ROLL_WINDOWS:
        # shift first, so today's sales never enter today's average
        df[f"rolling_mean_{n}"] = sales.transform(
            lambda s: s.shift(1).rolling(n).mean()
        )
    return df


def add_calendar_features(df):
    df["day_of_month"] = df["date"].dt.day
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype("int16")
    df["is_weekend"] = (df["date"].dt.day_of_week >= 5).astype("int8")

    # keep only the SNAP flag of the store's own state
    df["snap"] = 0
    for state in ["CA", "TX", "WI"]:
        in_state = df["state_id"] == state
        df.loc[in_state, "snap"] = df.loc[in_state, f"snap_{state}"]

    event_cols = [c for c in CATEGORY_COLS if c.startswith("event")]
    df[event_cols] = df[event_cols].fillna("none")
    return df


def add_price_features(df):
    price = df.groupby(SERIES)["sell_price"]

    df["price_change"] = df["sell_price"] / price.shift(7) - 1

    # compared with the average price seen so far, not the future
    usual_price = price.transform(lambda s: s.expanding().mean())
    df["relative_price"] = df["sell_price"] / usual_price
    return df


def add_features(df):
    df = df.sort_values(SERIES + ["date"]).reset_index(drop=True)

    df = add_sales_history(df)
    df = add_calendar_features(df)
    df = add_price_features(df)

    for col in CATEGORY_COLS:
        df[col] = df[col].astype("category")
    return df
