import numpy as np
import pandas as pd
from src import config as cfg

KEY = ["item_id", "store_id"]
CAT_FEATURES = ["item_id", "store_id", "dept_id", "cat_id", "state_id",
                "event_name_1", "event_type_1"]
LAG_FEATURES = [f"lag_{k}" for k in cfg.LAGS] + [f"rolling_mean_{w}" for w in cfg.ROLL_WINDOWS]
KNOWN_FEATURES = ["sell_price", "price_change_1w", "price_vs_max", "snap", "has_event",
                  "day_of_week", "day_of_month", "week_of_year", "month", "is_weekend"]
FEATURES = CAT_FEATURES + KNOWN_FEATURES + LAG_FEATURES


def sort_frame(df):
    return df.sort_values(KEY + ["day_number"]).reset_index(drop=True)


def add_known_features(df):
    """Features known in advance (calendar, events, SNAP, price). No sales used."""
    df = sort_frame(df)
    state = df["state_id"].astype(str)
    df["snap"] = np.select(
        [state == "CA", state == "TX", state == "WI"],
        [df["snap_CA"], df["snap_TX"], df["snap_WI"]], default=0).astype("int8")

    df["day_of_week"] = df["date"].dt.dayofweek.astype("int8")
    df["day_of_month"] = df["date"].dt.day.astype("int8")
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype("int16")
    df["month"] = df["date"].dt.month.astype("int8")
    df["is_weekend"] = (df["day_of_week"] >= 5).astype("int8")

    df["has_event"] = df["event_name_1"].notna().astype("int8")
    for c in ["event_name_1", "event_type_1"]:
        df[c] = df[c].astype(object).where(df[c].notna(), "none").astype("category")

    df["price_missing"] = df["sell_price"].isna().astype("int8")  # analysis only
    g = df.groupby(KEY, observed=True)["sell_price"]
    df["price_change_1w"] = df["sell_price"] / g.shift(7) - 1      # prices are known ahead
    df["price_vs_max"] = df["sell_price"] / g.cummax()             # expanding max: no future info
    return df


def add_lag_features(df):
    """Lags and prior-only rolling means (training-time version)."""
    g = df.groupby(KEY, observed=True)["sales"]
    for k in cfg.LAGS:
        df[f"lag_{k}"] = g.shift(k)
    df["_s1"] = g.shift(1)          # shift first, so today's sales is never included
    for w in cfg.ROLL_WINDOWS:
        df[f"rolling_mean_{w}"] = df.groupby(KEY, observed=True)["_s1"].transform(
            lambda s: s.rolling(w, min_periods=w).mean())
    return df.drop(columns="_s1")


def build_features(long_df):
    return add_lag_features(add_known_features(long_df))