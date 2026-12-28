import pandas as pd
from src import config as cfg

ID_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
CAL_COLS = ["d", "date", "wm_yr_wk", "month", "year", "event_name_1", "event_type_1",
            "snap_CA", "snap_TX", "snap_WI"]
KEEP = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]


def load_calendar():
    cal = pd.read_csv(cfg.RAW_DIR / "calendar.csv", parse_dates=["date"])
    cal["day_number"] = cal["d"].str[2:].astype("int16")
    return cal


def load_sales():
    path = cfg.RAW_DIR / "sales_train_evaluation.csv"
    header = pd.read_csv(path, nrows=1)
    day_cols = [c for c in header.columns if c.startswith("d_")]
    dtypes = {c: "category" for c in ID_COLS}
    dtypes.update({c: "int16" for c in day_cols})
    return pd.read_csv(path, dtype=dtypes)


def load_prices():
    return pd.read_csv(
        cfg.RAW_DIR / "sell_prices.csv",
        dtype={"store_id": "category", "item_id": "category",
               "wm_yr_wk": "int16", "sell_price": "float32"},
    )


def select_items(sales, n_per_group=cfg.ITEMS_PER_GROUP):
    """Per category: top-N by volume + N most intermittent. Uses TRAINING days only."""
    train_days = [f"d_{i}" for i in range(1, cfg.TRAIN_END_D + 1)]
    daily = sales.groupby("item_id", observed=True)[train_days].sum()
    stats = pd.DataFrame({
        "total_sales": daily.sum(axis=1),
        "positive_day_rate": daily.gt(0).mean(axis=1),
    })
    cats = sales[["item_id", "cat_id"]].drop_duplicates().set_index("item_id")
    stats = stats.join(cats)
    stats["cat_id"] = stats["cat_id"].astype(str)

    selected = []
    for _, grp in stats[stats["total_sales"] > 0].groupby("cat_id"):
        high = grp.nlargest(n_per_group, "total_sales").index.tolist()
        low = grp.drop(index=high).nsmallest(n_per_group, "positive_day_rate").index.tolist()
        selected += high + low
    return selected


def build_long_frame(sales, calendar, prices, items):
    day_cols = [f"d_{i}" for i in range(1, cfg.VAL_END_D + 1)]
    subset = sales.loc[sales["item_id"].isin(items), KEEP + day_cols].copy()
    for c in KEEP:
        subset[c] = subset[c].astype(str)

    prices = prices[prices["item_id"].isin(items)].copy()
    prices["item_id"] = prices["item_id"].astype(str)
    prices["store_id"] = prices["store_id"].astype(str)

    long = subset.melt(id_vars=KEEP, value_vars=day_cols, var_name="d", value_name="sales")
    long = long.merge(calendar[CAL_COLS + ["day_number"]], on="d", how="left",
                      validate="many_to_one")
    long = long.merge(prices, on=["item_id", "store_id", "wm_yr_wk"], how="left",
                      validate="many_to_one")

    for c in KEEP:
        long[c] = long[c].astype("category")
    return long.drop(columns="d")