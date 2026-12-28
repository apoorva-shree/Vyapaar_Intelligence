import pandas as pd

from src import config

ID_COLS = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]


def load_sales():
    day_cols = [f"d_{i}" for i in range(1, config.LAST_DAY + 1)]
    dtypes = {col: "int16" for col in day_cols}
    return pd.read_csv(config.SALES_FILE, usecols=ID_COLS + day_cols, dtype=dtypes)


def select_items(sales):
    # only training days, so validation data has no say in the selection
    train_cols = [f"d_{i}" for i in range(1, config.TRAIN_END_DAY + 1)]
    daily = sales.groupby("item_id")[train_cols].sum()

    # zeros before the first sale mean "not launched yet", not "no demand"
    launched = daily.cumsum(axis=1) > 0
    total = daily.sum(axis=1)
    selling_rate = daily.gt(0).sum(axis=1) / launched.sum(axis=1)

    category = sales.drop_duplicates("item_id").set_index("item_id")["cat_id"]

    selected = []
    for cat in sorted(category.unique()):
        items = category[category == cat].index
        cat_total = total[items]
        cat_total = cat_total[cat_total > 0]

        top = cat_total.nlargest(config.ITEMS_PER_GROUP).index
        rest = cat_total.index.difference(top)
        slow = selling_rate[rest].nsmallest(config.ITEMS_PER_GROUP).index

        selected += list(top) + list(slow)

    return selected


def to_long(sales, items):
    subset = sales[sales["item_id"].isin(items)]
    long_df = subset.melt(id_vars=ID_COLS, var_name="d", value_name="sales")
    long_df["day_number"] = long_df["d"].str[2:].astype("int16")
    return long_df


def add_calendar(df):
    calendar = pd.read_csv(config.CALENDAR_FILE, parse_dates=["date"])
    return df.merge(calendar, on="d", how="left", validate="many_to_one")


def add_prices(df):
    prices = pd.read_csv(config.PRICES_FILE)
    prices = prices[prices["item_id"].isin(df["item_id"].unique())]

    keys = ["store_id", "item_id"]
    df = df.merge(prices, on=keys + ["wm_yr_wk"], how="left", validate="many_to_one")

    # remove the weeks before a product was first priced in that store
    first_week = prices.groupby(keys)["wm_yr_wk"].min().rename("first_week")
    df = df.join(first_week, on=keys)
    df = df[df["wm_yr_wk"] >= df["first_week"]]

    return df.drop(columns="first_week")


def build_dataset():
    sales = load_sales()
    items = select_items(sales)

    df = to_long(sales, items)
    df = add_calendar(df)
    df = add_prices(df)
    df = df.sort_values(["item_id", "store_id", "date"]).reset_index(drop=True)

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(config.DATASET_FILE, index=False)
    return df


if __name__ == "__main__":
    data = build_dataset()
    series = data[["item_id", "store_id"]].drop_duplicates()
    print("Rows:", len(data))
    print("Series:", len(series))
    print("Dates:", data["date"].min().date(), "to", data["date"].max().date())