from src import data_pipeline as dp

sales = dp.load_sales()
cal = dp.load_calendar()
prices = dp.load_prices()
print("sales:", sales.shape, "| calendar:", cal.shape, "| prices:", prices.shape)

items = dp.select_items(sales)
print("selected items:", len(items))

long_df = dp.build_long_frame(sales, cal, prices, items)
print("long frame:", long_df.shape)
print("series:", long_df[["item_id", "store_id"]].drop_duplicates().shape[0])
print("missing sell_price:", long_df["sell_price"].isna().sum())
print("train rows:", (long_df["day_number"] <= 1913).sum(),
      "| val rows:", (long_df["day_number"] > 1913).sum())