import streamlit as st

from common import load_forecast, load_history, pick_series

st.title("Demand forecast")

history = load_history()
forecast = load_forecast()
store, item = pick_series(history)

past = history[(history["store_id"] == store) & (history["item_id"] == item)]
future = forecast[(forecast["store_id"] == store) & (forecast["item_id"] == item)]

# 90 days before the forecast, plus the forecast period itself
start = future["date"].min()
recent = past[past["date"] < start].tail(90).set_index("date")[["sales"]]
chart = recent.join(future.set_index("date")[["actual", "lightgbm"]], how="outer")

st.line_chart(chart)
st.dataframe(future[["date", "lightgbm", "actual"]], hide_index=True)
