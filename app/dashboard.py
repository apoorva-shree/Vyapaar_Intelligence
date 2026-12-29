import pandas as pd
import streamlit as st

from common import config, load_forecast

st.title("Vyapaar Intelligence")
st.caption("28-day demand forecast on a subset of the M5 Walmart data")
st.info("Historical demo: M5 Walmart data from 2011 to 2016. Not live data.")
forecast = load_forecast()
left, middle, right = st.columns(3)
left.metric("Product-store series", len(forecast[["item_id", "store_id"]].drop_duplicates()))
middle.metric("Forecast units (28 days)", f"{forecast['lightgbm'].sum():,.0f}")
right.metric("Forecast starts", str(forecast["date"].min().date()))

st.subheader("Total daily demand")
st.line_chart(forecast.groupby("date")[["actual", "lightgbm"]].sum())

st.subheader("Model performance")
st.dataframe(pd.read_csv(config.REPORT_DIR / "metrics_overall.csv"), hide_index=True)
