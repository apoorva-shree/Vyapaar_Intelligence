import pandas as pd
import streamlit as st

from common import load_forecast
from src.inventory import recommend

st.title("Inventory recommendations")

lead_time = st.sidebar.slider("Lead time (days)", 1, 14, 7)
review_days = st.sidebar.slider("Review period (days)", 1, 14, 7)
safety_days = st.sidebar.slider("Safety stock (days)", 0, 10, 3)
upload = st.sidebar.file_uploader("Stock CSV: item_id, store_id, on_hand, incoming", type="csv")

stock = pd.read_csv(upload) if upload else None
if stock is None:
    st.warning("No stock file uploaded, so stock is assumed (7 days of demand). Demo only.")

table = recommend(load_forecast(), stock, lead_time, review_days, safety_days)

risk = st.multiselect("Risk", ["high", "medium", "low"], default=["high", "medium"])
shown = table[table["risk"].isin(risk)].sort_values("reorder_qty", ascending=False)

st.dataframe(shown, hide_index=True)
st.download_button("Download CSV", shown.to_csv(index=False), "reorder_list.csv")
