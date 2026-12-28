import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# lets the app import from src/
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402


@st.cache_data
def load_history():
    cols = ["item_id", "store_id", "cat_id", "date", "sales"]
    return pd.read_parquet(config.DATASET_FILE, columns=cols)


@st.cache_data
def load_forecast():
    return pd.read_parquet(config.PROCESSED_DIR / "forecasts.parquet")


def pick_series(history):
    store = st.sidebar.selectbox("Store", sorted(history["store_id"].unique()))
    rows = history[history["store_id"] == store]
    category = st.sidebar.selectbox("Category", sorted(rows["cat_id"].unique()))
    rows = rows[rows["cat_id"] == category]
    item = st.sidebar.selectbox("Product", sorted(rows["item_id"].unique()))
    return store, item
