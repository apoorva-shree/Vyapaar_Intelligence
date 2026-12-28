import pandas as pd
import streamlit as st

from common import config, load_history, pick_series

st.title("Model insights")

st.subheader("Performance by category")
st.dataframe(pd.read_csv(config.REPORT_DIR / "metrics_by_category.csv"), hide_index=True)

st.subheader("Most influential features (all products)")
importance = pd.read_csv(config.REPORT_DIR / "shap_importance.csv")
st.bar_chart(importance.head(10), x="feature", y="mean_abs_shap", horizontal=True)

st.subheader("Selected product")
store, item = pick_series(load_history())
values = pd.read_parquet(config.PROCESSED_DIR / "shap_values.parquet")
rows = values[(values["store_id"] == store) & (values["item_id"] == item)]

effect = rows.filter(like="shap_").mean()
effect.index = effect.index.str.replace("shap_", "")
st.bar_chart(effect.sort_values(key=abs, ascending=False).head(8), horizontal=True)
st.caption("Positive pushes the forecast up, negative pushes it down. Not proof of cause.")
