import pandas as pd

from src.feature_engineering import FEATURES, add_features


def make_data(days=60):
    return pd.DataFrame({
        "item_id": "A", "store_id": "CA_1", "dept_id": "D", "cat_id": "C",
        "state_id": "CA",
        "date": pd.date_range("2016-01-01", periods=days),
        "sales": range(days),
        "wday": 1, "month": 1, "year": 2016,
        "event_name_1": None, "event_type_1": None,
        "event_name_2": None, "event_type_2": None,
        "snap_CA": 0, "snap_TX": 0, "snap_WI": 0,
        "sell_price": 2.0,
    })


def test_features_do_not_see_today_or_future():
    original = make_data()
    changed = original.copy()
    changed.loc[40:, "sales"] = 999

    before = add_features(original).loc[:40, FEATURES]
    after = add_features(changed).loc[:40, FEATURES]

    pd.testing.assert_frame_equal(before, after)
