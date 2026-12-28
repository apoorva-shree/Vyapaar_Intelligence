from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODEL_DIR = ROOT_DIR / "models"
REPORT_DIR = ROOT_DIR / "reports"

SALES_FILE = RAW_DIR / "sales_train_evaluation.csv"
CALENDAR_FILE = RAW_DIR / "calendar.csv"
PRICES_FILE = RAW_DIR / "sell_prices.csv"
DATASET_FILE = PROCESSED_DIR / "sales_subset.parquet"

SEED = 42
HORIZON = 28
TRAIN_END_DAY = 1913                  # 2016-04-24
LAST_DAY = TRAIN_END_DAY + HORIZON    # 1941, 2016-05-22
ITEMS_PER_GROUP = 10                  # top sellers and slow movers per category

LAGS = (1, 7, 14, 28)
ROLL_WINDOWS = (7, 28)