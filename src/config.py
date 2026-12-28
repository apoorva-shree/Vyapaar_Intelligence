from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

SEED = 42
HORIZON = 28
TRAIN_END_D = 1913                 # last training day (2016-04-24)
VAL_END_D = TRAIN_END_D + HORIZON  # 1941 (2016-05-22)
ITEMS_PER_GROUP = 10               # per category: 10 high-demand + 10 intermittent

LAGS = (1, 7, 14, 28)
ROLL_WINDOWS = (7, 28)