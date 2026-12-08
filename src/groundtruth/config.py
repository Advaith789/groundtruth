"""Paths and fixed settings shared across the project."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
DB_PATH = DATA_DIR / "groundtruth.duckdb"
RUNS_DIR = ROOT / "runs"

COMPONENTS = ("comp1", "comp2", "comp3", "comp4")
SENSORS = ("volt", "rotate", "pressure", "vibration")

# How much history the agent may look at before an alert.
WINDOW_HOURS = 48

# Golden-set construction.
SPLIT_SEED = 7
TEST_FRACTION = 0.30          # share of machines held out as the frozen test set
NEGATIVE_MARGIN_DAYS = 7      # a negative window has no failure within +/- this many days
NEGATIVES_PER_MACHINE = 3
