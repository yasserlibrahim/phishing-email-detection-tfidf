"""Shared settings used by every script, so both teammates stay in sync."""
from pathlib import Path

# --- Folders -------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "data" / "raw" / "meajor.csv"   # MeAJOR file goes here
SPLITS_DIR = ROOT / "data" / "splits"            # train.csv / test.csv
RESULTS_DIR = ROOT / "results"
MODELS_DIR = RESULTS_DIR / "models"
TUNING_DIR = RESULTS_DIR / "tuning"
INTERPRET_DIR = RESULTS_DIR / "interpret"

# --- Column names in the raw file ----------------------------------------
# Change these once we confirm MeAJOR's real column names.
TEXT_COL = "text"
LABEL_COL = "label"
SOURCE_COL = "source"     # set to None if the dataset has no source column

# Raw label values that mean "phishing" (anything else = legitimate).
PHISHING_VALUES = {1, "1", "phishing", "phish"}

# --- Experiment rules (agreed in the outline) ----------------------------
SEED = 42          # same random seed everywhere
TEST_SIZE = 0.20   # 80/20 train/test split
N_FOLDS = 5        # 5-fold cross-validation inside training data
