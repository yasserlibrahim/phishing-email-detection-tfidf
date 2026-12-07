"""Helpers shared by both models: load splits and reuse the same folds."""
import pandas as pd
from sklearn.model_selection import PredefinedSplit

from src import config


def load_train():
    """Training rows with their precomputed fold numbers."""
    return pd.read_csv(config.SPLITS_DIR / "train.csv")


def load_test():
    """Held-out test rows: only for the final evaluation."""
    return pd.read_csv(config.SPLITS_DIR / "test.csv")


def folds(train):
    """Same CV folds for every model (from the `fold` column)."""
    return PredefinedSplit(train["fold"].to_numpy())
