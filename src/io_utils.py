"""Small helpers for loading the raw data and saving JSON results."""
import json

import pandas as pd

from src import config


def load_raw(path=config.RAW_CSV):
    """Read the raw CSV and return it with a clean 0/1 `label` column."""
    df = pd.read_csv(path)
    missing = {config.TEXT_COL, config.LABEL_COL} - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns {missing}; update src/config.py")
    df = df.dropna(subset=[config.LABEL_COL]).copy()
    out = pd.DataFrame({"text": df[config.TEXT_COL].fillna("").astype(str)})
    # 1 = phishing, 0 = legitimate (matches the hand-off format)
    out["label"] = df[config.LABEL_COL].isin(config.PHISHING_VALUES).astype(int)
    out["raw_label"] = df[config.LABEL_COL]
    if config.SOURCE_COL and config.SOURCE_COL in df.columns:
        out["source"] = df[config.SOURCE_COL].astype(str)
    return out


def save_json(obj, path):
    """Write a dict to JSON, creating the folder if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))
