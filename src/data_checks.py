"""Step 1 (Orlane): check the dataset before training.

Reports label meaning, class balance, text lengths, duplicates and how
labels are spread across sources. Writes results/data_checks.json.
"""
import pandas as pd

from src import config
from src.io_utils import load_raw, save_json
from src.text_keys import exact_key, group_key


def source_label_table(df):
    """Phishing share per source: a source that is almost all one label
    means the model could learn the source instead of the content."""
    if "source" not in df:
        return None
    table = df.groupby("source")["label"].agg(["count", "mean"])
    table.columns = ["emails", "phishing_share"]
    return table.round(3).to_dict(orient="index")


def run():
    df = load_raw()
    keys = df["text"].map(exact_key)
    # Exact duplicates whose copies disagree on the label
    conflicts = df.groupby(keys)["label"].nunique().gt(1).sum()
    report = {
        "rows": len(df),
        "raw_label_values": df["raw_label"].value_counts().to_dict(),
        "phishing_rows": int(df["label"].sum()),
        "phishing_share": round(df["label"].mean(), 3),
        "empty_texts": int((df["text"].str.strip() == "").sum()),
        "text_length_words": df["text"].str.split().str.len()
                               .describe().round(1).to_dict(),
        "exact_duplicate_rows": int(keys.duplicated().sum()),
        "duplicate_groups_with_conflicting_labels": int(conflicts),
        "related_groups": int(df["text"].map(group_key).nunique()),
        "by_source": source_label_table(df),
    }
    save_json(report, config.RESULTS_DIR / "data_checks.json")
    return report


if __name__ == "__main__":
    for key, value in run().items():
        print(f"{key}: {value}")
