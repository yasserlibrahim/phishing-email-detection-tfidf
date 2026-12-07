"""Step 2 (Orlane): build clean, leak-free train/test splits.

1. Drop empty texts and exact duplicates (and duplicates whose labels
   disagree, since we can't tell which label is right).
2. Give related emails the same group_id so they never end up on both
   sides of a split.
3. Stratified + grouped 80/20 train/test split.
4. Stratified + grouped 5-fold CV folds inside the training set.
Writes data/splits/train.csv and test.csv (the agreed hand-off format).
"""
from sklearn.model_selection import StratifiedGroupKFold

from src import config
from src.io_utils import load_raw, save_json
from src.text_keys import exact_key, group_key


def clean(df):
    """Remove empty texts and exact duplicates; return cleaned frame."""
    df = df[df["text"].str.strip() != ""].copy()
    df["key"] = df["text"].map(exact_key)
    conflicting = df.groupby("key")["label"].transform("nunique") > 1
    df = df[~conflicting].drop_duplicates("key")
    df["group_id"] = df["text"].map(group_key).factorize()[0]
    return df.reset_index(drop=True)


def train_test(df):
    """Hold out ~20% of groups as the test set, keeping class balance."""
    n_splits = round(1 / config.TEST_SIZE)          # 5 parts -> 1 is test
    sgkf = StratifiedGroupKFold(n_splits, shuffle=True,
                                random_state=config.SEED)
    train_idx, test_idx = next(sgkf.split(df, df["label"], df["group_id"]))
    return df.iloc[train_idx].copy(), df.iloc[test_idx].copy()


def add_folds(train):
    """Label each training row with its CV fold (0..N_FOLDS-1)."""
    sgkf = StratifiedGroupKFold(config.N_FOLDS, shuffle=True,
                                random_state=config.SEED)
    train["fold"] = -1
    for fold, (_, val_idx) in enumerate(
            sgkf.split(train, train["label"], train["group_id"])):
        train.iloc[val_idx, train.columns.get_loc("fold")] = fold
    return train


def run():
    raw = load_raw()
    df = clean(raw)
    train, test = train_test(df)
    train = add_folds(train)
    # Safety check: no group appears in both train and test
    assert not set(train["group_id"]) & set(test["group_id"])
    config.SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    cols = ["id", "text", "label", "group_id"]
    train = train.rename_axis("id").reset_index()
    test = test.rename_axis("id").reset_index()
    train[cols + ["fold"]].to_csv(config.SPLITS_DIR / "train.csv", index=False)
    test[cols].to_csv(config.SPLITS_DIR / "test.csv", index=False)
    summary = {"raw_rows": len(raw), "after_cleaning": len(df),
               "train_rows": len(train), "test_rows": len(test),
               "train_phishing_share": round(train["label"].mean(), 3),
               "test_phishing_share": round(test["label"].mean(), 3),
               "fold_sizes": train["fold"].value_counts().sort_index().to_dict()}
    save_json(summary, config.RESULTS_DIR / "split_summary.json")
    return summary


if __name__ == "__main__":
    for key, value in run().items():
        print(f"{key}: {value}")
