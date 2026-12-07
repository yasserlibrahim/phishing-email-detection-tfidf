"""Tune decision trees exclusively on the supplied training folds."""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.features import FEATURE_SETS, make_tfidf

SEED = 42
TREE_GRID = {"model__max_depth": [10, 30, 60],
             "model__min_samples_leaf": [2, 5, 10]}


def read_training_data(path):
    """Validate the training-only handoff and prevent group leakage in CV."""
    df = pd.read_csv(path, dtype={"id": str, "group_id": str}, keep_default_na=False)
    required = {"id", "text", "label", "group_id", "fold"}
    if not required <= set(df.columns):
        raise ValueError(f"Missing training columns: {required - set(df.columns)}")
    if df["id"].duplicated().any() or df["id"].eq("").any() or df["group_id"].eq("").any():
        raise ValueError("Training IDs must be unique and group IDs nonempty.")
    if set(df["label"]) != {0, 1} or set(df["fold"]) != set(range(5)):
        raise ValueError("Expected binary labels and folds 0–4.")
    if df.groupby("group_id")["fold"].nunique().gt(1).any():
        raise ValueError("A related-email group spans multiple folds.")
    if df.groupby("fold")["label"].nunique().ne(2).any():
        raise ValueError("Every fold must contain both labels.")
    if df.groupby("text")["fold"].nunique().gt(1).any():
        raise ValueError("An exact duplicate spans multiple folds.")
    return df


def train_trees(train_path, results_dir, jobs=1):
    df = read_training_data(train_path)
    results = Path(results_dir)
    for folder in ("models", "tuning"):
        (results / folder).mkdir(parents=True, exist_ok=True)
    cv = PredefinedSplit(df["fold"].to_numpy())
    summaries = {}
    for name, ngrams in FEATURE_SETS.items():
        pipe = Pipeline([("tfidf", make_tfidf(ngrams)),
                         ("model", DecisionTreeClassifier(random_state=SEED))])
        search = GridSearchCV(pipe, TREE_GRID, scoring="f1", cv=cv,
                              n_jobs=jobs, refit=True, error_score="raise")
        search.fit(df["text"], df["label"])
        best = search.best_estimator_
        tree = best.named_steps["model"]
        key = f"tree_{name}"
        summary = {
            "seed": SEED, "ngram_range": list(ngrams),
            "scoring": "phishing-class F1", "cv_folds": 5,
            "grid": TREE_GRID, "best_params": search.best_params_,
            "best_cv_f1": float(search.best_score_),
            "feature_settings": best.named_steps["tfidf"].get_params(),
            "vocabulary_size": len(best.named_steps["tfidf"].vocabulary_),
            "tree_depth": int(tree.get_depth()), "tree_nodes": int(tree.tree_.node_count),
            "tree_leaves": int(tree.get_n_leaves()),
        }
        joblib.dump(best, results / "models" / f"{key}.joblib")
        (results / "tuning" / f"{key}.json").write_text(
            json.dumps(summary, indent=2, default=str), encoding="utf-8")
        summaries[key] = summary
    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default="data/splits/train.csv")
    parser.add_argument("--results", default="results")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    train_trees(args.train, args.results, args.jobs)
