"""Inspect stored tree predictions and decision paths without printing email text."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from src.features import FEATURE_SETS


def decision_path(pipeline, text):
    vectorizer = pipeline.named_steps["tfidf"]
    tree = pipeline.named_steps["model"]
    features = vectorizer.get_feature_names_out()
    x = vectorizer.transform([text])
    nodes = tree.decision_path(x).indices
    path = []
    for node in nodes:
        feature_index = tree.tree_.feature[node]
        if feature_index < 0:
            continue
        value = float(np.float32(x[0, feature_index]))
        threshold = float(tree.tree_.threshold[node])
        path.append({"term": str(features[feature_index]), "tfidf": value,
                     "operator": "<=" if value <= threshold else ">",
                     "threshold": threshold})
    return path


def interpret(test_path, results_dir, per_type=3):
    results = Path(results_dir)
    test = pd.read_csv(test_path, dtype={"id": str}, keep_default_na=False).set_index("id")
    output = results / "interpretation"
    output.mkdir(parents=True, exist_ok=True)
    for feature_set in FEATURE_SETS:
        name = f"tree_{feature_set}"
        pipeline = joblib.load(results / "models" / f"{name}.joblib")
        pred = pd.read_csv(results / "predictions" / f"{name}.csv", dtype={"id": str})
        if set(pred["id"]) != set(test.index):
            raise ValueError("Saved predictions do not match the supplied test split.")
        if not (pred["label"].to_numpy() == test.loc[pred["id"], "label"].to_numpy()).all():
            raise ValueError("Saved prediction labels do not match the test split.")
        tree = pipeline.named_steps["model"]
        summary = {"depth": int(tree.get_depth()), "nodes": int(tree.tree_.node_count),
                   "leaves": int(tree.get_n_leaves()), "examples": []}
        for kind, label, predicted in (("false_positive", 0, 1), ("false_negative", 1, 0),
                                         ("true_positive", 1, 1), ("true_negative", 0, 0)):
            rows = pred[(pred["label"] == label) & (pred["prediction"] == predicted)]
            for _, row in rows.sort_values("id").head(per_type).iterrows():
                summary["examples"].append({"type": kind, "label": label,
                    "prediction": predicted, "path": decision_path(pipeline, test.loc[row["id"], "text"])})
        (output / f"{name}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", default="data/splits/test.csv")
    parser.add_argument("--results", default="results")
    parser.add_argument("--per-type", type=int, default=3)
    args = parser.parse_args()
    interpret(args.test, args.results, args.per_type)
