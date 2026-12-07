"""Evaluate the four locked model pipelines against a held-out test set."""
import argparse
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             confusion_matrix, precision_recall_fscore_support)

MODEL_NAMES = ("logreg_unigram", "logreg_unigram_bigram",
               "tree_unigram", "tree_unigram_bigram")


def score_predictions(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=1, zero_division=0)
    return dict(accuracy=float(accuracy_score(y_true, y_pred)),
                precision=float(precision), recall=float(recall), f1=float(f1),
                false_positive_rate=float(fp / (fp + tn)),
                false_negative_rate=float(fn / (fn + tp)),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def evaluate(test_path, results_dir):
    results = Path(results_dir)
    paths = {name: results / "models" / f"{name}.joblib" for name in MODEL_NAMES}
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError("Need all four trained pipelines: " + ", ".join(missing))
    if (results / "metrics.csv").exists():
        raise FileExistsError("Final metrics already exist; do not reuse the held-out test set.")
    df = pd.read_csv(test_path, dtype={"id": str}, keep_default_na=False)
    if not {"id", "text", "label", "group_id"} <= set(df.columns):
        raise ValueError("Test split requires id, text, label, group_id.")
    if set(df["label"]) != {0, 1} or df["id"].duplicated().any() or df["id"].eq("").any():
        raise ValueError("Test data requires both labels and unique nonempty IDs.")
    metrics, predictions = [], {}
    # Load only trusted, locally trained joblib files.
    for name, path in paths.items():
        pred = joblib.load(path).predict(df["text"])
        predictions[name] = pred
        metrics.append({"model": name, **score_predictions(df["label"], pred)})
    (results / "figures").mkdir(parents=True, exist_ok=True)
    (results / "predictions").mkdir(parents=True, exist_ok=True)
    for name, pred in predictions.items():
        fig, ax = plt.subplots(figsize=(5, 4))
        ConfusionMatrixDisplay.from_predictions(
            df["label"], pred, labels=[0, 1],
            display_labels=["Legitimate", "Phishing"], cmap="Blues", ax=ax)
        ax.set_title(name.replace("_", " "))
        fig.tight_layout()
        fig.savefig(results / "figures" / f"{name}_confusion.png", dpi=150)
        plt.close(fig)
        pd.DataFrame({"id": df["id"], "label": df["label"], "prediction": pred}).to_csv(
            results / "predictions" / f"{name}.csv", index=False)
    pd.DataFrame(metrics).to_csv(results / "metrics.csv", index=False)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", default="data/splits/test.csv")
    parser.add_argument("--results", default="results")
    args = parser.parse_args()
    evaluate(args.test, args.results)
