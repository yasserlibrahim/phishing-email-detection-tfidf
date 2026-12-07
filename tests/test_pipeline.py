"""Synthetic tests; no real email data required."""
import json
import tempfile
import unittest
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted
from sklearn.exceptions import NotFittedError

from src.features import FEATURE_SETS, make_tfidf
from src.train_tree import read_training_data, train_trees
from src.evaluate import evaluate, score_predictions
from src.interpret_tree import interpret


class PipelineTests(unittest.TestCase):
    def test_features_preserve_placeholders_and_bigrams(self):
        vec = make_tfidf((1, 2))
        with self.assertRaises(NotFittedError):
            check_is_fitted(vec)
        vec.fit(["verify [URL] now", "verify [URL] now"])
        self.assertIn("[url]", vec.vocabulary_)
        self.assertIn("verify [url]", vec.vocabulary_)

    def test_metrics(self):
        metrics = score_predictions([0, 0, 1, 1], [0, 1, 1, 0])
        for name in ("precision", "recall", "f1", "false_positive_rate",
                     "false_negative_rate", "accuracy"):
            self.assertEqual(metrics[name], 0.5)

    def test_training_evaluation_interpretation(self):
        with tempfile.TemporaryDirectory() as location:
            root = Path(location)
            rows = []
            for fold in range(5):
                for label in (0, 1):
                    for i in range(6):
                        text = "verify password [URL]" if label else "team meeting schedule"
                        ident = f"{fold}-{label}-{i}"
                        rows.append(dict(id=ident, text=f"{text} reference{ident}",
                                         label=label, group_id=ident, fold=fold))
            train = pd.DataFrame(rows)
            train_path = root / "train.csv"
            train.to_csv(train_path, index=False)
            test_path = root / "test.csv"
            pd.DataFrame([
                dict(id="t0", text="team meeting schedule", label=0, group_id="t0"),
                dict(id="t1", text="verify password [URL]", label=1, group_id="t1"),
                dict(id="t2", text="team meeting schedule", label=1, group_id="t2"),
                dict(id="t3", text="verify password [URL]", label=0, group_id="t3"),
            ]).to_csv(test_path, index=False)
            results = root / "results"
            summary = train_trees(train_path, results)
            self.assertEqual(len(summary), 2)
            # Stand-in pipelines only for testing the four-model evaluation contract.
            for name, ngrams in FEATURE_SETS.items():
                model = Pipeline([("tfidf", make_tfidf(ngrams)),
                                  ("model", LogisticRegression(random_state=42))])
                model.fit(train["text"], train["label"])
                joblib.dump(model, results / "models" / f"logreg_{name}.joblib")
            self.assertEqual(len(evaluate(test_path, results)), 4)
            self.assertEqual(len(list((results / "figures").glob("*.png"))), 4)
            with self.assertRaises(FileExistsError):
                evaluate(test_path, results)
            interpret(test_path, results)
            report = json.loads((results / "interpretation" / "tree_unigram.json").read_text())
            self.assertGreater(report["nodes"], 1)
            self.assertEqual(len(report["examples"]), 4)
            train.loc[0, "group_id"] = train.loc[12, "group_id"]
            train.to_csv(train_path, index=False)
            with self.assertRaisesRegex(ValueError, "group"):
                read_training_data(train_path)


if __name__ == "__main__":
    unittest.main()
