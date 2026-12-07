"""Step 5 (Orlane): explain what the logistic regression models learned.

1. Top terms pushing toward phishing and toward legitimate.
2. For a few right and wrong test predictions, the words that pushed the
   score most. Only ids and words are saved, never the full email text.
Run this AFTER the final evaluation, since it looks at test emails.
These describe model behavior; they don't prove an email is malicious.
"""
import joblib
import numpy as np

from src import config
from src.cv_utils import load_test
from src.features import FEATURE_SETS
from src.io_utils import save_json


def top_terms(model, k=20):
    """Words with the largest positive and negative weights."""
    words = model["tfidf"].get_feature_names_out()
    coefs = model["clf"].coef_[0]
    order = np.argsort(coefs)
    pair = lambda i: (words[i], round(float(coefs[i]), 3))
    return {"phishing": [pair(i) for i in order[::-1][:k]],
            "legitimate": [pair(i) for i in order[:k]]}


def explain_one(model, text, k=5):
    """Each word's contribution = its TF–IDF value x its weight."""
    row = model["tfidf"].transform([text])
    words = model["tfidf"].get_feature_names_out()[row.indices]
    contrib = row.data * model["clf"].coef_[0][row.indices]
    order = np.argsort(-np.abs(contrib))[:k]
    return [(words[i], round(float(contrib[i]), 3)) for i in order]


def examples(model, test, per_type=3):
    """Pick a few emails of each outcome: TP, TN, false pos, false neg."""
    pred = model.predict(test["text"])
    kinds = {"true_positive": (1, 1), "true_negative": (0, 0),
             "false_positive": (0, 1), "false_negative": (1, 0)}
    out = {}
    for kind, (truth, guess) in kinds.items():
        rows = test[(test["label"] == truth) & (pred == guess)].head(per_type)
        out[kind] = [{"id": int(r.id), "top_words": explain_one(model, r.text)}
                     for r in rows.itertuples()]
    return out


def run():
    test = load_test()
    for name in FEATURE_SETS:
        tag = f"logreg_{name}"
        model = joblib.load(config.MODELS_DIR / f"{tag}.joblib")
        save_json({"top_terms": top_terms(model),
                   "examples": examples(model, test)},
                  config.INTERPRET_DIR / f"{tag}.json")
        print(f"{tag}: top phishing terms:",
              [w for w, _ in top_terms(model, 8)["phishing"]])


if __name__ == "__main__":
    run()
