"""Step 3 (Orlane): tune logistic regression on both feature sets.

For each feature set, grid-search the regularization strength C with the
shared CV folds, scoring by phishing-class F1. The test set is NOT used.
Saves the best pipeline (.joblib) and its settings (.json).
"""
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from src import config
from src.cv_utils import folds, load_train
from src.features import FEATURE_SETS, make_tfidf
from src.io_utils import save_json

C_GRID = [0.01, 0.1, 1, 10, 100]   # smaller C = stronger regularization


def tune(train, name, ngram_range):
    """Grid-search C for one feature set and return the fitted search."""
    pipe = Pipeline([
        ("tfidf", make_tfidf(ngram_range)),
        ("clf", LogisticRegression(max_iter=2000, solver="liblinear",
                                   random_state=config.SEED)),
    ])
    search = GridSearchCV(pipe, {"clf__C": C_GRID}, scoring="f1",
                          cv=folds(train), n_jobs=-1)
    search.fit(train["text"], train["label"])   # refits on all training data
    return search


def run():
    train = load_train()
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, ngram_range in FEATURE_SETS.items():
        search = tune(train, name, ngram_range)
        tag = f"logreg_{name}"
        joblib.dump(search.best_estimator_, config.MODELS_DIR / f"{tag}.joblib")
        info = {"best_C": search.best_params_["clf__C"],
                "cv_f1_mean": round(search.best_score_, 4),
                "cv_f1_by_C": dict(zip(map(str, C_GRID),
                    search.cv_results_["mean_test_score"].round(4))),
                "ngram_range": ngram_range, "seed": config.SEED,
                "vocab_size": len(search.best_estimator_["tfidf"].vocabulary_)}
        save_json(info, config.TUNING_DIR / f"{tag}.json")
        summary[tag] = info
    return summary


if __name__ == "__main__":
    for tag, info in run().items():
        print(tag, "best C:", info["best_C"], "CV F1:", info["cv_f1_mean"])
