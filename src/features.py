"""Shared TF-IDF configuration for both classifiers."""
from sklearn.feature_extraction.text import TfidfVectorizer

FEATURE_SETS = {"unigram": (1, 1), "unigram_bigram": (1, 2)}
# Keep anonymization placeholders (e.g. [URL], [EMAIL]) as complete tokens.
TOKEN_PATTERN = r"(?u)\[[a-zA-Z][a-zA-Z0-9_-]*\]|\b\w\w+\b"


def make_tfidf(ngram_range):
    """Return an unfitted vectorizer; place it inside each model pipeline."""
    if ngram_range not in FEATURE_SETS.values():
        raise ValueError("Expected (1, 1) or (1, 2).")
    return TfidfVectorizer(
        ngram_range=ngram_range,
        token_pattern=TOKEN_PATTERN,
        lowercase=True,
        min_df=2,
        max_features=30_000,
        sublinear_tf=True,
        norm="l2",
    )
