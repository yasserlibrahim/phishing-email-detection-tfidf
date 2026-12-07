"""TF–IDF settings (OWNER: Yasser).

TEMPORARY STAND-IN written so Orlane's scripts can run. Yasser replaces
the body, but keeps the function name and arguments (agreed hand-off).
"""
from sklearn.feature_extraction.text import TfidfVectorizer

# The two feature sets compared in the project
FEATURE_SETS = {"uni": (1, 1), "unibi": (1, 2)}

# Keeps placeholders like [URL] as one token, plus normal 2+ letter words
TOKEN_PATTERN = r"\[\w+\]|\b\w\w+\b"


def make_tfidf(ngram_range=(1, 1)):
    """Return an UNFITTED vectorizer; it gets fitted inside each training
    fold by the model's Pipeline, so test text never leaks in."""
    return TfidfVectorizer(ngram_range=ngram_range,
                           token_pattern=TOKEN_PATTERN,
                           lowercase=True, min_df=2, sublinear_tf=True)
