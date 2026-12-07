"""Keys used to find duplicate and related emails."""
import hashlib
import re


def exact_key(text):
    """Hash of the text with only whitespace and case normalized."""
    norm = " ".join(str(text).lower().split())
    return hashlib.md5(norm.encode()).hexdigest()


def group_key(text):
    """Looser hash: digits and punctuation removed, so emails that differ
    only by a number or reference code land in the same group."""
    norm = re.sub(r"\d+", " ", str(text).lower())
    norm = re.sub(r"[^\w\[\]]+", " ", norm)       # keep [URL]-style tokens
    norm = " ".join(norm.split())
    return hashlib.md5(norm.encode()).hexdigest()
