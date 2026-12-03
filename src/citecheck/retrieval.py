"""Retrieval methods for citecheck: tokenisation, BM25, LSA, embeddings and fusion."""

import re

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase text and split it into runs of letters and digits."""
    return TOKEN_RE.findall(text.lower())