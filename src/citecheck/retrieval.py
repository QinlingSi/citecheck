"""Retrieval methods for citecheck: tokenisation, BM25, LSA, embeddings and fusion."""

import re
import numpy as np
from rank_bm25 import BM25Okapi



TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase text and split it into runs of letters and digits."""
    return TOKEN_RE.findall(text.lower())

def top_k(scores: np.ndarray, k: int = 5) -> np.ndarray:
    """Return the indices of the k highest scores, best first."""
    return np.argsort(scores)[::-1][:k]


class BM25Retriever:
    """BM25 over a list of texts.

    epsilon=0 gives zero weight to words that appear in more than half of the
    documents; rank_bm25's default floor would otherwise weight them above rare
    words such as drug names.
    """

    def __init__(self, texts: list[str]):
        self.bm25 = BM25Okapi([tokenize(t) for t in texts], epsilon=0)

    def scores(self, query: str) -> np.ndarray:
        """Score every document against the query."""
        return self.bm25.get_scores(tokenize(query))