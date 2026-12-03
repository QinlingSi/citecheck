"""Retrieval methods for citecheck: tokenisation, BM25, LSA, embeddings and fusion."""

import re
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import normalize



TOKEN_RE = re.compile(r"[a-z0-9]+")
STOP_WORDS = ENGLISH_STOP_WORDS | {"ci", "vs", "hr", "rr", "mg", "kg"}


def tokenize(text: str) -> list[str]:
    """Lowercase text and split it into runs of letters and digits."""
    return TOKEN_RE.findall(text.lower())

def tokenize_clean(text: str) -> list[str]:
    """Tokenise for LSA, dropping numbers, single letters, stop words and statistical terms."""
    return [t for t in tokenize(text) if not t.isdigit() and len(t) > 1 and t not in STOP_WORDS]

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

class LSARetriever:
    """Latent semantic analysis: TF-IDF reduced by truncated SVD, ranked by cosine similarity."""

    def __init__(self, texts: list[str], n_components: int = 100,
                 min_df: int | float = 2, max_df: float = 0.5, random_state: int = 0):
        self.tfidf = TfidfVectorizer(tokenizer=tokenize_clean, lowercase=False,
                                     token_pattern=None, min_df=min_df, max_df=max_df)
        X = self.tfidf.fit_transform(texts)
        self.svd = TruncatedSVD(n_components=n_components, random_state=random_state)
        self.doc_vectors = normalize(self.svd.fit_transform(X))

    def scores(self, query: str) -> np.ndarray:
        """Cosine similarity between the query and every document in the LSA space."""
        q = self.svd.transform(self.tfidf.transform([query]))
        return self.doc_vectors @ normalize(q)[0]

class EmbeddingRetriever:
    """Dense retrieval: rank documents by cosine similarity of sentence embeddings.

    Any object with an ``encode(texts, normalize_embeddings=True)`` method can be
    passed as ``model``, so tests can use a small fake model. Precomputed
    ``doc_vectors`` (unit length, same order as ``texts``) skip encoding.
    """

    def __init__(self, texts: list[str], model=None, model_name: str = "all-MiniLM-L6-v2",
                 doc_vectors: np.ndarray | None = None):
        if model is None:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(model_name)
        self.model = model
        self.doc_vectors = self.encode(texts) if doc_vectors is None else doc_vectors

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode texts as unit-length vectors."""
        return np.asarray(self.model.encode(texts, normalize_embeddings=True))

    def scores(self, query: str) -> np.ndarray:
        """Cosine similarity between the query and every document."""
        return self.doc_vectors @ self.encode([query])[0]