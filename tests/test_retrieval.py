from citecheck.retrieval import (BM25Retriever, EmbeddingRetriever, LSARetriever,
                                 tokenize, tokenize_clean, top_k)

def test_tokenize_lowercases_and_drops_punctuation():
    assert tokenize("Type 2 Diabetes,") == ["type", "2", "diabetes"]


def test_tokenize_keeps_letter_digit_tokens():
    assert tokenize("SGLT2 and B12") == ["sglt2", "and", "b12"]


def test_tokenize_empty_string():
    assert tokenize("") == []

import numpy as np

DOCS = [
    "the metformin trial lowered glucose",
    "the semaglutide trial reduced weight",
    "the empagliflozin trial improved heart failure outcomes",
]


def test_top_k_returns_best_first():
    assert list(top_k(np.array([0.1, 0.9, 0.5]), k=2)) == [1, 2]


def test_bm25_ranks_matching_document_first():
    retriever = BM25Retriever(DOCS)
    assert top_k(retriever.scores("metformin"), k=1)[0] == 0


def test_bm25_ignores_words_in_every_document():
    retriever = BM25Retriever(DOCS)
    assert (retriever.scores("the trial") == 0).all()

TOPIC_DOCS = [
    "metformin lowered glucose",
    "metformin improved glucose control",
    "glucose fell in patients",
    "semaglutide reduced weight",
    "semaglutide caused weight loss",
    "weight dropped in patients",
]


def test_tokenize_clean_drops_numbers_and_stop_words():
    assert tokenize_clean("The 95% CI was 0.82 in a B12 study") == ["b12", "study"]


def test_lsa_returns_one_score_per_document():
    retriever = LSARetriever(TOPIC_DOCS, n_components=2, min_df=1, max_df=1.0)
    assert retriever.scores("metformin").shape == (len(TOPIC_DOCS),)


def test_lsa_matches_related_document_without_query_word():
    retriever = LSARetriever(TOPIC_DOCS, n_components=2, min_df=1, max_df=1.0)
    assert set(top_k(retriever.scores("metformin"), k=3)) == {0, 1, 2}

class FakeModel:
    """Stand-in for a sentence-embedding model: counts four keywords."""

    VOCAB = ["metformin", "glucose", "semaglutide", "weight"]

    def encode(self, texts, normalize_embeddings=True):
        vecs = np.array([[t.lower().count(w) for w in self.VOCAB] for t in texts], dtype=float)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / np.where(norms == 0, 1, norms)


EMB_DOCS = ["metformin lowered glucose", "semaglutide reduced weight", "weight and glucose"]


def test_embedding_ranks_matching_document_first():
    retriever = EmbeddingRetriever(EMB_DOCS, model=FakeModel())
    assert top_k(retriever.scores("semaglutide"), k=1)[0] == 1


def test_embedding_uses_precomputed_vectors():
    vectors = np.eye(3)
    retriever = EmbeddingRetriever(EMB_DOCS, model=FakeModel(), doc_vectors=vectors)
    assert retriever.doc_vectors is vectors