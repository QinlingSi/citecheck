from citecheck.retrieval import BM25Retriever, tokenize, top_k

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