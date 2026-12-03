"""Ranking metrics for retrieval evaluation."""


def precision_at_k(ranked: list, relevant: set, k: int = 10) -> float:
    """Share of the top k results that are relevant."""
    return sum(doc in relevant for doc in ranked[:k]) / k


def reciprocal_rank(ranked: list, relevant: set) -> float:
    """1 / position of the first relevant result, or 0 if none is relevant."""
    for i, doc in enumerate(ranked, start=1):
        if doc in relevant:
            return 1 / i
    return 0.0