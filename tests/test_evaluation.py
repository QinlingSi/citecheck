from citecheck.evaluation import precision_at_k, reciprocal_rank


def test_precision_at_k():
    assert precision_at_k([1, 2, 3, 4], {2, 4}, k=4) == 0.5


def test_reciprocal_rank_first_hit_second():
    assert reciprocal_rank([1, 2, 3], {2}) == 0.5


def test_reciprocal_rank_no_hit():
    assert reciprocal_rank([1, 2, 3], {9}) == 0.0