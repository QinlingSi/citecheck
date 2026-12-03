from citecheck.retrieval import tokenize


def test_tokenize_lowercases_and_drops_punctuation():
    assert tokenize("Type 2 Diabetes,") == ["type", "2", "diabetes"]


def test_tokenize_keeps_letter_digit_tokens():
    assert tokenize("SGLT2 and B12") == ["sglt2", "and", "b12"]


def test_tokenize_empty_string():
    assert tokenize("") == []