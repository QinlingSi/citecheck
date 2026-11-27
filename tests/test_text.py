from citecheck.text import clean_text


def test_collapses_whitespace():
    assert clean_text("Metformin   reduces\n\nHbA1c") == "Metformin reduces HbA1c"


def test_strips_ends():
    assert clean_text("  insulin  ") == "insulin"


def test_empty_and_none():
    assert clean_text("") == ""
    assert clean_text(None) == ""