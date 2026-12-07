import numpy as np

from citecheck.perturb import (DRUG_CLASS, change_number, flip_direction, pick_claim,
                               split_sentences, swap_drug)


def rng():
    return np.random.default_rng(0)


def test_split_sentences_keeps_decimals():
    text = "HbA1c fell (p = 0.003). Weight was stable."
    assert split_sentences(text) == ["HbA1c fell (p = 0.003).", "Weight was stable."]


def test_pick_claim_skips_short_sentences():
    sentences = ["Too short.", "Semaglutide reduced body weight in adults with obesity."]
    assert pick_claim(sentences) == sentences[1]


def test_pick_claim_returns_none_when_nothing_fits():
    assert pick_claim(["Too short."]) is None


def test_swap_drug_stays_in_class_and_replaces_every_occurrence():
    claim = "Dapagliflozin lowered HbA1c, and dapagliflozin was well tolerated."
    out = swap_drug(claim, rng())
    assert "dapagliflozin" not in out.lower()
    new = out.split()[0].lower()
    assert DRUG_CLASS[new] == "sglt2"
    assert out.lower().count(new) == 2


def test_swap_drug_never_reuses_a_drug_in_the_claim():
    claim = "Two GLP-1 medicines, semaglutide and tirzepatide, reduced weight."
    for seed in range(20):
        out = swap_drug(claim, np.random.default_rng(seed))
        assert out.lower().count("tirzepatide") == 1


def test_swap_drug_weights_by_frequency():
    freq = {"liraglutide": 1000}
    picks = {swap_drug("Semaglutide reduced weight.", np.random.default_rng(s), freq).split()[0]
             for s in range(20)}
    assert picks == {"Liraglutide"}


def test_swap_drug_without_drug():
    assert swap_drug("Diet reduced weight.", rng()) is None


def test_flip_direction_fixes_article():
    assert flip_direction("There was an increase in weight.") == "There was a decrease in weight."


def test_flip_direction_skips_negation_and_evaluation():
    assert flip_direction("Semaglutide did not increase risk.") is None
    assert flip_direction("It cannot be assumed that metformin can reduce risk.") is None
    assert flip_direction("Lower incidence suggesting a potential benefit.") is None


def test_change_number_skips_names_type_and_age():
    assert change_number("In type 2 diabetes, SGLT2 and GLP-1 helped in 2023.", rng()) is None
    assert change_number("Adults aged ≥ 75 years were included.", rng()) is None


def test_change_number_keeps_decimals_and_avoids_duplicates():
    out = change_number("Semaglutide 2.4 mg reduced weight.", rng())
    assert out in {"Semaglutide 1.2 mg reduced weight.", "Semaglutide 4.8 mg reduced weight."}
    out = change_number("A fall after 12 months was not sustained at 24 months.", rng())
    assert "after 6 months" in out
