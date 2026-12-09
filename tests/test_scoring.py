"""Fellegi-Sunter scoring: the weights, the comparisons, and the explanation."""

from __future__ import annotations

import math

import pytest

from signallake.core.blocking import ContactRecord
from signallake.core.normalise import normalise_person
from signallake.core.scoring import (
    DEFAULT_WEIGHTS,
    Agreement,
    FeatureWeight,
    compare_given_names,
    compare_seniority,
    max_possible_score,
    score_pair,
    score_pairs,
    weight_table,
)


def rec(record_id, **fields):
    return ContactRecord.build(record_id, **fields)


def feature(result, name):
    return next(f for f in result.features if f.feature == name)


# --- weights ----------------------------------------------------------------

def test_a_weight_is_the_log_ratio_of_m_over_u():
    w = FeatureWeight("t", m_exact=0.9, u_exact=0.1)
    assert w.weight_exact == pytest.approx(math.log2(9.0))


def test_a_discriminating_field_is_worth_more_bits():
    """Two random people share a surname far more often than a direct dial."""
    assert (DEFAULT_WEIGHTS["email"].weight_exact
            > DEFAULT_WEIGHTS["family_name"].weight_exact)
    assert (DEFAULT_WEIGHTS["phone"].weight_exact
            > DEFAULT_WEIGHTS["company_name"].weight_exact)


def test_disagreement_is_a_penalty():
    assert DEFAULT_WEIGHTS["email"].weight_disagree < 0


def test_the_penalty_is_derived_from_the_reward_not_set_apart_from_it():
    """A field that is strong evidence when it agrees is strong when it does not."""
    strong = FeatureWeight("s", m_exact=0.9, u_exact=0.001)
    weak = FeatureWeight("w", m_exact=0.6, u_exact=0.4)
    assert strong.weight_disagree < weak.weight_disagree


def test_a_near_match_is_worth_less_than_an_exact_one():
    w = DEFAULT_WEIGHTS["given_name"]
    assert 0 < w.weight_near < w.weight_exact


def test_a_feature_with_no_near_band_scores_a_near_match_at_zero():
    assert DEFAULT_WEIGHTS["phone"].weight_near == 0.0


def test_not_comparable_contributes_exactly_nothing():
    assert DEFAULT_WEIGHTS["email"].weight_for(Agreement.NOT_COMPARABLE) == 0.0


@pytest.mark.parametrize("bad", [
    {"m_exact": 1.5, "u_exact": 0.1},
    {"m_exact": 0.9, "u_exact": -0.1},
    {"m_exact": 0.0, "u_exact": 0.1},
    {"m_exact": 0.9, "u_exact": 0.0},
])
def test_an_impossible_probability_is_refused_at_construction(bad):
    with pytest.raises(ValueError):
        FeatureWeight("t", **bad)


def test_the_weight_table_sorts_by_strength():
    rows = weight_table()
    assert rows[0]["Bits if exact"] >= rows[-1]["Bits if exact"]
    assert {r["Feature"] for r in rows} == set(DEFAULT_WEIGHTS)


def test_the_maximum_is_the_sum_of_every_exact_weight():
    assert max_possible_score() == pytest.approx(
        sum(w.weight_exact for w in DEFAULT_WEIGHTS.values()), abs=1e-3
    )


# --- given-name comparison --------------------------------------------------

def test_identical_given_names_agree_exactly():
    a, b = normalise_person("Priya Raman"), normalise_person("Priya Raman")
    assert compare_given_names(a, b)[0] is Agreement.EXACT


def test_a_diminutive_is_a_near_match_with_a_reason():
    a, b = normalise_person("Bob Smith"), normalise_person("Robert Smith")
    agreement, note = compare_given_names(a, b)
    assert agreement is Agreement.NEAR
    assert "diminutive" in note


def test_an_initial_that_agrees_can_corroborate_but_never_confirm():
    a, b = normalise_person("P Raman"), normalise_person("Priya Raman")
    agreement, note = compare_given_names(a, b)
    assert agreement is Agreement.NEAR
    assert "initial" in note


def test_an_initial_that_differs_is_a_disagreement():
    a, b = normalise_person("S Raman"), normalise_person("Priya Raman")
    assert compare_given_names(a, b)[0] is Agreement.DISAGREE


def test_a_spelling_variant_is_a_near_match():
    a, b = normalise_person("Catherine Smith"), normalise_person("Catharine Smith")
    assert compare_given_names(a, b)[0] is Agreement.NEAR


def test_two_unrelated_given_names_disagree():
    a, b = normalise_person("Priya Raman"), normalise_person("Hans Raman")
    assert compare_given_names(a, b)[0] is Agreement.DISAGREE


def test_a_missing_given_name_is_not_comparable():
    a, b = normalise_person("Raman"), normalise_person("Priya Raman")
    assert compare_given_names(a, b)[0] is Agreement.NOT_COMPARABLE


# --- seniority comparison ---------------------------------------------------

def test_the_same_job_written_twice_agrees_on_band():
    """Comparing the strings disagrees; comparing the band is the point."""
    assert compare_seniority("VP of Sales", "Vice President, Global Sales")[0] \
        is Agreement.EXACT


def test_adjacent_bands_are_a_near_match():
    assert compare_seniority("Director of Engineering", "Head of Engineering")[0] \
        is Agreement.NEAR


def test_distant_bands_disagree():
    assert compare_seniority(
        "Chief Executive Officer", "Intern"
    )[0] is Agreement.DISAGREE


def test_an_unrecognised_title_is_not_comparable_rather_than_junior():
    """Absence of a known token is not evidence of seniority."""
    assert compare_seniority("Chocolatier", "CEO")[0] is Agreement.NOT_COMPARABLE


# --- pair scoring -----------------------------------------------------------

def test_an_identical_pair_scores_strongly_positive():
    a = rec("a", full_name="Priya Raman", email="priya.raman@acme.com",
            phone="+1 415 555 0142", company_name="Acme Corp", title="VP Sales")
    b = rec("b", full_name="Priya Raman", email="priya.raman@acme.com",
            phone="+1 415 555 0142", company_name="Acme Corporation", title="VP Sales")
    assert score_pair(a, b).score > 20


def test_two_different_people_score_negative():
    a = rec("a", full_name="Priya Raman", email="priya@acme.com", title="VP Sales")
    b = rec("b", full_name="Hans Mueller", email="hans@globex.de", title="Intern")
    assert score_pair(a, b).score < 0


def test_a_job_change_still_scores_positive_on_the_person():
    """Same person, new employer: name agrees, domain disagrees, net positive."""
    a = rec("a", full_name="Priya Raman", email="priya.raman@acme.com")
    b = rec("b", full_name="Priya Raman", email="p.raman@globex.com")
    result = score_pair(a, b)
    assert result.score > 0
    assert feature(result, "employer_domain").agreement is Agreement.DISAGREE


def test_a_blank_field_is_not_comparable_and_scores_zero():
    """Scoring absence as disagreement buries every match from a sparse source."""
    a = rec("a", full_name="Priya Raman", email="priya@acme.com")
    b = rec("b", full_name="Priya Raman")
    phone = feature(score_pair(a, b), "phone")
    assert phone.agreement is Agreement.NOT_COMPARABLE
    assert phone.weight == 0.0


def test_a_role_account_is_never_compared_as_identity():
    a = rec("a", full_name="Priya Raman", email="info@acme.com")
    b = rec("b", full_name="Priya Raman", email="info@acme.com")
    email = feature(score_pair(a, b), "email")
    assert email.agreement is Agreement.NOT_COMPARABLE
    assert "role account" in email.note


def test_a_common_surname_is_discounted():
    """A flat weight either over-credits Smith or under-credits everything else."""
    common = score_pair(
        rec("a", full_name="John Smith", email="a@x.com"),
        rec("b", full_name="John Smith", email="b@y.com"),
    )
    rare = score_pair(
        rec("c", full_name="John Zbigniewski", email="c@x.com"),
        rec("d", full_name="John Zbigniewski", email="d@y.com"),
    )
    assert feature(common, "family_name").weight < feature(rare, "family_name").weight
    assert "discounted" in feature(common, "family_name").note


def test_the_discount_applies_only_when_the_common_name_actually_agrees():
    result = score_pair(
        rec("a", full_name="John Smith"),
        rec("b", full_name="John Jones"),
    )
    assert feature(result, "family_name").note == ""


def test_every_feature_is_scored_on_every_pair():
    result = score_pair(rec("a"), rec("b"))
    assert {f.feature for f in result.features} == set(DEFAULT_WEIGHTS)


def test_an_empty_pair_scores_zero_rather_than_matching():
    assert score_pair(rec("a"), rec("b")).score == 0.0


# --- thin evidence ----------------------------------------------------------

def test_a_pair_with_one_comparable_field_is_flagged_as_thin():
    """One agreement and blank elsewhere is absence of contradiction, not a match."""
    a = rec("a", full_name="Smith")
    b = rec("b", full_name="Smith")
    result = score_pair(a, b)
    assert result.comparable_features == 1
    assert result.evidence_is_thin


def test_a_well_populated_pair_is_not_thin():
    a = rec("a", full_name="Priya Raman", email="priya@acme.com", title="VP Sales")
    b = rec("b", full_name="Priya Raman", email="priya@acme.com", title="VP Sales")
    assert not score_pair(a, b).evidence_is_thin


# --- explanation ------------------------------------------------------------

def test_a_score_decomposes_into_readable_reasons():
    """The sentence that survives an audit; '0.87' does not."""
    a = rec("a", full_name="Bob Smith", email="bob@acme.com", title="VP Sales")
    b = rec("b", full_name="Robert Smith", email="robert@acme.com", title="Director")
    lines = score_pair(a, b).explain()
    joined = " | ".join(lines)
    assert "family_name" in joined
    assert "employer_domain agreed" in joined
    assert "bits" in joined


def test_the_explanation_leads_with_the_strongest_evidence():
    a = rec("a", full_name="Priya Raman", email="priya@acme.com", title="VP Sales")
    b = rec("b", full_name="Priya Raman", email="priya@acme.com", title="VP Sales")
    result = score_pair(a, b)
    magnitudes = [abs(f.weight) for f in
                  sorted(result.features, key=lambda f: -abs(f.weight))]
    assert magnitudes == sorted(magnitudes, reverse=True)


def test_an_incomparable_feature_says_why():
    line = feature(score_pair(rec("a"), rec("b")), "phone").explain()
    assert "not comparable" in line


def test_the_row_form_carries_the_reasons():
    row = score_pair(
        rec("a", full_name="Priya Raman", email="priya@acme.com"),
        rec("b", full_name="Priya Raman", email="priya@acme.com"),
    ).as_row()
    assert row["Left"] == "a" and row["Right"] == "b"
    assert "bits" in row["Why"]


# --- batch ------------------------------------------------------------------

def test_scoring_a_batch_sorts_strongest_first():
    records = {
        "a": rec("a", full_name="Priya Raman", email="priya@acme.com"),
        "b": rec("b", full_name="Priya Raman", email="priya@acme.com"),
        "c": rec("c", full_name="Hans Mueller", email="hans@globex.de"),
    }
    scored = score_pairs(records, [("a", "c"), ("a", "b")])
    assert next((s.left_id, s.right_id) for s in scored) == ("a", "b")


def test_a_pair_naming_an_unknown_record_is_skipped_not_raised():
    records = {"a": rec("a", email="x@acme.com")}
    assert score_pairs(records, [("a", "missing")]) == []


def test_batch_scoring_is_deterministic():
    records = {k: rec(k, full_name="Priya Raman", email="priya@acme.com")
               for k in ("a", "b", "c")}
    pairs = [("a", "b"), ("b", "c"), ("a", "c")]
    first = [(s.left_id, s.right_id, s.score) for s in score_pairs(records, pairs)]
    second = [(s.left_id, s.right_id, s.score) for s in score_pairs(records, pairs)]
    assert first == second
