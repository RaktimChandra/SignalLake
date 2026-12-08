"""Candidate generation: recall through the union, cost through the cap."""

from __future__ import annotations

import pytest

from signallake.core.blocking import (
    ContactRecord,
    DEFAULT_STRATEGIES,
    block_size_profile,
    build_blocks,
    candidate_pairs,
    iter_pairs,
    key_domain_surname,
    key_email_exact,
    key_given_family_formal,
    key_phone,
    key_phonetic_surname,
)


def rec(record_id, **fields):
    return ContactRecord.build(record_id, **fields)


def ids(result):
    return {(a, b) for a, b, _ in iter_pairs(result)}


# --- record construction ----------------------------------------------------

def test_derived_fields_are_computed_once_on_build():
    r = rec("1", full_name="Dr. Priya Raman", email="Priya.Raman@ACME.com",
            company_name="Acme Corp.", phone="+1 415 555 0142")
    assert r.name.family == "RAMAN"
    assert r.email_parts.address == "priya.raman@acme.com"
    assert r.company_key == "ACME"
    assert r.phone_e164 == "+14155550142"


def test_the_employer_domain_falls_back_to_a_corporate_email():
    assert rec("1", email="priya@acme.com").domain == "acme.com"


def test_a_free_provider_address_never_becomes_an_employer_domain():
    """Otherwise every Gmail user in the dataset blocks together."""
    assert rec("1", email="priya@gmail.com").domain == ""


def test_an_explicit_company_domain_wins_over_the_email():
    r = rec("1", email="priya@acme-mail.com", company_domain="acme.com")
    assert r.domain == "acme.com"


def test_missing_fields_do_not_raise():
    r = rec("1")
    assert r.domain == "" and r.company_key == "" and not r.name.is_usable


# --- individual keys --------------------------------------------------------

def test_an_exact_personal_email_is_a_key():
    assert key_email_exact(rec("1", email="priya@acme.com")) == "email:priya@acme.com"


def test_a_role_account_is_not_a_key():
    """info@ on forty records is not forty copies of one person."""
    assert key_email_exact(rec("1", email="info@acme.com")) is None


def test_domain_and_surname_key_together():
    key = key_domain_surname(rec("1", full_name="Priya Raman", email="p@acme.com"))
    assert key == "dom-sur:acme.com|RAMAN"


def test_a_missing_surname_produces_no_key():
    """A key built from a blank collides every incomplete record."""
    assert key_domain_surname(rec("1", email="p@acme.com")) is None


def test_a_missing_domain_produces_no_key():
    assert key_domain_surname(rec("1", full_name="Priya Raman")) is None


def test_the_phonetic_key_keeps_the_domain_in_it():
    """Metaphone alone would block every Raman, Rahman and Romano together."""
    key = key_phonetic_surname(rec("1", full_name="Priya Raman", email="p@acme.com"))
    assert key is not None
    assert "acme.com" in key


def test_the_phonetic_key_unites_spelling_variants_at_one_employer():
    a = key_phonetic_surname(rec("1", full_name="Priya Raman", email="a@acme.com"))
    b = key_phonetic_surname(rec("2", full_name="Priya Rahman", email="b@acme.com"))
    assert a == b


def test_the_cross_employer_key_ignores_the_employer():
    """This is the key that follows a person who changed jobs."""
    a = key_given_family_formal(rec("1", full_name="Bob Smith", email="b@acme.com"))
    b = key_given_family_formal(rec("2", full_name="Robert Smith", email="r@globex.com"))
    assert a == b


def test_the_phone_key_is_the_exact_number():
    assert key_phone(rec("1", phone="+1 415 555 0142")) == "phone:+14155550142"


def test_an_unparseable_phone_produces_no_key():
    assert key_phone(rec("1", phone="call me")) is None


# --- union recall -----------------------------------------------------------

def test_an_exact_email_match_is_a_candidate():
    result = candidate_pairs([
        rec("a", email="priya@acme.com"),
        rec("b", email="PRIYA@acme.com"),
    ])
    assert ("a", "b") in ids(result)


def test_a_job_change_is_caught_even_with_no_shared_employer():
    """The domain key misses this entirely; the cross-employer key saves it."""
    result = candidate_pairs([
        rec("a", full_name="Priya Raman", email="priya@acme.com"),
        rec("b", full_name="Priya Raman", email="p.raman@globex.com"),
    ])
    assert ("a", "b") in ids(result)
    assert "name_across_employers" in result.strategies_for("a", "b")


def test_a_personal_address_is_caught_by_the_name_key():
    result = candidate_pairs([
        rec("a", full_name="Priya Raman", company_name="Acme Corp"),
        rec("b", full_name="Priya Raman", email="priya.raman@gmail.com"),
    ])
    assert ("a", "b") in ids(result)


def test_a_spelling_variant_is_caught_at_a_shared_employer():
    result = candidate_pairs([
        rec("a", full_name="Priya Raman", email="p.raman@acme.com"),
        rec("b", full_name="Priya Rahman", email="p.rahman@acme.com"),
    ])
    assert ("a", "b") in ids(result)


def test_one_pair_records_every_key_that_found_it():
    """The trace for a disputed match: which key should have caught it."""
    result = candidate_pairs([
        rec("a", full_name="Priya Raman", email="priya@acme.com"),
        rec("b", full_name="Priya Raman", email="priya@acme.com"),
    ])
    assert len(result.strategies_for("a", "b")) >= 2


def test_unrelated_records_are_not_candidates():
    result = candidate_pairs([
        rec("a", full_name="Priya Raman", email="priya@acme.com"),
        rec("b", full_name="Hans Mueller", email="hans@globex.de"),
    ])
    assert ids(result) == set()


def test_pair_identity_is_order_independent():
    result = candidate_pairs([
        rec("z", email="priya@acme.com"),
        rec("a", email="priya@acme.com"),
    ])
    assert result.strategies_for("z", "a") == result.strategies_for("a", "z")


def test_a_single_record_produces_no_pairs():
    assert candidate_pairs([rec("a", email="x@acme.com")]).candidate_count == 0


def test_an_empty_input_does_not_crash():
    result = candidate_pairs([])
    assert result.candidate_count == 0
    assert result.reduction_ratio == 1.0


# --- block size cap ---------------------------------------------------------

def test_an_oversized_block_is_skipped_and_reported():
    """A shared switchboard would otherwise cost more than the whole dataset."""
    records = [rec(f"r{i}", phone="+1 415 555 0142") for i in range(50)]
    result = candidate_pairs(records, max_block_size=10)

    assert result.oversized
    skipped = result.oversized[0]
    assert skipped.strategy == "phone"
    assert skipped.size == 50
    assert skipped.pairs_skipped == 50 * 49 // 2


def test_a_block_at_the_cap_is_still_compared():
    records = [rec(f"r{i}", phone="+1 415 555 0142") for i in range(10)]
    result = candidate_pairs(records, max_block_size=10)
    assert result.oversized == []
    assert result.candidate_count == 45


def test_an_oversized_block_on_one_key_does_not_lose_the_pair_on_another():
    """Recall is a property of the union, so one capped key is survivable."""
    records = [rec(f"r{i}", phone="+1 415 555 0142") for i in range(30)]
    records.append(rec("x", phone="+1 415 555 0142", email="priya@acme.com"))
    records.append(rec("y", phone="+1 415 555 0142", email="priya@acme.com"))
    result = candidate_pairs(records, max_block_size=5)
    assert ("x", "y") in ids(result)


def test_skipped_pairs_are_counted_so_the_loss_is_visible():
    records = [rec(f"r{i}", phone="+1 415 555 0142") for i in range(20)]
    result = candidate_pairs(records, max_block_size=5)
    assert result.pairs_skipped == 190


# --- reduction and reporting ------------------------------------------------

DISTINCT_NAMES = [
    "Priya Raman", "Hans Mueller", "Yuki Tanaka", "Olumide Bello", "Sofia Rossi",
    "Liam Gallagher", "Nadia Haddad", "Chen Wei", "Ingrid Larsen", "Diego Alvarez",
]


def test_reduction_ratio_measures_the_space_avoided():
    """Ten unrelated people at ten unrelated companies share no key at all."""
    records = [
        rec(f"r{i}", full_name=name, email=f"contact@firm{chr(97 + i)}.com")
        for i, name in enumerate(DISTINCT_NAMES)
    ]
    result = candidate_pairs(records)
    assert result.exhaustive_count == 45
    assert result.candidate_count == 0
    assert result.reduction_ratio == 1.0


def test_digits_in_a_name_field_are_noise_and_collapse():
    """Names do not contain digits, so 'Person1' and 'Person2' normalise alike.

    Correct, and worth pinning: it means synthetic test data numbered by
    suffix will block together, which is a property of the fixture rather
    than a defect in the scheme.
    """
    result = candidate_pairs([
        rec("a", full_name="Person1 Sur1", email="p1@co1.com"),
        rec("b", full_name="Person2 Sur2", email="p2@co2.com"),
    ])
    assert ("a", "b") in ids(result)


def test_reduction_ratio_of_nothing_is_one_not_a_crash():
    assert candidate_pairs([]).reduction_ratio == 1.0


def test_the_summary_reports_both_sides_of_the_trade():
    records = [rec(f"r{i}", phone="+1 415 555 0142") for i in range(20)]
    summary = candidate_pairs(records, max_block_size=5).summary()
    assert summary["Records"] == 20
    assert summary["Pairs skipped by the size cap"] == 190


def test_build_blocks_groups_by_key_per_strategy():
    blocks = build_blocks([
        rec("a", full_name="Priya Raman", email="p@acme.com"),
        rec("b", full_name="Sam Raman", email="s@acme.com"),
    ])
    assert blocks["domain_surname"]["dom-sur:acme.com|RAMAN"] == ["a", "b"]


def test_the_profile_surfaces_the_strategy_with_the_worst_block():
    records = [rec(f"r{i}", phone="+1 415 555 0142") for i in range(30)]
    profile = block_size_profile(records)
    assert profile[0]["Strategy"] == "phone"
    assert profile[0]["Largest block"] == 30


def test_the_profile_names_every_strategy_even_the_empty_ones():
    """A strategy producing nothing is a finding, not an omission."""
    profile = block_size_profile([rec("a", email="p@acme.com")])
    assert {r["Strategy"] for r in profile} == {n for n, _ in DEFAULT_STRATEGIES}


def test_pairs_iterate_in_a_stable_order():
    records = [rec(c, email="priya@acme.com") for c in "cba"]
    first = list(iter_pairs(candidate_pairs(records)))
    second = list(iter_pairs(candidate_pairs(records)))
    assert first == second == sorted(first)
