"""Canonical forms. Everything downstream compares these, so they go first."""

from __future__ import annotations

import pytest

from signallake.core.normalise import (
    Email,
    PersonName,
    company_tokens,
    is_free_email_domain,
    normalise_company,
    normalise_domain,
    normalise_email,
    normalise_person,
    normalise_phone,
    normalise_title,
    seniority,
    strip_accents,
)

# --- company names ----------------------------------------------------------

@pytest.mark.parametrize("raw", [
    "Acme Corp.", "ACME CORPORATION", "Acme Corporation Ltd", "The Acme Company",
    "  acme   inc  ", "Acme, Inc.", "Acme B.V.", "Acme GmbH",
])
def test_every_legal_dress_reduces_to_the_same_core(raw):
    assert normalise_company(raw) == "ACME"


def test_dotted_abbreviations_survive_as_one_token():
    """Splitting on the dot leaves 'B V' as two stray letters that never match."""
    assert normalise_company("Nestlé S.p.A.") == "NESTLE"


def test_accents_fold_so_one_company_stays_one():
    assert normalise_company("Nestlé") == normalise_company("Nestle")


def test_ampersand_and_the_word_and_are_the_same_company():
    assert normalise_company("Smith & Jones Ltd") == normalise_company(
        "Smith and Jones"
    )


def test_a_leading_the_is_dropped():
    assert normalise_company("The Boston Group") == "BOSTON"


def test_distinct_companies_do_not_collapse():
    assert normalise_company("Harbour Foods") != normalise_company("Harbour Freight")


def test_a_suffix_word_at_the_front_is_kept():
    """'Group Health' is a real company; stripping 'Group' merges it with 'Health'."""
    assert normalise_company("Group Health Ltd") == "GROUP HEALTH"


def test_a_name_that_is_only_legal_forms_normalises_to_empty():
    """Callers must read this as 'no usable name', never as a match."""
    assert normalise_company("Ltd.") == ""
    assert normalise_company("GmbH & Co KG") == ""


@pytest.mark.parametrize("raw", [None, "", "   ", "..."])
def test_empty_input_gives_empty_output(raw):
    assert normalise_company(raw) == ""


def test_tokens_are_order_independent():
    assert company_tokens("Smith & Jones") == company_tokens("Jones and Smith")


def test_tokens_of_an_unusable_name_are_empty():
    assert company_tokens("Ltd") == frozenset()


def test_strip_accents_leaves_plain_ascii_alone():
    assert strip_accents("Acme") == "Acme"


# --- person names -----------------------------------------------------------

def test_a_simple_name_splits_into_given_and_family():
    name = normalise_person("Priya Raman")
    assert name.given == "PRIYA"
    assert name.family == "RAMAN"
    assert name.is_usable


def test_the_comma_form_is_read_the_other_way_round():
    assert normalise_person("Raman, Priya").given == "PRIYA"
    assert normalise_person("Raman, Priya").family == "RAMAN"


def test_titles_and_post_nominals_are_dropped():
    name = normalise_person("Dr. Robert Smith Jr., PhD")
    assert name.given == "ROBERT"
    assert name.family == "SMITH"


def test_a_middle_name_is_kept_separately():
    name = normalise_person("John Fitzgerald Kennedy")
    assert name.given == "JOHN"
    assert name.middle == ("FITZGERALD",)
    assert name.family == "KENNEDY"


def test_particles_attach_to_the_family_name():
    name = normalise_person("Jan van der Berg")
    assert name.given == "JAN"
    assert name.family == "BERG"
    assert name.particles == ("VAN", "DER")


def test_a_particle_name_matches_its_run_together_spelling():
    """'van der Berg' and 'Vanderberg' are one person written two ways."""
    assert normalise_person("Jan van der Berg").family_key == "VANDERBERG"
    assert normalise_person("Jan Vanderberg").family_key == "VANDERBERG"


def test_a_single_token_is_a_family_name_not_a_given_name():
    """It is what a source means by a surname with no first name on file."""
    name = normalise_person("Raman")
    assert name.family == "RAMAN"
    assert name.given == ""


def test_a_diminutive_expands_to_its_formal_name():
    assert normalise_person("Bob Smith").given_formal == "ROBERT"
    assert normalise_person("Robert Smith").given_formal == "ROBERT"


def test_an_unknown_given_name_is_left_alone():
    assert normalise_person("Xavier Smith").given_formal == "XAVIER"


def test_the_given_initial_is_exposed_for_blocking():
    assert normalise_person("Priya Raman").given_initial == "P"


def test_accents_fold_in_person_names_too():
    assert normalise_person("José García").family == "GARCIA"


def test_a_name_with_no_family_part_is_not_usable():
    assert not PersonName(given="PRIYA").is_usable
    assert not normalise_person("").is_usable


def test_the_display_form_reassembles_in_order():
    assert str(normalise_person("Jan van der Berg")) == "JAN VAN DER BERG"


def test_punctuation_only_input_yields_nothing():
    assert normalise_person("---").given == ""
    assert normalise_person("---").family == ""


# --- email ------------------------------------------------------------------

def test_an_address_lowercases_and_splits():
    email = normalise_email("  Priya.Raman@ACME.com ")
    assert email.local == "priya.raman"
    assert email.domain == "acme.com"
    assert email.address == "priya.raman@acme.com"


def test_gmail_ignores_dots_and_plus_tags():
    a = normalise_email("priya.raman+jobs@gmail.com")
    b = normalise_email("priyaraman@gmail.com")
    assert a.address == b.address


def test_a_corporate_domain_keeps_its_dots():
    """Folding dots universally merges two real people at one company."""
    a = normalise_email("j.smith@acme.com")
    b = normalise_email("js.mith@acme.com")
    assert a.address != b.address


def test_outlook_strips_a_plus_tag_but_keeps_dots():
    assert normalise_email("a.b+x@outlook.com").local == "a.b"


def test_angle_brackets_from_a_mail_header_are_stripped():
    assert normalise_email("<priya@acme.com>").domain == "acme.com"


@pytest.mark.parametrize("raw", [None, "", "not-an-email", "a@b@c.com", "@acme.com",
                                 "priya@"])
def test_an_unusable_address_yields_an_empty_email(raw):
    assert normalise_email(raw).address == ""


@pytest.mark.parametrize("local", ["info", "SALES", "no-reply", "careers", "billing"])
def test_role_accounts_are_recognised(local):
    """Treating info@ as a person is how one cluster swallows a whole company."""
    assert normalise_email(f"{local}@acme.com").is_role_account


def test_a_role_account_cannot_stand_for_an_individual():
    assert not normalise_email("info@acme.com").is_personal_identity
    assert normalise_email("priya@acme.com").is_personal_identity


@pytest.mark.parametrize("domain", ["gmail.com", "yahoo.co.uk", "outlook.com",
                                    "icloud.com", "rediffmail.com"])
def test_free_providers_are_recognised(domain):
    assert normalise_email(f"a@{domain}").is_free_provider
    assert is_free_email_domain(domain)


def test_a_free_provider_address_is_no_evidence_of_an_employer():
    assert not normalise_email("priya@gmail.com").carries_employer
    assert normalise_email("priya@acme.com").carries_employer


def test_an_empty_email_carries_no_employer():
    assert not Email().carries_employer


# --- domains ----------------------------------------------------------------

@pytest.mark.parametrize("raw", [
    "acme.com", "ACME.com", "www.acme.com", "https://www.acme.com",
    "http://acme.com/careers", "https://acme.com:8443/x?y=1", "//acme.com",
])
def test_every_url_dress_reduces_to_the_registrable_domain(raw):
    assert normalise_domain(raw) == "acme.com"


def test_a_multi_label_public_suffix_is_handled():
    """Naive last-two-labels turns this into 'co.uk' and merges all of Britain."""
    assert normalise_domain("https://www.mail.acme.co.uk/x") == "acme.co.uk"


def test_a_subdomain_folds_into_its_parent():
    assert normalise_domain("careers.acme.com") == "acme.com"


def test_a_full_address_is_tolerated():
    assert normalise_domain("priya@acme.com") == "acme.com"


@pytest.mark.parametrize("raw", [None, "", "   ", "localhost", "..."])
def test_an_unusable_host_yields_empty(raw):
    assert normalise_domain(raw) == ""


def test_an_unrecognised_suffix_is_returned_rather_than_discarded():
    """So the contract layer can report it instead of it vanishing here."""
    assert normalise_domain("server.internal") == "server.internal"


# --- phone ------------------------------------------------------------------

@pytest.mark.parametrize("raw", [
    "+1 (415) 555-0142", "+1 415 555 0142", "+14155550142", "(415) 555-0142",
    "415.555.0142", "415-555-0142",
])
def test_every_format_reaches_the_same_e164(raw):
    assert normalise_phone(raw, "US").e164 == "+14155550142"


def test_an_extension_is_split_off_not_absorbed():
    """Absorbed, it silently changes the E.164 for the same desk."""
    phone = normalise_phone("+1 415 555 0142 ext. 229", "US")
    assert phone.e164 == "+14155550142"
    assert phone.extension == "229"
    assert phone.full == "+14155550142x229"


@pytest.mark.parametrize("suffix", ["ext 229", "extension 229", "x229", "#229"])
def test_every_extension_spelling_is_recognised(suffix):
    assert normalise_phone(f"+14155550142 {suffix}", "US").extension == "229"


def test_the_country_is_reported():
    assert normalise_phone("+14155550142", "US").country == "US"
    assert normalise_phone("+442071838750", "GB").country == "GB"


def test_the_default_region_decides_an_ambiguous_national_number():
    """'415 555 0142' is only American if you assume it is — so it is a parameter."""
    assert normalise_phone("415 555 0142", "US").e164 == "+14155550142"
    assert not normalise_phone("415 555 0142", "GB").is_usable


@pytest.mark.parametrize("raw", [None, "", "   ", "not a phone", "123"])
def test_an_unusable_number_is_not_usable(raw):
    assert not normalise_phone(raw, "US").is_usable


def test_an_invalid_number_still_reports_its_extension():
    assert normalise_phone("nonsense ext 44", "US").extension == "44"


# --- titles -----------------------------------------------------------------

def test_a_title_canonicalises():
    assert normalise_title("  Sr. Director, Product & Growth ") == \
        "SR DIRECTOR PRODUCT AND GROWTH"


@pytest.mark.parametrize("raw,expected", [
    ("Chief Executive Officer", 100), ("CEO", 100), ("Founder", 100),
    ("VP of Sales", 80), ("Director of Engineering", 70),
    ("Senior Engineer", 50), ("Manager", 45), ("Analyst", 25), ("Intern", 5),
])
def test_seniority_ranks_the_recognised_tokens(raw, expected):
    assert seniority(raw) == expected


def test_seniority_takes_the_most_senior_token_not_the_first():
    """'Senior Director' must outrank 'Senior Engineer'; both open the same."""
    assert seniority("Senior Director") > seniority("Senior Engineer")


def test_a_vice_president_is_not_a_president():
    """Regression: a plain max over tokens promoted every VP to the C-suite,
    and then scoring said a VP and a President hold the same job."""
    assert seniority("Vice President, Global Sales") == seniority("VP of Sales")
    assert seniority("Vice President") < seniority("President")


@pytest.mark.parametrize("junior,senior", [
    ("Assistant Manager", "Manager"),
    ("Associate Director", "Director"),
    ("Deputy Director", "Director"),
    ("Assistant Vice President", "Vice President"),
])
def test_a_modifier_lowers_the_rank_it_qualifies(junior, senior):
    assert seniority(junior) < seniority(senior)


@pytest.mark.parametrize("higher,lower", [
    ("Managing Director", "Director"),
    ("Senior Vice President", "Vice President"),
    ("Executive Vice President", "Senior Vice President"),
    ("Senior Director", "Director"),
])
def test_a_modifier_raises_the_rank_it_qualifies(higher, lower):
    assert seniority(higher) > seniority(lower)


def test_a_phrase_consumes_its_words_so_they_are_not_scored_again():
    """'Chief of Staff' is senior, but it is not a chief officer."""
    assert seniority("Chief of Staff") == 70
    assert seniority("Chief of Staff") < seniority("Chief Executive Officer")


def test_an_unrecognised_title_ranks_zero():
    assert seniority("Chocolatier") == 0


def test_an_empty_title_ranks_zero():
    assert seniority(None) == 0
    assert normalise_title(None) == ""
