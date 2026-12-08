"""Tests for layer contracts and quarantine.

The assertions that carry weight are about blast radius: one bad row must
not fail a batch, and a bad *source* must. Everything else is plumbing
around those two.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from signallake.core.contracts import (
    BRONZE_CONTRACT,
    CONTRACTS,
    GOLD_CONTRACT,
    GOLD_FIELD_CONTRACT,
    SILVER_CONTRACT,
    AnyOfRequired,
    Contract,
    Custom,
    InRange,
    InSet,
    Matches,
    MaxLength,
    Required,
    Severity,
    Verdict,
    gate,
    replay,
)

NOW = datetime(2026, 12, 8, tzinfo=timezone.utc)


def silver_row(**overrides) -> dict:
    """A row shaped the way the silver layer actually emits them.

    Including silver's own derived columns, not just the checked ones —
    otherwise the drift assertions below pass against a fixture no layer
    produces, and the drift report they exercise is not the one that runs.
    """
    row = {
        "record_id": "r-1",
        "ingest_id": "b-0001",
        "email": "priya@acme.com",
        "phone": "+14155550123",
        "family_name": "Raghunathan",
        "given_name": "Priyanka",
        "middle_name": "",
        "company_domain": "acme.com",
        "title": "CFO",
        "company": "Acme",
        "source": "crm",
        "batch_id": "2026-12-01-001",
        "ingested_at": "2026-12-01",
        "observed_at": "2026-11-28",
        "raw_full_name": "Priyanka Raghunathan",
        "raw_email": "Priya@Acme.com",
        "raw_phone": "+1 415 555 0123",
        "raw_company": "Acme Corp.",
        "is_role_account": False,
        "email_carries_employer": True,
    }
    row.update(overrides)
    return row


# --------------------------------------------------------------------------
# Severity
# --------------------------------------------------------------------------


class TestSeverity:
    def test_fatal_and_error_both_quarantine(self) -> None:
        assert Severity.FATAL.quarantines
        assert Severity.ERROR.quarantines

    def test_a_warning_does_not(self) -> None:
        # The split between fatal and error is for triage, not for routing:
        # "can never be resolved" versus "fixable upstream".
        assert not Severity.WARN.quarantines


# --------------------------------------------------------------------------
# Individual checks
# --------------------------------------------------------------------------


class TestRequired:
    def test_a_present_value_passes(self) -> None:
        assert Required("email").check({"email": "a@b.com"}) is None

    @pytest.mark.parametrize("value", [None, "", "   "])
    def test_missing_none_and_blank_all_fail(self, value) -> None:
        violation = Required("email").check({"email": value})
        assert violation is not None
        assert violation.field_name == "email"

    def test_an_absent_key_fails(self) -> None:
        assert Required("email").check({}) is not None

    def test_a_falsy_non_string_still_counts_as_present(self) -> None:
        # 0 and False are values. Treating them as missing is the classic
        # truthiness bug, and in this domain it silently drops a legitimate
        # confidence of 0.0.
        assert Required("confidence").check({"confidence": 0.0}) is None
        assert Required("flag").check({"flag": False}) is None


class TestAnyOfRequired:
    def test_one_present_field_satisfies_the_set(self) -> None:
        check = AnyOfRequired(("email", "phone", "family_name"))
        assert check.check({"email": "a@b.com"}) is None
        assert check.check({"family_name": "Smith"}) is None

    def test_an_empty_set_of_identifiers_is_fatal(self) -> None:
        # A row with no email, no phone and no surname cannot be matched to
        # anything, so it would otherwise sit in silver forever as a cluster
        # of one.
        check = AnyOfRequired(("email", "phone", "family_name"))
        violation = check.check({"title": "CFO", "company": "Acme"})
        assert violation is not None
        assert violation.severity is Severity.FATAL
        assert "none of" in violation.detail

    def test_blank_values_do_not_satisfy_the_set(self) -> None:
        check = AnyOfRequired(("email", "phone"))
        assert check.check({"email": "  ", "phone": None}) is not None


class TestMatches:
    def test_a_bad_pattern_fails_at_construction_not_mid_batch(self) -> None:
        with pytest.raises(ValueError, match="does not compile"):
            Matches("email", r"([unclosed")

    def test_absence_is_not_this_rules_business(self) -> None:
        # Required owns presence. Overlapping the two produces two violations
        # for one problem and makes the quarantine table read as worse than
        # it is.
        assert Matches("email", r"@").check({}) is None
        assert Matches("email", r"@").check({"email": ""}) is None

    def test_a_non_matching_value_fails_with_the_value_in_the_detail(self) -> None:
        violation = Matches("email", r"^\S+@\S+$").check({"email": "not an email"})
        assert violation is not None
        assert "not an email" in violation.detail


class TestInSet:
    def test_case_is_ignored_by_default(self) -> None:
        check = InSet("band", ("fresh", "stale"))
        assert check.check({"band": "FRESH"}) is None

    def test_case_can_be_enforced(self) -> None:
        check = InSet("band", ("fresh",), case_sensitive=True)
        assert check.check({"band": "FRESH"}) is not None

    def test_absence_is_required_s_business_here_too(self) -> None:
        assert InSet("band", ("fresh",)).check({}) is None
        assert InSet("band", ("fresh",)).check({"band": ""}) is None

    def test_the_checked_field_is_declared(self) -> None:
        assert InSet("band", ("fresh",)).fields == ("band",)

    def test_a_long_allowed_set_is_truncated_in_the_message(self) -> None:
        check = InSet("code", tuple(f"c{n}" for n in range(20)))
        violation = check.check({"code": "zzz"})
        assert violation is not None
        assert "…" in violation.detail


class TestInRange:
    def test_a_value_inside_the_bounds_passes(self) -> None:
        assert InRange("confidence", 0.0, 1.0).check({"confidence": 0.5}) is None

    @pytest.mark.parametrize("value", [-0.1, 1.1])
    def test_a_value_outside_the_bounds_fails(self, value) -> None:
        assert InRange("confidence", 0.0, 1.0).check({"confidence": value}) is not None

    def test_the_boundaries_themselves_are_allowed(self) -> None:
        check = InRange("confidence", 0.0, 1.0)
        assert check.check({"confidence": 0.0}) is None
        assert check.check({"confidence": 1.0}) is None

    def test_an_unparseable_value_fails_with_a_clear_reason(self) -> None:
        violation = InRange("confidence", 0.0, 1.0).check({"confidence": "high"})
        assert violation is not None
        assert "not a number" in violation.detail

    def test_an_absent_value_is_not_out_of_range(self) -> None:
        # A missing confidence is Required's problem. Reporting it here too
        # would double-count one defect in the quarantine table.
        assert InRange("confidence", 0.0, 1.0).check({}) is None
        assert InRange("confidence", 0.0, 1.0).check({"confidence": ""}) is None

    def test_one_sided_bounds_work(self) -> None:
        assert InRange("age", minimum=0).check({"age": 10_000}) is None
        assert InRange("age", maximum=150).check({"age": 10_000}) is not None


class TestMaxLength:
    def test_a_long_value_warns_rather_than_quarantining(self) -> None:
        violation = MaxLength("title", 10).check({"title": "x" * 50})
        assert violation is not None
        assert violation.severity is Severity.WARN
        assert not violation.severity.quarantines


class TestCustom:
    def test_a_predicate_decides(self) -> None:
        check = Custom(
            "email_matches_domain",
            lambda row: str(row.get("email", "")).endswith(
                str(row.get("company_domain", ""))
            ),
            detail="email domain disagrees with the company domain",
        )
        assert check.check(
            {"email": "p@acme.com", "company_domain": "acme.com"}
        ) is None
        broken = check.check({"email": "p@gmail.com", "company_domain": "acme.com"})
        assert broken is not None
        assert "disagrees" in broken.detail

    def test_a_cross_field_rule_declares_no_single_field(self) -> None:
        assert Custom("r", lambda row: True).fields == ()

    def test_but_it_can_name_one_for_the_report(self) -> None:
        check = Custom("r", lambda row: True, field_name="email")
        assert check.fields == ("email",)


# --------------------------------------------------------------------------
# Judging one row
# --------------------------------------------------------------------------


class TestJudgement:
    def test_a_clean_row_is_accepted_outright(self) -> None:
        judgement = SILVER_CONTRACT.judge(silver_row())
        assert judgement.verdict is Verdict.ACCEPT
        assert judgement.violations == ()
        assert judgement.worst is None

    def test_a_warning_accepts_but_is_recorded(self) -> None:
        judgement = SILVER_CONTRACT.judge(silver_row(title="x" * 300))
        assert judgement.verdict is Verdict.ACCEPT_WITH_WARNINGS
        assert judgement.is_accepted
        assert judgement.worst is Severity.WARN

    def test_an_error_quarantines(self) -> None:
        judgement = SILVER_CONTRACT.judge(silver_row(email="not-an-email"))
        assert judgement.verdict is Verdict.QUARANTINE
        assert not judgement.is_accepted

    def test_worst_reports_the_highest_severity_present(self) -> None:
        judgement = SILVER_CONTRACT.judge(
            silver_row(record_id="", email="bad", title="x" * 300)
        )
        assert judgement.worst is Severity.FATAL


# --------------------------------------------------------------------------
# Blast radius — the two assertions the module exists for
# --------------------------------------------------------------------------


class TestBlastRadius:
    def test_one_bad_row_does_not_fail_a_batch(self) -> None:
        # A single malformed record killing a large load is how pipelines end
        # up being run with validation switched off, which is worse than no
        # contract at all.
        batch = [silver_row(record_id=f"r-{n}") for n in range(100)]
        batch[7] = silver_row(record_id="r-7", email="broken")
        result = gate(batch, SILVER_CONTRACT, now=NOW)
        assert result.passed
        assert len(result.accepted) == 99
        assert len(result.quarantined) == 1
        assert result.quarantined[0].row_number == 8      # 1-indexed

    def test_a_changed_source_does_fail_the_batch(self) -> None:
        # Per-row tolerance without a batch limit is how a layer ends up half
        # empty while every dashboard stays green.
        batch = [silver_row(record_id=f"r-{n}") for n in range(100)]
        for index in range(40):
            batch[index] = silver_row(record_id=f"r-{index}", email="broken")
        result = gate(batch, SILVER_CONTRACT, now=NOW)
        assert not result.passed
        assert result.quarantine_rate == pytest.approx(0.40)
        assert "exceeds the 5% limit" in result.reasons()[0]

    def test_a_failed_batch_still_reports_what_got_through(self) -> None:
        # The quarantine table is the diagnosis. Discarding it on failure
        # would leave nothing to diagnose with.
        batch = [silver_row(email="broken") for _ in range(10)]
        batch.append(silver_row())
        result = gate(batch, SILVER_CONTRACT, now=NOW)
        assert not result.passed
        assert len(result.accepted) == 1
        assert len(result.quarantine_rows()) == 10

    def test_reasons_rank_the_rules_that_broke_most_often(self) -> None:
        batch = (
            [silver_row(email="broken") for _ in range(6)]
            + [silver_row(record_id="") for _ in range(3)]
        )
        result = gate(batch, SILVER_CONTRACT, now=NOW)
        assert not result.passed
        ranked = result.reasons()[1:]
        assert ranked[0].startswith("matches: 6")
        assert any(r.startswith("required: 3") for r in ranked)

    def test_a_passing_batch_has_no_reasons(self) -> None:
        result = gate([silver_row()], SILVER_CONTRACT, now=NOW)
        assert result.passed
        assert result.reasons() == []


# --------------------------------------------------------------------------
# Empty batches
# --------------------------------------------------------------------------


class TestEmptyBatch:
    def test_an_empty_batch_passes(self) -> None:
        # Nothing arriving is a scheduling question. Failing the contract
        # here would point the investigation at the wrong system.
        result = gate([], SILVER_CONTRACT, now=NOW)
        assert result.passed
        assert result.total == 0
        assert result.quarantine_rate == 0.0

    def test_an_empty_batch_reports_no_absent_fields(self) -> None:
        result = gate([], SILVER_CONTRACT, now=NOW)
        assert not result.drift.has_drift
        assert result.drift.describe() == "no drift"


# --------------------------------------------------------------------------
# Drift
# --------------------------------------------------------------------------


class TestDrift:
    def test_a_new_field_is_noted_and_passed_through(self) -> None:
        # A new column is usually a source improving. Rejecting it means
        # never noticing the improvement.
        result = gate(
            [silver_row(linkedin_url="https://example.com/in/x")],
            SILVER_CONTRACT,
            now=NOW,
        )
        assert result.passed
        assert result.drift.unexpected == ("linkedin_url",)
        assert "linkedin_url" in result.accepted[0]
        assert "source improving" in result.drift.describe()

    def test_a_field_absent_from_every_row_is_reported(self) -> None:
        rows = [silver_row() for _ in range(3)]
        for row in rows:
            del row["observed_at"]
        result = gate(rows, SILVER_CONTRACT, now=NOW)
        assert result.drift.absent == ("observed_at",)
        assert "absent from every row" in result.drift.describe()

    def test_an_unchecked_but_expected_field_is_still_watched(self) -> None:
        # given_name carries no check at all, so drift would miss a source
        # dropping it unless the contract lists it explicitly.
        assert "given_name" in SILVER_CONTRACT.declared_fields
        rows = [silver_row() for _ in range(2)]
        for row in rows:
            del row["given_name"]
        assert gate(rows, SILVER_CONTRACT, now=NOW).drift.absent == ("given_name",)

    def test_bronze_does_not_report_drift_at_all(self) -> None:
        # Bronze accepts arbitrary payloads by design, so every field would
        # read as unexpected and the report would be pure noise.
        result = gate(
            [{"source": "crm", "ingested_at": "2026-12-01", "anything": 1,
              "else": 2, "entirely": 3}],
            BRONZE_CONTRACT,
            now=NOW,
        )
        assert result.passed
        assert not result.drift.has_drift

    def test_drift_appears_in_the_summary(self) -> None:
        result = gate([silver_row(new_column="x")], SILVER_CONTRACT, now=NOW)
        assert "drift:" in result.summary()


# --------------------------------------------------------------------------
# Quarantine and replay
# --------------------------------------------------------------------------


class TestQuarantine:
    def test_a_held_row_keeps_its_original_payload(self) -> None:
        original = silver_row(email="broken", title="CFO")
        result = gate([original], SILVER_CONTRACT, now=NOW)
        held = result.quarantined[0]
        assert held.payload == original
        assert held.payload is not original          # defensive copy

    def test_a_held_row_names_the_rules_it_broke(self) -> None:
        result = gate(
            [silver_row(record_id="", email="broken")], SILVER_CONTRACT, now=NOW
        )
        held = result.quarantined[0]
        assert held.rules_broken == ["matches", "required"]
        assert held.is_fatal
        assert held.contract == "silver_conform"
        assert held.quarantined_at == NOW

    def test_the_quarantine_table_is_readable_without_the_objects(self) -> None:
        result = gate([silver_row(email="broken")], SILVER_CONTRACT, now=NOW)
        row = result.quarantine_rows()[0]
        assert row["Contract"] == "silver_conform"
        assert row["Severity"] == "error"
        assert "matches" in row["Rules broken"]
        assert "broken" in row["Detail"]

    def test_fatal_rows_are_counted_separately(self) -> None:
        batch = [silver_row(record_id=""), silver_row(email="broken")]
        result = gate(batch, SILVER_CONTRACT, now=NOW)
        assert len(result.quarantined) == 2
        assert result.fatal_count == 1

    def test_warnings_are_kept_in_the_same_shape_as_quarantine(self) -> None:
        # One table for a reviewer to read, not two.
        result = gate([silver_row(title="x" * 300)], SILVER_CONTRACT, now=NOW)
        assert len(result.accepted) == 1
        assert len(result.warnings) == 1
        assert result.warnings[0].as_row()["Rules broken"] == "max_length"


class TestReplay:
    def test_a_fixed_contract_recovers_held_rows(self) -> None:
        # The reason quarantine keeps the payload: recovery is a replay, and
        # for a source that has moved on a re-fetch would not return the
        # same rows at all.
        strict = Contract(
            "strict", "silver",
            checks=(Matches("company_domain", r"^acme\.com$"),),
        )
        batch = [silver_row(company_domain="acme.co.uk") for _ in range(5)]
        first = gate(batch, strict, now=NOW)
        assert not first.passed
        assert len(first.quarantined) == 5

        corrected = Contract(
            "corrected", "silver",
            checks=(Matches("company_domain", r"^acme\.(com|co\.uk)$"),),
        )
        second = replay(first.quarantined, corrected, now=NOW)
        assert second.passed
        assert len(second.accepted) == 5
        assert second.quarantined == []

    def test_replay_against_the_same_contract_holds_the_rows_again(self) -> None:
        first = gate([silver_row(email="broken")], SILVER_CONTRACT, now=NOW)
        second = replay(first.quarantined, SILVER_CONTRACT, now=NOW)
        assert len(second.quarantined) == 1

    def test_replay_renumbers_from_the_replayed_batch(self) -> None:
        batch = [silver_row(record_id=f"r-{n}") for n in range(5)]
        batch[3] = silver_row(record_id="r-3", email="broken")
        first = gate(batch, SILVER_CONTRACT, now=NOW)
        assert first.quarantined[0].row_number == 4
        second = replay(first.quarantined, SILVER_CONTRACT, now=NOW)
        assert second.quarantined[0].row_number == 1


# --------------------------------------------------------------------------
# The contracts this pipeline ships with
# --------------------------------------------------------------------------


class TestShippedContracts:
    def test_every_layer_boundary_has_a_contract(self) -> None:
        # Gold has two: the entity table and the per-field provenance table
        # are different shapes, and gating one against the other's schema
        # makes the drift report name every column of both.
        assert set(CONTRACTS) == {"bronze", "silver", "gold", "gold_fields"}

    def test_the_provenance_table_requires_a_source(self) -> None:
        # It is the table that answers "why do you think she is CFO?", so a
        # row without a source is the one row it cannot afford to publish.
        result = gate(
            [{"entity_id": "e-1", "field_name": "title",
              "valid_from": "2026-03-01", "recorded_from": "2026-04-02",
              "confidence": 0.8, "merit": 0.9}],
            GOLD_FIELD_CONTRACT, now=NOW,
        )
        assert not result.passed
        assert "required" in result.quarantined[0].rules_broken

    def test_the_provenance_table_accepts_a_complete_row(self) -> None:
        result = gate(
            [{"entity_id": "e-1", "field_name": "title", "value": "CFO",
              "source": "newsroom:s-1", "valid_from": "2026-03-01",
              "recorded_from": "2026-04-02", "confidence": 0.8, "merit": 0.9}],
            GOLD_FIELD_CONTRACT, now=NOW,
        )
        assert result.passed

    def test_a_merit_outside_zero_to_one_is_rejected(self) -> None:
        result = gate(
            [{"entity_id": "e-1", "field_name": "title", "source": "x",
              "valid_from": "2026-03-01", "recorded_from": "2026-04-02",
              "confidence": 0.8, "merit": 1.9}],
            GOLD_FIELD_CONTRACT, now=NOW,
        )
        assert not result.passed

    def test_limits_tighten_as_rows_move_towards_the_customer(self) -> None:
        # Bronze near-zero because only a broken connector fails it; silver
        # tolerant because sources are messy; gold zero because a row without
        # provenance is a row nobody can explain.
        assert BRONZE_CONTRACT.quarantine_limit < SILVER_CONTRACT.quarantine_limit
        assert GOLD_CONTRACT.quarantine_limit == 0.0

    def test_bronze_only_asks_where_a_row_came_from_and_when(self) -> None:
        # Validating content at bronze would defeat the layer: the raw row is
        # the evidence for every later decision.
        assert BRONZE_CONTRACT.declared_fields == ("ingested_at", "source")
        result = gate(
            [{"source": "crm", "ingested_at": "2026-12-01", "junk": "!!!"}],
            BRONZE_CONTRACT, now=NOW,
        )
        assert result.passed

    def test_bronze_rejects_a_row_with_no_provenance(self) -> None:
        result = gate([{"email": "a@b.com"}], BRONZE_CONTRACT, now=NOW)
        assert not result.passed
        assert result.quarantined[0].is_fatal

    def test_silver_rejects_a_row_that_can_never_be_matched(self) -> None:
        result = gate(
            [{"record_id": "r-1", "title": "CFO", "company": "Acme"}],
            SILVER_CONTRACT, now=NOW,
        )
        assert not result.passed
        assert "any_of_required" in result.quarantined[0].rules_broken

    def test_silver_accepts_a_row_identified_by_surname_alone(self) -> None:
        result = gate(
            [{"record_id": "r-1", "family_name": "Raghunathan"}],
            SILVER_CONTRACT, now=NOW,
        )
        assert result.passed

    def test_gold_rejects_a_row_without_a_bitemporal_stamp(self) -> None:
        result = gate(
            [{"entity_id": "e-1", "confidence": 0.9,
              "resolution_method": "fellegi_sunter"}],
            GOLD_CONTRACT, now=NOW,
        )
        assert not result.passed
        assert "required" in result.quarantined[0].rules_broken

    def test_gold_accepts_a_fully_stamped_row(self) -> None:
        result = gate(
            [{"entity_id": "e-1", "valid_from": "2026-03-01",
              "recorded_from": "2026-04-02", "confidence": 0.84,
              "resolution_method": "fellegi_sunter"}],
            GOLD_CONTRACT, now=NOW,
        )
        assert result.passed

    def test_gold_rejects_a_confidence_outside_zero_to_one(self) -> None:
        result = gate(
            [{"entity_id": "e-1", "valid_from": "2026-03-01",
              "recorded_from": "2026-04-02", "confidence": 1.4,
              "resolution_method": "fellegi_sunter"}],
            GOLD_CONTRACT, now=NOW,
        )
        assert not result.passed

    def test_one_bad_gold_row_fails_the_publish(self) -> None:
        batch = [
            {"entity_id": f"e-{n}", "valid_from": "2026-03-01",
             "recorded_from": "2026-04-02", "confidence": 0.8,
             "resolution_method": "fellegi_sunter"}
            for n in range(500)
        ]
        batch[123]["entity_id"] = ""
        result = gate(batch, GOLD_CONTRACT, now=NOW)
        assert not result.passed
        assert len(result.accepted) == 499


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------


class TestReporting:
    def test_a_contract_describes_its_own_checks(self) -> None:
        text = SILVER_CONTRACT.describe()
        assert "silver_conform" in text
        assert "any_of_required" in text
        assert "5%" in text

    def test_the_summary_states_the_verdict_and_the_counts(self) -> None:
        batch = [silver_row() for _ in range(9)] + [silver_row(email="broken")]
        summary = gate(batch, SILVER_CONTRACT, now=NOW).summary()
        assert "FAILED" in summary
        assert "9 accepted" in summary
        assert "1 quarantined" in summary

    def test_a_clean_summary_says_passed(self) -> None:
        summary = gate([silver_row()], SILVER_CONTRACT, now=NOW).summary()
        assert "PASSED" in summary

    def test_an_out_of_bounds_quarantine_limit_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="between 0 and 1"):
            Contract("bad", "silver", quarantine_limit=1.5)
