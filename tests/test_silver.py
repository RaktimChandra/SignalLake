"""Tests for the silver layer.

The load-bearing property is idempotence: silver is a derived view, so
rebuilding it from bronze must produce the same record ids, or every cluster
id, review entry and run-over-run delta downstream silently invalidates.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from signallake.io.store import MemoryStore, Tables
from signallake.layers.aliases import FIELD_ALIASES, harmonise, identifiers
from signallake.layers.bronze import ingest
from signallake.layers.silver import (
    conform,
    conform_batch,
    read_silver,
    record_id_for,
    records_from_silver,
)

NOW = datetime(2026, 12, 8, tzinfo=timezone.utc)


def bronze_rows(store: MemoryStore, rows: list[dict]) -> list[dict]:
    return ingest(
        rows, store=store, source="crm", batch_id="b1", ingested_at=NOW
    ).rows


# --------------------------------------------------------------------------
# Aliases
# --------------------------------------------------------------------------


class TestAliases:
    def test_every_field_lists_its_canonical_name_first(self) -> None:
        for field_name, aliases in FIELD_ALIASES.items():
            assert aliases[0] == field_name

    def test_a_specific_spelling_wins_over_a_generic_one(self) -> None:
        # A row carrying both almost certainly means the specific field.
        assert harmonise({"work_email": "a@b.com", "mail": "c@d.com"})["email"] == (
            "a@b.com"
        )

    def test_blank_values_fall_through_to_the_next_alias(self) -> None:
        assert harmonise({"email": "   ", "work_email": "a@b.com"})["email"] == (
            "a@b.com"
        )

    def test_a_missing_field_harmonises_to_empty(self) -> None:
        assert harmonise({})["email"] == ""

    def test_identifiers_skips_what_is_absent(self) -> None:
        assert identifiers({"name": "A B"}) == []
        assert identifiers({"work_email": "a@b.com"}) == ["a@b.com"]

    def test_name_is_not_an_identifier(self) -> None:
        # Suppressing by name would withhold every namesake of an erased
        # subject, which is a worse failure than needing a second identifier.
        assert identifiers({"name": "Priyanka Raghunathan"}) == []


# --------------------------------------------------------------------------
# Record ids
# --------------------------------------------------------------------------


class TestRecordId:
    def test_it_is_derived_from_the_bronze_id(self) -> None:
        assert record_id_for("b-abc") == record_id_for("b-abc")

    def test_different_bronze_rows_get_different_ids(self) -> None:
        assert record_id_for("b-abc") != record_id_for("b-xyz")

    def test_rebuilding_silver_reproduces_the_same_ids(self) -> None:
        # Idempotence is what lets silver be rebuilt from bronze at any time,
        # and being rebuildable from bronze is the only reason the medallion
        # split pays for itself.
        store = MemoryStore()
        rows = bronze_rows(store, [{"name": "A B", "email": "a@b.com"}])
        first = conform_batch(rows, store=store)
        second = conform_batch(rows, store=store)
        assert [r["record_id"] for r in first.rows] == [
            r["record_id"] for r in second.rows
        ]


# --------------------------------------------------------------------------
# Conforming one row
# --------------------------------------------------------------------------


class TestConform:
    def test_canonical_and_raw_forms_are_both_kept(self) -> None:
        # The canonical form is compared; the raw string is what a human is
        # shown when asking why two rows matched. Keeping only one of the two
        # makes either every dispute unanswerable or every read a re-parse.
        store = MemoryStore()
        row = bronze_rows(store, [{
            "name": "Priyanka Raghunathan", "email": "Priya@Acme.COM",
            "company": "Acme Corp. Inc.", "phone": "+1 (415) 555-0123",
        }])[0]
        _, conformed = conform(row)
        assert conformed["email"] == "priya@acme.com"
        assert conformed["raw_email"] == "Priya@Acme.COM"
        assert conformed["company"] == "ACME"
        assert conformed["raw_company"] == "Acme Corp. Inc."
        assert conformed["phone"] == "+14155550123"
        assert conformed["raw_phone"] == "+1 (415) 555-0123"

    def test_the_name_is_split_into_comparable_parts(self) -> None:
        store = MemoryStore()
        row = bronze_rows(store, [{"name": "Priyanka Raghunathan",
                                   "email": "p@acme.com"}])[0]
        _, conformed = conform(row)
        assert conformed["family_name"] == "RAGHUNATHAN"
        assert conformed["given_name"]
        assert conformed["raw_full_name"] == "Priyanka Raghunathan"

    def test_the_employer_domain_comes_from_a_corporate_email(self) -> None:
        store = MemoryStore()
        row = bronze_rows(store, [{"name": "A B", "email": "a@acme.com"}])[0]
        _, conformed = conform(row)
        assert conformed["company_domain"] == "acme.com"

    def test_a_free_provider_does_not_become_an_employer_domain(self) -> None:
        # Treating gmail.com as an employer blocks every Gmail user together.
        store = MemoryStore()
        row = bronze_rows(store, [{"name": "A B", "email": "a@gmail.com"}])[0]
        _, conformed = conform(row)
        assert conformed["company_domain"] == ""
        assert conformed["email_carries_employer"] is False

    def test_a_role_mailbox_is_flagged(self) -> None:
        store = MemoryStore()
        row = bronze_rows(store, [{"name": "Sales Team",
                                   "email": "sales@acme.com"}])[0]
        _, conformed = conform(row)
        assert conformed["is_role_account"] is True

    def test_observed_at_falls_back_to_the_ingest_time(self) -> None:
        # A source that does not say when it saw something is treated as
        # having seen it on arrival, which is the only defensible guess and
        # is the conservative one for decay.
        store = MemoryStore()
        row = bronze_rows(store, [{"name": "A B", "email": "a@b.com"}])[0]
        _, conformed = conform(row)
        assert conformed["observed_at"] == conformed["ingested_at"]

    def test_a_stated_observation_date_is_preserved(self) -> None:
        store = MemoryStore()
        row = bronze_rows(store, [{"name": "A B", "email": "a@b.com",
                                   "observed_at": "2024-06-01"}])[0]
        _, conformed = conform(row)
        assert conformed["observed_at"] == "2024-06-01"

    def test_a_row_with_no_bronze_id_gets_no_record_id(self) -> None:
        _, conformed = conform({"name": "A B", "email": "a@b.com"})
        assert conformed["record_id"] == ""


# --------------------------------------------------------------------------
# Conforming a batch
# --------------------------------------------------------------------------


class TestConformBatch:
    def test_a_clean_batch_is_conformed_and_written(self) -> None:
        store = MemoryStore()
        rows = bronze_rows(store, [
            {"name": "Priyanka Raghunathan", "email": "p@acme.com"},
            {"name": "Sam Okafor", "phone": "+14155550199"},
        ])
        result = conform_batch(rows, store=store)
        assert result.conformed == 2
        assert result.passed
        assert len(result.records) == 2
        assert len(read_silver(store)) == 2

    def test_silver_overwrites_rather_than_appending(self) -> None:
        # Silver is a derived view of bronze. Appending would accumulate
        # stale copies of rows bronze has since superseded — and the store
        # keeps every version, so nothing is lost by rewriting.
        store = MemoryStore()
        rows = bronze_rows(store, [{"name": "A B", "email": "a@b.com"}])
        conform_batch(rows, store=store)
        conform_batch(rows, store=store)
        assert len(read_silver(store)) == 1
        assert store.version(Tables.SILVER) == 1

    def test_a_row_with_no_identifier_is_held_back_as_unmatchable(self) -> None:
        store = MemoryStore()
        rows = bronze_rows(store, [{"job_title": "Analyst"}])
        result = conform_batch(rows, store=store)
        assert result.conformed == 0
        assert result.unmatchable == 1
        assert "cannot be matched to anything" in result.summary()

    def test_the_held_back_rows_reach_quarantine(self) -> None:
        store = MemoryStore()
        rows = bronze_rows(store, [{"job_title": "Analyst"}])
        conform_batch(rows, store=store)
        assert store.exists(Tables.SILVER_QUARANTINE)

    def test_records_match_the_rows_that_survived_the_gate(self) -> None:
        # A record whose row was quarantined must not reach resolution, or
        # the cluster would reference a row no table contains.
        store = MemoryStore()
        rows = bronze_rows(store, [
            {"name": "A B", "email": "a@b.com"},
            {"job_title": "Analyst"},
        ])
        result = conform_batch(rows, store=store)
        kept = {row["record_id"] for row in result.rows}
        assert {r.record_id for r in result.records} == kept

    def test_the_transform_works_without_a_store_at_all(self) -> None:
        # The point of keeping the engine at the edges: the transform can be
        # reasoned about and tested with no storage in the picture.
        store = MemoryStore()
        rows = bronze_rows(store, [{"name": "A B", "email": "a@b.com"}])
        result = conform_batch(rows)
        assert result.conformed == 1
        assert result.version is None

    def test_an_empty_batch_writes_nothing(self) -> None:
        store = MemoryStore()
        result = conform_batch([], store=store)
        assert result.conformed == 0
        assert result.version is None
        assert read_silver(store) == []


# --------------------------------------------------------------------------
# Rebuilding records from stored silver
# --------------------------------------------------------------------------


class TestRecordsFromSilver:
    def test_records_rebuilt_from_storage_match_the_originals(self) -> None:
        # Resolution may run in a different process from the one that
        # conformed the rows — a scheduled resolve reading yesterday's
        # silver. The comparison must see exactly what silver committed.
        store = MemoryStore()
        rows = bronze_rows(store, [
            {"name": "Priyanka Raghunathan", "email": "Priya@Acme.com",
             "company": "Acme Corp. Inc.", "job_title": "CFO"},
            {"name": "Sam Okafor", "phone": "+1 (415) 555-0199"},
        ])
        result = conform_batch(rows, store=store)
        rebuilt = records_from_silver(read_silver(store))

        original = {r.record_id: r for r in result.records}
        assert {r.record_id for r in rebuilt} == set(original)
        for record in rebuilt:
            source = original[record.record_id]
            assert record.name.family_key == source.name.family_key
            assert record.email_parts.address == source.email_parts.address
            assert record.phone_e164 == source.phone_e164
            assert record.company_key == source.company_key
            assert record.domain == source.domain

    def test_rebuilding_from_an_empty_table_yields_nothing(self) -> None:
        assert records_from_silver([]) == []
