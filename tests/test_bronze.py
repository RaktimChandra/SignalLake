"""Tests for the bronze layer.

The behaviours worth pinning are the ones about capture being faithful and
suppression being effective, because bronze is append-only: a mistake here
is permanent in a way a mistake in silver or gold is not.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from signallake.core.contracts import BRONZE_CONTRACT, Contract, Required, Severity
from signallake.core.erasure import SuppressionList
from signallake.io.store import MemoryStore, Tables
from signallake.layers.bronze import (
    RESERVED,
    ingest,
    ingest_id,
    payload_hash,
    read_bronze,
    stamp,
)

NOW = datetime(2026, 12, 8, tzinfo=timezone.utc)
SALT = "pepper"


def raw() -> list[dict]:
    return [
        {"name": "Priyanka Raghunathan", "email": "Priya@Acme.com",
         "job_title": "VP Finance"},
        {"name": "Sam Okafor", "direct_dial": "+1 (415) 555-0199"},
    ]


def store() -> MemoryStore:
    return MemoryStore()


# --------------------------------------------------------------------------
# Hashing and ids
# --------------------------------------------------------------------------


class TestPayloadHash:
    def test_key_order_does_not_change_the_hash(self) -> None:
        # Otherwise two crawls of an identical row report different payloads,
        # and a stuck crawler reads as a stream of fresh evidence.
        first = payload_hash({"a": 1, "b": 2})
        second = payload_hash({"b": 2, "a": 1})
        assert first == second

    def test_a_changed_value_changes_the_hash(self) -> None:
        assert payload_hash({"title": "CFO"}) != payload_hash({"title": "VP"})

    def test_bronze_s_own_columns_are_excluded(self) -> None:
        # The hash describes what the source said, so the metadata bronze
        # adds must not be part of it — or the same payload would hash
        # differently in every batch.
        base = {"title": "CFO"}
        with_metadata = base | {
            "ingest_id": "x", "payload_hash": "y",
            "batch_id": "z", "ingested_at": "2026-01-01",
        }
        assert payload_hash(base) == payload_hash(with_metadata)


class TestIngestId:
    def test_it_is_deterministic(self) -> None:
        # Re-running a failed batch must rewrite the same rows rather than
        # appending a parallel set that later reads as corroboration.
        assert ingest_id("crm", "b1", "abc") == ingest_id("crm", "b1", "abc")

    def test_source_batch_and_payload_each_change_it(self) -> None:
        base = ingest_id("crm", "b1", "abc")
        assert ingest_id("other", "b1", "abc") != base
        assert ingest_id("crm", "b2", "abc") != base
        assert ingest_id("crm", "b1", "xyz") != base


# --------------------------------------------------------------------------
# Stamping
# --------------------------------------------------------------------------


class TestStamp:
    def test_it_adds_provenance_without_touching_the_payload(self) -> None:
        stamped = stamp(raw(), source="crm", batch_id="b1", ingested_at=NOW)
        assert stamped[0]["name"] == "Priyanka Raghunathan"
        assert stamped[0]["email"] == "Priya@Acme.com"
        for column in RESERVED:
            assert column in stamped[0]
        assert stamped[0]["source"] == "crm"

    def test_a_source_column_clashing_with_ours_is_preserved_under_a_prefix(
        self
    ) -> None:
        # Silently overwriting a source's own column is the kind of data loss
        # that is never traced back to the layer that did it.
        stamped = stamp(
            [{"name": "A B", "batch_id": "THEIR-OWN-VALUE"}],
            source="crm", batch_id="ours", ingested_at=NOW,
        )
        assert stamped[0]["src_batch_id"] == "THEIR-OWN-VALUE"
        assert stamped[0]["batch_id"] == "ours"

    def test_a_row_carrying_its_own_source_keeps_it(self) -> None:
        stamped = stamp(
            [{"name": "A B", "source": "upstream_feed"}],
            source="crm", batch_id="b1", ingested_at=NOW,
        )
        assert stamped[0]["source"] == "upstream_feed"

    def test_identical_payloads_share_a_hash_but_not_within_one_batch_id(
        self
    ) -> None:
        stamped = stamp(
            [{"name": "A B"}, {"name": "A B"}],
            source="crm", batch_id="b1", ingested_at=NOW,
        )
        assert stamped[0]["payload_hash"] == stamped[1]["payload_hash"]
        assert stamped[0]["ingest_id"] == stamped[1]["ingest_id"]


# --------------------------------------------------------------------------
# Ingest
# --------------------------------------------------------------------------


class TestIngest:
    def test_a_clean_batch_is_captured_and_written(self) -> None:
        held = store()
        result = ingest(raw(), store=held, source="crm", batch_id="b1",
                        ingested_at=NOW)
        assert result.received == 2
        assert result.captured == 2
        assert result.passed
        assert result.version == 0
        assert len(read_bronze(held)) == 2

    def test_bronze_appends_rather_than_replacing(self) -> None:
        # A re-crawl finding the same value is a new arrival. It is the
        # confidence model's job to decide a repeat from one source buys
        # nothing; collapsing it here would hide the input to that decision.
        held = store()
        ingest(raw(), store=held, source="crm", batch_id="b1", ingested_at=NOW)
        ingest(raw(), store=held, source="crm", batch_id="b2", ingested_at=NOW)
        assert len(read_bronze(held)) == 4

    def test_duplicates_inside_one_batch_are_reported_not_dropped(self) -> None:
        held = store()
        result = ingest(
            [{"name": "A B"}, {"name": "A B"}, {"name": "C D"}],
            store=held, source="crm", batch_id="b1", ingested_at=NOW,
        )
        assert result.duplicates_within_batch == 1
        assert result.captured == 3

    def test_an_empty_batch_writes_nothing_and_does_not_fail(self) -> None:
        held = store()
        result = ingest([], store=held, source="crm", batch_id="b1",
                        ingested_at=NOW)
        assert result.captured == 0
        assert result.passed
        assert result.version is None
        assert read_bronze(held) == []

    def test_read_bronze_on_an_empty_store_returns_nothing(self) -> None:
        assert read_bronze(store()) == []


class TestIngestSuppression:
    def test_a_suppressed_subject_is_never_written(self) -> None:
        # Screening after the write would mean every ingest briefly stores
        # data the platform has undertaken to hold no copy of.
        held = store()
        suppression = SuppressionList(salt=SALT)
        suppression.add("priya@acme.com", at=NOW)
        result = ingest(raw(), store=held, source="crm", batch_id="b1",
                        suppression=suppression, ingested_at=NOW)
        assert result.suppressed == 1
        assert result.captured == 1
        assert all("Priya" not in str(row) for row in read_bronze(held))

    def test_screening_recognises_a_source_s_own_spelling(self) -> None:
        # The regression this guards: bronze screened a literal `email`
        # column, so a feed sending `work_email` was ingested despite a
        # tombstone, and the erasure held only because silver screened again.
        held = store()
        suppression = SuppressionList(salt=SALT)
        suppression.add("priya@acme.com", at=NOW)
        result = ingest(
            [{"name": "P R", "work_email": "Priya@Acme.com"}],
            store=held, source="crm", batch_id="b1",
            suppression=suppression, ingested_at=NOW,
        )
        assert result.suppressed == 1
        assert result.captured == 0

    def test_screening_recognises_a_phone_alias_too(self) -> None:
        held = store()
        suppression = SuppressionList(salt=SALT)
        suppression.add("+14155550199", at=NOW)
        result = ingest(
            [{"name": "S O", "direct_dial": "+1 (415) 555-0199"}],
            store=held, source="crm", batch_id="b1",
            suppression=suppression, ingested_at=NOW,
        )
        assert result.suppressed == 1

    def test_no_suppression_list_means_no_screening(self) -> None:
        held = store()
        result = ingest(raw(), store=held, source="crm", batch_id="b1",
                        ingested_at=NOW)
        assert result.suppressed == 0


class TestIngestGate:
    def test_a_row_with_no_provenance_is_quarantined_and_the_batch_stops(
        self
    ) -> None:
        # Bronze's limit is near zero because the only way to fail it is a
        # broken connector — and bronze is append-only, so a row written
        # without provenance is permanently beyond decay, audit and erasure.
        held = store()
        broken = Contract(
            name="broken_bronze", layer="bronze",
            checks=(Required("never_present", Severity.FATAL),),
            quarantine_limit=0.0, track_drift=False,
        )
        result = ingest(raw(), store=held, source="crm", batch_id="b1",
                        contract=broken, ingested_at=NOW)
        assert not result.passed
        assert not held.exists(Tables.BRONZE)
        assert held.exists(Tables.BRONZE_QUARANTINE)

    def test_quarantined_rows_keep_their_batch_for_replay(self) -> None:
        held = store()
        broken = Contract(
            name="broken_bronze", layer="bronze",
            checks=(Required("never_present", Severity.FATAL),),
            quarantine_limit=0.0, track_drift=False,
        )
        ingest(raw(), store=held, source="crm", batch_id="b1",
               contract=broken, ingested_at=NOW)
        quarantined = held.read(Tables.BRONZE_QUARANTINE)
        assert all(row["batch_id"] == "b1" for row in quarantined)

    def test_the_shipped_contract_asks_only_for_source_and_time(self) -> None:
        held = store()
        result = ingest(
            [{"literally": "anything", "at": "all"}],
            store=held, source="crm", batch_id="b1",
            contract=BRONZE_CONTRACT, ingested_at=NOW,
        )
        assert result.passed
        assert result.captured == 1


class TestSummary:
    def test_it_states_the_counts(self) -> None:
        held = store()
        suppression = SuppressionList(salt=SALT)
        suppression.add("priya@acme.com", at=NOW)
        summary = ingest(raw(), store=held, source="crm", batch_id="b1",
                         suppression=suppression, ingested_at=NOW).summary()
        assert "2 received" in summary
        assert "1 captured" in summary
        assert "1 suppressed" in summary
        assert "version 0" in summary

    def test_it_mentions_duplicates_when_there_are_some(self) -> None:
        held = store()
        summary = ingest(
            [{"name": "A B"}, {"name": "A B"}],
            store=held, source="crm", batch_id="b1", ingested_at=NOW,
        ).summary()
        assert "repeated the same payload" in summary
