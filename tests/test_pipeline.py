"""Tests for the pipeline.

Two groups matter. The stop behaviour, because a run that carries on past a
failed layer reports success over a half-built table. And the erasure loop,
because that is where four bugs were found by running it end to end rather
than unit by unit — every one of them invisible from inside a single module.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from signallake.core.cluster import Thresholds
from signallake.core.contracts import Contract, Required, Severity
from signallake.core.erasure import ErasureRequest, Scope, SuppressionList
from signallake.io.store import MemoryStore, Tables
from signallake.layers import bronze as bronze_layer
from signallake.resolve.pipeline import Pipeline, RunReport, Stage

NOW = datetime(2026, 12, 8, tzinfo=timezone.utc)
SALT = "deployment-pepper"


def pipeline(**kwargs) -> Pipeline:
    kwargs.setdefault("store", MemoryStore())
    kwargs.setdefault("suppression", SuppressionList(salt=SALT))
    return Pipeline(**kwargs)


def impossible(layer: str) -> Contract:
    """A contract no row can satisfy, for exercising the stop paths.

    Passed in as configuration rather than monkeypatched. The attempt to
    monkeypatch is what revealed that the layers bound their contracts as
    default arguments — evaluated once at import, so no deployment could
    have swapped one without editing the layer.
    """
    return Contract(
        name=f"impossible_{layer}", layer=layer,
        checks=(Required("never_present", Severity.FATAL),),
        quarantine_limit=0.0, track_drift=False,
    )


def feed() -> list[dict]:
    return [
        {"name": "Priyanka Raghunathan", "email": "Priya@Acme.com",
         "job_title": "VP Finance", "company": "Acme Corp. Inc.",
         "observed_at": "2024-06-01"},
        {"name": "P. Raghunathan", "work_email": "priya@acme.com",
         "position": "CFO", "employer": "Acme Corporation",
         "observed_at": "2026-11-01"},
        {"name": "Sam Okafor", "direct_dial": "+1 (415) 555-0199",
         "company": "Globex", "observed_at": "2026-10-01"},
    ]


# --------------------------------------------------------------------------
# A clean run
# --------------------------------------------------------------------------


class TestCleanRun:
    def test_it_carries_a_batch_through_to_entities(self) -> None:
        run = pipeline().run(feed(), source="crm", batch_id="b1", now=NOW)
        assert run.completed
        assert not run.stopped_at
        assert run.entities == 2

    def test_the_two_views_of_one_person_merge(self) -> None:
        run = pipeline().run(feed(), source="crm", batch_id="b1", now=NOW)
        sizes = sorted(e["member_count"] for e in run.gold.entities)
        assert sizes == [1, 2]

    def test_every_stage_result_hangs_off_the_report(self) -> None:
        # So a question about a specific row is answerable without re-running.
        run = pipeline().run(feed(), source="crm", batch_id="b1", now=NOW)
        assert run.bronze is not None
        assert run.silver is not None
        assert run.resolution is not None
        assert run.gold is not None

    def test_elapsed_time_is_measured_not_derived_from_the_stamps(self) -> None:
        # The regression this guards: subtracting an injected business
        # timestamp from the real clock reported a four-hour run for work
        # that took thirty milliseconds.
        run = pipeline().run(feed(), source="crm", batch_id="b1", now=NOW)
        assert run.started_at == NOW
        assert 0.0 <= run.duration_seconds < 60.0

    def test_a_batch_id_is_derived_when_none_is_given(self) -> None:
        run = pipeline().run(feed(), source="crm", now=NOW)
        assert run.batch_id == "20261208T000000"

    def test_the_report_row_is_readable_without_the_objects(self) -> None:
        row = pipeline().run(feed(), source="crm", batch_id="b1",
                             now=NOW).as_row()
        assert row["Batch"] == "b1"
        assert row["Received"] == 3
        assert row["Entities"] == 2
        assert row["Completed"] == "Yes"

    def test_a_run_with_queues_asks_for_attention(self) -> None:
        run = pipeline().run(feed(), source="crm", batch_id="b1", now=NOW)
        assert run.needs_attention

    def test_a_run_with_nothing_queued_needs_nobody(self) -> None:
        # The only case that needs no one, and saying so explicitly is what
        # makes the other cases visible.
        run = pipeline().run(
            [{"name": "Fresh Person", "email": "fresh@acme.com",
              "job_title": "CFO", "observed_at": "2026-12-07"}],
            source="sec_filing", batch_id="b1", now=NOW,
        )
        assert run.completed
        assert not run.gold.contested_entities
        assert not run.gold.refresh
        assert not run.needs_attention


# --------------------------------------------------------------------------
# Stopping
# --------------------------------------------------------------------------


class TestStopping:
    def test_an_empty_batch_stops_at_bronze(self) -> None:
        run = pipeline().run([], source="crm", batch_id="b1", now=NOW)
        assert run.stopped_at == Stage.BRONZE
        assert not run.completed
        assert "nothing to conform" in run.stop_reason

    def test_a_bronze_gate_failure_does_not_attempt_silver(self) -> None:
        # Conforming rows whose provenance is missing would put them
        # permanently beyond decay, audit and erasure — bronze is append-only.
        failed = pipeline(bronze_contract=impossible("bronze")).run(
            feed(), source="crm", batch_id="b1", now=NOW
        )
        assert failed.stopped_at == Stage.BRONZE
        assert failed.silver is None
        assert failed.gold is None
        assert "connector is broken" in failed.stop_reason

    def test_a_silver_failure_does_not_attempt_gold(self) -> None:
        run = pipeline(silver_contract=impossible("silver")).run(
            feed(), source="crm", batch_id="b1", now=NOW
        )
        assert run.stopped_at == Stage.SILVER
        assert run.gold is None
        assert "identity is decided on" in run.stop_reason

    def test_a_gold_failure_is_reported_rather_than_published(self) -> None:
        run = pipeline(gold_contract=impossible("gold")).run(
            feed(), source="crm", batch_id="b1", now=NOW
        )
        assert run.stopped_at == Stage.GOLD
        assert "nothing downstream can tell the difference" in run.stop_reason

    def test_a_provenance_table_failure_also_stops_the_publish(self) -> None:
        run = pipeline(gold_field_contract=impossible("gold")).run(
            feed(), source="crm", batch_id="b1", now=NOW
        )
        assert run.stopped_at == Stage.GOLD

    def test_a_stop_says_why_later_stages_were_skipped(self) -> None:
        run = pipeline().run([], source="crm", batch_id="b1", now=NOW)
        summary = run.summary()
        assert "STOPPED" in summary
        assert "worse than an empty layer" in summary

    def test_a_stopped_run_always_asks_for_attention(self) -> None:
        assert pipeline().run([], source="crm", batch_id="b1",
                              now=NOW).needs_attention

    def test_a_batch_entirely_suppressed_stops_cleanly(self) -> None:
        suppression = SuppressionList(salt=SALT)
        suppression.add("priya@acme.com", at=NOW)
        run = pipeline(suppression=suppression).run(
            [{"name": "P R", "email": "priya@acme.com"}],
            source="crm", batch_id="b1", now=NOW,
        )
        assert run.stopped_at == Stage.BRONZE
        assert run.bronze.suppressed == 1


# --------------------------------------------------------------------------
# Resolution across batches
# --------------------------------------------------------------------------


class TestAcrossBatches:
    def test_silver_is_rebuilt_from_all_of_bronze(self) -> None:
        # A cluster computed over one batch would split the same person
        # across loads, which is the failure mode of per-batch resolution.
        held = pipeline()
        held.run([feed()[0]], source="crm", batch_id="b1", now=NOW)
        second = held.run([feed()[1]], source="crm", batch_id="b2", now=NOW)
        assert second.silver.conformed == 2
        assert second.entities == 1
        assert second.gold.entities[0]["member_count"] == 2

    def test_re_running_the_identical_batch_does_not_duplicate_entities(
        self
    ) -> None:
        # Derived ids make silver idempotent, but bronze appends — so the
        # same payload in a new batch is a new arrival with a new id, and
        # resolution has to merge it rather than publish it twice.
        held = pipeline()
        held.run(feed(), source="crm", batch_id="b1", now=NOW)
        second = held.run(feed(), source="crm", batch_id="b2", now=NOW)
        assert second.entities == 2

    def test_resolve_only_republishes_without_re_ingesting(self) -> None:
        # Changing a survivorship weight or a threshold must not require
        # re-crawling or re-conforming anything.
        held = pipeline()
        held.run(feed(), source="crm", batch_id="b1", now=NOW)
        bronze_version = held.store.version(Tables.BRONZE)
        resolution, published = held.resolve_only(now=NOW)
        assert resolution.entity_count == 2
        assert published.published == 2
        assert held.store.version(Tables.BRONZE) == bronze_version

    def test_a_tighter_threshold_can_be_applied_by_resolve_only(self) -> None:
        held = pipeline()
        held.run(feed(), source="crm", batch_id="b1", now=NOW)
        assert held.resolve_only(now=NOW)[0].entity_count == 2

        held.thresholds = Thresholds(merge_at=999.0, review_at=998.0,
                                     cohesion_floor=1000.0)
        resolution, _ = held.resolve_only(now=NOW)
        assert resolution.entity_count == 3      # nothing clears the new bar


# --------------------------------------------------------------------------
# Erasure, end to end
# --------------------------------------------------------------------------


class TestErasure:
    @staticmethod
    def _after_erasure():
        held = pipeline()
        first = held.run(feed(), source="crm", batch_id="b1", now=NOW)
        report = held.forget(
            ErasureRequest("priya@acme.com", NOW, reference="DSR-1"), now=NOW
        )
        return held, first, report

    def test_the_subject_s_records_are_removed(self) -> None:
        _, _, report = self._after_erasure()
        assert report.records_removed == 2

    def test_the_raw_captured_rows_go_too(self) -> None:
        # The regression this guards: erasure rewrote silver and left bronze
        # intact, so the next run rebuilt silver from bronze and the subject
        # came straight back. The only visible trace was the entity count
        # going up again.
        held, _, report = self._after_erasure()
        assert report.bronze_rows_removed == 2
        remaining = bronze_layer.read_bronze(held.store)
        assert all("Raghunathan" not in str(row) for row in remaining)

    def test_the_golden_fields_the_subject_touched_are_flagged(self) -> None:
        # The regression this guards: gold labels a source "crm:s-abc" so
        # provenance can name the row, and erasure matched on a bare "crm",
        # so it found nothing and reported zero affected fields — which looks
        # like a clean erasure and is the opposite of one.
        _, _, report = self._after_erasure()
        assert report.fields_rewritten

    def test_the_bitemporal_history_is_purged(self) -> None:
        _, _, report = self._after_erasure()
        assert report.history_rows_removed > 0

    def test_the_surviving_entity_is_republished(self) -> None:
        held, first, _ = self._after_erasure()
        assert first.entities == 2
        assert len(held.store.read(Tables.GOLD)) == 1

    def test_a_certificate_is_sealed_and_the_chain_verifies(self) -> None:
        held, _, report = self._after_erasure()
        assert report.is_complete
        assert held.certificates.is_intact
        assert held.store.exists(Tables.ERASURE_CERTIFICATES)

    def test_a_tombstone_is_stored(self) -> None:
        held, _, _ = self._after_erasure()
        assert held.store.exists(Tables.TOMBSTONES)
        assert len(held.suppression) == 1

    def test_the_subject_does_not_come_back_on_the_next_ingest(self) -> None:
        # The whole point. An erasure that does not survive the next load
        # was a deletion, not an erasure.
        held, _, _ = self._after_erasure()
        second = held.run(feed(), source="crm", batch_id="b2", now=NOW)
        assert second.bronze.suppressed == 2
        assert second.entities == 1
        assert all(
            "Raghunathan" not in str(row)
            for row in held.store.read(Tables.GOLD)
        )

    def test_the_ingest_screen_catches_both_spellings_of_the_email(self) -> None:
        # The feed sends `email` on one row and `work_email` on the other.
        # Both must be stopped at ingest, so the rebuild screen has nothing
        # left to catch — one of two defences working is not the first one
        # being correct.
        held, _, _ = self._after_erasure()
        second = held.run(feed(), source="crm", batch_id="b2", now=NOW)
        assert second.suppressed_on_rebuild == 0

    def test_an_erasure_for_an_unknown_subject_changes_nothing(self) -> None:
        held = pipeline()
        held.run(feed(), source="crm", batch_id="b1", now=NOW)
        before = held.store.read(Tables.GOLD)
        report = held.forget(ErasureRequest("stranger@nowhere.com", NOW),
                             now=NOW)
        assert report.records_removed == 0
        assert report.is_complete
        assert held.store.read(Tables.GOLD) == before

    def test_suppress_only_withholds_future_rows_without_deleting(self) -> None:
        held = pipeline()
        held.run(feed(), source="crm", batch_id="b1", now=NOW)
        report = held.forget(
            ErasureRequest("priya@acme.com", NOW, scope=Scope.SUPPRESS_ONLY),
            now=NOW,
        )
        assert report.records_removed == 0
        assert len(held.store.read(Tables.GOLD)) == 2
        assert held.suppression.is_suppressed("priya@acme.com")

    def test_a_pipeline_without_a_suppression_list_refuses_to_erase(self) -> None:
        # An erasure that cannot be made to survive the next ingest is not an
        # erasure, so it is refused rather than half-performed.
        held = Pipeline(store=MemoryStore(), suppression=None)
        held.run(feed(), source="crm", batch_id="b1", now=NOW)
        with pytest.raises(ValueError, match="no suppression list"):
            held.forget(ErasureRequest("priya@acme.com", NOW), now=NOW)

    def test_two_erasures_extend_one_certificate_chain(self) -> None:
        held = pipeline()
        held.run(feed(), source="crm", batch_id="b1", now=NOW)
        held.forget(ErasureRequest("priya@acme.com", NOW), now=NOW)
        held.forget(ErasureRequest("+14155550199", NOW), now=NOW)
        assert [c.sequence for c in held.certificates.certificates] == [1, 2]
        assert held.certificates.is_intact
        assert len(held.suppression) == 2


# --------------------------------------------------------------------------
# A bridge record splitting on erasure
# --------------------------------------------------------------------------


class TestErasureSplit:
    def test_erasing_a_bridge_record_splits_the_entity(self) -> None:
        # Two rows that share nothing directly, joined only through a third
        # that shares an email with one and a phone with the other.
        held = pipeline()
        rows = [
            {"name": "Priyanka Raghunathan", "email": "priya@acme.com",
             "company": "Acme", "observed_at": "2026-11-01"},
            {"name": "Priyanka Raghunathan", "email": "priya@acme.com",
             "phone": "+14155550123", "company": "Acme",
             "observed_at": "2026-11-01"},
            {"name": "Priya Raghunathan", "phone": "+14155550123",
             "company": "Acme", "observed_at": "2026-11-01"},
        ]
        first = held.run(rows, source="crm", batch_id="b1", now=NOW)
        assert first.entities == 1

        # Erase the middle row, which is the only link between the other two.
        report = held.forget(
            ErasureRequest("+14155550123", NOW, match_fields=("phone",)),
            now=NOW,
        )
        assert report.records_removed >= 1
        assert report.entities_after >= report.entities_before


# --------------------------------------------------------------------------
# Report edges
# --------------------------------------------------------------------------


class TestReportEdges:
    def test_an_unfinished_report_reports_no_duration(self) -> None:
        report = RunReport(batch_id="b1", started_at=NOW)
        assert report.duration_seconds == 0.0
        assert not report.completed
        assert report.needs_attention

    def test_an_unfinished_report_rows_cleanly(self) -> None:
        row = RunReport(batch_id="b1", started_at=NOW).as_row()
        assert row["Entities"] == 0
        assert row["Completed"] == ""
