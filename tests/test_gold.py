"""Tests for the gold layer.

Gold is where the four core models meet, so the tests here are about the
joins between them: that each field is decided under its own policy, that
confidence counts distinct sources and not rows, and that nothing publishes
without provenance.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from signallake.core.contracts import GOLD_CONTRACT, Contract, Required, Severity
from signallake.io.store import MemoryStore, Tables
from signallake.layers.bronze import ingest
from signallake.layers.gold import (
    DEFAULT_TRUST,
    GOLD_FIELDS,
    RESOLUTION_METHOD,
    SOURCE_TRUST,
    beliefs_for,
    candidates_for,
    entity_id_for,
    publish,
    read_gold,
    resolve,
    trust_for,
)
from signallake.layers.silver import conform_batch

NOW = datetime(2026, 12, 8, tzinfo=timezone.utc)


def pipeline_to_silver(rows: list[dict], *, source: str = "crm"):
    store = MemoryStore()
    bronze = ingest(rows, store=store, source=source, batch_id="b1",
                    ingested_at=NOW)
    silver = conform_batch(bronze.rows, store=store)
    return store, silver


def two_views_of_one_person() -> list[dict]:
    """The same person seen twice: an old complete name, a fresh new title."""
    return [
        {"name": "Priyanka Raghunathan", "email": "Priya@Acme.com",
         "job_title": "VP Finance", "company": "Acme Corp. Inc.",
         "observed_at": "2024-06-01"},
        {"name": "P. Raghunathan", "work_email": "priya@acme.com",
         "position": "CFO", "employer": "Acme Corporation",
         "observed_at": "2026-11-01"},
    ]


# --------------------------------------------------------------------------
# Trust
# --------------------------------------------------------------------------


class TestTrust:
    def test_a_known_source_gets_its_configured_weight(self) -> None:
        assert trust_for("sec_filing") == SOURCE_TRUST["sec_filing"]

    def test_an_unknown_source_is_believed_less_than_a_known_poor_one(
        self
    ) -> None:
        # The absence of an assessment is itself information. Defaulting high
        # would let a new connector quietly outrank a reviewed one.
        assert trust_for("brand_new_connector") == DEFAULT_TRUST
        assert DEFAULT_TRUST < SOURCE_TRUST["crm"]
        assert DEFAULT_TRUST < SOURCE_TRUST["web_crawl"]

    def test_a_deployment_can_override_the_whole_table(self) -> None:
        # Trust is configuration. Numbers buried in a function stop being
        # argued about, which for trust weights defeats the purpose.
        assert trust_for("crm", {"crm": 0.99}) == 0.99


# --------------------------------------------------------------------------
# Entity ids
# --------------------------------------------------------------------------


class TestEntityId:
    def test_it_anchors_on_the_lowest_member(self) -> None:
        assert entity_id_for(["s-ccc", "s-aaa", "s-bbb"]) == "e-aaa"

    def test_it_is_stable_as_a_cluster_grows(self) -> None:
        # Customers hold onto entity ids. Hashing the whole membership is
        # tidier but renames every entity the moment one record joins.
        before = entity_id_for(["s-aaa", "s-bbb"])
        after = entity_id_for(["s-aaa", "s-bbb", "s-zzz"])
        assert before == after

    def test_it_changes_when_the_anchor_leaves(self) -> None:
        # The cost of anchoring, and the reason membership is stored
        # alongside the id so the change is traceable.
        assert entity_id_for(["s-bbb", "s-ccc"]) != entity_id_for(
            ["s-aaa", "s-bbb", "s-ccc"]
        )

    def test_the_silver_prefix_is_stripped_not_nested(self) -> None:
        # An id that reads "e-s-abc" has to be parsed, and an id that has to
        # be parsed will be parsed wrong.
        assert entity_id_for(["s-abc"]) == "e-abc"

    def test_an_empty_cluster_is_named_rather_than_crashing(self) -> None:
        assert entity_id_for([]) == "e-unknown"


# --------------------------------------------------------------------------
# Candidates
# --------------------------------------------------------------------------


class TestCandidates:
    def test_each_member_row_contributes_its_own_candidate(self) -> None:
        # Collapsing the rows first would hand survivorship one pre-decided
        # value and leave it nothing to weigh.
        _, silver = pipeline_to_silver(two_views_of_one_person())
        built = candidates_for(silver.rows, "title")
        assert len(built) == 2
        assert {c.value for c in built} == {"VP Finance", "CFO"}

    def test_each_candidate_carries_its_own_observation_date(self) -> None:
        _, silver = pipeline_to_silver(two_views_of_one_person())
        built = {c.value: c for c in candidates_for(silver.rows, "title")}
        assert built["VP Finance"].observed_at < built["CFO"].observed_at

    def test_the_source_label_names_the_exact_row(self) -> None:
        # Provenance has to name the row, not just the feed, or "why do you
        # think she is CFO?" is answered with the name of a whole connector.
        _, silver = pipeline_to_silver(two_views_of_one_person())
        for candidate in candidates_for(silver.rows, "title"):
            feed, _, record_id = candidate.source.partition(":")
            assert feed == "crm"
            assert record_id.startswith("s-")

    def test_blank_values_produce_no_candidate(self) -> None:
        _, silver = pipeline_to_silver([{"name": "A B", "email": "a@b.com"}])
        assert candidates_for(silver.rows, "phone") == []

    def test_the_full_name_candidate_uses_the_raw_form(self) -> None:
        # Gold publishes the name a person would recognise, not the
        # upper-cased comparison key.
        _, silver = pipeline_to_silver(two_views_of_one_person())
        values = {c.value for c in candidates_for(silver.rows, "full_name")}
        assert "Priyanka Raghunathan" in values


# --------------------------------------------------------------------------
# Beliefs
# --------------------------------------------------------------------------


class TestBeliefs:
    def test_two_rows_from_one_feed_count_as_one_source(self) -> None:
        # The regression this guards: survivorship labels sources per row so
        # provenance can name the row, and feeding those labels to the
        # confidence model would read two rows from one crawler as two
        # independent sources — exactly what noisy-OR exists to prevent.
        store, silver = pipeline_to_silver([
            {"name": "A B", "email": "a@acme.com", "job_title": "CFO",
             "observed_at": "2026-11-01"},
            {"name": "A B", "email": "a@acme.com", "job_title": "CFO",
             "observed_at": "2026-11-02"},
        ])
        resolution = resolve(silver.records)
        result = publish(resolution, silver.rows, as_of=NOW)
        titles = [b for b in result.beliefs if b.field_name == "title"]
        assert titles
        assert titles[0].distinct_sources == ["crm"]

    def test_two_different_feeds_do_count_as_two_sources(self) -> None:
        store = MemoryStore()
        first = ingest([{"name": "A B", "email": "a@acme.com",
                         "job_title": "CFO", "observed_at": "2026-11-01"}],
                       store=store, source="crm", batch_id="b1",
                       ingested_at=NOW)
        second = ingest([{"name": "A B", "email": "a@acme.com",
                          "job_title": "CFO", "observed_at": "2026-11-01"}],
                        store=store, source="sec_filing", batch_id="b2",
                        ingested_at=NOW)
        silver = conform_batch(first.rows + second.rows, store=store)
        result = publish(resolve(silver.records), silver.rows, as_of=NOW)
        titles = [b for b in result.beliefs if b.field_name == "title"]
        assert titles[0].distinct_sources == ["crm", "sec_filing"]
        assert titles[0].confidence_at(NOW) > SOURCE_TRUST["sec_filing"]

    def test_only_sources_agreeing_with_the_chosen_value_count(self) -> None:
        # Confidence is in the published value, not in the field having been
        # populated. Counting a dissenting row as support would make a
        # contested field look better evidenced than an agreed one.
        _, silver = pipeline_to_silver(two_views_of_one_person())
        result = publish(resolve(silver.records), silver.rows, as_of=NOW)
        record = next(iter(result.records.values()))
        belief = next(b for b in result.beliefs if b.field_name == "title")
        assert record.get("title") == "CFO"
        assert len(belief.observations) == 1

    def test_an_unsourced_field_produces_no_belief(self) -> None:
        _, silver = pipeline_to_silver([{"name": "A B", "email": "a@b.com"}])
        result = publish(resolve(silver.records), silver.rows, as_of=NOW)
        assert all(b.field_name != "phone" for b in result.beliefs)


# --------------------------------------------------------------------------
# Resolution
# --------------------------------------------------------------------------


class TestResolve:
    def test_two_views_of_one_person_become_one_entity(self) -> None:
        _, silver = pipeline_to_silver(two_views_of_one_person())
        resolution = resolve(silver.records)
        assert resolution.entity_count == 1
        assert resolution.clusters.clusters[0].size == 2

    def test_unrelated_people_stay_separate(self) -> None:
        _, silver = pipeline_to_silver([
            {"name": "Priyanka Raghunathan", "email": "p@acme.com"},
            {"name": "Sam Okafor", "phone": "+14155550199"},
        ])
        assert resolve(silver.records).entity_count == 2

    def test_a_record_with_only_a_surname_stays_a_singleton(self) -> None:
        # Silver admits a surname-only row, and the thin-evidence guard in
        # scoring refuses to merge on one comparable field. Layered defence:
        # neither layer alone is enough, and that is the design.
        _, silver = pipeline_to_silver([
            {"name": "Someone Raghunathan"},
            {"name": "Priyanka Raghunathan", "email": "p@acme.com"},
        ])
        resolution = resolve(silver.records)
        assert resolution.entity_count == 2

    def test_the_summary_reports_the_blocking_reduction(self) -> None:
        _, silver = pipeline_to_silver(two_views_of_one_person())
        summary = resolve(silver.records).summary()
        assert "candidate pair" in summary
        assert "reduction" in summary

    def test_resolving_nothing_produces_nothing(self) -> None:
        resolution = resolve([])
        assert resolution.entity_count == 0
        assert resolution.scores == []


# --------------------------------------------------------------------------
# Publishing
# --------------------------------------------------------------------------


class TestPublish:
    def test_each_field_is_decided_under_its_own_policy(self) -> None:
        # The whole argument for per-field weights, end to end: the complete
        # name survives a fresher initial, and the fresher title wins.
        _, silver = pipeline_to_silver(two_views_of_one_person())
        result = publish(resolve(silver.records), silver.rows, as_of=NOW)
        entity = result.entities[0]
        assert entity["full_name"] == "Priyanka Raghunathan"
        assert entity["title"] == "CFO"

    def test_every_published_row_carries_all_four_stamps(self) -> None:
        _, silver = pipeline_to_silver(two_views_of_one_person())
        result = publish(resolve(silver.records), silver.rows, as_of=NOW)
        for row in result.entities + result.fields:
            for stamp in ("valid_from", "valid_to",
                          "recorded_from", "recorded_to"):
                assert row[stamp], f"{stamp} missing from {row.keys()}"

    def test_an_unstated_valid_from_opens_at_dawn_not_today(self) -> None:
        # An unstated start means "as far back as we know". Dating it today
        # would silently claim the fact is new.
        _, silver = pipeline_to_silver([{"name": "A B", "email": "a@acme.com"}])
        result = publish(resolve(silver.records), silver.rows, as_of=NOW)
        assert result.entities[0]["valid_from"].startswith("1900")

    def test_the_provenance_table_explains_every_value(self) -> None:
        _, silver = pipeline_to_silver(two_views_of_one_person())
        result = publish(resolve(silver.records), silver.rows, as_of=NOW)
        title = next(f for f in result.fields if f["field_name"] == "title")
        assert title["value"] == "CFO"
        assert title["source"].startswith("crm:")
        assert 0.0 <= title["merit"] <= 1.0
        assert "recency" in title["policy"]
        assert title["candidates_considered"] == 2
        assert len(title["contributing_sources"]) == 2

    def test_the_entity_records_how_it_was_resolved(self) -> None:
        _, silver = pipeline_to_silver(two_views_of_one_person())
        result = publish(resolve(silver.records), silver.rows, as_of=NOW)
        entity = result.entities[0]
        assert entity["resolution_method"] == RESOLUTION_METHOD
        assert entity["member_count"] == 2
        assert entity["evidence"]

    def test_the_bitemporal_log_carries_one_row_per_field(self) -> None:
        _, silver = pipeline_to_silver(two_views_of_one_person())
        result = publish(resolve(silver.records), silver.rows, as_of=NOW)
        entity_id = result.entities[0]["entity_id"]
        keys = result.history.keys()
        assert f"{entity_id}:title" in keys
        assert all(key.startswith(f"{entity_id}:") for key in keys)

    def test_coverage_is_reported_as_bands(self) -> None:
        _, silver = pipeline_to_silver(two_views_of_one_person())
        result = publish(resolve(silver.records), silver.rows, as_of=NOW)
        for band in ("fresh", "adequate", "stale", "expired"):
            assert band in result.coverage
        assert result.coverage["total"] == len(result.beliefs)

    def test_tables_are_written_when_a_store_is_given(self) -> None:
        store, silver = pipeline_to_silver(two_views_of_one_person())
        publish(resolve(silver.records), silver.rows, store=store, as_of=NOW)
        assert len(read_gold(store)) == 1
        assert store.exists(Tables.GOLD_FIELDS)

    def test_publishing_works_without_a_store(self) -> None:
        _, silver = pipeline_to_silver(two_views_of_one_person())
        result = publish(resolve(silver.records), silver.rows, as_of=NOW)
        assert result.published == 1
        assert result.version is None

    def test_read_gold_on_an_empty_store_returns_nothing(self) -> None:
        assert read_gold(MemoryStore()) == []


class TestPublishGate:
    def test_a_single_unprovenanced_row_stops_the_whole_publish(self) -> None:
        # Gold's limit is zero. A partial gold table is worse than a stale
        # one, because downstream cannot tell the difference.
        store, silver = pipeline_to_silver(two_views_of_one_person())
        impossible = Contract(
            name="impossible_gold", layer="gold",
            checks=(Required("never_present", Severity.FATAL),),
            quarantine_limit=0.0, track_drift=False,
        )
        result = publish(
            resolve(silver.records), silver.rows, store=store,
            contract=impossible, as_of=NOW,
        )
        assert not result.passed
        assert not store.exists(Tables.GOLD)
        assert store.exists(Tables.GOLD_QUARANTINE)

    def test_the_provenance_table_is_gated_on_its_own_terms(self) -> None:
        # Publishing entities whose provenance was withheld would leave every
        # value unexplainable, so a field-table failure stops the publish too.
        store, silver = pipeline_to_silver(two_views_of_one_person())
        impossible = Contract(
            name="impossible_fields", layer="gold",
            checks=(Required("never_present", Severity.FATAL),),
            quarantine_limit=0.0, track_drift=False,
        )
        result = publish(
            resolve(silver.records), silver.rows, store=store,
            field_contract=impossible, as_of=NOW,
        )
        assert not result.passed
        assert not store.exists(Tables.GOLD)

    def test_the_shipped_contracts_pass_a_normal_publish_cleanly(self) -> None:
        # Including no drift noise: a layer whose own output columns are
        # reported as drift every run produces the unreadable report the
        # contract design argues against.
        _, silver = pipeline_to_silver(two_views_of_one_person())
        result = publish(resolve(silver.records), silver.rows, as_of=NOW,
                         contract=GOLD_CONTRACT)
        assert result.passed
        assert not result.gate_result.drift.has_drift
        assert not result.field_gate_result.drift.has_drift


class TestReviewAndRefresh:
    def test_a_contested_field_reaches_the_review_queue(self) -> None:
        store = MemoryStore()
        # Two equally trusted feeds, same date, disagreeing on the title.
        first = ingest([{"name": "A B", "email": "a@acme.com",
                         "job_title": "VP Finance", "observed_at": "2026-11-01"}],
                       store=store, source="crm", batch_id="b1", ingested_at=NOW)
        second = ingest([{"name": "A B", "email": "a@acme.com",
                          "job_title": "VP Operations",
                          "observed_at": "2026-11-01"}],
                        store=store, source="crm", batch_id="b2", ingested_at=NOW)
        silver = conform_batch(first.rows + second.rows, store=store)
        result = publish(resolve(silver.records), silver.rows, as_of=NOW)
        assert result.contested_entities
        assert any(row["Field"] == "title" for row in result.review)
        assert "contested field" in result.summary()

    def test_stale_fields_reach_the_refresh_queue(self) -> None:
        _, silver = pipeline_to_silver([
            {"name": "A B", "email": "a@acme.com", "job_title": "CFO",
             "observed_at": "2019-01-01"},
        ])
        result = publish(resolve(silver.records), silver.rows, as_of=NOW)
        assert result.refresh
        assert "re-verification" in result.summary()

    def test_the_refresh_budget_is_honoured(self) -> None:
        _, silver = pipeline_to_silver([
            {"name": f"Person{n} Surname{n}", "email": f"p{n}@acme.com",
             "job_title": "Analyst", "observed_at": "2019-01-01"}
            for n in range(6)
        ])
        result = publish(resolve(silver.records), silver.rows, as_of=NOW,
                         refresh_budget=2)
        assert len(result.refresh) == 2


class TestFieldCoverage:
    def test_every_declared_gold_field_is_attempted(self) -> None:
        # A field silently missing from the output is indistinguishable from
        # a field no source populated.
        _, silver = pipeline_to_silver(two_views_of_one_person())
        result = publish(resolve(silver.records), silver.rows, as_of=NOW)
        record = next(iter(result.records.values()))
        assert set(record.fields) == set(GOLD_FIELDS)
