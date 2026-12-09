"""The defensive branches.

Each of these guards a case that does not arise on the happy path, which is
exactly why they need tests: an untested guard is a guess about what happens
when something goes wrong, and the guess is usually wrong.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from signallake.core.blocking import ContactRecord
from signallake.core.cluster import ClusterResult
from signallake.core.normalise import normalise_company, normalise_person
from signallake.core.scoring import _similar
from signallake.io.store import MemoryStore
from signallake.layers.gold import Resolution, publish
from signallake.layers.silver import SilverResult
from signallake.resolve.pipeline import Pipeline

NOW = datetime(2026, 12, 9, tzinfo=timezone.utc)


class TestNormaliseEdges:
    @pytest.mark.parametrize("raw", ["Ltd", "GmbH & Co KG", "Inc.", "S.A."])
    def test_a_name_that_is_only_legal_suffixes_yields_no_key(
        self, raw
    ) -> None:
        # The strip loop runs until nothing is left, which is right: "Ltd"
        # names no company. The question is what an empty key then does.
        assert normalise_company(raw) == ""

    def test_and_two_empty_keys_do_not_count_as_agreeing(self) -> None:
        # The dangerous reading of an empty key is "these two agree". Every
        # record with an unusable company name would then corroborate every
        # other. It has to read as "nothing to compare" instead.
        from signallake.core.blocking import ContactRecord
        from signallake.core.scoring import Agreement, score_pair

        left = ContactRecord.build("a", full_name="Alice Smith",
                                   company_name="Ltd")
        right = ContactRecord.build("b", full_name="Bob Jones",
                                    company_name="GmbH")
        assert left.company_key == right.company_key == ""
        company = next(
            feature for feature in score_pair(left, right).features
            if feature.feature == "company_name"
        )
        assert company.agreement is Agreement.NOT_COMPARABLE

    def test_a_name_that_is_a_suffix_and_a_particle_still_parses(
        self
    ) -> None:
        parsed = normalise_person("van der III")
        assert parsed.family or parsed.given or parsed.suffix

    @pytest.mark.parametrize("raw", ["", "   ", ",", ".", "Jr.", "PhD"])
    def test_degenerate_names_never_raise(self, raw) -> None:
        normalise_person(raw)


class TestSimilarity:
    @pytest.mark.parametrize("left,right", [
        ("", ""), ("", "abc"), ("abc", ""),
    ])
    def test_an_empty_side_is_not_similar_to_anything(self, left, right) -> None:
        # Returning 1.0 for two empty strings would make every pair of rows
        # with a missing field look like an exact agreement.
        assert _similar(left, right) == 0.0


class TestSilverResultEdges:
    def test_unmatchable_is_zero_before_any_gate_has_run(self) -> None:
        assert SilverResult().unmatchable == 0
        assert SilverResult().passed
        assert "0 row(s) conformed" in SilverResult().summary()


class TestGoldEdges:
    def test_a_cluster_whose_members_are_absent_is_skipped(self) -> None:
        # Resolution and the silver rows can disagree if a caller passes
        # mismatched inputs. Skipping is right; indexing would crash on the
        # first missing member, mid-publish.
        resolution = Resolution(clusters=_one_cluster("ghost-1", "ghost-2"))
        result = publish(resolution, [], as_of=NOW)
        assert result.published == 0
        assert result.passed


class TestPipelineEdges:
    def test_a_batch_that_conforms_to_nothing_stops_at_silver(self) -> None:
        # Rows that pass bronze but carry no identifier at all: captured,
        # then quarantined. Gold must not be attempted on an empty silver.
        pipeline = Pipeline(store=MemoryStore())
        report = pipeline.run(
            [{"job_title": "Analyst", "company": "Unknown Co"}],
            source="crm", batch_id="b1", now=NOW,
        )
        assert report.stopped_at == "silver"
        assert report.gold is None

    def test_a_tolerant_silver_contract_that_keeps_nothing_still_stops(
        self
    ) -> None:
        # The other way to reach an empty silver: a contract loose enough to
        # pass the batch while quarantining every row in it. Gold would
        # otherwise be handed nothing and publish an empty table over a good
        # one.
        from dataclasses import replace

        from signallake.core.contracts import SILVER_CONTRACT

        pipeline = Pipeline(
            store=MemoryStore(),
            silver_contract=replace(
                SILVER_CONTRACT, name="tolerant", quarantine_limit=1.0
            ),
        )
        report = pipeline.run(
            [{"job_title": "Analyst"}], source="crm", batch_id="b1", now=NOW
        )
        assert report.stopped_at == "silver"
        assert report.silver.passed            # the gate did pass
        assert not report.silver.records       # and kept nothing
        assert "no records survived" in report.stop_reason

    def test_purging_bronze_on_an_empty_lake_removes_nothing(self) -> None:
        pipeline = Pipeline(store=MemoryStore())
        assert pipeline._purge_bronze() == 0


def _one_cluster(*members: str) -> ClusterResult:
    from signallake.core.cluster import Cluster

    result = ClusterResult()
    result.clusters.append(
        Cluster(cluster_id="E000001", members=list(members))
    )
    return result
