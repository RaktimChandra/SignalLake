"""Tests for right-to-erasure propagation.

Two assertions carry the module. That erasing a record *splits* a cluster
which only held together through it, and that an erased subject does not
come back on the next crawl. Everything else in Article 17 is easy; those
two are what entity resolution makes hard.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone

import pytest

from signallake.core.cluster import cluster_pairs
from signallake.core.erasure import (
    GENESIS,
    Certificate,
    CertificateChain,
    ErasureRequest,
    Scope,
    SuppressionList,
    Tombstone,
    affected_fields,
    erase,
    find_subject_records,
    recluster_without,
    subject_digest,
)
from signallake.core.scoring import Agreement, FeatureScore, PairScore
from signallake.core.survivorship import Candidate, assemble
from signallake.core.temporal import BitemporalLog

SALT = "deployment-pepper-not-a-real-secret"
REQUESTED = datetime(2026, 11, 20, tzinfo=timezone.utc)
COMPLETED = datetime(2026, 11, 21, tzinfo=timezone.utc)


def pair(left: str, right: str, score: float) -> PairScore:
    """A merge-strength pair with two *independent kinds* of evidence.

    Two groups, not two columns: the thin-evidence guard withholds any pair
    resting on one kind of evidence, so `family_name` plus `given_name`
    would not do — both measure the name. A fixture that tripped the guard
    would leave these tests asserting against the guard rather than against
    erasure.
    """
    half = score / 2.0
    return PairScore(
        left_id=left,
        right_id=right,
        features=[
            FeatureScore("family_name", Agreement.EXACT, half,
                         note="test fixture"),
            FeatureScore("phone", Agreement.EXACT, half, note="test fixture"),
        ],
    )


def rows() -> list[dict]:
    return [
        {"record_id": "r1", "email": "priya@acme.com", "source": "crm"},
        {"record_id": "r2", "email": "p.raghunathan@acme.com", "source": "filing"},
        {"record_id": "r3", "email": "priya.r@globex.com", "source": "crawl"},
    ]


def chain() -> CertificateChain:
    return CertificateChain()


def suppression() -> SuppressionList:
    return SuppressionList(salt=SALT)


# --------------------------------------------------------------------------
# Hashing
# --------------------------------------------------------------------------


class TestSubjectDigest:
    def test_an_unsalted_digest_is_refused(self) -> None:
        # Unsalted tombstones can be enumerated against a dictionary of
        # common addresses offline, which is the one protection the hash buys.
        with pytest.raises(ValueError, match="salt is required"):
            subject_digest("priya@acme.com", salt="")

    def test_capitalisation_does_not_change_the_digest(self) -> None:
        # Otherwise a suppression silently stops working the first time a
        # source changes its capitalisation.
        assert subject_digest("Priya@Acme.COM", salt=SALT) == subject_digest(
            "priya@acme.com", salt=SALT
        )

    def test_surrounding_whitespace_does_not_change_the_digest(self) -> None:
        assert subject_digest("  priya@acme.com  ", salt=SALT) == subject_digest(
            "priya@acme.com", salt=SALT
        )

    def test_different_subjects_get_different_digests(self) -> None:
        assert subject_digest("a@acme.com", salt=SALT) != subject_digest(
            "b@acme.com", salt=SALT
        )

    def test_a_different_salt_gives_a_different_digest(self) -> None:
        assert subject_digest("a@acme.com", salt=SALT) != subject_digest(
            "a@acme.com", salt="other"
        )

    def test_a_malformed_address_does_not_collapse_to_one_digest(self) -> None:
        # Hashing the empty string on a parse failure would make every
        # malformed value collide and suppress unrelated records.
        first = subject_digest("not@@an@@address", salt=SALT)
        second = subject_digest("also@@broken", salt=SALT)
        assert first != second

    def test_non_email_identifiers_also_canonicalise(self) -> None:
        assert subject_digest("+1 415 555 0123", salt=SALT) == subject_digest(
            "+1   415 555 0123", salt=SALT
        )


# --------------------------------------------------------------------------
# Suppression
# --------------------------------------------------------------------------


class TestSuppression:
    def test_a_tombstone_suppresses_the_subject(self) -> None:
        held = suppression()
        held.add("priya@acme.com", at=COMPLETED)
        assert held.is_suppressed("priya@acme.com")
        assert held.is_suppressed("PRIYA@ACME.COM")
        assert not held.is_suppressed("someone@else.com")

    def test_a_repeated_request_does_not_reset_the_original_date(self) -> None:
        # The first date is the one an audit asks about.
        held = suppression()
        first = held.add("priya@acme.com", at=COMPLETED)
        again = held.add("priya@acme.com", at=datetime(2027, 5, 1, tzinfo=timezone.utc))
        assert again is first
        assert again.created_at == COMPLETED
        assert len(held) == 1

    def test_an_empty_value_is_never_suppressed(self) -> None:
        # Otherwise one erasure would drop every row with a blank email.
        held = suppression()
        held.add("priya@acme.com", at=COMPLETED)
        assert not held.is_suppressed("")
        assert not held.is_suppressed("   ")

    def test_screening_drops_the_subject_from_the_next_crawl(self) -> None:
        # An erasure that does not survive the next load was a deletion, not
        # an erasure.
        held = suppression()
        held.add("priya@acme.com", at=COMPLETED)
        allowed, dropped = held.screen(rows())
        assert dropped == 1
        assert [r["record_id"] for r in allowed] == ["r2", "r3"]

    def test_a_match_on_any_checked_field_drops_the_row(self) -> None:
        # A subject erased by email must not reappear because the same record
        # also carries their phone number.
        held = suppression()
        held.add("+14155550123", at=COMPLETED)
        allowed, dropped = held.screen(
            [{"record_id": "r1", "email": "new@acme.com",
              "phone": "+1 415 555 0123"}]
        )
        assert dropped == 1
        assert allowed == []

    def test_screening_an_empty_list_is_harmless(self) -> None:
        allowed, dropped = suppression().screen([])
        assert allowed == [] and dropped == 0

    def test_a_tombstone_row_shows_no_identifier(self) -> None:
        row = Tombstone(
            digest=subject_digest("priya@acme.com", salt=SALT),
            created_at=COMPLETED,
        ).as_row()
        assert "priya" not in str(row).lower()
        assert row["Reason"] == "article_17_erasure"


# --------------------------------------------------------------------------
# Certificates
# --------------------------------------------------------------------------


class TestCertificateChain:
    @staticmethod
    def _three() -> CertificateChain:
        built = chain()
        for index in range(3):
            built.append(
                subject_digest=subject_digest(f"s{index}@acme.com", salt=SALT),
                scope=Scope.FULL,
                requested_at=REQUESTED,
                completed_at=COMPLETED,
                records_removed=index,
                fields_rewritten=0,
                history_rows_removed=0,
                clusters_split=0,
            )
        return built

    def test_the_first_certificate_chains_from_genesis(self) -> None:
        built = self._three()
        assert built.certificates[0].previous_digest == GENESIS

    def test_each_certificate_commits_to_its_predecessor(self) -> None:
        built = self._three()
        pairs = zip(built.certificates, built.certificates[1:], strict=False)
        for earlier, later in pairs:
            assert later.previous_digest == earlier.digest

    def test_an_intact_chain_reports_no_problems(self) -> None:
        assert self._three().verify() == []
        assert self._three().is_intact

    def test_altering_a_certificate_is_caught_by_its_own_digest(self) -> None:
        # A tamperer who edits the contents but leaves the stored digest
        # alone keeps the chain *links* consistent — successors still point
        # at the same digest string. The recomputation is what catches it,
        # which is why verify checks both and not only the links.
        built = self._three()
        built.certificates[1] = replace(built.certificates[1], records_removed=999)
        problems = built.verify()
        assert any("has been altered" in p for p in problems)

    def test_altering_a_digest_to_match_breaks_the_following_link(self) -> None:
        # The other half of the pincer: recompute the digest to cover the
        # edit and the successor's previous_digest no longer matches. Either
        # way round, one of the two checks fires.
        built = self._three()
        edited = replace(built.certificates[1], records_removed=999)
        built.certificates[1] = replace(edited, digest=edited.compute_digest())
        problems = built.verify()
        assert built.certificates[1].is_intact
        assert any("chains from" in p for p in problems)

    def test_removing_a_certificate_is_detected(self) -> None:
        built = self._three()
        del built.certificates[1]
        problems = built.verify()
        assert any("removed or reordered" in p for p in problems)

    def test_reordering_certificates_is_detected(self) -> None:
        built = self._three()
        built.certificates[0], built.certificates[1] = (
            built.certificates[1], built.certificates[0]
        )
        assert not built.is_intact

    def test_verify_reports_every_problem_not_just_the_first(self) -> None:
        # An auditor needs the full list; stopping early hides whether the
        # rest of the chain is sound.
        built = self._three()
        built.certificates[0] = replace(built.certificates[0], records_removed=7)
        built.certificates[2] = replace(built.certificates[2], records_removed=8)
        problems = built.verify()
        assert len(problems) == 2
        assert all("has been altered" in p for p in problems)

    def test_a_certificate_carries_counts_but_never_values(self) -> None:
        row = self._three().certificates[0].as_row()
        assert "acme.com" not in str(row)
        assert "Records removed" in row

    def test_the_digest_covers_an_explicit_field_order(self) -> None:
        # Deriving the payload from asdict would tie the chain's validity to
        # dataclass field ordering, so a later refactor would invalidate
        # every historical certificate without changing a value.
        certificate = self._three().certificates[0]
        assert certificate.payload().startswith("1|")
        assert certificate.payload().endswith(GENESIS)

    def test_an_unsealed_certificate_is_not_intact(self) -> None:
        draft = Certificate(
            sequence=1, subject_digest="x", scope=Scope.FULL,
            requested_at=REQUESTED, completed_at=COMPLETED,
            records_removed=0, fields_rewritten=0, history_rows_removed=0,
            clusters_split=0, previous_digest=GENESIS,
        )
        assert not draft.is_intact

    def test_an_empty_chain_heads_at_genesis_and_is_intact(self) -> None:
        empty = chain()
        assert empty.head == GENESIS
        assert empty.is_intact
        assert empty.as_rows() == []


# --------------------------------------------------------------------------
# Finding the footprint
# --------------------------------------------------------------------------


class TestFindSubjectRecords:
    def test_it_matches_on_canonical_form(self) -> None:
        # A record left behind is the whole failure mode: erasure is judged
        # on the row that survived, not the ninety-nine that went.
        request = ErasureRequest("PRIYA@ACME.COM", REQUESTED)
        assert find_subject_records(rows(), request) == ["r1"]

    def test_it_finds_every_matching_record_once(self) -> None:
        batch = [
            *rows(),
            {"record_id": "r4", "email": " priya@acme.com ", "source": "other"},
        ]
        request = ErasureRequest("priya@acme.com", REQUESTED)
        assert find_subject_records(batch, request) == ["r1", "r4"]

    def test_a_subject_with_no_records_yields_nothing(self) -> None:
        request = ErasureRequest("nobody@nowhere.com", REQUESTED)
        assert find_subject_records(rows(), request) == []

    def test_it_can_match_on_a_second_field(self) -> None:
        batch = [{"record_id": "r9", "email": "", "phone": "+14155550123"}]
        request = ErasureRequest("+1 415 555 0123", REQUESTED)
        assert find_subject_records(batch, request) == ["r9"]

    def test_a_blank_subject_does_not_match_blank_rows(self) -> None:
        batch = [{"record_id": "r1", "email": "", "phone": ""}]
        request = ErasureRequest("priya@acme.com", REQUESTED)
        assert find_subject_records(batch, request) == []


class TestAffectedFields:
    def test_fields_the_erased_source_won_are_listed(self) -> None:
        record = assemble(
            "ent-1",
            {"title": [Candidate.build("CFO", "crm", trust=0.9)]},
        )
        assert affected_fields(record, ["crm"]) == ["title"]

    def test_fields_the_erased_source_merely_contested_are_also_listed(self) -> None:
        # A losing candidate still shaped consensus and the contest margin,
        # so removing it can change both the winner and the review flag.
        record = assemble(
            "ent-1",
            {"title": [
                Candidate.build("CFO", "newsroom", trust=0.9),
                Candidate.build("Director", "crm", trust=0.3),
            ]},
        )
        assert record.get("title") == "CFO"
        assert affected_fields(record, ["crm"]) == ["title"]

    def test_an_unrelated_source_affects_nothing(self) -> None:
        record = assemble(
            "ent-1", {"title": [Candidate.build("CFO", "crm", trust=0.9)]}
        )
        assert affected_fields(record, ["some_other_feed"]) == []


# --------------------------------------------------------------------------
# Re-resolution — the hard part
# --------------------------------------------------------------------------


class TestRecluster:
    def test_a_bridge_record_holds_two_others_together(self) -> None:
        # r1 ~ r2 and r2 ~ r3 are both strong; r1 and r3 were never scored
        # against each other. r2 is the only reason they are one entity.
        before = cluster_pairs(
            ["r1", "r2", "r3"], [pair("r1", "r2", 20.0), pair("r2", "r3", 20.0)]
        )
        assert before.entity_count == 1
        assert before.clusters[0].size == 3

    def test_erasing_the_bridge_splits_the_entity(self) -> None:
        # The step that makes erasure correct rather than cosmetic: a cluster
        # justified only by a path through an erased record is no longer
        # justified, and leaving it merged asserts an entity with no evidence.
        scores = [pair("r1", "r2", 20.0), pair("r2", "r3", 20.0)]
        after = recluster_without(["r1", "r2", "r3"], scores, ["r2"])
        assert after.entity_count == 2
        assert all(c.size == 1 for c in after.clusters)

    def test_erasing_a_leaf_leaves_the_rest_merged(self) -> None:
        scores = [
            pair("r1", "r2", 20.0), pair("r2", "r3", 20.0), pair("r1", "r3", 20.0),
        ]
        after = recluster_without(["r1", "r2", "r3"], scores, ["r3"])
        assert after.entity_count == 1
        assert after.clusters[0].size == 2

    def test_every_edge_touching_an_erased_record_is_dropped(self) -> None:
        scores = [pair("r1", "r2", 20.0), pair("r2", "r3", 20.0)]
        after = recluster_without(["r1", "r2", "r3"], scores, ["r2"])
        for cluster in after.clusters:
            for edge in cluster.edges:
                assert "r2" not in (edge.left_id, edge.right_id)

    def test_erasing_everything_leaves_no_entities(self) -> None:
        scores = [pair("r1", "r2", 20.0)]
        after = recluster_without(["r1", "r2"], scores, ["r1", "r2"])
        assert after.entity_count == 0


# --------------------------------------------------------------------------
# The orchestrator
# --------------------------------------------------------------------------


class TestErase:
    @staticmethod
    def _setup():
        batch = rows()
        scores = [pair("r1", "r2", 20.0), pair("r2", "r3", 20.0)]
        clusters = cluster_pairs([r["record_id"] for r in batch], scores)
        golden = {
            "ent-1": assemble(
                "ent-1",
                {"title": [
                    Candidate.build("CFO", "filing", trust=0.9),
                    Candidate.build("Director", "crm", trust=0.4),
                ]},
            )
        }
        return batch, scores, clusters, golden

    def test_a_full_erasure_removes_rows_and_leaves_the_rest(self) -> None:
        batch, scores, clusters, golden = self._setup()
        report, surviving, _ = erase(
            ErasureRequest("priya@acme.com", REQUESTED, reference="DSR-412"),
            rows=batch, scores=scores, clusters=clusters, golden=golden,
            suppression=suppression(), chain=chain(), completed_at=COMPLETED,
        )
        assert report.removed_record_ids == ["r1"]
        assert [r["record_id"] for r in surviving] == ["r2", "r3"]
        assert report.request_reference == "DSR-412"

    def test_it_does_not_mutate_the_inputs(self) -> None:
        # The caller gets the new state to diff before committing, because an
        # erasure routinely changes other people's entities.
        batch, scores, clusters, golden = self._setup()
        erase(
            ErasureRequest("priya@acme.com", REQUESTED),
            rows=batch, scores=scores, clusters=clusters, golden=golden,
            suppression=suppression(), chain=chain(), completed_at=COMPLETED,
        )
        assert len(batch) == 3
        assert clusters.entity_count == 1

    def test_erasing_a_bridge_record_reports_the_split(self) -> None:
        batch, scores, clusters, golden = self._setup()
        report, _, after = erase(
            ErasureRequest("p.raghunathan@acme.com", REQUESTED),
            rows=batch, scores=scores, clusters=clusters, golden=golden,
            suppression=suppression(), chain=chain(), completed_at=COMPLETED,
        )
        assert report.removed_record_ids == ["r2"]
        assert report.entities_before == 1
        assert report.entities_after == 2
        assert report.clusters_split
        assert "no longer hold together" in report.summary()
        assert after.entity_count == 2

    def test_golden_fields_touched_by_the_erased_source_are_flagged(self) -> None:
        batch, scores, clusters, golden = self._setup()
        report, _, _ = erase(
            ErasureRequest("priya@acme.com", REQUESTED),
            rows=batch, scores=scores, clusters=clusters, golden=golden,
            suppression=suppression(), chain=chain(), completed_at=COMPLETED,
        )
        # r1's source is "crm", which contributed the losing title candidate.
        assert report.fields_rewritten == ["ent-1.title"]

    def test_a_tombstone_is_written_and_screens_the_next_crawl(self) -> None:
        batch, scores, clusters, golden = self._setup()
        held = suppression()
        report, _, _ = erase(
            ErasureRequest("priya@acme.com", REQUESTED),
            rows=batch, scores=scores, clusters=clusters, golden=golden,
            suppression=held, chain=chain(), completed_at=COMPLETED,
        )
        assert report.tombstone is not None
        _, dropped = held.screen(rows())
        assert dropped == 1

    def test_a_certificate_is_sealed_and_the_chain_verifies(self) -> None:
        batch, scores, clusters, golden = self._setup()
        log = chain()
        report, _, _ = erase(
            ErasureRequest("priya@acme.com", REQUESTED),
            rows=batch, scores=scores, clusters=clusters, golden=golden,
            suppression=suppression(), chain=log, completed_at=COMPLETED,
        )
        assert report.is_complete
        assert report.certificate.sequence == 1
        assert report.certificate.records_removed == 1
        assert log.is_intact

    def test_bitemporal_history_is_purged(self) -> None:
        batch, scores, clusters, golden = self._setup()
        history = BitemporalLog()
        history.assert_value("r1:title", "CFO", recorded_at=REQUESTED)
        history.assert_value("r1:title", "Director", recorded_at=COMPLETED)
        history.assert_value("r2:title", "VP", recorded_at=REQUESTED)

        report, _, _ = erase(
            ErasureRequest("priya@acme.com", REQUESTED),
            rows=batch, scores=scores, clusters=clusters, golden=golden,
            history=history, suppression=suppression(), chain=chain(),
            completed_at=COMPLETED,
        )
        assert report.history_rows_removed == 2
        assert history.keys() == ["r2:title"]

    def test_a_caller_can_supply_its_own_history_key_scheme(self) -> None:
        batch, scores, clusters, golden = self._setup()
        history = BitemporalLog()
        history.assert_value("subject/priya/title", "CFO", recorded_at=REQUESTED)

        report, _, _ = erase(
            ErasureRequest("priya@acme.com", REQUESTED),
            rows=batch, scores=scores, clusters=clusters, golden=golden,
            history=history, suppression=suppression(), chain=chain(),
            completed_at=COMPLETED,
            history_keys=lambda value: ["subject/priya/title"],
        )
        assert report.history_rows_removed == 1
        assert history.keys() == []

    def test_the_default_history_match_is_narrow_on_purpose(self) -> None:
        # Bitemporal keys are caller-defined, so guessing cleverly would
        # quietly purge the wrong subject's history — worse than purging none.
        batch, scores, clusters, golden = self._setup()
        history = BitemporalLog()
        history.assert_value("unrelated-scheme-r1", "CFO", recorded_at=REQUESTED)
        report, _, _ = erase(
            ErasureRequest("priya@acme.com", REQUESTED),
            rows=batch, scores=scores, clusters=clusters, golden=golden,
            history=history, suppression=suppression(), chain=chain(),
            completed_at=COMPLETED,
        )
        assert report.history_rows_removed == 0
        assert history.keys() == ["unrelated-scheme-r1"]

    def test_erasing_a_subject_with_no_records_still_certifies(self) -> None:
        # A request about someone we never held is still a request, and the
        # certificate is the proof we looked.
        batch, scores, clusters, golden = self._setup()
        report, surviving, after = erase(
            ErasureRequest("stranger@nowhere.com", REQUESTED),
            rows=batch, scores=scores, clusters=clusters, golden=golden,
            suppression=suppression(), chain=chain(), completed_at=COMPLETED,
        )
        assert report.records_removed == 0
        assert len(surviving) == 3
        assert after is clusters
        assert report.is_complete

    def test_several_requests_extend_one_chain(self) -> None:
        batch, scores, clusters, golden = self._setup()
        log = chain()
        held = suppression()
        for address in ("priya@acme.com", "priya.r@globex.com"):
            erase(
                ErasureRequest(address, REQUESTED),
                rows=batch, scores=scores, clusters=clusters, golden=golden,
                suppression=held, chain=log, completed_at=COMPLETED,
            )
        assert [c.sequence for c in log.certificates] == [1, 2]
        assert log.is_intact
        assert len(held) == 2


class TestScopes:
    @staticmethod
    def _setup():
        batch = rows()
        scores = [pair("r1", "r2", 20.0)]
        clusters = cluster_pairs([r["record_id"] for r in batch], scores)
        return batch, scores, clusters

    def test_suppress_only_removes_nothing(self) -> None:
        # A do-not-contact request is a different right and must not quietly
        # delete the record.
        batch, scores, clusters = self._setup()
        held = suppression()
        report, surviving, after = erase(
            ErasureRequest("priya@acme.com", REQUESTED, scope=Scope.SUPPRESS_ONLY),
            rows=batch, scores=scores, clusters=clusters,
            suppression=held, chain=chain(), completed_at=COMPLETED,
        )
        assert report.records_removed == 0
        assert len(surviving) == 3
        assert after is clusters
        assert held.is_suppressed("priya@acme.com")
        assert report.is_complete

    def test_history_only_leaves_the_current_record_standing(self) -> None:
        batch, scores, clusters = self._setup()
        history = BitemporalLog()
        history.assert_value("r1:title", "CFO", recorded_at=REQUESTED)
        held = suppression()
        report, surviving, _ = erase(
            ErasureRequest("priya@acme.com", REQUESTED, scope=Scope.HISTORY_ONLY),
            rows=batch, scores=scores, clusters=clusters, history=history,
            suppression=held, chain=chain(), completed_at=COMPLETED,
        )
        assert len(surviving) == 3
        assert report.records_removed == 0
        # No record ids were collected, so the narrow default matches nothing
        # and the caller must supply a key scheme for this scope.
        assert not held.is_suppressed("priya@acme.com")

    def test_the_scope_flags_describe_themselves_consistently(self) -> None:
        assert Scope.FULL.removes_records
        assert Scope.FULL.removes_history
        assert Scope.FULL.suppresses
        assert not Scope.HISTORY_ONLY.removes_records
        assert Scope.HISTORY_ONLY.removes_history
        assert not Scope.HISTORY_ONLY.suppresses
        assert not Scope.SUPPRESS_ONLY.removes_records
        assert not Scope.SUPPRESS_ONLY.removes_history
        assert Scope.SUPPRESS_ONLY.suppresses


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------


class TestReport:
    def test_an_erasure_without_a_certificate_is_not_complete(self) -> None:
        # Deliberately not "complete when nothing failed": an unprovable
        # erasure is not a finished one.
        from signallake.core.erasure import ErasureReport

        report = ErasureReport(
            request_reference="x", subject_digest="d", scope=Scope.FULL
        )
        assert not report.is_complete
        assert "NO CERTIFICATE" in report.summary()

    def test_the_summary_never_contains_the_subject_value(self) -> None:
        batch = rows()
        scores = [pair("r1", "r2", 20.0)]
        clusters = cluster_pairs([r["record_id"] for r in batch], scores)
        report, _, _ = erase(
            ErasureRequest("priya@acme.com", REQUESTED, reference="DSR-9"),
            rows=batch, scores=scores, clusters=clusters,
            suppression=suppression(), chain=chain(), completed_at=COMPLETED,
        )
        summary = report.summary()
        assert "priya@acme.com" not in summary
        assert "DSR-9" in summary
        assert "tombstone written" in summary

    def test_the_summary_pluralises_a_single_surviving_entity(self) -> None:
        from signallake.core.erasure import ErasureReport

        report = ErasureReport(
            request_reference="", subject_digest="d", scope=Scope.FULL,
            clusters_split=[("c-1", 1)],
        )
        assert "became 1 separate entity" in report.summary()
        report.clusters_split = [("c-1", 3)]
        assert "became 3 separate entities" in report.summary()
