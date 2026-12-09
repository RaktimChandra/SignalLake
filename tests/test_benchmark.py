"""Tests for the labelled evaluation.

Two things need guarding. The metric itself, because a benchmark that
flatters is worse than none — and the calibration fixes the benchmark
forced, because every one of them was a false merge and false merges are the
failure that loses accounts.
"""

from __future__ import annotations

import pytest

from signallake.core.blocking import ContactRecord
from signallake.core.scoring import Agreement, score_pair
from signallake.eval.benchmark import (
    PRECISION_FLOOR,
    RECALL_FLOOR,
    Benchmark,
    meets_bar,
    score,
    truth_pairs,
)
from signallake.eval.run import (
    demonstrate_erasure,
    evaluate,
    key_by_record_id,
    main,
)
from signallake.io.store import MemoryStore, Tables
from signallake.eval.seed import (
    ALL_CASES,
    CASE_DESCRIPTIONS,
    expected_entities,
    records,
    source_rows,
    summary_rows,
    truth,
)
from signallake.layers.aliases import harmonise


def rec(seed) -> ContactRecord:
    return ContactRecord.build(
        seed.key, source="seed", **harmonise(seed.fields)
    )


def pair_in(case: str, left: str, right: str):
    members = {r.key: rec(r) for r in ALL_CASES[case]}
    return score_pair(members[left], members[right])


# --------------------------------------------------------------------------
# The dataset
# --------------------------------------------------------------------------


class TestSeedDataset:
    def test_every_case_has_a_description(self) -> None:
        assert set(ALL_CASES) == set(CASE_DESCRIPTIONS)

    def test_record_keys_are_unique(self) -> None:
        keys = [r.key for r in records()]
        assert len(keys) == len(set(keys))

    def test_the_labels_never_reach_the_matcher(self) -> None:
        # A matcher that can see the answer is not being tested.
        for row in source_rows():
            assert "case" not in row
            assert "person" not in row
            assert "key" not in row

    def test_every_case_is_either_a_merge_or_a_split_trap(self) -> None:
        for case, members in ALL_CASES.items():
            people = {r.person for r in members}
            assert people, f"case {case} labels nobody"
            if len(members) > 1:
                # Either they are the same person (must merge) or they are
                # not (must not). A case where that is unclear is a case the
                # benchmark cannot judge.
                assert len(people) in (1, len(members)) or case in {"I", "L"}

    def test_the_summary_table_describes_every_case(self) -> None:
        rows = summary_rows()
        assert len(rows) == len(ALL_CASES)
        assert all(row["What it plants"] for row in rows)

    def test_expected_entities_counts_distinct_people(self) -> None:
        assert expected_entities() == len(set(truth().values()))


# --------------------------------------------------------------------------
# The metric
# --------------------------------------------------------------------------


class TestMetric:
    def test_truth_pairs_are_the_within_person_pairs(self) -> None:
        pairs = truth_pairs({"a": "p1", "b": "p1", "c": "p2"})
        assert pairs == {("a", "b")}

    def test_a_perfect_result_scores_one(self) -> None:
        result = score([["a", "b"], ["c"]], {"a": "p1", "b": "p1", "c": "p2"})
        assert result.precision == 1.0
        assert result.recall == 1.0
        assert result.mistakes == []
        assert "resolved as intended" in result.summary()

    def test_a_false_merge_costs_precision_only(self) -> None:
        result = score([["a", "b"]], {"a": "p1", "b": "p2"})
        assert result.precision == 0.0
        assert result.recall == 1.0
        assert [m.kind for m in result.mistakes] == ["false_merge"]
        assert "FALSE MERGES" in result.summary()

    def test_a_missed_merge_costs_recall_only(self) -> None:
        result = score([["a"], ["b"]], {"a": "p1", "b": "p1"})
        assert result.precision == 1.0
        assert result.recall == 0.0
        assert [m.kind for m in result.mistakes] == ["missed_merge"]

    def test_quarantined_records_are_excluded_rather_than_punished(self) -> None:
        # Without this, a contract working correctly costs recall, and the
        # quarantine is reported as its own number instead.
        labels = {"a": "p1", "b": "p1", "c": "p1"}
        result = score([["a", "b"]], labels, scored_keys=["a", "b"])
        assert result.recall == 1.0
        assert result.records_quarantined == 1

    def test_a_generator_of_groups_is_counted_correctly(self) -> None:
        # The body reads the groups twice. A generator scored its pairs and
        # then reported zero entities found.
        labels = {"a": "p1", "b": "p1"}
        result = score((g for g in [["a", "b"]]), labels)
        assert result.entities_found == 1
        assert result.true_positives == 1

    def test_mistakes_name_the_case_that_planted_them(self) -> None:
        # So a regression reads as "trap C broke", not as a number moving.
        result = score([["c1", "c2"]], {"c1": "x", "c2": "y"})
        assert result.mistakes[0].case == "C"
        assert "father and son" in result.mistakes[0].as_row()["What it planted"]


class TestMetricReporting:
    def test_a_missed_merge_is_named_in_the_summary(self) -> None:
        result = score([["a1"], ["a2"]], {"a1": "p1", "a2": "p1"})
        assert "duplicates left for one person" in result.summary()

    def test_failed_cases_are_listed_for_triage(self) -> None:
        result = score([["b1", "b2"]], {"b1": "x", "b2": "y"})
        assert result.cases_failed == ["B"]

    def test_the_score_row_carries_both_metrics_separately(self) -> None:
        # Never averaged away: they are different business failures costing
        # different things.
        row = score([["a", "b"]], {"a": "p1", "b": "p2"}).as_row()
        assert row["Precision"] == 0.0
        assert row["Recall"] == 1.0
        assert row["False merges"] == 1

    def test_the_mistake_table_is_readable_without_the_objects(self) -> None:
        rows = score([["c1", "c2"]], {"c1": "x", "c2": "y"}).mistake_rows()
        assert rows[0]["Kind"] == "false_merge"
        assert rows[0]["Records"] == "c1 ~ c2"

    def test_recall_below_the_floor_is_reported_with_its_misses(self) -> None:
        labels = {f"r{n}": "p1" for n in range(5)}
        clear, problems = meets_bar(score([[k] for k in labels], labels))
        assert not clear
        assert any("recall" in problem for problem in problems)


class TestThresholds:
    def test_the_bars_are_asymmetric_on_purpose(self) -> None:
        # A false merge sends one person's details out under another's name
        # and loses accounts; a missed merge leaves a duplicate.
        assert PRECISION_FLOOR > RECALL_FLOOR

    def test_a_vacuous_score_never_clears_the_bar(self) -> None:
        # With nothing scored, precision and recall are both vacuously 1.0,
        # so an empty run would otherwise report a perfect score. A benchmark
        # that passes on an empty run actively conceals the failure.
        empty = score([], {"a": "p1", "b": "p1"}, scored_keys=[])
        assert empty.precision == 1.0 and empty.recall == 1.0
        clear, problems = meets_bar(empty)
        assert not clear
        assert "vacuous" in problems[0]

    def test_a_single_false_merge_fails_the_bar(self) -> None:
        clear, problems = meets_bar(score([["a", "b"]], {"a": "p1", "b": "p2"}))
        assert not clear
        assert "precision" in problems[0]

    def test_a_clean_result_clears_the_bar(self) -> None:
        clear, problems = meets_bar(
            score([["a", "b"]], {"a": "p1", "b": "p1"})
        )
        assert clear and problems == []


# --------------------------------------------------------------------------
# What the benchmark forced — one test per calibration fix
# --------------------------------------------------------------------------


class TestCalibrationFixes:
    def test_the_employer_is_one_signal_not_two(self) -> None:
        # employer_domain and company_name are the same fact measured twice,
        # and Fellegi-Sunter assumes the features are independent. Adding
        # both gave +16.6 bits for agreeing on an employer, which on its own
        # nearly cleared the merge bar: any two colleagues were most of the
        # way to being one person before any personal evidence was weighed.
        scored = pair_in("B", "b1", "b2")
        company = next(f for f in scored.features if f.feature == "company_name")
        assert company.agreement is Agreement.NOT_COMPARABLE
        assert "weigh one fact twice" in company.note

    def test_company_name_is_still_consulted_when_no_domain_is_known(
        self
    ) -> None:
        # A fallback hierarchy, not a deletion: the weaker signal speaks when
        # the stronger one cannot.
        left = ContactRecord.build("x", company_name="Summit Foods")
        right = ContactRecord.build("y", company_name="Summit Foods")
        scored = score_pair(left, right)
        company = next(f for f in scored.features if f.feature == "company_name")
        assert company.agreement is Agreement.EXACT

    def test_a_generational_suffix_survives_normalisation(self) -> None:
        # It was being discarded as a post-nominal alongside "PhD", so a
        # father and son normalised to the same name.
        members = {r.key: rec(r) for r in ALL_CASES["C"]}
        assert members["c1"].name.suffix == "SR"
        assert members["c2"].name.suffix == "JR"

    def test_a_father_and_son_are_held_for_review_not_merged(self) -> None:
        scored = pair_in("C", "c1", "c2")
        assert scored.is_vetoed
        assert "generational" in scored.vetoes[0]

    def test_two_colleagues_sharing_a_surname_are_vetoed(self) -> None:
        for case, left, right in [("B", "b1", "b2"), ("G", "g1", "g2")]:
            scored = pair_in(case, left, right)
            assert scored.is_vetoed, f"case {case} was not vetoed"
            assert "given names" in " ".join(scored.vetoes)

    def test_a_diminutive_or_initial_is_never_vetoed(self) -> None:
        # The veto must not fire on the forms that legitimately differ.
        assert not pair_in("A", "a1", "a2").is_vetoed
        assert not pair_in("L", "l1", "l2").is_vetoed

    def test_email_similarity_is_measured_on_the_local_part(self) -> None:
        # The domain is two thirds of a typical address, so fuzzy-matching
        # the whole string mostly measures whether two people work at the
        # same company — already covered by employer_domain.
        scored = pair_in("G", "g1", "g2")
        email = next(f for f in scored.features if f.feature == "email")
        assert email.agreement is not Agreement.EXACT

    def test_the_same_mailbox_at_two_employers_reads_as_near_not_exact(
        self
    ) -> None:
        # Suggestive of a job change, not proof of one.
        left = ContactRecord.build("x", email="lena.fischer@acme.com")
        right = ContactRecord.build("y", email="lena.fischer@globex.com")
        email = next(
            f for f in score_pair(left, right).features if f.feature == "email"
        )
        assert email.agreement is Agreement.NEAR

    def test_a_full_name_match_alone_is_thin_evidence(self) -> None:
        # Two people can share a full name. Counting given_name and
        # family_name as two corroborations let an exact name match with no
        # email, phone or shared employer auto-merge.
        left = ContactRecord.build("x", full_name="Amara Diallo")
        right = ContactRecord.build("y", full_name="Amara Diallo")
        scored = score_pair(left, right)
        assert scored.agreeing_groups == ["name"]
        assert scored.evidence_is_thin

    def test_a_name_plus_one_other_kind_of_evidence_is_not_thin(self) -> None:
        left = ContactRecord.build("x", full_name="Amara Diallo",
                                   phone="+16465550188")
        right = ContactRecord.build("y", full_name="Amara Diallo",
                                    phone="+1 646 555 0188")
        scored = score_pair(left, right)
        assert scored.agreeing_groups == ["name", "phone"]
        assert not scored.evidence_is_thin


# --------------------------------------------------------------------------
# The end-to-end run
# --------------------------------------------------------------------------


class TestEvaluation:
    @staticmethod
    @pytest.fixture(scope="class")
    def result():
        return evaluate()

    def test_the_labels_can_be_traced_through_the_layers(self) -> None:
        # Derived by replaying the two deterministic id functions rather than
        # smuggling a label column through, so the evaluation measures the
        # same pipeline that runs in production.
        mapping = key_by_record_id()
        assert len(mapping) == len(records())
        assert all(key.startswith("s-") for key in mapping)

    def test_the_run_completes(self, result) -> None:
        assert result.report.completed

    def test_precision_is_perfect_on_the_seeded_set(self, result) -> None:
        # The bar this project holds itself to. A regression here means a
        # planted trap broke, and the summary names which.
        assert result.benchmark.precision == 1.0, result.benchmark.summary()
        assert result.benchmark.false_merges == []

    def test_recall_clears_its_floor(self, result) -> None:
        assert result.benchmark.recall >= RECALL_FLOOR, (
            result.benchmark.summary()
        )

    def test_the_thresholds_are_met(self, result) -> None:
        assert result.passed, result.summary()

    def test_the_unmatchable_rows_are_quarantined_not_resolved(
        self, result
    ) -> None:
        assert result.unresolved == ["n1", "n2"]
        assert result.benchmark.records_quarantined == 2

    def test_each_merge_trap_produced_one_entity(self, result) -> None:
        groups = {tuple(group) for group in result.entity_groups}
        assert ("a1", "a2") in groups          # name must not regress
        assert ("d1", "d2") in groups          # job change, linked by phone
        assert ("i1", "i2") in groups          # exact shared mailbox
        assert ("k1", "k2") in groups          # contested title, one person
        assert ("l1", "l2", "l3") in groups    # the bridge chain
        assert ("m1", "m2", "m3") in groups    # rebrand against a typo

    def test_each_split_trap_stayed_apart(self, result) -> None:
        merged = {
            frozenset({left, right})
            for group in result.entity_groups
            for left in group for right in group if left != right
        }
        must_not_merge = [
            ("b1", "b2"), ("c1", "c2"), ("e1", "e2"), ("f1", "f2"),
            ("g1", "g2"), ("i2", "i3"), ("h1", "h2"),
        ]
        for left, right in must_not_merge:
            assert frozenset({left, right}) not in merged, (
                f"{left} and {right} should not have merged"
            )

    def test_the_switchboard_colleagues_all_stay_separate(self, result) -> None:
        # Eight people behind one phone: 28 pairs for union-find to fuse.
        for group in result.entity_groups:
            switchboard = [key for key in group if key.startswith("h")]
            assert len(switchboard) <= 1, group

    def test_the_stale_record_reaches_the_refresh_queue(self, result) -> None:
        assert result.report.gold is not None
        assert result.report.gold.refresh

    def test_the_contested_title_reaches_the_review_queue(self, result) -> None:
        assert result.report.gold is not None
        assert any(row["Field"] == "title" for row in result.report.gold.review)

    def test_the_summary_states_the_verdict(self, result) -> None:
        text = result.summary()
        assert "Precision" in text
        assert "Thresholds: MET" in text


class TestErasureDemonstration:
    """Case L exists for one claim: that erasure propagates through
    resolution. Demonstrated on the same dataset everything else is measured
    on, because a headline claim shown only in a unit test is a claim about
    a unit test."""

    @staticmethod
    @pytest.fixture(scope="class")
    def demo():
        return demonstrate_erasure(evaluate())

    def test_only_the_bridge_record_is_removed(self, demo) -> None:
        # Each of l2's identifiers is unique to it. An earlier version shared
        # l1's address, so the erasure took both rows and the split never
        # happened — the demonstration quietly measured nothing.
        assert demo["records_removed"] == 1
        assert demo["raw_rows_removed"] == 1

    def test_removing_it_splits_the_entity(self, demo) -> None:
        # The whole point: nothing else connects l1 to l3, so leaving the
        # entity merged would assert a person for whom no evidence remains.
        assert demo["entities_after"] == demo["entities_before"] + 1
        assert demo["clusters_split"]

    def test_the_golden_fields_it_touched_are_flagged(self, demo) -> None:
        assert demo["golden_fields_rewritten"] > 0

    def test_the_bitemporal_history_is_purged(self, demo) -> None:
        assert demo["history_rows_removed"] > 0

    def test_a_verifiable_certificate_is_sealed(self, demo) -> None:
        assert demo["certificate_sealed"] == 1
        assert demo["chain_intact"]

    def test_the_subject_value_never_appears_in_the_report(self, demo) -> None:
        assert "diallo" not in demo["summary"].lower()
        assert demo["subject_digest"].endswith("…")

    def test_it_declines_rather_than_crashing_with_nothing_published(
        self
    ) -> None:
        empty = evaluate(store=MemoryStore())
        empty.pipeline.store.drop(Tables.GOLD)
        assert "skipped" in demonstrate_erasure(empty)


class TestEntryPoint:
    def test_main_exits_zero_when_the_thresholds_are_met(self, capsys) -> None:
        assert main() == 0
        printed = capsys.readouterr().out
        assert "Thresholds: MET" in printed
        assert "Erasure demonstration" in printed
