"""Tests for golden record assembly.

The interesting assertions are the ones where "most recent wins" gives the
wrong answer, because that is the rule this module exists to replace.
"""

from __future__ import annotations

import random
from datetime import datetime, timezone

import pytest

from signallake.core.survivorship import (
    CONTEST_MARGIN,
    DEFAULT,
    DOMAIN,
    EMAIL,
    NAME,
    TITLE,
    Candidate,
    Weights,
    assemble,
    decide_field,
    default_completeness,
    review_queue,
)


def utc(year: int, month: int, day: int = 1) -> datetime:
    return datetime(year, month, day, tzinfo=timezone.utc)


NOW = utc(2026, 12)


# --------------------------------------------------------------------------
# Weights
# --------------------------------------------------------------------------


class TestWeights:
    def test_all_zero_weights_are_rejected(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            Weights()

    def test_negative_weights_are_rejected(self) -> None:
        with pytest.raises(ValueError, match="negative"):
            Weights(recency=1.0, trust=-0.5)

    def test_describe_lists_only_the_signals_in_play(self) -> None:
        described = NAME.describe()
        assert "completeness" in described
        assert "recency" not in described      # weight is zero for names

    def test_describe_reports_the_weight_alongside_each_signal(self) -> None:
        assert Weights(recency=0.6, trust=0.4).describe() == (
            "recency 0.60, trust 0.40"
        )


# --------------------------------------------------------------------------
# Completeness
# --------------------------------------------------------------------------


class TestCompleteness:
    def test_a_full_given_name_beats_an_initial_by_more_than_its_length(self) -> None:
        full = default_completeness("Priyanka Raghunathan")
        initial = default_completeness("P. Raghunathan")
        assert full > initial
        # The gap exceeds the raw character difference: an initial is barely
        # information, and a length-only measure would understate that.
        assert full - initial > len("Priyanka") - len("P.")

    def test_empty_values_score_zero(self) -> None:
        assert default_completeness("") == 0.0
        assert default_completeness(None) == 0.0
        assert default_completeness("   ") == 0.0


# --------------------------------------------------------------------------
# Per-field policy: the four cases that justify the whole design
# --------------------------------------------------------------------------


class TestTitleFollowsRecency:
    def test_a_promotion_overtakes_a_more_trusted_stale_title(self) -> None:
        decision = decide_field(
            "title",
            [
                Candidate.build("Director", "sec_filing", trust=0.8,
                                observed_at=utc(2024, 6)),
                Candidate.build("CFO", "newsroom", trust=0.6,
                                observed_at=utc(2026, 11)),
            ],
            as_of=NOW,
        )
        assert decision.value == "CFO"
        assert decision.weights == TITLE


class TestNameResistsRegression:
    def test_a_fresh_initial_does_not_overwrite_a_full_name(self) -> None:
        # The failure mode a recency rule produces: every refresh makes the
        # record slightly worse, and nobody notices for months.
        decision = decide_field(
            "full_name",
            [
                Candidate.build("Priyanka Raghunathan", "sec_filing", trust=0.6,
                                observed_at=utc(2024, 1)),
                Candidate.build("P. Raghunathan", "web_crawl", trust=0.6,
                                observed_at=utc(2026, 11)),
            ],
            as_of=NOW,
        )
        assert decision.value == "Priyanka Raghunathan"
        assert not decision.is_contested

    def test_recency_carries_no_weight_for_names(self) -> None:
        assert NAME.recency == 0.0


class TestEmailFollowsVerification:
    def test_a_verified_old_address_beats_a_fresh_unverified_one(self) -> None:
        decision = decide_field(
            "email",
            [
                Candidate.build("p.raghunathan@acme.com", "bounce_check",
                                trust=0.5, verified=True, observed_at=utc(2024, 3)),
                Candidate.build("priyanka@acme.com", "pattern_guess",
                                trust=0.5, observed_at=utc(2026, 11)),
            ],
            as_of=NOW,
        )
        assert decision.value == "p.raghunathan@acme.com"
        assert decision.signals is not None
        assert decision.signals.verified == 1.0
        assert decision.weights == EMAIL


class TestDomainFollowsConsensus:
    def test_three_agreeing_sources_outweigh_one_fresher_dissent(self) -> None:
        decision = decide_field(
            "company_domain",
            [
                Candidate.build("acme.com", "crm", trust=0.5,
                                observed_at=utc(2026, 1)),
                Candidate.build("acme.com", "careers_page", trust=0.5,
                                observed_at=utc(2026, 1)),
                Candidate.build("acme.com", "signature_parse", trust=0.5,
                                observed_at=utc(2026, 1)),
                Candidate.build("acme-corp.com", "web_crawl", trust=0.5,
                                observed_at=utc(2026, 6)),
            ],
            as_of=NOW,
        )
        assert decision.value == "acme.com"
        assert decision.weights == DOMAIN

    def test_but_a_fresh_lone_dissent_is_still_flagged_not_buried(self) -> None:
        # Consensus wins, and correctly — but one fresh dissent against three
        # older agreements could also be a real rebrand. The margin is narrow,
        # so the field goes to review rather than shipping as settled.
        decision = decide_field(
            "company_domain",
            [
                Candidate.build("acme.com", "crm", trust=0.5,
                                observed_at=utc(2026, 1)),
                Candidate.build("acme.com", "careers_page", trust=0.5,
                                observed_at=utc(2026, 1)),
                Candidate.build("acme.com", "signature_parse", trust=0.5,
                                observed_at=utc(2026, 1)),
                Candidate.build("acme-corp.com", "web_crawl", trust=0.5,
                                observed_at=utc(2026, 6)),
            ],
            as_of=NOW,
        )
        assert decision.is_contested
        assert decision.runner_up is not None
        assert decision.runner_up.candidate.value == "acme-corp.com"

    def test_consensus_is_weighted_by_trust_not_counted_by_head(self) -> None:
        # Three scrapes of one aggregator must not outvote the filing.
        decision = decide_field(
            "company_domain",
            [
                Candidate.build("acme.com", "sec_filing", trust=1.0,
                                observed_at=utc(2026, 1)),
                Candidate.build("acme-holdings.com", "aggregator_a", trust=0.1,
                                observed_at=utc(2026, 1)),
                Candidate.build("acme-holdings.com", "aggregator_b", trust=0.1,
                                observed_at=utc(2026, 1)),
                Candidate.build("acme-holdings.com", "aggregator_c", trust=0.1,
                                observed_at=utc(2026, 1)),
            ],
            as_of=NOW,
        )
        assert decision.value == "acme.com"


# --------------------------------------------------------------------------
# Temporal eligibility
# --------------------------------------------------------------------------


class TestValidityGate:
    def test_an_expired_fact_cannot_win_however_trusted_its_source(self) -> None:
        decision = decide_field(
            "employer",
            [
                Candidate.build("Acme", "sec_filing", trust=1.0,
                                observed_at=utc(2024, 1),
                                valid_from=utc(2020, 1), valid_to=utc(2026, 3)),
                Candidate.build("Globex", "newsroom", trust=0.4,
                                observed_at=utc(2026, 4), valid_from=utc(2026, 3)),
            ],
            as_of=NOW,
        )
        assert decision.value == "Globex"
        reasons = [r.reason for r in decision.rejected]
        assert any("not valid at" in r for r in reasons)

    def test_an_expired_fact_still_wins_when_asked_as_of_its_own_period(self) -> None:
        candidates = [
            Candidate.build("Acme", "sec_filing", trust=1.0,
                            observed_at=utc(2024, 1),
                            valid_from=utc(2020, 1), valid_to=utc(2026, 3)),
            Candidate.build("Globex", "newsroom", trust=0.4,
                            observed_at=utc(2026, 4), valid_from=utc(2026, 3)),
        ]
        decision = decide_field("employer", candidates, as_of=utc(2025, 1))
        assert decision.value == "Acme"

    def test_every_candidate_expired_leaves_the_field_unsourced(self) -> None:
        decision = decide_field(
            "employer",
            [
                Candidate.build("Acme", "crm", valid_to=utc(2026, 3)),
            ],
            as_of=NOW,
        )
        assert decision.is_unsourced
        assert decision.value is None
        assert "no value survived" in decision.explain()


# --------------------------------------------------------------------------
# Empty and missing values
# --------------------------------------------------------------------------


class TestEmptyValues:
    def test_blank_candidates_are_rejected_before_scoring(self) -> None:
        decision = decide_field(
            "title",
            [
                Candidate.build("", "crm", trust=1.0, observed_at=utc(2026, 11)),
                Candidate.build("   ", "crm2", trust=1.0, observed_at=utc(2026, 11)),
                Candidate.build("CFO", "newsroom", trust=0.2,
                                observed_at=utc(2024, 1)),
            ],
            as_of=NOW,
        )
        assert decision.value == "CFO"
        assert sum(1 for r in decision.rejected if r.reason == "value is empty") == 2

    def test_no_candidates_at_all(self) -> None:
        decision = decide_field("title", [], as_of=NOW)
        assert decision.is_unsourced
        assert decision.considered == 0
        assert not decision.is_contested


# --------------------------------------------------------------------------
# Contest detection
# --------------------------------------------------------------------------


class TestContest:
    def test_a_near_tie_on_different_values_is_contested(self) -> None:
        decision = decide_field(
            "title",
            [
                Candidate.build("VP Finance", "crm", trust=0.5,
                                observed_at=utc(2026, 10)),
                Candidate.build("VP Operations", "linkedin_like", trust=0.5,
                                observed_at=utc(2026, 10)),
            ],
            as_of=NOW,
        )
        assert decision.is_contested
        assert decision.merit - decision.runner_up.merit <= CONTEST_MARGIN

    def test_a_near_tie_on_the_same_value_is_not_contested(self) -> None:
        # Two sources agreeing is the opposite of a problem. Flagging it would
        # bury the real contests in noise.
        decision = decide_field(
            "title",
            [
                Candidate.build("CFO", "crm", trust=0.5, observed_at=utc(2026, 10)),
                Candidate.build("cfo", "newsroom", trust=0.5,
                                observed_at=utc(2026, 10)),
            ],
            as_of=NOW,
        )
        assert not decision.is_contested

    def test_a_clear_winner_is_not_contested(self) -> None:
        decision = decide_field(
            "title",
            [
                Candidate.build("CFO", "sec_filing", trust=1.0,
                                observed_at=utc(2026, 11)),
                Candidate.build("Intern", "scraped_forum", trust=0.05,
                                observed_at=utc(2019, 1)),
            ],
            as_of=NOW,
        )
        assert not decision.is_contested

    def test_a_single_candidate_is_never_contested(self) -> None:
        decision = decide_field(
            "title", [Candidate.build("CFO", "crm")], as_of=NOW
        )
        assert decision.runner_up is None
        assert not decision.is_contested

    def test_unanimous_candidates_leave_no_disagreement_to_examine(self) -> None:
        decision = decide_field(
            "company_domain",
            [
                Candidate.build("acme.com", s, trust=0.5, observed_at=utc(2026, 10))
                for s in ("crm", "careers_page", "signature_parse")
            ],
            as_of=NOW,
        )
        assert decision.runner_up is None
        assert not decision.is_contested

    def test_the_runner_up_is_the_leading_dissent_not_second_place(self) -> None:
        # Three sources agree and one disagrees. Second place by raw merit is
        # another agreeing row, so taking it would hide the dissent entirely
        # and the field would ship as settled.
        decision = decide_field(
            "company_domain",
            [
                Candidate.build("acme.com", "crm", trust=0.5,
                                observed_at=utc(2026, 1)),
                Candidate.build("acme.com", "careers_page", trust=0.5,
                                observed_at=utc(2026, 1)),
                Candidate.build("acme.com", "signature_parse", trust=0.5,
                                observed_at=utc(2026, 1)),
                Candidate.build("acme-corp.com", "web_crawl", trust=0.5,
                                observed_at=utc(2026, 6)),
            ],
            as_of=NOW,
        )
        assert decision.value == "acme.com"
        assert decision.runner_up is not None
        assert decision.runner_up.candidate.value == "acme-corp.com"
        # And it sits below two agreeing rows on raw merit, which is exactly
        # why second place was the wrong slot to read.
        agreeing = [
            r for r in decision.rejected
            if r.candidate.value == "acme.com" and r.merit is not None
        ]
        assert len(agreeing) == 2
        assert all(r.merit > decision.runner_up.merit for r in agreeing)


# --------------------------------------------------------------------------
# Determinism
# --------------------------------------------------------------------------


class TestDeterminism:
    @staticmethod
    def _tied() -> list[Candidate]:
        # Identical on every weighted signal, so only the tiebreak separates
        # them. Value order and source order deliberately disagree.
        return [
            Candidate.build("Zeta", "alpha_source", trust=0.5,
                            observed_at=utc(2026, 5)),
            Candidate.build("Alpha", "beta_source", trust=0.5,
                            observed_at=utc(2026, 5)),
        ]

    def test_ties_break_on_source_name_not_input_order(self) -> None:
        candidates = self._tied()
        forwards = decide_field("nickname", candidates, as_of=NOW)
        backwards = decide_field("nickname", list(reversed(candidates)), as_of=NOW)
        assert forwards.value == backwards.value == "Zeta"
        assert forwards.winner.source == "alpha_source"

    def test_shuffling_the_input_never_changes_the_winner(self) -> None:
        # A golden record that flips between runs makes every downstream
        # run-over-run delta meaningless.
        candidates = self._tied()
        rng = random.Random(7)
        for _ in range(25):
            shuffled = candidates[:]
            rng.shuffle(shuffled)
            assert decide_field("nickname", shuffled, as_of=NOW).value == "Zeta"


# --------------------------------------------------------------------------
# Recency normalisation
# --------------------------------------------------------------------------


class TestRecencyNormalisation:
    def test_one_batch_of_identical_timestamps_does_not_penalise_everyone(self) -> None:
        # If recency cannot discriminate it must not deduct. Scoring them all
        # at zero would turn the recency weight into a flat tax and let the
        # remaining signals decide on a shrunken scale.
        decision = decide_field(
            "title",
            [
                Candidate.build("CFO", "a", trust=0.9, observed_at=utc(2026, 5)),
                Candidate.build("VP", "b", trust=0.3, observed_at=utc(2026, 5)),
            ],
            as_of=NOW,
        )
        assert decision.signals is not None
        assert decision.signals.recency == 1.0
        assert decision.value == "CFO"

    def test_a_single_candidate_scores_full_recency(self) -> None:
        decision = decide_field(
            "title",
            [Candidate.build("CFO", "a", trust=1.0, observed_at=utc(1999, 1))],
            as_of=NOW,
        )
        assert decision.signals is not None
        assert decision.signals.recency == 1.0
        assert decision.merit == pytest.approx(1.0)


# --------------------------------------------------------------------------
# Provenance
# --------------------------------------------------------------------------


class TestProvenance:
    @staticmethod
    def _decision():
        return decide_field(
            "title",
            [
                Candidate.build("CFO", "newsroom", trust=0.6,
                                observed_at=utc(2026, 11)),
                Candidate.build("Director", "sec_filing", trust=0.8,
                                observed_at=utc(2024, 6)),
                Candidate.build("", "empty_crm", trust=0.9),
            ],
            as_of=NOW,
        )

    def test_losers_are_kept_with_their_merit(self) -> None:
        decision = self._decision()
        lower = [r for r in decision.rejected if r.reason == "lower merit"]
        assert [r.candidate.source for r in lower] == ["sec_filing"]
        assert lower[0].merit is not None

    def test_sources_include_losers_for_erasure_fan_out(self) -> None:
        # Removing a source means revisiting every field it touched, not only
        # the ones it won.
        decision = self._decision()
        assert decision.sources == ["empty_crm", "newsroom", "sec_filing"]

    def test_explain_names_the_winner_the_policy_and_the_dissent(self) -> None:
        text = self._decision().explain()
        assert "newsroom" in text
        assert "recency" in text          # the policy line
        assert "leading disagreement" in text
        assert "rejected sec_filing" in text

    def test_explain_shouts_when_a_field_is_contested(self) -> None:
        # The flag has to be visible in the artefact a human reads, not only
        # on the object a caller can inspect.
        decision = decide_field(
            "title",
            [
                Candidate.build("VP Finance", "crm", trust=0.5,
                                observed_at=utc(2026, 10)),
                Candidate.build("VP Operations", "scrape", trust=0.5,
                                observed_at=utc(2026, 10)),
            ],
            as_of=NOW,
        )
        assert decision.is_contested
        assert "CONTESTED" in decision.explain()

    def test_a_record_with_a_contested_field_says_so_in_its_header(self) -> None:
        record = assemble(
            "ent-003",
            {"title": [
                Candidate.build("VP Finance", "crm", trust=0.5,
                                observed_at=utc(2026, 10)),
                Candidate.build("VP Operations", "scrape", trust=0.5,
                                observed_at=utc(2026, 10)),
            ]},
            as_of=NOW,
        )
        header = record.explain().splitlines()[0]
        assert "contested: title" in header

    def test_a_custom_completeness_measure_that_scores_everything_zero(self) -> None:
        # A caller can supply any measure. One that discriminates nothing must
        # fall through to the other signals rather than dividing by its peak.
        decision = decide_field(
            "full_name",
            [
                Candidate.build("Priyanka Raghunathan", "a", trust=0.9),
                Candidate.build("P. Raghunathan", "b", trust=0.2),
            ],
            as_of=NOW,
            completeness=lambda value: 0.0,
        )
        assert decision.signals is not None
        assert decision.signals.completeness == 0.0
        assert decision.value == "Priyanka Raghunathan"      # decided on trust

    def test_a_default_policy_field_says_so(self) -> None:
        decision = decide_field(
            "favourite_colour", [Candidate.build("blue", "crm")], as_of=NOW
        )
        assert decision.weights == DEFAULT
        assert decision.policy_is_default

    def test_a_field_with_a_considered_policy_does_not(self) -> None:
        decision = decide_field("title", [Candidate.build("CFO", "crm")], as_of=NOW)
        assert not decision.policy_is_default


# --------------------------------------------------------------------------
# Whole records
# --------------------------------------------------------------------------


class TestAssemble:
    @staticmethod
    def _record():
        return assemble(
            "ent-001",
            {
                "full_name": [
                    Candidate.build("Priyanka Raghunathan", "sec_filing",
                                    trust=0.9, observed_at=utc(2024, 1)),
                    Candidate.build("P. Raghunathan", "web_crawl",
                                    trust=0.4, observed_at=utc(2026, 11)),
                ],
                "title": [
                    Candidate.build("Director", "sec_filing", trust=0.9,
                                    observed_at=utc(2024, 1)),
                    Candidate.build("CFO", "newsroom", trust=0.7,
                                    observed_at=utc(2026, 11)),
                ],
                "email": [
                    Candidate.build("p.raghunathan@acme.com", "bounce_check",
                                    trust=0.8, verified=True,
                                    observed_at=utc(2025, 2)),
                ],
                "phone": [],
            },
            as_of=NOW,
        )

    def test_each_field_resolves_under_its_own_policy(self) -> None:
        record = self._record()
        assert record.get("full_name") == "Priyanka Raghunathan"   # completeness
        assert record.get("title") == "CFO"                        # recency
        assert record.get("email") == "p.raghunathan@acme.com"     # verification

    def test_a_field_with_no_candidates_is_unsourced_not_absent(self) -> None:
        # Silently dropping the key would make a missing phone number
        # indistinguishable from a field nobody asked for.
        record = self._record()
        assert record.unsourced_fields == ["phone"]
        assert record.get("phone") is None
        assert record.get("phone", "unknown") == "unknown"

    def test_contributing_sources_maps_sources_to_the_fields_they_touched(self) -> None:
        record = self._record()
        contributions = record.contributing_sources()
        assert contributions["sec_filing"] == ["full_name", "title"]
        assert contributions["bounce_check"] == ["email"]

    def test_record_level_sources_is_the_union(self) -> None:
        record = self._record()
        assert record.sources == [
            "bounce_check", "newsroom", "sec_filing", "web_crawl"
        ]

    def test_mean_merit_ignores_unsourced_fields(self) -> None:
        record = self._record()
        sourced = [d.merit for n, d in record.fields.items() if n != "phone"]
        assert record.mean_merit == pytest.approx(sum(sourced) / len(sourced))

    def test_as_row_carries_the_value_source_and_merit_per_field(self) -> None:
        row = self._record().as_row()
        assert row["Entity"] == "ent-001"
        assert row["title"] == "CFO"
        assert row["title__source"] == "newsroom"
        assert isinstance(row["title__merit"], float)
        assert row["phone__source"] == ""

    def test_explain_covers_the_whole_record(self) -> None:
        text = self._record().explain()
        assert "ent-001" in text
        assert "mean merit" in text
        for name in ("full_name", "title", "email", "phone"):
            assert name in text

    def test_a_policy_override_changes_the_outcome(self) -> None:
        candidates = {
            "full_name": [
                Candidate.build("Priyanka Raghunathan", "sec_filing", trust=0.6,
                                observed_at=utc(2024, 1)),
                Candidate.build("P. Raghunathan", "web_crawl", trust=0.6,
                                observed_at=utc(2026, 11)),
            ]
        }
        default = assemble("e", candidates, as_of=NOW)
        overridden = assemble(
            "e", candidates, policies={"full_name": Weights(recency=1.0)}, as_of=NOW
        )
        assert default.get("full_name") == "Priyanka Raghunathan"
        assert overridden.get("full_name") == "P. Raghunathan"


# --------------------------------------------------------------------------
# Review queue
# --------------------------------------------------------------------------


class TestReviewQueue:
    def test_narrower_margins_come_first(self) -> None:
        close = assemble(
            "ent-close",
            {"title": [
                Candidate.build("VP Finance", "a", trust=0.50,
                                observed_at=utc(2026, 10)),
                Candidate.build("VP Operations", "b", trust=0.50,
                                observed_at=utc(2026, 10)),
            ]},
            as_of=NOW,
        )
        wider = assemble(
            "ent-wider",
            {"title": [
                Candidate.build("VP Finance", "a", trust=0.55,
                                observed_at=utc(2026, 10)),
                Candidate.build("VP Operations", "b", trust=0.45,
                                observed_at=utc(2026, 10)),
            ]},
            as_of=NOW,
        )
        assert close.needs_review and wider.needs_review

        rows = review_queue([wider, close])
        assert [r["Entity"] for r in rows] == ["ent-close", "ent-wider"]
        assert rows[0]["Margin"] <= rows[1]["Margin"]

    def test_the_queue_names_both_answers_and_both_sources(self) -> None:
        record = assemble(
            "ent-001",
            {"title": [
                Candidate.build("VP Finance", "crm", trust=0.5,
                                observed_at=utc(2026, 10)),
                Candidate.build("VP Operations", "scrape", trust=0.5,
                                observed_at=utc(2026, 10)),
            ]},
            as_of=NOW,
        )
        row = review_queue([record])[0]
        assert {row["Chosen"], row["Alternative"]} == {"VP Finance", "VP Operations"}
        assert {row["Chosen source"], row["Alternative source"]} == {"crm", "scrape"}

    def test_settled_records_produce_no_queue(self) -> None:
        record = assemble(
            "ent-002",
            {"title": [
                Candidate.build("CFO", "sec_filing", trust=1.0,
                                observed_at=utc(2026, 11)),
                Candidate.build("Intern", "forum", trust=0.05,
                                observed_at=utc(2018, 1)),
            ]},
            as_of=NOW,
        )
        assert not record.needs_review
        assert review_queue([record]) == []
