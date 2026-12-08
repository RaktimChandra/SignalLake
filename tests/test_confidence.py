"""Tests for confidence decay and the refresh queue.

The assertions that matter are the ones about *corroboration*: that a source
repeating itself buys nothing, and that a second independent source buys a
lot. Those two properties are the difference between a confidence model and
a timestamp.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from signallake.core.confidence import (
    BRISK,
    DEFAULT_THRESHOLDS,
    FAST,
    IMMUTABLE,
    MAX_CONFIDENCE,
    MODERATE,
    SLOW,
    VERIFIED_TRUST,
    Band,
    Belief,
    DecayProfile,
    Observation,
    Thresholds,
    coverage,
    decay_for,
    importance_for,
    refresh_queue,
)


def utc(year: int, month: int, day: int = 1) -> datetime:
    return datetime(year, month, day, tzinfo=timezone.utc)


NOW = utc(2026, 12)


def belief(
    field_name: str = "title",
    value: str = "CFO",
    *,
    entity_id: str = "ent-001",
    observations: list[Observation] | None = None,
) -> Belief:
    made = Belief(entity_id=entity_id, field_name=field_name, value=value)
    for observation in observations or []:
        made.observe(observation)
    return made


# --------------------------------------------------------------------------
# Decay profiles
# --------------------------------------------------------------------------


class TestDecayProfile:
    def test_a_non_positive_half_life_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            DecayProfile(0.0, "nonsense")
        with pytest.raises(ValueError, match="positive"):
            DecayProfile(-30.0, "nonsense")

    def test_one_half_life_halves_the_force(self) -> None:
        assert BRISK.weight_at(BRISK.half_life_days) == pytest.approx(0.5)
        assert BRISK.weight_at(2 * BRISK.half_life_days) == pytest.approx(0.25)

    def test_a_fresh_observation_keeps_all_of_its_force(self) -> None:
        assert BRISK.weight_at(0.0) == 1.0

    def test_negative_age_does_not_amplify(self) -> None:
        # Clock skew between sources is normal; it must not manufacture
        # confidence above what the source actually offered.
        assert BRISK.weight_at(-500.0) == 1.0

    def test_the_profiles_are_ordered_as_their_names_claim(self) -> None:
        half_lives = [
            FAST.half_life_days, BRISK.half_life_days,
            MODERATE.half_life_days, SLOW.half_life_days,
            IMMUTABLE.half_life_days,
        ]
        assert half_lives == sorted(half_lives)

    def test_fields_map_to_sensible_profiles(self) -> None:
        # A work email dies with the job; a family name does not.
        assert decay_for("email") is FAST
        assert decay_for("title") is BRISK
        assert decay_for("family_name") is IMMUTABLE

    def test_an_unknown_field_gets_the_moderate_default(self) -> None:
        assert decay_for("favourite_colour") is MODERATE

    def test_an_explicit_profile_overrides_the_field_default(self) -> None:
        made = Belief("e", "title", "CFO", profile=IMMUTABLE)
        assert made.decay is IMMUTABLE


# --------------------------------------------------------------------------
# Observations
# --------------------------------------------------------------------------


class TestObservation:
    def test_verification_raises_trust_to_the_verified_floor(self) -> None:
        observation = Observation.build("bounce_check", trust=0.3, verified=True)
        assert observation.trust == VERIFIED_TRUST

    def test_verification_never_lowers_an_already_higher_trust(self) -> None:
        observation = Observation.build("sec_filing", trust=0.99, verified=True)
        assert observation.trust == 0.99

    def test_verification_stops_short_of_certainty(self) -> None:
        # A mail server accepting a message proves deliverability, not that
        # the person still reads the mailbox.
        assert VERIFIED_TRUST < 1.0

    def test_trust_is_clamped_rather_than_rejected(self) -> None:
        assert Observation.build("a", trust=5.0).trust == 1.0
        assert Observation.build("b", trust=-2.0).trust == 0.0

    def test_age_never_goes_negative(self) -> None:
        future = Observation.build("a", observed_at=utc(2030, 1))
        assert future.age_days(NOW) == 0.0


# --------------------------------------------------------------------------
# Corroboration — the heart of the module
# --------------------------------------------------------------------------


class TestCorroboration:
    def test_one_source_gives_its_decayed_trust_and_no_more(self) -> None:
        made = belief(observations=[
            Observation.build("crm", trust=0.6, observed_at=NOW),
        ])
        assert made.confidence_at(NOW) == pytest.approx(0.6)

    def test_a_second_independent_source_lifts_confidence_sharply(self) -> None:
        one = belief(observations=[
            Observation.build("crm", trust=0.6, observed_at=NOW),
        ])
        two = belief(observations=[
            Observation.build("crm", trust=0.6, observed_at=NOW),
            Observation.build("careers_page", trust=0.6, observed_at=NOW),
        ])
        # Noisy-OR: 1 - 0.4*0.4 = 0.84
        assert two.confidence_at(NOW) == pytest.approx(0.84)
        assert two.confidence_at(NOW) - one.confidence_at(NOW) > 0.2

    def test_returns_diminish_with_each_further_source(self) -> None:
        gains = []
        made = belief()
        previous = 0.0
        for index in range(5):
            made.observe(
                Observation.build(f"source_{index}", trust=0.6, observed_at=NOW)
            )
            current = made.confidence_at(NOW)
            gains.append(current - previous)
            previous = current
        assert gains == sorted(gains, reverse=True)
        assert gains[0] > gains[-1] * 10

    def test_confidence_never_reaches_certainty(self) -> None:
        # With fifty agreeing sources the product of doubts underflows
        # float64 to zero and the arithmetic alone reports 1.000. It must
        # not: the subject can change job the morning after every source
        # agreed, and printing 1.00 is a promise the inputs cannot keep.
        made = belief()
        for index in range(50):
            made.observe(
                Observation.build(f"source_{index}", trust=0.9, observed_at=NOW)
            )
        assert made.confidence_at(NOW) == MAX_CONFIDENCE
        assert made.confidence_at(NOW) < 1.0

    def test_the_ceiling_does_not_flatten_ordinary_corroboration(self) -> None:
        # The cap must bite only at the far end; three or four sources should
        # still be distinguishable from each other.
        made = belief()
        readings = []
        for index in range(4):
            made.observe(
                Observation.build(f"source_{index}", trust=0.6, observed_at=NOW)
            )
            readings.append(made.confidence_at(NOW))
        assert len(set(readings)) == 4
        assert max(readings) < MAX_CONFIDENCE

    def test_the_same_source_seen_twice_adds_nothing(self) -> None:
        # The failure this module exists to prevent: a stuck crawler running
        # hourly must not read as a continuously verified fact.
        made = belief(observations=[
            Observation.build("crm", trust=0.6, observed_at=utc(2026, 11)),
        ])
        before = made.confidence_at(NOW)
        for _ in range(20):
            made.observe(
                Observation.build("crm", trust=0.6, observed_at=utc(2026, 11))
            )
        assert made.confidence_at(NOW) == pytest.approx(before)
        assert made.distinct_sources == ["crm"]

    def test_a_fresher_sighting_from_a_known_source_replaces_the_old_one(self) -> None:
        made = belief(observations=[
            Observation.build("crm", trust=0.6, observed_at=utc(2024, 1)),
        ])
        stale = made.confidence_at(NOW)
        made.observe(Observation.build("crm", trust=0.6, observed_at=NOW))
        assert made.confidence_at(NOW) > stale
        assert len(made.observations) == 1

    def test_an_older_sighting_does_not_overwrite_a_fresher_one(self) -> None:
        # Backfills and replays arrive out of order. One must not age a
        # belief that newer evidence already supports.
        made = belief(observations=[
            Observation.build("crm", trust=0.6, observed_at=NOW),
        ])
        fresh = made.confidence_at(NOW)
        made.observe(Observation.build("crm", trust=0.6, observed_at=utc(2020, 1)))
        assert made.confidence_at(NOW) == pytest.approx(fresh)

    def test_a_belief_with_no_evidence_has_no_confidence(self) -> None:
        made = belief()
        assert made.confidence_at(NOW) == 0.0
        assert made.assess(as_of=NOW).band is Band.EXPIRED
        assert not made.assess(as_of=NOW).is_servable

    def test_a_zero_trust_source_contributes_nothing(self) -> None:
        made = belief(observations=[
            Observation.build("junk", trust=0.0, observed_at=NOW),
        ])
        assert made.confidence_at(NOW) == 0.0


# --------------------------------------------------------------------------
# Decay over time
# --------------------------------------------------------------------------


class TestDecayOverTime:
    def test_evidence_fades_on_its_own_clock_per_source(self) -> None:
        # One fresh corroboration holds the value up while the other fades.
        made = belief(observations=[
            Observation.build("old_crm", trust=0.8, observed_at=utc(2021, 1)),
            Observation.build("fresh_feed", trust=0.5, observed_at=NOW),
        ])
        old_force = made.observations[0].force_at(NOW, made.decay)
        fresh_force = made.observations[1].force_at(NOW, made.decay)
        assert old_force < 0.1 < fresh_force

    def test_a_title_decays_much_faster_than_a_family_name(self) -> None:
        observed = [Observation.build("crm", trust=0.9, observed_at=utc(2023, 12))]
        title = belief("title", observations=list(observed))
        surname = belief("family_name", observations=list(observed))
        assert title.confidence_at(NOW) < surname.confidence_at(NOW)
        assert surname.confidence_at(NOW) > 0.85      # barely moved in 3 years

    def test_confidence_is_monotonically_decreasing_without_new_evidence(self) -> None:
        made = belief(observations=[
            Observation.build("crm", trust=0.9, observed_at=NOW),
            Observation.build("feed", trust=0.7, observed_at=utc(2026, 6)),
        ])
        readings = [
            made.confidence_at(NOW + timedelta(days=days))
            for days in range(0, 2000, 100)
        ]
        assert readings == sorted(readings, reverse=True)


# --------------------------------------------------------------------------
# Bands
# --------------------------------------------------------------------------


class TestThresholds:
    def test_thresholds_must_descend(self) -> None:
        with pytest.raises(ValueError, match="descend"):
            Thresholds(fresh_at=0.4, adequate_at=0.6, stale_at=0.2)

    def test_thresholds_must_sit_inside_zero_and_one(self) -> None:
        with pytest.raises(ValueError, match="between"):
            Thresholds(fresh_at=1.5)

    def test_each_band_covers_its_range(self) -> None:
        t = DEFAULT_THRESHOLDS
        assert t.band(0.95) is Band.FRESH
        assert t.band(0.75) is Band.FRESH         # inclusive at the boundary
        assert t.band(0.60) is Band.ADEQUATE
        assert t.band(0.30) is Band.STALE
        assert t.band(0.10) is Band.EXPIRED

    def test_the_serve_line_sits_at_the_stale_boundary(self) -> None:
        # The point of a band called "stale" is that it stops shipping.
        assert DEFAULT_THRESHOLDS.serve_at == DEFAULT_THRESHOLDS.adequate_at


# --------------------------------------------------------------------------
# days_until
# --------------------------------------------------------------------------


class TestDaysUntil:
    def test_it_finds_the_crossing_point(self) -> None:
        made = belief(observations=[
            Observation.build("crm", trust=0.8, observed_at=NOW),
        ])
        days = made.days_until(0.4, as_of=NOW)
        assert days is not None
        # 0.8 * 2^(-d/450) = 0.4  →  d = 450
        assert days == pytest.approx(450.0, abs=1.0)

    def test_an_already_stale_belief_crosses_in_zero_days(self) -> None:
        made = belief(observations=[
            Observation.build("crm", trust=0.3, observed_at=NOW),
        ])
        assert made.days_until(0.5, as_of=NOW) == 0.0

    def test_a_belief_that_will_not_cross_within_the_horizon_returns_none(self) -> None:
        made = belief("family_name", "Raghunathan", observations=[
            Observation.build("sec_filing", trust=0.95, observed_at=NOW),
        ])
        assert made.days_until(0.5, as_of=NOW, horizon_days=365.0) is None

    def test_bisection_agrees_with_direct_evaluation(self) -> None:
        made = belief(observations=[
            Observation.build("a", trust=0.9, observed_at=NOW),
            Observation.build("b", trust=0.7, observed_at=utc(2025, 6)),
        ])
        days = made.days_until(0.5, as_of=NOW)
        assert days is not None
        at_crossing = made.confidence_at(NOW + timedelta(days=days))
        assert at_crossing == pytest.approx(0.5, abs=1e-6)


# --------------------------------------------------------------------------
# Assessment
# --------------------------------------------------------------------------


class TestAssessment:
    def test_a_fresh_well_sourced_belief_is_servable(self) -> None:
        assessment = belief(observations=[
            Observation.build("crm", trust=0.7, observed_at=NOW),
            Observation.build("careers_page", trust=0.7, observed_at=NOW),
        ]).assess(as_of=NOW)
        assert assessment.band is Band.FRESH
        assert assessment.is_servable
        assert assessment.deficit == 0.0

    def test_a_decayed_belief_falls_below_the_serve_line(self) -> None:
        assessment = belief(observations=[
            Observation.build("crm", trust=0.6, observed_at=utc(2021, 1)),
        ]).assess(as_of=NOW)
        assert not assessment.is_servable
        assert assessment.deficit > 0
        assert "BELOW SERVE LINE" in assessment.explain()

    def test_explain_shows_each_source_with_its_decayed_force(self) -> None:
        text = belief(observations=[
            Observation.build("crm", trust=0.6, observed_at=utc(2025, 1)),
            Observation.build("bounce_check", trust=0.4, verified=True,
                              observed_at=NOW),
        ]).assess(as_of=NOW).explain()
        assert "crm" in text and "bounce_check" in text
        assert "verified" in text
        assert "force" in text
        assert "2 source(s)" in text

    def test_explain_warns_a_servable_belief_that_is_about_to_cross(self) -> None:
        text = belief(observations=[
            Observation.build("crm", trust=0.55, observed_at=utc(2026, 11)),
        ]).assess(as_of=NOW).explain()
        assert "crosses the serve line in" in text

    def test_as_row_reports_the_band_and_source_count(self) -> None:
        row = belief(observations=[
            Observation.build("crm", trust=0.7, observed_at=NOW),
        ]).assess(as_of=NOW).as_row()
        assert row["Field"] == "title"
        assert row["Band"] == "adequate"
        assert row["Sources"] == 1
        assert row["Servable"] == "Yes"
        assert row["Half-life"] == "brisk"

    def test_as_row_leaves_days_blank_when_there_is_no_crossing(self) -> None:
        # A verified family name will not fall below the serve line inside
        # the 20-year horizon, so there is no date to report and the column
        # stays empty rather than inventing one.
        row = belief("family_name", "Raghunathan", observations=[
            Observation.build("sec_filing", trust=0.95, observed_at=NOW),
        ]).assess(as_of=NOW).as_row()
        assert row["Days to stale"] == ""

    def test_an_unsourced_belief_reports_cleanly(self) -> None:
        assessment = belief().assess(as_of=NOW)
        text = assessment.explain()
        assert "0 source(s)" in text
        assert "none" in text


# --------------------------------------------------------------------------
# Priority
# --------------------------------------------------------------------------


class TestPriority:
    def test_importance_ranks_email_above_a_given_name(self) -> None:
        assert importance_for("email") > importance_for("given_name")

    def test_an_unknown_field_gets_the_default_importance(self) -> None:
        assert importance_for("favourite_colour") == pytest.approx(0.40)

    def test_a_comfortable_belief_has_no_priority_at_all(self) -> None:
        assessment = belief("family_name", "Raghunathan", observations=[
            Observation.build("sec_filing", trust=0.95, observed_at=NOW),
        ]).assess(as_of=NOW)
        assert assessment.priority == 0.0

    def test_a_belief_below_the_line_outranks_one_merely_approaching_it(self) -> None:
        below = belief("title", observations=[
            Observation.build("crm", trust=0.6, observed_at=utc(2021, 1)),
        ]).assess(as_of=NOW)
        approaching = belief("title", observations=[
            Observation.build("crm", trust=0.55, observed_at=utc(2026, 11)),
        ]).assess(as_of=NOW)
        assert approaching.is_servable
        assert below.priority > approaching.priority > 0

    def test_a_belief_about_to_cross_is_ranked_before_it_does(self) -> None:
        # The predictive half. Ranking only on current confidence means every
        # queued record is already shipping wrong.
        approaching = belief("email", observations=[
            Observation.build("crm", trust=0.62, observed_at=utc(2026, 11)),
        ]).assess(as_of=NOW)
        assert approaching.is_servable
        assert approaching.days_until_stale is not None
        assert approaching.days_until_stale < 90        # inside the pay-off window
        assert approaching.priority > 0

    def test_importance_separates_two_equally_stale_fields(self) -> None:
        observed = [Observation.build("crm", trust=0.6, observed_at=utc(2024, 1))]
        email = belief("email", "a@b.com", observations=list(observed))
        surname = belief("family_name", "Smith", observations=list(observed))
        assert (
            email.assess(as_of=NOW).priority
            > surname.assess(as_of=NOW).priority
        )


# --------------------------------------------------------------------------
# The refresh queue
# --------------------------------------------------------------------------


class TestRefreshQueue:
    @staticmethod
    def _population() -> list[Belief]:
        return [
            # Badly stale and important.
            belief("email", "p@acme.com", entity_id="e1", observations=[
                Observation.build("pattern_guess", trust=0.4,
                                  observed_at=utc(2022, 1)),
            ]),
            # Stale but a low-value field.
            belief("given_name", "Priyanka", entity_id="e2", observations=[
                Observation.build("crm", trust=0.3, observed_at=utc(2016, 1)),
            ]),
            # Perfectly healthy: should not appear at all.
            belief("title", "CFO", entity_id="e3", observations=[
                Observation.build("sec_filing", trust=0.9, observed_at=NOW),
                Observation.build("newsroom", trust=0.8, observed_at=NOW),
            ]),
        ]

    def test_healthy_beliefs_are_dropped_not_ranked_last(self) -> None:
        # A queue nobody can finish is a queue nobody reads.
        plan = refresh_queue(self._population(), as_of=NOW)
        assert "e3" not in [a.belief.entity_id for a in plan.items]

    def test_the_most_costly_staleness_comes_first(self) -> None:
        plan = refresh_queue(self._population(), as_of=NOW)
        assert plan.items[0].belief.field_name == "email"

    def test_a_budget_truncates_and_reports_what_was_left(self) -> None:
        plan = refresh_queue(self._population(), as_of=NOW, budget=1)
        assert plan.covered == 1
        assert plan.skipped == 1
        assert "left out of a budget of 1" in plan.summary()

    def test_a_budget_larger_than_the_queue_skips_nothing(self) -> None:
        plan = refresh_queue(self._population(), as_of=NOW, budget=99)
        assert plan.skipped == 0

    def test_rows_carry_a_rank_and_the_priority_behind_it(self) -> None:
        rows = refresh_queue(self._population(), as_of=NOW).as_rows()
        assert [r["Rank"] for r in rows] == list(range(1, len(rows) + 1))
        assert rows[0]["Priority"] >= rows[-1]["Priority"]

    def test_a_healthy_population_queues_nothing(self) -> None:
        plan = refresh_queue(
            [belief("title", "CFO", observations=[
                Observation.build("sec_filing", trust=0.9, observed_at=NOW),
                Observation.build("newsroom", trust=0.8, observed_at=NOW),
            ])],
            as_of=NOW,
        )
        assert plan.items == []
        assert plan.summary() == "Nothing needs refreshing."

    def test_the_ordering_is_deterministic_for_equal_priorities(self) -> None:
        observed = [Observation.build("crm", trust=0.3, observed_at=utc(2020, 1))]
        population = [
            belief("title", "A", entity_id=f"e{n}", observations=list(observed))
            for n in (3, 1, 2)
        ]
        plan = refresh_queue(population, as_of=NOW)
        assert [a.belief.entity_id for a in plan.items] == ["e1", "e2", "e3"]


# --------------------------------------------------------------------------
# Coverage reporting
# --------------------------------------------------------------------------


class TestCoverage:
    def test_bands_are_counted_rather_than_averaged(self) -> None:
        # An average hides the shape: half-fresh-half-expired averages to the
        # same number as uniformly adequate, and only one is sellable.
        population = [
            belief("title", entity_id="e1", observations=[
                Observation.build("a", trust=0.9, observed_at=NOW),
                Observation.build("b", trust=0.9, observed_at=NOW),
            ]),
            belief("title", entity_id="e2", observations=[
                Observation.build("a", trust=0.6, observed_at=utc(2021, 1)),
            ]),
            belief("title", entity_id="e3"),
        ]
        report = coverage(population, as_of=NOW)
        assert report["total"] == 3
        assert report["fresh"] == 1
        assert report["expired"] == 2 - report["stale"]
        assert report["servable"] == 1
        assert report["servable_share"] == pytest.approx(1 / 3, abs=1e-4)

    def test_an_empty_population_does_not_divide_by_zero(self) -> None:
        report = coverage([], as_of=NOW)
        assert report["total"] == 0
        assert report["servable_share"] == 0.0

    def test_every_band_appears_in_the_report_even_at_zero(self) -> None:
        report = coverage(
            [belief("title", observations=[
                Observation.build("a", trust=0.9, observed_at=NOW),
            ])],
            as_of=NOW,
        )
        for band in Band:
            assert band.value in report
