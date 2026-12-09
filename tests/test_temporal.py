"""Tests for the bitemporal model.

The behaviour worth pinning here is not "does the dataclass hold four
timestamps". It is: when a correction arrives late, does the platform still
know what it used to believe, and can it say how long it was wrong.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from signallake.core.temporal import (
    DAWN,
    FOREVER,
    BitemporalLog,
    BitemporalRow,
    Interval,
    as_instant,
    corrections,
    timeline,
)


def utc(year: int, month: int, day: int) -> datetime:
    return datetime(year, month, day, tzinfo=timezone.utc)


# --------------------------------------------------------------------------
# as_instant
# --------------------------------------------------------------------------


class TestAsInstant:
    def test_none_falls_back_to_the_default(self) -> None:
        assert as_instant(None, default=DAWN) == DAWN

    def test_blank_string_falls_back_to_the_default(self) -> None:
        assert as_instant("   ", default=FOREVER) == FOREVER

    def test_unparseable_string_falls_back_rather_than_raising(self) -> None:
        # Source extracts carry junk. A single bad date should not stop a run.
        assert as_instant("not a date", default=DAWN) == DAWN

    def test_naive_datetime_is_read_as_utc(self) -> None:
        # Deliberately naive: the point of the test is that a source
        # extract without an offset is read as UTC rather than rejected.
        got = as_instant(datetime(2026, 3, 1), default=DAWN)  # noqa: DTZ001
        assert got == utc(2026, 3, 1)
        assert got.tzinfo is timezone.utc

    def test_aware_datetime_is_left_alone(self) -> None:
        given = utc(2026, 3, 1)
        assert as_instant(given, default=DAWN) is given

    def test_date_becomes_midnight_utc(self) -> None:
        assert as_instant(utc(2026, 3, 1).date(), default=DAWN) == utc(2026, 3, 1)

    def test_iso_string_with_z_suffix(self) -> None:
        assert as_instant("2026-03-01T00:00:00Z", default=DAWN) == utc(2026, 3, 1)

    def test_plain_iso_date_string(self) -> None:
        assert as_instant("2026-03-01", default=DAWN) == utc(2026, 3, 1)


# --------------------------------------------------------------------------
# Interval
# --------------------------------------------------------------------------


class TestInterval:
    def test_end_before_start_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="ends"):
            Interval(utc(2026, 3, 1), utc(2026, 1, 1))

    def test_equal_start_and_end_is_empty_not_invalid(self) -> None:
        # A fact recorded and corrected in the same instant. Meaningful, and
        # skippable, but not an error.
        zero = Interval(utc(2026, 3, 1), utc(2026, 3, 1))
        assert zero.is_empty
        assert not zero.contains(utc(2026, 3, 1))

    def test_half_open_includes_the_start_and_excludes_the_end(self) -> None:
        period = Interval(utc(2026, 3, 1), utc(2026, 4, 1))
        assert period.contains(utc(2026, 3, 1))
        assert period.contains(utc(2026, 3, 31))
        assert not period.contains(utc(2026, 4, 1))

    def test_adjacent_periods_share_no_instant(self) -> None:
        # The reason for half-open intervals: no instant belongs to two rows.
        first = Interval(utc(2026, 1, 1), utc(2026, 4, 1))
        second = Interval(utc(2026, 4, 1), utc(2026, 7, 1))
        boundary = utc(2026, 4, 1)
        assert [first.contains(boundary), second.contains(boundary)] == [False, True]
        assert first.meets(second)
        assert not first.overlaps(second)

    def test_overlap_and_intersection(self) -> None:
        left = Interval(utc(2026, 1, 1), utc(2026, 6, 1))
        right = Interval(utc(2026, 4, 1), utc(2026, 9, 1))
        assert left.overlaps(right)
        assert left.intersection(right) == Interval(utc(2026, 4, 1), utc(2026, 6, 1))

    def test_intersection_of_disjoint_periods_is_none(self) -> None:
        left = Interval(utc(2026, 1, 1), utc(2026, 3, 1))
        right = Interval(utc(2026, 6, 1), utc(2026, 9, 1))
        assert left.intersection(right) is None

    def test_open_ended_by_default(self) -> None:
        assert Interval(utc(2026, 1, 1)).is_open_ended

    def test_closing_before_the_start_is_rejected(self) -> None:
        period = Interval(utc(2026, 6, 1))
        with pytest.raises(ValueError, match="before"):
            period.close_at(utc(2026, 1, 1))

    def test_str_shows_an_infinity_marker_for_open_ends(self) -> None:
        assert str(Interval(utc(2026, 1, 1))) == "[2026-01-01, ∞)"
        assert (
            str(Interval(utc(2026, 1, 1), utc(2026, 4, 1)))
            == "[2026-01-01, 2026-04-01)"
        )


# --------------------------------------------------------------------------
# The two axes
# --------------------------------------------------------------------------


class TestTwoAxes:
    def test_a_plain_assertion_is_the_current_belief(self) -> None:
        log = BitemporalLog()
        log.assert_value(
            "priya:title", "CFO",
            valid_from=utc(2026, 3, 1), recorded_at=utc(2026, 4, 2),
            source="press release",
        )
        current = log.current("priya:title")
        assert current is not None
        assert current.value == "CFO"
        assert current.is_current_belief
        assert current.detection_lag is None

    def test_a_new_value_closes_the_old_belief_in_system_time_only(self) -> None:
        log = BitemporalLog()
        log.assert_value(
            "priya:title", "CFO",
            valid_from=utc(2026, 3, 1), recorded_at=utc(2026, 4, 2),
        )
        log.assert_value(
            "priya:title", "CEO",
            valid_from=utc(2026, 11, 1), recorded_at=utc(2026, 11, 20),
        )

        history = log.history("priya:title")
        assert [r.value for r in history] == ["CFO", "CEO"]

        superseded = history[0]
        # Closed in system time...
        assert superseded.system.end == utc(2026, 11, 20)
        # ...but its valid time is untouched. We did not claim she was never CFO.
        assert superseded.valid.start == utc(2026, 3, 1)
        assert superseded.valid.is_open_ended

    def test_re_asserting_the_same_fact_changes_nothing(self) -> None:
        log = BitemporalLog()
        first = log.assert_value(
            "acme:domain", "acme.com",
            valid_from=utc(2026, 1, 1), recorded_at=utc(2026, 1, 1),
        )
        again = log.assert_value(
            "acme:domain", "acme.com",
            valid_from=utc(2026, 1, 1), recorded_at=utc(2026, 5, 5),
        )
        # Idempotent: a re-crawl that finds the same fact must not churn history.
        assert again is first
        assert len(log.rows) == 1

    def test_keys_do_not_interfere(self) -> None:
        log = BitemporalLog()
        log.assert_value("priya:title", "CFO", recorded_at=utc(2026, 1, 1))
        log.assert_value("priya:email", "p@acme.com", recorded_at=utc(2026, 1, 1))
        log.assert_value("priya:title", "CEO", recorded_at=utc(2026, 6, 1))

        assert log.current("priya:email").value == "p@acme.com"
        assert log.current("priya:email").is_current_belief
        assert log.current("priya:title").value == "CEO"
        assert sorted(log.keys()) == ["priya:email", "priya:title"]


# --------------------------------------------------------------------------
# The late-arriving correction — the case the whole module exists for
# --------------------------------------------------------------------------


class TestLateCorrection:
    """She left in September. We found out in November.

    Three questions must all be answerable afterwards.
    """

    @staticmethod
    def _log() -> BitemporalLog:
        log = BitemporalLog()
        log.assert_value(
            "priya:title", "CFO",
            valid_from=utc(2026, 3, 1), recorded_at=utc(2026, 4, 2),
            source="press release",
        )
        log.correct_validity(
            "priya:title",
            valid_to=utc(2026, 9, 1), recorded_at=utc(2026, 11, 12),
        )
        return log

    def test_who_was_cfo_in_june_asks_valid_time(self) -> None:
        log = self._log()
        row = log.as_of("priya:title", valid_at=utc(2026, 6, 1))
        assert row is not None and row.value == "CFO"

    def test_she_is_not_cfo_in_october_on_todays_understanding(self) -> None:
        log = self._log()
        assert log.as_of("priya:title", valid_at=utc(2026, 10, 1)) is None

    def test_but_in_october_we_believed_she_was(self) -> None:
        # System time reconstructs the belief we were actually selling.
        log = self._log()
        row = log.as_of(
            "priya:title", valid_at=utc(2026, 10, 1), known_at=utc(2026, 10, 1)
        )
        assert row is not None and row.value == "CFO"

    def test_the_old_belief_is_closed_not_deleted(self) -> None:
        log = self._log()
        history = log.history("priya:title")
        assert len(history) == 2
        stale, corrected = history
        assert stale.valid.is_open_ended          # what we used to think
        assert stale.system.end == utc(2026, 11, 12)
        assert corrected.valid.end == utc(2026, 9, 1)
        assert corrected.is_current_belief

    def test_we_served_stale_data_for_seventy_two_days(self) -> None:
        # The lag lives on the row that carries the correction, because that
        # is the only row holding both dates: she left on 1 Sep, we wrote it
        # down on 12 Nov.
        log = self._log()
        corrected = log.current("priya:title")
        assert corrected is not None
        assert corrected.detection_lag == (utc(2026, 11, 12) - utc(2026, 9, 1)).days
        assert corrected.detection_lag == 72

    def test_the_superseded_row_claims_no_lag_of_its_own(self) -> None:
        # Its valid interval is open-ended, so on its own terms it was never
        # wrong. Attributing the gap here would double-count it.
        log = self._log()
        stale = log.history("priya:title")[0]
        assert stale.detection_lag is None

    def test_source_and_confidence_carry_through_a_correction(self) -> None:
        log = self._log()
        assert log.current("priya:title").source == "press release"

    def test_correcting_an_unknown_key_is_a_no_op(self) -> None:
        log = BitemporalLog()
        assert log.correct_validity("nobody", valid_to=utc(2026, 1, 1)) is None
        assert log.rows == []

    def test_knowing_an_end_date_in_advance_is_not_a_lag(self) -> None:
        # An announced departure: we recorded in January that she leaves in
        # September. Early, not late. Counting it would overstate the error
        # rate on exactly the facts we got right.
        row = BitemporalRow(
            key="k", value="v",
            valid=Interval(utc(2026, 1, 1), utc(2026, 9, 1)),
            system=Interval(utc(2026, 1, 1)),
        )
        assert row.detection_lag is None


# --------------------------------------------------------------------------
# Views
# --------------------------------------------------------------------------


class TestViews:
    def test_as_of_defaults_to_the_current_view(self) -> None:
        log = BitemporalLog()
        log.assert_value("k", "v", valid_from=utc(2020, 1, 1))
        row = log.as_of("k")
        assert row is not None and row.value == "v"

    def test_as_of_before_anything_was_recorded_is_empty(self) -> None:
        log = BitemporalLog()
        log.assert_value("k", "v", recorded_at=utc(2026, 6, 1))
        assert log.as_of("k", known_at=utc(2026, 1, 1)) is None

    def test_a_zero_width_belief_is_never_reported_as_held(self) -> None:
        log = BitemporalLog()
        log.assert_value("k", "first", recorded_at=utc(2026, 6, 1))
        log.assert_value("k", "second", recorded_at=utc(2026, 6, 1))
        # Both writes landed on the same instant, so the first was never
        # actually believed for any measurable period.
        row = log.as_of("k", known_at=utc(2026, 6, 1))
        assert row is not None and row.value == "second"

    def test_timeline_renders_both_axes(self) -> None:
        log = BitemporalLog()
        log.assert_value(
            "priya:title", "CFO",
            valid_from=utc(2026, 3, 1), recorded_at=utc(2026, 4, 2),
        )
        log.correct_validity(
            "priya:title", valid_to=utc(2026, 9, 1), recorded_at=utc(2026, 11, 12)
        )
        rows = timeline(log, "priya:title")
        assert [r["Current belief"] for r in rows] == ["", "Yes"]
        assert rows[0]["Days stale"] == ""
        assert rows[1]["Days stale"] == 72

    def test_corrections_report_is_ordered_by_how_wrong_we_were(self) -> None:
        log = BitemporalLog()
        for key, left, found in [
            ("a:title", utc(2026, 1, 1), utc(2026, 2, 1)),     # 31 days
            ("b:title", utc(2026, 1, 1), utc(2026, 7, 1)),     # 181 days
            ("c:title", utc(2026, 1, 1), utc(2026, 3, 1)),     # 59 days
        ]:
            log.assert_value(key, "Director", recorded_at=utc(2025, 6, 1))
            log.correct_validity(key, valid_to=left, recorded_at=found)

        report = corrections(log)
        assert [r["Key"] for r in report] == ["b:title", "c:title", "a:title"]
        assert report[0]["Days stale"] == 181

    def test_corrections_report_is_empty_when_nothing_was_wrong(self) -> None:
        log = BitemporalLog()
        log.assert_value("k", "v", recorded_at=utc(2026, 1, 1))
        assert corrections(log) == []


# --------------------------------------------------------------------------
# Erasure
# --------------------------------------------------------------------------


class TestPurge:
    def test_purge_removes_every_row_for_one_key_only(self) -> None:
        log = BitemporalLog()
        log.assert_value("priya:title", "CFO", recorded_at=utc(2026, 1, 1))
        log.assert_value("priya:title", "CEO", recorded_at=utc(2026, 6, 1))
        log.assert_value("sam:title", "VP", recorded_at=utc(2026, 1, 1))

        assert log.purge("priya:title") == 2
        assert log.keys() == ["sam:title"]
        assert log.current("priya:title") is None

    def test_purging_an_absent_key_removes_nothing(self) -> None:
        log = BitemporalLog()
        log.assert_value("sam:title", "VP", recorded_at=utc(2026, 1, 1))
        assert log.purge("nobody") == 0
        assert len(log.rows) == 1
