"""Bitemporal intervals.

Two independent time axes, and keeping them apart is the difference between a
platform that can answer a dispute and one that cannot.

**Valid time** — when a fact was true in the world. Priya was CFO from March
to November.

**System time** — when we believed it. We recorded her as CFO on 2 April, and
only learned on 20 November that she had left in September.

The pair answers three questions a single timestamp cannot:

- *Who was CFO in June?*  → filter valid time.
- *Who did we tell customers was CFO in June?*  → filter system time.
- *When did we find out we were wrong, and for how long were we wrong?*
  → the gap between them.

That third question is the one that matters commercially. A B2B data vendor
sells accuracy, and "we were wrong for 72 days" is a fact about the product
that single-timestamp storage physically cannot reconstruct.

The implementation detail that makes this work: **nothing is ever deleted or
overwritten.** A correction closes the old row in system time and opens a new
one. The old row remains queryable forever as "what we used to believe", which
is exactly what an audit asks for.

Intervals are half-open — `[start, end)` — throughout. Closed intervals make
adjacent periods either overlap by one instant or leave a one-instant hole,
and both bugs are miserable to find. With half-open, `end` of one period is
`start` of the next, and no instant belongs to two rows.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timezone
from typing import Any, TypeVar

# The open end of an interval. A sentinel rather than None because it sorts
# and compares naturally, which keeps every interval comparison free of null
# handling — the usual source of off-by-one-row bugs in temporal code.
FOREVER = datetime(9999, 12, 31, tzinfo=timezone.utc)
DAWN = datetime(1900, 1, 1, tzinfo=timezone.utc)


def as_instant(value: datetime | date | str | None, *, default: datetime) -> datetime:
    """Coerce to a timezone-aware UTC instant.

    Naive datetimes are assumed UTC rather than rejected: source extracts
    rarely carry an offset, and refusing them would mean no temporal data at
    all. The assumption is documented here and made once, rather than
    scattered through every comparison.
    """
    if value is None:
        return default
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day, tzinfo=timezone.utc)

    text = str(value).strip()
    if not text:
        return default
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return default
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


@dataclass(frozen=True, order=True)
class Interval:
    """A half-open period, `[start, end)`."""

    start: datetime
    end: datetime = FOREVER

    def __post_init__(self) -> None:
        if self.end < self.start:
            raise ValueError(
                f"interval ends ({self.end.isoformat()}) before it starts "
                f"({self.start.isoformat()})"
            )

    @property
    def is_open_ended(self) -> bool:
        return self.end >= FOREVER

    @property
    def is_empty(self) -> bool:
        """An interval covering no instant at all.

        Possible and meaningful: a fact recorded and corrected in the same
        instant leaves a zero-width system-time row, which should be skipped
        rather than reported as a belief anyone ever held.
        """
        return self.start == self.end

    def contains(self, instant: datetime) -> bool:
        """Half-open: the start instant is inside, the end instant is not."""
        return self.start <= instant < self.end

    def overlaps(self, other: "Interval") -> bool:
        return self.start < other.end and other.start < self.end

    def meets(self, other: "Interval") -> bool:
        """True when this interval ends exactly where the other begins."""
        return self.end == other.start

    def intersection(self, other: "Interval") -> "Interval | None":
        if not self.overlaps(other):
            return None
        return Interval(max(self.start, other.start), min(self.end, other.end))

    def close_at(self, instant: datetime) -> "Interval":
        """Close an open interval, refusing to close it before it opened."""
        if instant < self.start:
            raise ValueError(
                f"cannot close an interval at {instant.isoformat()}, before "
                f"its start of {self.start.isoformat()}"
            )
        return Interval(self.start, instant)

    def __str__(self) -> str:
        end = "∞" if self.is_open_ended else self.end.date().isoformat()
        return f"[{self.start.date().isoformat()}, {end})"


@dataclass(frozen=True)
class BitemporalRow:
    """One assertion, placed on both time axes.

    `key` identifies the thing being asserted about — an entity id plus a
    field name. `value` is what was asserted.
    """

    key: str
    value: Any
    valid: Interval
    system: Interval
    source: str = ""
    confidence: float = 1.0

    @property
    def is_current_belief(self) -> bool:
        """True when this is what we believe now, right or wrong."""
        return self.system.is_open_ended

    def was_believed_at(self, instant: datetime) -> bool:
        return self.system.contains(instant)

    def was_true_at(self, instant: datetime) -> bool:
        return self.valid.contains(instant)

    @property
    def detection_lag(self) -> int | None:
        """Days between the fact expiring and us writing down that it had.

        The product metric, and the reason the second axis pays for itself.
        Read it off *this* row's two axes: the row asserts the fact ended on
        `valid.end`, but we only recorded that on `system.start`. Everything
        we served in between was stale, and this is how long that lasted.

        It belongs on the row carrying the correction, not on the row that
        was superseded — the stale row's own valid interval is open-ended, so
        on its own terms it was never wrong. The correction is the only row
        that knows both numbers.

        None when the fact has not expired, or when we recorded the expiry
        before or as it happened: early is not late, and counting it as error
        would overstate the error rate.
        """
        if self.valid.is_open_ended:
            return None
        if self.system.start <= self.valid.end:
            return None
        return (self.system.start - self.valid.end).days

    def as_row(self) -> dict[str, Any]:
        return {
            "Key": self.key,
            "Value": self.value,
            "Valid": str(self.valid),
            "Recorded": str(self.system),
            "Current belief": "Yes" if self.is_current_belief else "",
            "Source": self.source,
            "Confidence": round(self.confidence, 3),
            "Days stale": self.detection_lag if self.detection_lag else "",
        }


T = TypeVar("T")


@dataclass
class BitemporalLog:
    """The full history of assertions about one key.

    Append-only. Correcting a fact adds rows; it never edits or removes one,
    because the previous belief is itself a fact about the platform that an
    audit will ask for.
    """

    rows: list[BitemporalRow] = field(default_factory=list)

    def assert_value(
        self,
        key: str,
        value: Any,
        *,
        valid_from: datetime | date | str | None = None,
        valid_to: datetime | date | str | None = None,
        recorded_at: datetime | date | str | None = None,
        source: str = "",
        confidence: float = 1.0,
    ) -> BitemporalRow:
        """Record a new assertion, superseding any current belief it replaces.

        Superseding closes the previous row in *system* time only. Its valid
        time is left exactly as it was: we are not claiming the old fact was
        never true, only that we stopped believing it at this instant. That
        distinction is the whole point of the second axis, and collapsing it
        is the most common way bitemporal storage is got wrong.
        """
        now = as_instant(recorded_at, default=datetime.now(timezone.utc))
        valid = Interval(
            as_instant(valid_from, default=DAWN),
            as_instant(valid_to, default=FOREVER),
        )

        for index, existing in enumerate(self.rows):
            if existing.key != key or not existing.is_current_belief:
                continue
            if existing.value == value and existing.valid == valid:
                return existing      # idempotent: re-asserting changes nothing
            self.rows[index] = replace(
                existing, system=existing.system.close_at(now)
            )

        row = BitemporalRow(
            key=key, value=value, valid=valid,
            system=Interval(now, FOREVER), source=source, confidence=confidence,
        )
        self.rows.append(row)
        return row

    def correct_validity(
        self,
        key: str,
        *,
        valid_to: datetime | date | str,
        recorded_at: datetime | date | str | None = None,
    ) -> BitemporalRow | None:
        """Learn, late, that a currently believed fact stopped being true.

        This is the late-arriving correction: "she actually left in January".
        The old row is closed in system time and a replacement is written
        with the corrected valid interval — so the record still shows both
        what we thought and when we found out.
        """
        now = as_instant(recorded_at, default=datetime.now(timezone.utc))
        ends = as_instant(valid_to, default=FOREVER)

        current = self.current(key)
        if current is None:
            return None

        for index, existing in enumerate(self.rows):
            if existing is current:
                self.rows[index] = replace(
                    existing, system=existing.system.close_at(now)
                )
                break

        corrected = BitemporalRow(
            key=key,
            value=current.value,
            valid=Interval(current.valid.start, ends),
            system=Interval(now, FOREVER),
            source=current.source,
            confidence=current.confidence,
        )
        self.rows.append(corrected)
        return corrected

    def current(self, key: str) -> BitemporalRow | None:
        """What we believe now about this key."""
        live = [r for r in self.rows if r.key == key and r.is_current_belief]
        return max(live, key=lambda r: r.system.start) if live else None

    def as_of(
        self,
        key: str,
        *,
        valid_at: datetime | date | str | None = None,
        known_at: datetime | date | str | None = None,
    ) -> BitemporalRow | None:
        """What we believed at `known_at` about the state at `valid_at`.

        Both default to now, which gives the ordinary current view. Setting
        only `known_at` reconstructs a past belief; setting only `valid_at`
        asks today's best understanding of a past state. They are different
        answers and both are often needed.
        """
        now = datetime.now(timezone.utc)
        valid_instant = as_instant(valid_at, default=now)
        known_instant = as_instant(known_at, default=now)

        candidates = [
            r for r in self.rows
            if r.key == key
            and r.was_believed_at(known_instant)
            and r.was_true_at(valid_instant)
            and not r.system.is_empty
        ]
        return max(candidates, key=lambda r: r.system.start) if candidates else None

    def history(self, key: str) -> list[BitemporalRow]:
        """Every assertion ever made about this key, oldest belief first."""
        return sorted(
            (r for r in self.rows if r.key == key),
            key=lambda r: (r.system.start, r.valid.start),
        )

    def keys(self) -> list[str]:
        return sorted({r.key for r in self.rows})

    def purge(self, key: str) -> int:
        """Remove every row for a key, returning how many went.

        The single exception to append-only, and it exists for one reason:
        a right-to-erasure request outranks an audit trail. It is a separate,
        named method rather than a flag on another one, so that erasure is
        always a deliberate act and never a side effect.
        """
        before = len(self.rows)
        self.rows = [r for r in self.rows if r.key != key]
        return before - len(self.rows)


def timeline(log: BitemporalLog, key: str) -> list[dict[str, Any]]:
    """The history of one key as rows, for the audit view."""
    return [r.as_row() for r in log.history(key)]


def corrections(log: BitemporalLog) -> list[dict[str, Any]]:
    """Every fact we learned late, longest gap first.

    The accuracy report. A vendor that cannot produce this cannot honestly
    quote a freshness figure.
    """
    rows = []
    for row in log.rows:
        lag = row.detection_lag
        if lag is None or lag <= 0:
            continue
        rows.append({
            "Key": row.key,
            "Value": row.value,
            "Stopped being true": row.valid.end.date().isoformat(),
            "Recorded as ended": row.system.start.date().isoformat(),
            "Days stale": lag,
            "Source": row.source,
        })
    return sorted(rows, key=lambda r: -r["Days stale"])
