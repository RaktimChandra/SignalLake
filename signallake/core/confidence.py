"""Confidence decay, and deciding what to go and re-check.

A B2B contact record is not wrong or right. It is *ageing*. The title was
correct when it was collected and becomes less likely to be correct every
month afterwards, and nothing in the pipeline observes the moment it stops
being true. So confidence has to be modelled, not stored.

Two mechanisms, and the second is the one usually missing.

**Decay.** Each observation's evidence halves over a per-field half-life.
A family name barely decays; a work email dies with the job it belongs to.
One half-life per field, not one global freshness window, because a global
window either expires names needlessly or keeps titles far too long.

**Corroboration by noisy-OR.** Confidence in a value is

    1 - Π (1 - trustᵢ · 2^(-ageᵢ / half_life))

over *distinct* sources. Two properties fall out of that shape, and both
are the behaviour you want:

- Re-scraping the same source adds nothing. One crawler seeing the same
  string twice is one piece of evidence observed twice, not two pieces.
  A naive "refresh the timestamp on every sighting" model treats a stuck
  crawler as a continuously verified fact, which is the single easiest way
  for a data platform to be confidently wrong at scale.
- A second *independent* source lifts confidence sharply, a fifth barely
  moves it. Diminishing returns without needing a rule for it.

Each observation decays on its own clock, so old evidence fades while a
fresh corroboration holds the value up.

**The refresh queue is predictive, not reactive.** Ranking by "lowest
confidence first" refreshes records that are already stale — the damage has
been done and shipped. `days_until_stale` solves for when a belief will
*cross* the threshold, so the queue can be worked before the record starts
being wrong. Priority weights that by how much the field matters, because
no real budget re-verifies everything.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any

from signallake.core.temporal import as_instant

DAY = 86_400.0

VERIFIED_TRUST = 0.95
"""Trust floor for an observation that was actively checked.

Not 1.0: a mail server accepting a message today is strong evidence of
deliverability, not proof the person still reads it.
"""

MAX_CONFIDENCE = 0.999
"""Ceiling on any belief, however well corroborated.

Noisy-OR approaches 1 asymptotically, and with enough sources the product
of doubts underflows float64 to exactly zero — so the arithmetic alone will
happily report 1.000. It should not. No volume of third-party corroboration
makes a fact about a living person certain; they can change job the morning
after every source agreed. A platform that prints 1.00 has made a promise
its inputs cannot keep, and the one record where that promise fails is the
one a customer remembers.
"""


# --------------------------------------------------------------------------
# Decay profiles
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class DecayProfile:
    """How fast one field's evidence loses force."""

    half_life_days: float
    label: str

    def __post_init__(self) -> None:
        if self.half_life_days <= 0:
            raise ValueError("half life must be positive")

    def weight_at(self, age_days: float) -> float:
        """Share of an observation's force surviving after `age_days`."""
        if age_days <= 0:
            return 1.0
        return 2.0 ** (-age_days / self.half_life_days)


IMMUTABLE = DecayProfile(365.0 * 100, "immutable")
"""Family names and dates of birth. They change, rarely, and a change is an
   event we are told about — not something to infer from the calendar."""

SLOW = DecayProfile(365.0 * 5, "slow")
"""Company domains and given names. Rebrands and legal name changes happen,
   but a five-year-old domain is still a good guess."""

MODERATE = DecayProfile(365.0 * 2, "moderate")
"""Direct phone numbers and employer. Survives a reorganisation, usually not
   a job change."""

BRISK = DecayProfile(450.0, "brisk")
"""Titles and seniority. Median tenure in a role runs a couple of years, so
   half the evidence should be gone well inside that."""

FAST = DecayProfile(270.0, "fast")
"""Work email and anything scoped to the current employer. A work address
   stops working the week someone leaves, and nobody sends a notification."""

FIELD_DECAY: dict[str, DecayProfile] = {
    "family_name": IMMUTABLE,
    "full_name": SLOW,
    "given_name": SLOW,
    "company_domain": SLOW,
    "company": MODERATE,
    "employer": MODERATE,
    "phone": MODERATE,
    "title": BRISK,
    "seniority": BRISK,
    "email": FAST,
}

DEFAULT_DECAY = MODERATE


def decay_for(field_name: str) -> DecayProfile:
    return FIELD_DECAY.get(field_name, DEFAULT_DECAY)


FIELD_IMPORTANCE: dict[str, float] = {
    "email": 1.00,          # the field an outbound campaign actually needs
    "title": 0.90,          # drives targeting and message relevance
    "company": 0.85,
    "employer": 0.85,
    "phone": 0.70,
    "company_domain": 0.60,
    "full_name": 0.55,
    "seniority": 0.50,
    "given_name": 0.35,
    "family_name": 0.30,
}

DEFAULT_IMPORTANCE = 0.40


def importance_for(field_name: str) -> float:
    return FIELD_IMPORTANCE.get(field_name, DEFAULT_IMPORTANCE)


# --------------------------------------------------------------------------
# Bands
# --------------------------------------------------------------------------


class Band(str, Enum):
    FRESH = "fresh"
    ADEQUATE = "adequate"
    STALE = "stale"
    EXPIRED = "expired"


@dataclass(frozen=True)
class Thresholds:
    """Where the bands sit, and the line below which a value is not served.

    `serve_at` sits at the ADEQUATE boundary deliberately: the point of a
    band called "stale" is that it stops going out of the door.
    """

    fresh_at: float = 0.75
    adequate_at: float = 0.50
    stale_at: float = 0.25
    serve_at: float = 0.50

    def __post_init__(self) -> None:
        ordered = (self.fresh_at, self.adequate_at, self.stale_at)
        if not all(0.0 < value < 1.0 for value in ordered):
            raise ValueError("band thresholds must sit strictly between 0 and 1")
        if not ordered[0] > ordered[1] > ordered[2]:
            raise ValueError(
                "thresholds must descend: fresh_at > adequate_at > stale_at"
            )

    def band(self, confidence: float) -> Band:
        if confidence >= self.fresh_at:
            return Band.FRESH
        if confidence >= self.adequate_at:
            return Band.ADEQUATE
        if confidence >= self.stale_at:
            return Band.STALE
        return Band.EXPIRED


DEFAULT_THRESHOLDS = Thresholds()


# --------------------------------------------------------------------------
# Observations and beliefs
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Observation:
    """One source, on one date, asserting one value."""

    source: str
    trust: float
    observed_at: datetime
    verified: bool = False

    @classmethod
    def build(
        cls,
        source: str,
        *,
        trust: float = 0.5,
        observed_at: datetime | str | None = None,
        verified: bool = False,
    ) -> "Observation":
        instant = as_instant(observed_at, default=datetime.now(timezone.utc))
        effective = max(trust, VERIFIED_TRUST) if verified else trust
        return cls(
            source=source,
            trust=min(1.0, max(0.0, effective)),
            observed_at=instant,
            verified=verified,
        )

    def age_days(self, as_of: datetime) -> float:
        return max(0.0, (as_of - self.observed_at).total_seconds() / DAY)

    def force_at(self, as_of: datetime, profile: DecayProfile) -> float:
        return self.trust * profile.weight_at(self.age_days(as_of))


@dataclass
class Belief:
    """What we think one field of one entity says, and how sure we are."""

    entity_id: str
    field_name: str
    value: Any
    observations: list[Observation] = field(default_factory=list)
    profile: DecayProfile | None = None

    @property
    def decay(self) -> DecayProfile:
        return self.profile or decay_for(self.field_name)

    def observe(self, observation: Observation) -> None:
        """Record a sighting.

        A repeat from a source already present replaces that source's entry
        rather than adding one. Keeping both would let a single crawler
        inflate confidence by running more often, which is the failure this
        module exists to prevent.
        """
        for index, existing in enumerate(self.observations):
            if existing.source == observation.source:
                if observation.observed_at >= existing.observed_at:
                    self.observations[index] = observation
                return
        self.observations.append(observation)

    @property
    def distinct_sources(self) -> list[str]:
        return sorted({o.source for o in self.observations})

    def confidence_at(self, as_of: datetime | None = None) -> float:
        """Noisy-OR over independently decayed evidence."""
        instant = as_of or datetime.now(timezone.utc)
        if not self.observations:
            return 0.0
        doubt = 1.0
        for observation in self.observations:
            doubt *= 1.0 - observation.force_at(instant, self.decay)
        return min(MAX_CONFIDENCE, 1.0 - doubt)

    def days_until(
        self,
        target: float,
        *,
        as_of: datetime | None = None,
        horizon_days: float = 365.0 * 20,
    ) -> float | None:
        """When confidence will fall to `target`, or None if not within the horizon.

        Solved by bisection rather than algebraically: noisy-OR over several
        half-lives has no clean closed form, and confidence is monotonically
        decreasing in time with no new evidence, so bisection is exact to
        tolerance and cannot pick a wrong root.
        """
        instant = as_of or datetime.now(timezone.utc)
        if self.confidence_at(instant) <= target:
            return 0.0

        def confidence_in(days: float) -> float:
            return self.confidence_at(instant + timedelta(days=days))

        if confidence_in(horizon_days) > target:
            return None

        low, high = 0.0, horizon_days
        for _ in range(60):
            middle = (low + high) / 2.0
            if confidence_in(middle) > target:
                low = middle
            else:
                high = middle
        # Returned unrounded. Rounding here looked tidier but moved the
        # answer off the crossing point by up to half a day, so evaluating
        # confidence at the returned day no longer gave the target — which
        # is exactly the property a caller would check it against. Display
        # rounding belongs in as_row.
        return high

    def assess(
        self,
        *,
        as_of: datetime | None = None,
        thresholds: Thresholds = DEFAULT_THRESHOLDS,
    ) -> "Assessment":
        instant = as_of or datetime.now(timezone.utc)
        confidence = self.confidence_at(instant)
        return Assessment(
            belief=self,
            as_of=instant,
            confidence=confidence,
            band=thresholds.band(confidence),
            thresholds=thresholds,
            days_until_stale=self.days_until(
                thresholds.serve_at, as_of=instant
            ),
        )


@dataclass(frozen=True)
class Assessment:
    """A belief judged at one instant."""

    belief: Belief
    as_of: datetime
    confidence: float
    band: Band
    thresholds: Thresholds
    days_until_stale: float | None

    @property
    def is_servable(self) -> bool:
        return self.confidence >= self.thresholds.serve_at

    @property
    def deficit(self) -> float:
        """How far below the serve line it sits. Zero when it is above."""
        return max(0.0, self.thresholds.serve_at - self.confidence)

    @property
    def priority(self) -> float:
        """Refresh priority: what it costs us to be wrong here, roughly.

        Three terms. The field's importance, because a stale email hurts more
        than a stale given name. The deficit, for beliefs already below the
        line. And an urgency term for beliefs still above it but close to
        crossing — this is what makes the queue predictive. Without it the
        queue only ever contains records that are already shipping wrong.
        """
        weight = importance_for(self.belief.field_name)
        if self.deficit > 0:
            return weight * (1.0 + self.deficit)
        if self.days_until_stale is None:
            return 0.0
        # Within a quarter of crossing is where refreshing pays; further out
        # the evidence may be corroborated by then anyway.
        window = 90.0
        if self.days_until_stale >= window:
            return 0.0
        return weight * (1.0 - self.days_until_stale / window)

    def explain(self) -> str:
        sources = ", ".join(self.belief.distinct_sources) or "none"
        lines = [
            f"{self.belief.entity_id}.{self.belief.field_name} = "
            f"{self.belief.value!r}",
            f"  confidence {self.confidence:.3f} ({self.band.value}), "
            f"half-life {self.belief.decay.label} "
            f"({self.belief.decay.half_life_days:.0f}d)",
            f"  evidence from {len(self.belief.distinct_sources)} source(s): "
            f"{sources}",
        ]
        for observation in sorted(
            self.belief.observations, key=lambda o: o.observed_at, reverse=True
        ):
            force = observation.force_at(self.as_of, self.belief.decay)
            tag = " verified" if observation.verified else ""
            lines.append(
                f"    {observation.source}{tag}: trust {observation.trust:.2f}, "
                f"age {observation.age_days(self.as_of):.0f}d, "
                f"force {force:.3f}"
            )
        if not self.is_servable:
            lines.append(
                f"  BELOW SERVE LINE by {self.deficit:.3f} — withhold "
                f"or re-verify before this value goes out"
            )
        elif self.days_until_stale is not None:
            lines.append(
                f"  crosses the serve line in {self.days_until_stale:.0f} days"
            )
        return "\n".join(lines)

    def as_row(self) -> dict[str, Any]:
        return {
            "Entity": self.belief.entity_id,
            "Field": self.belief.field_name,
            "Value": self.belief.value,
            "Confidence": round(self.confidence, 3),
            "Band": self.band.value,
            "Sources": len(self.belief.distinct_sources),
            "Half-life": self.belief.decay.label,
            "Days to stale": (
                "" if self.days_until_stale is None
                else round(self.days_until_stale)
            ),
            "Servable": "Yes" if self.is_servable else "",
        }


# --------------------------------------------------------------------------
# The refresh queue
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class RefreshPlan:
    """What to re-verify next, and what did not fit in the budget."""

    items: list[Assessment]
    skipped: int
    budget: int | None

    @property
    def covered(self) -> int:
        return len(self.items)

    def as_rows(self) -> list[dict[str, Any]]:
        rows = []
        for rank, assessment in enumerate(self.items, start=1):
            row = assessment.as_row()
            row["Rank"] = rank
            row["Priority"] = round(assessment.priority, 4)
            rows.append(row)
        return rows

    def summary(self) -> str:
        if not self.items:
            return "Nothing needs refreshing."
        worst = self.items[0]
        line = (
            f"{self.covered} field(s) queued; highest priority is "
            f"{worst.belief.entity_id}.{worst.belief.field_name} "
            f"at confidence {worst.confidence:.3f}"
        )
        if self.skipped:
            line += f"; {self.skipped} left out of a budget of {self.budget}"
        return line


def refresh_queue(
    beliefs: Iterable[Belief],
    *,
    as_of: datetime | None = None,
    thresholds: Thresholds = DEFAULT_THRESHOLDS,
    budget: int | None = None,
) -> RefreshPlan:
    """Rank beliefs by what it costs to leave them unchecked.

    Beliefs comfortably above the line score zero priority and are dropped
    rather than ranked last — a queue nobody can finish is a queue nobody
    reads.
    """
    instant = as_of or datetime.now(timezone.utc)
    assessed = [b.assess(as_of=instant, thresholds=thresholds) for b in beliefs]
    ranked = [a for a in assessed if a.priority > 0]
    ranked.sort(
        key=lambda a: (
            -a.priority,
            a.confidence,
            a.belief.entity_id,
            a.belief.field_name,
        )
    )

    if budget is None or budget >= len(ranked):
        return RefreshPlan(items=ranked, skipped=0, budget=budget)
    return RefreshPlan(
        items=ranked[:budget],
        skipped=len(ranked) - budget,
        budget=budget,
    )


def coverage(
    beliefs: Iterable[Belief],
    *,
    as_of: datetime | None = None,
    thresholds: Thresholds = DEFAULT_THRESHOLDS,
) -> dict[str, Any]:
    """Band counts across a population: the freshness figure, honestly derived.

    Reported as counts per band rather than one average confidence. An
    average hides the shape — a population half fresh and half expired
    averages to the same number as one that is uniformly adequate, and only
    one of those is a product you can sell.
    """
    instant = as_of or datetime.now(timezone.utc)
    counts = {band: 0 for band in Band}
    servable = 0
    total = 0
    for belief in beliefs:
        assessment = belief.assess(as_of=instant, thresholds=thresholds)
        counts[assessment.band] += 1
        servable += 1 if assessment.is_servable else 0
        total += 1
    return {
        "total": total,
        "servable": servable,
        "servable_share": round(servable / total, 4) if total else 0.0,
        **{band.value: counts[band] for band in Band},
    }
