"""Golden record assembly: choosing a value, and saying why.

Once a cluster of rows is agreed to be one person, something has to decide
what that person's title, email and employer actually are. The sources will
disagree — that is the whole reason the cluster exists.

**The naive rule is "most recent wins", and it is wrong per field.**

- A *title* should follow recency. People get promoted.
- A *name* must not. A sloppy new crawl that reports "P. Raghunathan" would
  overwrite "Priyanka Raghunathan" and the record would get worse with every
  refresh. Names follow completeness.
- An *email* should follow verification before anything else. A bounced
  address from this morning is worth less than one that delivered last year.
- A *domain* should follow consensus. Five sources saying acme.com outweigh
  one saying acme-corp.com, however fresh the one is.

So there is no single rule. The design here is one merit function with a
**per-field weight vector** over five normalised signals:

    recency · trust · completeness · verification · consensus

"Most recent wins" is then just `Weights(recency=1)`, and the interesting
policies are mixtures. Because every signal is normalised to 0–1 within the
candidate set, merit is always 0–1 and a single contest margin means the
same thing for every field.

Two things this buys that a per-rule switch statement does not:

**Provenance.** Every decision carries the winner, the rejected candidates,
each one's merit, and the signal breakdown. "Why do you think she's CFO?"
has an answer, and erasure knows which source contributed what.

**Contest detection.** When the runner-up is within the margin *and*
disagrees on the value, the field is marked contested rather than silently
resolved. Quietly picking one of two credible answers is how a data vendor
loses a customer: the wrong value ships with the same confidence as a sure
one, and nobody finds out until it is in front of a prospect.

Nothing here imports a storage engine. Survivorship is a decision, and the
decisions have to be testable without a cluster running.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from signallake.core.temporal import DAWN, FOREVER, Interval, as_instant

# --------------------------------------------------------------------------
# Weights
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Weights:
    """How much each signal counts for one field.

    Weights need not sum to anything; merit divides by their total. A weight
    of zero removes a signal from consideration entirely, which is the point
    of `NAME` leaving recency at zero.
    """

    recency: float = 0.0
    trust: float = 0.0
    completeness: float = 0.0
    verified: float = 0.0
    consensus: float = 0.0

    @property
    def total(self) -> float:
        return (
            self.recency + self.trust + self.completeness
            + self.verified + self.consensus
        )

    def __post_init__(self) -> None:
        for name in ("recency", "trust", "completeness", "verified", "consensus"):
            if getattr(self, name) < 0:
                raise ValueError(f"weight {name} cannot be negative")
        if self.total <= 0:
            raise ValueError("at least one weight must be positive")

    def describe(self) -> str:
        parts = [
            f"{name} {getattr(self, name):.2f}"
            for name in ("recency", "trust", "completeness", "verified", "consensus")
            if getattr(self, name) > 0
        ]
        return ", ".join(parts)


# Per-field policies. The comments are the argument for each shape; they are
# the part that would be challenged in review, so they are written down.
TITLE = Weights(recency=0.60, trust=0.30, consensus=0.10)
"""People get promoted. Recency leads, trust stops a junk source renaming them."""

NAME = Weights(completeness=0.50, trust=0.30, consensus=0.20)
"""Deliberately no recency: a fresh initial must never beat a full given name."""

EMAIL = Weights(verified=0.50, trust=0.25, recency=0.25)
"""Deliverability outranks freshness. A bounced address is worth nothing new."""

DOMAIN = Weights(consensus=0.50, trust=0.30, recency=0.20)
"""One oddity against five agreements is a typo, not a rebrand."""

PHONE = Weights(verified=0.40, trust=0.30, recency=0.30)
"""Same argument as email: a number that connected beats a number that is new."""

EMPLOYER = Weights(recency=0.40, trust=0.30, consensus=0.30)
"""Job changes are the point of the product, but one blog post is not a move."""

DEFAULT = Weights(recency=0.35, trust=0.35, consensus=0.30)
"""For fields with no considered policy yet. Balanced, and never silently
   assumed to be correct — `FieldDecision.policy_is_default` says so."""

FIELD_POLICIES: dict[str, Weights] = {
    "title": TITLE,
    "seniority": TITLE,
    "given_name": NAME,
    "family_name": NAME,
    "full_name": NAME,
    "email": EMAIL,
    "company_domain": DOMAIN,
    "phone": PHONE,
    "company": EMPLOYER,
    "employer": EMPLOYER,
}

CONTEST_MARGIN = 0.08
"""How close the leading disagreement may come before a field is contested.

Merit is 0–1 for every field, so this is one number rather than one per
rule. Loose enough that a clear winner is not second-guessed; tight enough
that two credible answers get flagged instead of silently reconciled.
"""

MARGIN_TOLERANCE = 1e-9
"""Slack on the margin comparison.

Merit is a weighted sum of floats, so a margin that is exactly the contest
threshold in arithmetic lands either side of it in binary. Without this a
field's contested flag can flip on representation noise alone, which would
make the review queue non-reproducible for no reason anyone could find.
"""


# --------------------------------------------------------------------------
# Candidates
# --------------------------------------------------------------------------


def default_completeness(value: Any) -> float:
    """How much a value tells us, in rough units of useful characters.

    Tokens count for more than characters so that "Priyanka Raghunathan"
    (two full tokens) beats "P Raghunathan" by more than the three-character
    difference suggests — an initial is barely information, and the gap
    should reflect that.
    """
    text = str(value or "").strip()
    if not text:
        return 0.0
    tokens = [t for t in text.replace(".", " ").split() if t]
    substantial = sum(1 for t in tokens if len(t) > 1)
    return float(len(text.replace(" ", ""))) + 4.0 * substantial


def default_key(value: Any) -> str:
    """When two candidates count as saying the same thing."""
    return " ".join(str(value or "").casefold().split())


@dataclass(frozen=True)
class Candidate:
    """One source's claim about one field."""

    value: Any
    source: str
    trust: float = 0.5
    observed_at: datetime = DAWN
    verified: bool = False
    valid: Interval = field(default_factory=lambda: Interval(DAWN, FOREVER))

    @classmethod
    def build(
        cls,
        value: Any,
        source: str,
        *,
        trust: float = 0.5,
        observed_at: datetime | str | None = None,
        verified: bool = False,
        valid_from: datetime | str | None = None,
        valid_to: datetime | str | None = None,
    ) -> Candidate:
        """Coerce loose source input into a candidate.

        Trust is clamped rather than rejected: a bad config value should not
        stop a run, and a clamped weight is visible in the explanation.
        """
        return cls(
            value=value,
            source=source,
            trust=min(1.0, max(0.0, trust)),
            observed_at=as_instant(observed_at, default=DAWN),
            verified=verified,
            valid=Interval(
                as_instant(valid_from, default=DAWN),
                as_instant(valid_to, default=FOREVER),
            ),
        )

    def is_live_at(self, instant: datetime) -> bool:
        return self.valid.contains(instant)

    @property
    def is_empty(self) -> bool:
        return not str(self.value or "").strip()


@dataclass(frozen=True)
class Signals:
    """One candidate's five normalised scores, kept for the explanation."""

    recency: float
    trust: float
    completeness: float
    verified: float
    consensus: float

    def merit(self, weights: Weights) -> float:
        return (
            weights.recency * self.recency
            + weights.trust * self.trust
            + weights.completeness * self.completeness
            + weights.verified * self.verified
            + weights.consensus * self.consensus
        ) / weights.total

    def describe(self, weights: Weights) -> str:
        parts = []
        for name in ("recency", "trust", "completeness", "verified", "consensus"):
            weight = getattr(weights, name)
            if weight > 0:
                parts.append(f"{name} {getattr(self, name):.2f}")
        return ", ".join(parts)


@dataclass(frozen=True)
class Scored:
    candidate: Candidate
    signals: Signals
    merit: float


@dataclass(frozen=True)
class Rejection:
    """Why a candidate did not win. Half of provenance is the road not taken."""

    candidate: Candidate
    reason: str
    merit: float | None = None


@dataclass
class FieldDecision:
    """The chosen value for one field, with everything behind it."""

    name: str
    value: Any
    weights: Weights
    winner: Candidate | None
    signals: Signals | None
    merit: float
    runner_up: Scored | None
    """The best-scoring candidate that *disagrees* with the winner, if any.

    Not simply second place. Agreement is not a contest, and letting a
    second corroborating row occupy this slot would hide the one source
    saying something different.
    """
    rejected: list[Rejection] = field(default_factory=list)
    considered: int = 0

    @property
    def is_contested(self) -> bool:
        """A credible disagreement the pipeline chose not to prefer.

        `runner_up` is already the leading *disagreement* rather than simply
        the second-placed row, so no value comparison is needed here. That
        distinction matters: with three sources agreeing on acme.com and one
        fresh dissent, plain second place is another acme.com row and the
        dissent would never be examined.
        """
        if self.winner is None or self.runner_up is None:
            return False
        return (self.merit - self.runner_up.merit) <= CONTEST_MARGIN + MARGIN_TOLERANCE

    @property
    def is_unsourced(self) -> bool:
        return self.winner is None

    @property
    def policy_is_default(self) -> bool:
        """True when no considered policy exists for this field yet."""
        return self.weights == DEFAULT and self.name not in FIELD_POLICIES

    @property
    def sources(self) -> list[str]:
        """Every source that contributed a candidate, winning or not.

        Erasure needs this: removing a source means revisiting each field it
        touched, not only the ones it won.
        """
        seen = {self.winner.source} if self.winner else set()
        seen.update(r.candidate.source for r in self.rejected)
        if self.runner_up:
            seen.add(self.runner_up.candidate.source)
        return sorted(seen)

    def explain(self) -> str:
        if self.winner is None:
            why = "; ".join(f"{r.candidate.source}: {r.reason}" for r in self.rejected)
            return f"{self.name}: no value survived" + (f" ({why})" if why else "")

        # A sourced decision always carries both, and decide_field is the
        # only thing that builds one. Stating the invariant is cheaper than
        # a None check that can never be true, and it fails loudly if some
        # later caller constructs a FieldDecision by hand and gets it wrong.
        assert self.signals is not None, (
            "a decision with a winner must carry that winner's signals"
        )
        lines = [
            f"{self.name} = {self.value!r} from {self.winner.source} "
            f"at merit {self.merit:.3f}",
            f"  policy: {self.weights.describe()}",
            f"  signals: {self.signals.describe(self.weights)}",
        ]
        if self.runner_up is not None:
            runner = self.runner_up
            lines.append(
                f"  leading disagreement: {runner.candidate.value!r} from "
                f"{runner.candidate.source} at merit {runner.merit:.3f}"
            )
        if self.is_contested:
            lines.append(
                f"  CONTESTED: the leading disagreement sits within "
                f"{CONTEST_MARGIN:.2f} merit. Needs a human or a better source."
            )
        for rejection in self.rejected:
            detail = (
                f" (merit {rejection.merit:.3f})" if rejection.merit is not None else ""
            )
            lines.append(
                f"  rejected {rejection.candidate.source}: {rejection.reason}{detail}"
            )
        return "\n".join(lines)


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------


def _normalise_recency(candidates: Sequence[Candidate]) -> list[float]:
    """Oldest observation scores 0, newest scores 1.

    All-equal timestamps give every candidate 1.0 rather than 0.0: when
    recency cannot discriminate it should not penalise, or a field where
    every source landed in the same batch would see its recency weight
    silently become a tax on all of them.
    """
    stamps = [c.observed_at for c in candidates]
    oldest, newest = min(stamps), max(stamps)
    span = (newest - oldest).total_seconds()
    if span <= 0:
        return [1.0] * len(candidates)
    return [(c.observed_at - oldest).total_seconds() / span for c in candidates]


def _normalise(values: Sequence[float]) -> list[float]:
    peak = max(values) if values else 0.0
    if peak <= 0:
        return [0.0] * len(values)
    return [v / peak for v in values]


def _consensus(
    candidates: Sequence[Candidate],
    key_for: Callable[[Any], str],
) -> list[float]:
    """Trust-weighted share of candidates agreeing with each value.

    Weighted by trust, not a plain head count, so that three scrapes of the
    same aggregator cannot outvote the company's own filing.
    """
    # The floor keeps a zero-trust source counting as present, which also
    # makes the total strictly positive for any non-empty candidate list —
    # so there is no divide-by-zero branch to guard here.
    weight_by_key: dict[str, float] = {}
    for candidate in candidates:
        key = key_for(candidate.value)
        weight_by_key[key] = weight_by_key.get(key, 0.0) + max(candidate.trust, 0.01)
    total = sum(weight_by_key.values())
    return [weight_by_key[key_for(c.value)] / total for c in candidates]


def decide_field(
    name: str,
    candidates: Iterable[Candidate],
    *,
    weights: Weights | None = None,
    as_of: datetime | None = None,
    completeness: Callable[[Any], float] = default_completeness,
    key_for: Callable[[Any], str] = default_key,
) -> FieldDecision:
    """Choose one value for one field, and record the whole argument."""
    weights = weights or FIELD_POLICIES.get(name, DEFAULT)
    instant = as_of or datetime.now(timezone.utc)
    all_candidates = list(candidates)

    eligible: list[Candidate] = []
    rejected: list[Rejection] = []
    for candidate in all_candidates:
        if candidate.is_empty:
            rejected.append(Rejection(candidate, "value is empty"))
        elif not candidate.is_live_at(instant):
            # A once-true fact is not a current fact, however trusted its
            # source. Without this the most authoritative stale row wins.
            rejected.append(
                Rejection(candidate, f"not valid at {instant.date().isoformat()} "
                                     f"(valid {candidate.valid})")
            )
        else:
            eligible.append(candidate)

    if not eligible:
        return FieldDecision(
            name=name, value=None, weights=weights, winner=None, signals=None,
            merit=0.0, runner_up=None, rejected=rejected,
            considered=len(all_candidates),
        )

    recency = _normalise_recency(eligible)
    completeness_scores = _normalise([completeness(c.value) for c in eligible])
    consensus = _consensus(eligible, key_for)

    scored: list[Scored] = []
    for index, candidate in enumerate(eligible):
        signals = Signals(
            recency=recency[index],
            trust=candidate.trust,
            completeness=completeness_scores[index],
            verified=1.0 if candidate.verified else 0.0,
            consensus=consensus[index],
        )
        scored.append(Scored(candidate, signals, signals.merit(weights)))

    # Source name breaks ties so that two identical candidates always resolve
    # the same way. A golden record that flips between runs makes every
    # downstream delta meaningless.
    scored.sort(key=lambda s: (-s.merit, s.candidate.source))
    best, rest = scored[0], scored[1:]

    for loser in rest:
        rejected.append(
            Rejection(loser.candidate, "lower merit", merit=loser.merit)
        )

    # The leading disagreement, not second place. Corroboration is not a
    # contest, and a second agreeing row in this slot would mask the dissent
    # that review actually needs to see.
    winning_key = key_for(best.candidate.value)
    runner_up = next(
        (s for s in rest if key_for(s.candidate.value) != winning_key), None
    )

    return FieldDecision(
        name=name,
        value=best.candidate.value,
        weights=weights,
        winner=best.candidate,
        signals=best.signals,
        merit=best.merit,
        runner_up=runner_up,
        rejected=rejected,
        considered=len(all_candidates),
    )


# --------------------------------------------------------------------------
# The record
# --------------------------------------------------------------------------


@dataclass
class GoldenRecord:
    """One resolved entity, field by field, with provenance throughout."""

    entity_id: str
    fields: dict[str, FieldDecision] = field(default_factory=dict)

    def get(self, name: str, default: Any = None) -> Any:
        decision = self.fields.get(name)
        return decision.value if decision and not decision.is_unsourced else default

    @property
    def contested_fields(self) -> list[str]:
        return sorted(n for n, d in self.fields.items() if d.is_contested)

    @property
    def unsourced_fields(self) -> list[str]:
        return sorted(n for n, d in self.fields.items() if d.is_unsourced)

    @property
    def needs_review(self) -> bool:
        return bool(self.contested_fields)

    @property
    def sources(self) -> list[str]:
        """Every source behind any field. The erasure fan-out list."""
        seen: set[str] = set()
        for decision in self.fields.values():
            seen.update(decision.sources)
        return sorted(seen)

    def contributing_sources(self) -> dict[str, list[str]]:
        """Which fields each source touched, winning or not."""
        out: dict[str, list[str]] = {}
        for name, decision in self.fields.items():
            for source in decision.sources:
                out.setdefault(source, []).append(name)
        return {source: sorted(names) for source, names in sorted(out.items())}

    @property
    def mean_merit(self) -> float:
        """Average merit across sourced fields: a record-level confidence."""
        merits = [d.merit for d in self.fields.values() if not d.is_unsourced]
        return sum(merits) / len(merits) if merits else 0.0

    def as_row(self) -> dict[str, Any]:
        row: dict[str, Any] = {"Entity": self.entity_id}
        for name in sorted(self.fields):
            decision = self.fields[name]
            row[name] = decision.value
            row[f"{name}__source"] = decision.winner.source if decision.winner else ""
            row[f"{name}__merit"] = round(decision.merit, 3)
            row[f"{name}__contested"] = "Yes" if decision.is_contested else ""
        return row

    def explain(self) -> str:
        header = f"Entity {self.entity_id} (mean merit {self.mean_merit:.3f})"
        if self.contested_fields:
            header += f" — contested: {', '.join(self.contested_fields)}"
        body = "\n".join(self.fields[n].explain() for n in sorted(self.fields))
        return f"{header}\n{body}"


def assemble(
    entity_id: str,
    candidates_by_field: dict[str, Iterable[Candidate]],
    *,
    policies: dict[str, Weights] | None = None,
    as_of: datetime | None = None,
    completeness: Callable[[Any], float] = default_completeness,
) -> GoldenRecord:
    """Build one golden record from per-field candidates."""
    overrides = policies or {}
    instant = as_of or datetime.now(timezone.utc)
    record = GoldenRecord(entity_id=entity_id)
    for name, candidates in candidates_by_field.items():
        record.fields[name] = decide_field(
            name,
            candidates,
            weights=overrides.get(name),
            as_of=instant,
            completeness=completeness,
        )
    return record


def review_queue(records: Iterable[GoldenRecord]) -> list[dict[str, Any]]:
    """Contested fields across many records, worst disagreement first.

    The output of resolution that a human actually works through. Sorted by
    how close the contest was, because a field decided by 0.001 of merit is
    where review time pays back most.
    """
    rows: list[dict[str, Any]] = []
    for record in records:
        for name in record.contested_fields:
            decision = record.fields[name]
            runner = decision.runner_up
            assert runner is not None  # is_contested implies a runner-up
            rows.append({
                "Entity": record.entity_id,
                "Field": name,
                "Chosen": decision.value,
                "Chosen source": decision.winner.source if decision.winner else "",
                "Alternative": runner.candidate.value,
                "Alternative source": runner.candidate.source,
                "Margin": round(decision.merit - runner.merit, 4),
            })
    return sorted(rows, key=lambda r: (r["Margin"], r["Entity"], r["Field"]))
