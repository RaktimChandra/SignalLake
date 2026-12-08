"""Layer contracts, and what happens to a row that breaks one.

Every layer boundary is a promise. Bronze promises the raw payload is
captured verbatim. Silver promises the fields identity is decided on are
present and parseable. Gold promises every row resolved to an entity. If a
boundary does not enforce its promise, the layer below it becomes the one
everybody debugs.

The design turns on four positions, and the first is the one that decides
whether a pipeline survives contact with real sources.

**A rejected row must not reject the batch.** One malformed record killing a
ten-million-row load is how pipelines come to be run with validation
switched off — which is strictly worse than no contract at all, because now
nobody knows what got in. Failing rows are diverted, and the rest proceed.

**Quarantine is a holding area, not a bin.** A quarantined row keeps its
original payload alongside its violations, so once the contract or the
source is fixed the row is replayed rather than re-fetched. Dropping it
means the only copy of that data was in a log line.

**A quarantine *rate* does fail the batch.** Per-row tolerance without a
batch-level limit is how a layer ends up half empty while every dashboard
stays green: if forty percent of rows fail, the source changed shape and
accepting the other sixty silently publishes a partial layer that looks
complete downstream. So rows are tolerated individually and the batch has a
circuit breaker.

**Drift is reported asymmetrically, on purpose.** An unexpected new field is
usually a source improving, so it is noted and passed — rejecting it means
never noticing the improvement. A *missing* expected field is a break, and
is a violation. Treating both as errors trains people to ignore the report.

Contracts are declarative dataclasses rather than arbitrary callables so
they can be loaded from config, diffed in review, and shown to the person
who owns the source. Patterns compile at construction, so a bad regex fails
at load rather than halfway through a batch.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

Row = Mapping[str, Any]


class Severity(str, Enum):
    """How badly a broken rule matters.

    FATAL and ERROR both quarantine; the split exists so triage can tell
    "this row can never be resolved" from "this row is fixable upstream".
    """

    FATAL = "fatal"
    ERROR = "error"
    WARN = "warn"

    @property
    def quarantines(self) -> bool:
        return self in (Severity.FATAL, Severity.ERROR)


@dataclass(frozen=True)
class Violation:
    rule: str
    severity: Severity
    detail: str
    field_name: str = ""

    def __str__(self) -> str:
        where = f" [{self.field_name}]" if self.field_name else ""
        return f"{self.severity.value}: {self.rule}{where} — {self.detail}"


# --------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------


def _present(row: Row, name: str) -> bool:
    value = row.get(name)
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    return True


@dataclass(frozen=True)
class Required:
    """The field must be present and non-blank."""

    field_name: str
    severity: Severity = Severity.ERROR

    @property
    def rule(self) -> str:
        return "required"

    @property
    def fields(self) -> tuple[str, ...]:
        return (self.field_name,)

    def check(self, row: Row) -> Violation | None:
        if _present(row, self.field_name):
            return None
        return Violation(
            self.rule, self.severity, "missing or blank", self.field_name
        )


@dataclass(frozen=True)
class AnyOfRequired:
    """At least one of these fields must be present.

    The rule that matters for identity: a row with no email, no phone and no
    name cannot be matched to anything, however complete the rest of it is.
    No single field is mandatory, but the set is.
    """

    field_names: tuple[str, ...]
    severity: Severity = Severity.FATAL

    @property
    def rule(self) -> str:
        return "any_of_required"

    @property
    def fields(self) -> tuple[str, ...]:
        return self.field_names

    def check(self, row: Row) -> Violation | None:
        if any(_present(row, name) for name in self.field_names):
            return None
        return Violation(
            self.rule,
            self.severity,
            f"none of {', '.join(self.field_names)} is present",
        )


@dataclass(frozen=True)
class Matches:
    """A present value must match a pattern. Absence is Required's business."""

    field_name: str
    pattern: str
    severity: Severity = Severity.ERROR
    _compiled: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        try:
            compiled = re.compile(self.pattern)
        except re.error as error:
            # Loud at load, not halfway through ten million rows.
            raise ValueError(
                f"contract pattern for {self.field_name!r} does not compile: {error}"
            ) from error
        object.__setattr__(self, "_compiled", compiled)

    @property
    def rule(self) -> str:
        return "matches"

    @property
    def fields(self) -> tuple[str, ...]:
        return (self.field_name,)

    def check(self, row: Row) -> Violation | None:
        if not _present(row, self.field_name):
            return None
        value = str(row[self.field_name])
        if self._compiled.search(value):
            return None
        return Violation(
            self.rule,
            self.severity,
            f"{value!r} does not match {self.pattern}",
            self.field_name,
        )


@dataclass(frozen=True)
class InSet:
    """A present value must come from a known set."""

    field_name: str
    allowed: tuple[str, ...]
    severity: Severity = Severity.ERROR
    case_sensitive: bool = False

    @property
    def rule(self) -> str:
        return "in_set"

    @property
    def fields(self) -> tuple[str, ...]:
        return (self.field_name,)

    def check(self, row: Row) -> Violation | None:
        if not _present(row, self.field_name):
            return None
        value = str(row[self.field_name])
        candidates = self.allowed
        if not self.case_sensitive:
            value = value.casefold()
            candidates = tuple(a.casefold() for a in self.allowed)
        if value in candidates:
            return None
        shown = ", ".join(self.allowed[:6]) + ("…" if len(self.allowed) > 6 else "")
        return Violation(
            self.rule, self.severity, f"{value!r} not in {{{shown}}}", self.field_name
        )


@dataclass(frozen=True)
class InRange:
    """A present value must parse as a number inside bounds."""

    field_name: str
    minimum: float | None = None
    maximum: float | None = None
    severity: Severity = Severity.ERROR

    @property
    def rule(self) -> str:
        return "in_range"

    @property
    def fields(self) -> tuple[str, ...]:
        return (self.field_name,)

    def check(self, row: Row) -> Violation | None:
        if not _present(row, self.field_name):
            return None
        raw = row[self.field_name]
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return Violation(
                self.rule, self.severity, f"{raw!r} is not a number", self.field_name
            )
        if self.minimum is not None and value < self.minimum:
            return Violation(
                self.rule, self.severity,
                f"{value} below minimum {self.minimum}", self.field_name,
            )
        if self.maximum is not None and value > self.maximum:
            return Violation(
                self.rule, self.severity,
                f"{value} above maximum {self.maximum}", self.field_name,
            )
        return None


@dataclass(frozen=True)
class MaxLength:
    field_name: str
    limit: int
    severity: Severity = Severity.WARN

    @property
    def rule(self) -> str:
        return "max_length"

    @property
    def fields(self) -> tuple[str, ...]:
        return (self.field_name,)

    def check(self, row: Row) -> Violation | None:
        if not _present(row, self.field_name):
            return None
        length = len(str(row[self.field_name]))
        if length <= self.limit:
            return None
        return Violation(
            self.rule, self.severity,
            f"{length} characters exceeds {self.limit}", self.field_name,
        )


@dataclass(frozen=True)
class Custom:
    """Escape hatch for a rule no declarative form covers.

    Deliberately last and deliberately named: a contract made of these is
    not reviewable by the person who owns the source, which is most of the
    point of writing contracts down.
    """

    rule: str
    predicate: Callable[[Row], bool]
    detail: str = "failed a custom rule"
    severity: Severity = Severity.ERROR
    field_name: str = ""

    @property
    def fields(self) -> tuple[str, ...]:
        return (self.field_name,) if self.field_name else ()

    def check(self, row: Row) -> Violation | None:
        if self.predicate(row):
            return None
        return Violation(self.rule, self.severity, self.detail, self.field_name)


# A check is anything with .rule, .fields and .check(row).
Check = Required | AnyOfRequired | Matches | InSet | InRange | MaxLength | Custom


# --------------------------------------------------------------------------
# Verdicts and quarantine
# --------------------------------------------------------------------------


class Verdict(str, Enum):
    ACCEPT = "accept"
    ACCEPT_WITH_WARNINGS = "accept_with_warnings"
    QUARANTINE = "quarantine"


@dataclass(frozen=True)
class Judgement:
    """One row, judged."""

    row: Row
    violations: tuple[Violation, ...]

    @property
    def verdict(self) -> Verdict:
        if any(v.severity.quarantines for v in self.violations):
            return Verdict.QUARANTINE
        if self.violations:
            return Verdict.ACCEPT_WITH_WARNINGS
        return Verdict.ACCEPT

    @property
    def is_accepted(self) -> bool:
        return self.verdict is not Verdict.QUARANTINE

    @property
    def worst(self) -> Severity | None:
        for severity in (Severity.FATAL, Severity.ERROR, Severity.WARN):
            if any(v.severity is severity for v in self.violations):
                return severity
        return None


@dataclass(frozen=True)
class QuarantinedRow:
    """A row held back, with everything needed to replay it later."""

    payload: dict[str, Any]
    violations: tuple[Violation, ...]
    contract: str
    quarantined_at: datetime
    row_number: int

    @property
    def rules_broken(self) -> list[str]:
        return sorted({v.rule for v in self.violations})

    @property
    def is_fatal(self) -> bool:
        return any(v.severity is Severity.FATAL for v in self.violations)

    def as_row(self) -> dict[str, Any]:
        return {
            "Row": self.row_number,
            "Contract": self.contract,
            "Severity": "fatal" if self.is_fatal else "error",
            "Rules broken": ", ".join(self.rules_broken),
            "Detail": "; ".join(str(v) for v in self.violations),
            "Quarantined at": self.quarantined_at.isoformat(timespec="seconds"),
        }


@dataclass(frozen=True)
class Drift:
    """What the batch's shape says about the source."""

    unexpected: tuple[str, ...]
    absent: tuple[str, ...]

    @property
    def has_drift(self) -> bool:
        return bool(self.unexpected or self.absent)

    def describe(self) -> str:
        parts = []
        if self.unexpected:
            parts.append(
                f"new field(s) not in the contract: {', '.join(self.unexpected)} "
                f"(passed through — a new column is usually the source improving)"
            )
        if self.absent:
            parts.append(
                f"contract field(s) absent from every row: {', '.join(self.absent)}"
            )
        return "; ".join(parts) if parts else "no drift"


# --------------------------------------------------------------------------
# The contract
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Contract:
    """One layer boundary's promise."""

    name: str
    layer: str
    checks: tuple[Check, ...] = ()
    quarantine_limit: float = 0.05
    """Share of rows that may be quarantined before the batch itself fails.

    Five percent by default: high enough that real-world source noise does
    not stop a load, low enough that a changed source trips it on the first
    batch rather than the hundredth.
    """
    known_fields: tuple[str, ...] = ()
    """The schema drift is measured against. Empty means "whatever the checks
       mention", which is right for a boundary whose checks cover the schema
       and wrong for one where they do not — hence the override."""
    track_drift: bool = True
    """Off for a boundary that accepts arbitrary payloads by design.

    Bronze is the case: its contract deliberately declares almost nothing,
    so every field of every row would read as unexpected and the drift
    report would be pure noise. A report nobody can read is worse than no
    report, because its silence then means nothing either.
    """

    def __post_init__(self) -> None:
        if not 0.0 <= self.quarantine_limit <= 1.0:
            raise ValueError("quarantine_limit must sit between 0 and 1")

    @property
    def declared_fields(self) -> tuple[str, ...]:
        """Every field the contract knows about, checked or merely expected."""
        names: list[str] = list(self.known_fields)
        for check in self.checks:
            for name in check.fields:
                if name and name not in names:
                    names.append(name)
        return tuple(sorted(names))

    def judge(self, row: Row) -> Judgement:
        violations = tuple(
            violation
            for violation in (check.check(row) for check in self.checks)
            if violation is not None
        )
        return Judgement(row=row, violations=violations)

    def describe(self) -> str:
        lines = [
            f"Contract {self.name} at the {self.layer} boundary "
            f"({len(self.checks)} check(s), quarantine limit "
            f"{self.quarantine_limit:.0%})"
        ]
        for check in self.checks:
            where = ", ".join(check.fields) or "row"
            lines.append(f"  {check.rule} on {where} ({check.severity.value})")
        return "\n".join(lines)


# --------------------------------------------------------------------------
# The gate
# --------------------------------------------------------------------------


@dataclass
class GateResult:
    """The outcome of running one batch through one contract."""

    contract: str
    layer: str
    accepted: list[dict[str, Any]] = field(default_factory=list)
    quarantined: list[QuarantinedRow] = field(default_factory=list)
    warnings: list[QuarantinedRow] = field(default_factory=list)
    """Rows that passed but broke a WARN rule. Kept with the same shape as
       quarantine so a reviewer reads one table, not two."""
    drift: Drift = field(default_factory=lambda: Drift((), ()))
    limit: float = 0.05

    @property
    def total(self) -> int:
        return len(self.accepted) + len(self.quarantined)

    @property
    def quarantine_rate(self) -> float:
        return len(self.quarantined) / self.total if self.total else 0.0

    @property
    def passed(self) -> bool:
        """The circuit breaker.

        An empty batch passes: nothing arrived is a scheduling question, not
        a contract violation, and failing here would mask the real cause.
        """
        if not self.total:
            return True
        return self.quarantine_rate <= self.limit

    @property
    def fatal_count(self) -> int:
        return sum(1 for q in self.quarantined if q.is_fatal)

    def reasons(self) -> list[str]:
        """Why the batch failed, worst rule first."""
        if self.passed:
            return []
        counts: dict[str, int] = {}
        for quarantined in self.quarantined:
            for rule in quarantined.rules_broken:
                counts[rule] = counts.get(rule, 0) + 1
        ranked = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))
        return [
            f"quarantine rate {self.quarantine_rate:.1%} exceeds the "
            f"{self.limit:.0%} limit"
        ] + [f"{rule}: {count} row(s)" for rule, count in ranked]

    def summary(self) -> str:
        verdict = "PASSED" if self.passed else "FAILED"
        line = (
            f"{self.contract} ({self.layer}): {verdict} — "
            f"{len(self.accepted)} accepted, {len(self.quarantined)} quarantined "
            f"({self.quarantine_rate:.1%}), {len(self.warnings)} with warnings"
        )
        if self.drift.has_drift:
            line += f"\n  drift: {self.drift.describe()}"
        for reason in self.reasons():
            line += f"\n  {reason}"
        return line

    def quarantine_rows(self) -> list[dict[str, Any]]:
        return [q.as_row() for q in self.quarantined]


def _detect_drift(rows: Sequence[Row], contract: Contract) -> Drift:
    if not contract.track_drift:
        return Drift((), ())
    seen: set[str] = set()
    for row in rows:
        seen.update(row.keys())
    declared = set(contract.declared_fields)
    return Drift(
        unexpected=tuple(sorted(seen - declared)),
        # An empty batch has no shape to compare, so reporting every declared
        # field as absent would turn a scheduling gap into a schema alarm.
        absent=tuple(sorted(declared - seen)) if rows else (),
    )


def gate(
    rows: Iterable[Row],
    contract: Contract,
    *,
    now: datetime | None = None,
) -> GateResult:
    """Run a batch through a contract.

    Rows are judged individually and the batch verdict is separate, so a
    caller can always see what got through even when the batch failed — the
    quarantine table is the diagnosis, and discarding it on failure would
    leave nothing to diagnose with.
    """
    batch = list(rows)
    stamp = now or datetime.now(timezone.utc)
    result = GateResult(
        contract=contract.name,
        layer=contract.layer,
        drift=_detect_drift(batch, contract),
        limit=contract.quarantine_limit,
    )

    for number, row in enumerate(batch, start=1):
        judgement = contract.judge(row)
        held = QuarantinedRow(
            payload=dict(row),
            violations=judgement.violations,
            contract=contract.name,
            quarantined_at=stamp,
            row_number=number,
        )
        if judgement.verdict is Verdict.QUARANTINE:
            result.quarantined.append(held)
        else:
            result.accepted.append(dict(row))
            if judgement.verdict is Verdict.ACCEPT_WITH_WARNINGS:
                result.warnings.append(held)
    return result


def replay(
    quarantined: Iterable[QuarantinedRow],
    contract: Contract,
    *,
    now: datetime | None = None,
) -> GateResult:
    """Re-run held rows against a contract, usually a corrected one.

    The reason quarantine keeps the original payload. Once the source or the
    contract is fixed, recovery is a replay rather than a re-fetch — and for
    a source that has since moved on, a re-fetch would not return the same
    rows at all.
    """
    return gate((q.payload for q in quarantined), contract, now=now)


# --------------------------------------------------------------------------
# The contracts this pipeline actually uses
# --------------------------------------------------------------------------

EMAIL_SHAPE = r"^[^@\s]+@[^@\s.]+\.[^@\s]+$"
DOMAIN_SHAPE = r"^[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)+$"

BRONZE_CONTRACT = Contract(
    name="bronze_ingest",
    layer="bronze",
    checks=(
        # Bronze's promise is capture, not quality. Only two things are
        # required: we must know where a row came from and when, or it can
        # never be audited, decayed or erased.
        Required("source", Severity.FATAL),
        Required("ingested_at", Severity.FATAL),
    ),
    quarantine_limit=0.001,
    track_drift=False,
)
"""Bronze keeps the payload verbatim, so its contract is almost empty.

Validating content here would defeat the layer: the raw row is the evidence
for every later decision, and a row rejected at bronze is a row nobody can
re-examine. The limit is near zero because the only way to fail these two
checks is a broken connector, not a messy source.
"""

SILVER_CONTRACT = Contract(
    name="silver_conform",
    layer="silver",
    checks=(
        Required("record_id", Severity.FATAL),
        AnyOfRequired(("email", "phone", "family_name"), Severity.FATAL),
        Matches("email", EMAIL_SHAPE, Severity.ERROR),
        Matches("company_domain", DOMAIN_SHAPE, Severity.ERROR),
        MaxLength("title", 200, Severity.WARN),
        MaxLength("company", 200, Severity.WARN),
    ),
    quarantine_limit=0.05,
    known_fields=(
        # Fields the layer expects but does not constrain. Listed so that
        # drift reports a source dropping one, rather than only reporting on
        # the fields that happen to carry a check.
        "given_name", "middle_name", "source", "ingested_at", "observed_at",
        # Silver's own output columns. Without these the drift report names
        # every column the layer itself adds, every single run — which is
        # precisely the unreadable report this contract's design argues
        # against, and it would be this project generating it.
        "record_id", "ingest_id", "batch_id",
        "raw_full_name", "raw_email", "raw_phone", "raw_company",
        "is_role_account", "email_carries_employer",
    ),
)
"""Silver is where identity gets decided, so the fields identity rests on
   have to be there and parseable. The AnyOfRequired is the load-bearing
   rule: a row with no email, no phone and no surname cannot be matched to
   anything, so it would otherwise sit in silver forever as a cluster of one.
"""

GOLD_CONTRACT = Contract(
    name="gold_publish",
    layer="gold",
    checks=(
        Required("entity_id", Severity.FATAL),
        Required("valid_from", Severity.FATAL),
        Required("recorded_from", Severity.FATAL),
        InRange("confidence", 0.0, 1.0, Severity.ERROR),
        Required("resolution_method", Severity.ERROR),
    ),
    quarantine_limit=0.0,
    known_fields=(
        "valid_to", "recorded_to",
        # The resolved entity's own columns. A contract that named only the
        # checked ones would report the layer's entire output as drift on
        # every run — the unreadable report this module's design argues
        # against, generated by this module.
        "members", "member_count", "cohesion", "density", "split_from",
        "full_name", "title", "company", "company_domain", "email", "phone",
        "contested_fields", "evidence",
    ),
)
"""Gold is what customers see, so its limit is zero: a single row published
   without provenance or a bitemporal stamp is a row nobody can explain, and
   "we published some of it" is not an acceptable answer to that question.
"""

GOLD_FIELD_CONTRACT = Contract(
    name="gold_fields_publish",
    layer="gold",
    checks=(
        Required("entity_id", Severity.FATAL),
        Required("field_name", Severity.FATAL),
        Required("valid_from", Severity.FATAL),
        Required("recorded_from", Severity.FATAL),
        Required("source", Severity.ERROR),
        InRange("confidence", 0.0, 1.0, Severity.ERROR),
        InRange("merit", 0.0, 1.0, Severity.ERROR),
    ),
    quarantine_limit=0.0,
    known_fields=(
        "value", "contested", "policy", "candidates_considered",
        "contributing_sources", "valid_to", "recorded_to",
    ),
)
"""The per-field provenance table, gated separately from the entity table.

A separate contract because it is a separate shape, and gating one against
the other's schema makes the drift report name every column of both as
missing or unexpected. It is also the table that answers "why do you think
she is CFO?", so `source` is required here even though the entity row's own
`resolution_method` is enough for the entity.
"""

CONTRACTS: dict[str, Contract] = {
    "bronze": BRONZE_CONTRACT,
    "silver": SILVER_CONTRACT,
    "gold": GOLD_CONTRACT,
    "gold_fields": GOLD_FIELD_CONTRACT,
}
