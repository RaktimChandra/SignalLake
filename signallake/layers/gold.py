"""Gold: resolved entities, bitemporally stamped, every value explained.

This is where the four core models meet. Blocking and scoring propose,
clustering decides, survivorship chooses each field, confidence says how
much to trust it, and the bitemporal stamp records both when it was true and
when we came to believe it. The gold contract then refuses to publish
anything missing provenance.

Two decisions here that are judgement calls rather than mechanics.

**Entity ids anchor on the lowest member record id, not on a hash of the
whole membership.** Hashing the member set is tidier and fully determined by
content, but it means every entity is renamed the moment one more record
joins — and customers hold onto entity ids. Anchoring keeps the id stable
through the common case (a cluster growing) and changes it only when the
anchor itself leaves, which is rare and is recorded. The cost is that the id
is no longer a pure function of the membership, so the membership is stored
alongside it; that is the cheaper half of the trade.

**Field candidates come from the member rows, not from the cluster.** Each
silver row contributes its own value, its own source and its own observation
date, so survivorship sees genuine independent evidence rather than a
pre-flattened cluster. Flattening first would collapse five sources into one
value and then ask which source to trust, which is the wrong question in the
wrong order.

Source trust is configuration, not a constant in the code path. A deployment
knows its own sources are better or worse than this default list, and
burying the numbers in a function is how they stop being reviewed.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from signallake.core.blocking import ContactRecord, candidate_pairs, iter_pairs
from signallake.core.cluster import Cluster, ClusterResult, Thresholds, cluster_pairs
from signallake.core.confidence import (
    Belief,
    Observation,
    coverage,
    refresh_queue,
)
from signallake.core.contracts import (
    GOLD_CONTRACT,
    GOLD_FIELD_CONTRACT,
    Contract,
    GateResult,
    gate,
)
from signallake.core.scoring import PairScore, score_pairs
from signallake.core.survivorship import (
    Candidate,
    GoldenRecord,
    assemble,
    review_queue,
)
from signallake.core.temporal import DAWN, FOREVER, BitemporalLog, as_instant
from signallake.io.store import Store, Tables

Row = Mapping[str, Any]

SOURCE_TRUST: dict[str, float] = {
    "sec_filing": 0.95,
    "careers_page": 0.80,
    "newsroom": 0.78,
    "bounce_check": 0.90,
    "signature_parse": 0.70,
    "crm": 0.65,
    "web_crawl": 0.45,
    "pattern_guess": 0.25,
    "aggregator": 0.30,
}
"""How much each source is believed, by name.

Configuration rather than a constant inside the scoring path: a deployment
knows its own sources better than this list does, and numbers buried in a
function stop being argued about — which for trust weights is the whole
point of having them.
"""

DEFAULT_TRUST = 0.40
"""An unknown source is believed less than a known mediocre one.

Deliberately below `crm` and `web_crawl`. A source nobody has assessed is
not a neutral source; the absence of an assessment is itself information,
and defaulting high lets a new connector quietly outrank a reviewed one.
"""

VERIFIED_FIELDS = ("email", "phone")
"""Fields where a source may claim to have actively checked the value."""

RESOLUTION_METHOD = "fellegi_sunter_blocked"

# Fields gold resolves, in the order a person reads them.
GOLD_FIELDS = (
    "full_name", "given_name", "family_name",
    "title", "seniority", "company", "company_domain",
    "email", "phone",
)

# Which silver column feeds each gold field. Mostly identical; the name
# fields differ because gold publishes the raw full name while comparison
# used the canonical parts.
SILVER_SOURCE_COLUMN: dict[str, str] = {
    "full_name": "raw_full_name",
    "given_name": "given_name",
    "family_name": "family_name",
    "title": "title",
    "seniority": "title",
    "company": "raw_company",
    "company_domain": "company_domain",
    "email": "email",
    "phone": "phone",
}


def trust_for(source: str, trust: Mapping[str, float] | None = None) -> float:
    table = trust if trust is not None else SOURCE_TRUST
    return float(table.get(source, DEFAULT_TRUST))


def entity_id_for(members: Sequence[str]) -> str:
    """Anchor the entity on its lowest member id.

    Stable while a cluster grows, which is the common case and the one
    customers feel. It changes if the anchor is erased or split away, and
    the membership is stored alongside so that change is traceable.

    The silver prefix is stripped rather than nested, so an id reads `e-abc`
    and not `e-s-abc`. Layered prefixes look harmless until someone parses
    one, and an id that has to be parsed is an id that will be parsed wrong.
    """
    if not members:
        return "e-unknown"
    return "e-" + min(members).removeprefix("s-")


# --------------------------------------------------------------------------
# Resolution
# --------------------------------------------------------------------------


@dataclass
class Resolution:
    """The matching stage, kept separate from the publishing stage."""

    records: dict[str, ContactRecord] = field(default_factory=dict)
    scores: list[PairScore] = field(default_factory=list)
    clusters: ClusterResult = field(default_factory=ClusterResult)
    blocking_summary: dict[str, Any] = field(default_factory=dict)

    @property
    def entity_count(self) -> int:
        return self.clusters.entity_count

    def summary(self) -> str:
        blocking = self.blocking_summary
        return (
            f"Resolution: {len(self.records)} record(s) → "
            f"{self.entity_count} entit{'y' if self.entity_count == 1 else 'ies'}; "
            f"{blocking.get('Candidate pairs', 0)} candidate pair(s) from "
            f"{blocking.get('Exhaustive pairs', 0)} possible "
            f"(reduction {blocking.get('Reduction ratio', 0)}); "
            f"{len(self.clusters.review_pairs)} pair(s) queued for review"
        )


def resolve(
    records: Sequence[ContactRecord],
    *,
    thresholds: Thresholds | None = None,
) -> Resolution:
    """Block, score and cluster.

    Separate from publishing because it is the expensive, re-runnable half:
    a changed threshold needs this run again, a changed survivorship policy
    does not.
    """
    blocking = candidate_pairs(records)
    by_id = {record.record_id: record for record in records}
    pairs = [(left, right) for left, right, _ in iter_pairs(blocking)]
    scores = score_pairs(by_id, pairs)
    clusters = cluster_pairs(by_id.keys(), scores, thresholds)
    return Resolution(
        records=by_id,
        scores=scores,
        clusters=clusters,
        blocking_summary=dict(blocking.summary()),
    )


# --------------------------------------------------------------------------
# Candidates from member rows
# --------------------------------------------------------------------------


def candidates_for(
    rows: Sequence[Row],
    field_name: str,
    *,
    trust: Mapping[str, float] | None = None,
) -> list[Candidate]:
    """Turn a cluster's member rows into survivorship candidates for one field.

    One candidate per member row, carrying that row's own source, trust and
    observation date — which is what makes the consensus and recency signals
    mean anything. Collapsing the rows first would hand survivorship a single
    pre-decided value and leave it nothing to weigh.
    """
    column = SILVER_SOURCE_COLUMN.get(field_name, field_name)
    built: list[Candidate] = []
    for row in rows:
        value = row.get(column)
        if value is None or not str(value).strip():
            continue
        source = str(row.get("source", "")) or "unknown"
        built.append(Candidate.build(
            value,
            source=f"{source}:{row.get('record_id', '')}",
            trust=trust_for(source, trust),
            observed_at=row.get("observed_at") or row.get("ingested_at"),
            verified=bool(row.get(f"{field_name}_verified"))
            and field_name in VERIFIED_FIELDS,
            valid_from=row.get("valid_from"),
            valid_to=row.get("valid_to"),
        ))
    return built


def beliefs_for(
    entity_id: str,
    record: GoldenRecord,
    rows: Sequence[Row],
    *,
    trust: Mapping[str, float] | None = None,
) -> list[Belief]:
    """Build a confidence belief per resolved field.

    Observations are keyed by the *underlying* source, not by the
    source-plus-record label survivorship uses. Two rows from one crawler
    must count as one piece of evidence, and the per-record label — needed
    upstream so provenance can name the exact row — would otherwise read as
    two independent sources and inflate confidence exactly as the noisy-OR
    model is designed to prevent.
    """
    built: list[Belief] = []
    for field_name, decision in record.fields.items():
        if decision.is_unsourced:
            continue
        belief = Belief(
            entity_id=entity_id, field_name=field_name, value=decision.value
        )
        column = SILVER_SOURCE_COLUMN.get(field_name, field_name)
        for row in rows:
            value = row.get(column)
            if value is None or not str(value).strip():
                continue
            if str(value).strip().casefold() != str(decision.value).strip().casefold():
                continue
            source = str(row.get("source", "")) or "unknown"
            belief.observe(Observation.build(
                source,
                trust=trust_for(source, trust),
                observed_at=row.get("observed_at") or row.get("ingested_at"),
                verified=bool(row.get(f"{field_name}_verified"))
                and field_name in VERIFIED_FIELDS,
            ))
        built.append(belief)
    return built


# --------------------------------------------------------------------------
# Publishing
# --------------------------------------------------------------------------


@dataclass
class GoldResult:
    """One publish: the entities, the evidence, and what was withheld."""

    entities: list[dict[str, Any]] = field(default_factory=list)
    fields: list[dict[str, Any]] = field(default_factory=list)
    records: dict[str, GoldenRecord] = field(default_factory=dict)
    beliefs: list[Belief] = field(default_factory=list)
    history: BitemporalLog = field(default_factory=BitemporalLog)
    gate_result: GateResult | None = None
    field_gate_result: GateResult | None = None
    review: list[dict[str, Any]] = field(default_factory=list)
    refresh: list[dict[str, Any]] = field(default_factory=list)
    coverage: dict[str, Any] = field(default_factory=dict)
    version: int | None = None

    @property
    def published(self) -> int:
        return len(self.entities)

    @property
    def passed(self) -> bool:
        """Both tables must pass. Publishing entities whose provenance was
           withheld would leave every value unexplainable."""
        return all(
            result is None or result.passed
            for result in (self.gate_result, self.field_gate_result)
        )

    @property
    def contested_entities(self) -> list[str]:
        return sorted(
            record.entity_id for record in self.records.values()
            if record.needs_review
        )

    def summary(self) -> str:
        lines = [f"Gold: {self.published} entit{'y' if self.published == 1 else 'ies'}"]
        if self.gate_result is not None:
            lines.append("  " + self.gate_result.summary().replace("\n", "\n  "))
        if self.coverage:
            lines.append(
                f"  servable fields: {self.coverage.get('servable', 0)}"
                f"/{self.coverage.get('total', 0)} "
                f"({self.coverage.get('servable_share', 0):.0%}) — "
                f"fresh {self.coverage.get('fresh', 0)}, "
                f"adequate {self.coverage.get('adequate', 0)}, "
                f"stale {self.coverage.get('stale', 0)}, "
                f"expired {self.coverage.get('expired', 0)}"
            )
        if self.contested_entities:
            lines.append(
                f"  {len(self.contested_entities)} entit"
                f"{'y' if len(self.contested_entities) == 1 else 'ies'} with a "
                f"contested field, queued for review rather than shipped as settled"
            )
        if self.refresh:
            lines.append(f"  {len(self.refresh)} field(s) queued for re-verification")
        if self.version is not None:
            lines.append(f"  written at version {self.version}")
        return "\n".join(lines)


def _members_rows(
    cluster: Cluster, by_record: Mapping[str, Row]
) -> list[dict[str, Any]]:
    return [dict(by_record[m]) for m in cluster.members if m in by_record]


def publish(
    resolution: Resolution,
    silver_rows: Sequence[Row],
    *,
    store: Store | None = None,
    trust: Mapping[str, float] | None = None,
    contract: Contract = GOLD_CONTRACT,
    field_contract: Contract = GOLD_FIELD_CONTRACT,
    as_of: datetime | None = None,
    refresh_budget: int | None = 100,
) -> GoldResult:
    """Assemble golden records from resolved clusters and publish them."""
    instant = as_of or datetime.now(timezone.utc)
    by_record = {str(row.get("record_id", "")): row for row in silver_rows}
    result = GoldResult()

    for cluster in resolution.clusters.clusters:
        rows = _members_rows(cluster, by_record)
        if not rows:
            continue
        entity_id = entity_id_for(cluster.members)

        record = assemble(
            entity_id,
            {
                name: candidates_for(rows, name, trust=trust)
                for name in GOLD_FIELDS
            },
            as_of=instant,
        )
        result.records[entity_id] = record
        beliefs = beliefs_for(entity_id, record, rows, trust=trust)
        result.beliefs.extend(beliefs)
        confidence_by_field = {
            belief.field_name: belief.confidence_at(instant) for belief in beliefs
        }

        # One bitemporal assertion per resolved field. Valid time comes from
        # the source where it said so and otherwise opens at DAWN — an
        # unstated start is "as far back as we know", not "starting today",
        # and dating it today would silently claim the fact is new.
        valid_from = min(
            (as_instant(row.get("valid_from"), default=DAWN) for row in rows),
            default=DAWN,
        )
        for field_name, decision in record.fields.items():
            if decision.is_unsourced:
                continue
            result.history.assert_value(
                f"{entity_id}:{field_name}",
                decision.value,
                valid_from=valid_from,
                recorded_at=instant,
                source=decision.winner.source if decision.winner else "",
                confidence=confidence_by_field.get(field_name, 0.0),
            )
            result.fields.append({
                "entity_id": entity_id,
                "field_name": field_name,
                "value": decision.value,
                "source": decision.winner.source if decision.winner else "",
                "merit": round(decision.merit, 4),
                "confidence": round(confidence_by_field.get(field_name, 0.0), 4),
                "contested": decision.is_contested,
                "policy": decision.weights.describe(),
                "candidates_considered": decision.considered,
                "contributing_sources": sorted(decision.sources),
                # All four stamps, both axes, written explicitly. The open
                # ends carry the FOREVER sentinel rather than being left out:
                # a missing recorded_to is indistinguishable from a row whose
                # belief was closed and the column dropped, and a query
                # filtering on an absent column silently matches nothing.
                "valid_from": valid_from.isoformat(),
                "valid_to": FOREVER.isoformat(),
                "recorded_from": instant.isoformat(),
                "recorded_to": FOREVER.isoformat(),
            })

        result.entities.append({
            "entity_id": entity_id,
            "members": sorted(cluster.members),
            "member_count": cluster.size,
            "cohesion": (
                round(cluster.cohesion, 4) if cluster.edges else None
            ),
            "density": round(cluster.density, 4),
            "split_from": cluster.split_from or "",
            "full_name": record.get("full_name"),
            "title": record.get("title"),
            "company": record.get("company"),
            "company_domain": record.get("company_domain"),
            "email": record.get("email"),
            "phone": record.get("phone"),
            "confidence": round(record.mean_merit, 4),
            "contested_fields": record.contested_fields,
            "resolution_method": RESOLUTION_METHOD,
            "valid_from": valid_from.isoformat(),
            "valid_to": FOREVER.isoformat(),
            "recorded_from": instant.isoformat(),
            "recorded_to": FOREVER.isoformat(),
            "evidence": cluster.explain(),
        })

    gated = gate(result.entities, contract)
    result.gate_result = gated
    result.entities = gated.accepted

    # The provenance table is gated on its own terms. It is the table that
    # answers "why do you think she is CFO?", so a field row without a source
    # or a stamp is worth no less scrutiny than an entity row without one.
    field_gated = gate(result.fields, field_contract)
    result.field_gate_result = field_gated
    result.fields = field_gated.accepted

    result.review = review_queue(result.records.values())
    plan = refresh_queue(result.beliefs, as_of=instant, budget=refresh_budget)
    result.refresh = plan.as_rows()
    result.coverage = coverage(result.beliefs, as_of=instant)

    if store is not None:
        held = gated.quarantined + field_gated.quarantined
        if held:
            store.append(
                Tables.GOLD_QUARANTINE, [q.as_row() for q in held]
            )
        # Gold's limit is zero, so any quarantined row stops the publish. A
        # partial gold table is worse than a stale one: downstream cannot
        # tell the difference, and "we published some of it" is not an
        # answer to a customer asking why a record vanished.
        if result.passed:
            result.version = _replace(store, Tables.GOLD, result.entities)
            _replace(store, Tables.GOLD_FIELDS, result.fields)
            _replace(store, Tables.REVIEW, result.review)
            _replace(store, Tables.REFRESH, result.refresh)

    return result


def _replace(store: Store, table: str, rows: Sequence[Row]) -> int | None:
    """Overwrite a derived table, emptying it when the result is empty.

    Guarding the write with `if rows:` leaves a stale table behind when a
    result legitimately becomes empty — erase every record held and the last
    published entity stayed visible, as did a review queue that had been
    cleared. A derived table has to track its source down to zero.

    Creating an empty table is still skipped: there is no schema to infer,
    and an absent table reads as "nothing published yet", which is true.
    """
    if not rows and not store.exists(table):
        return None
    return store.overwrite(table, list(rows)).version


def read_gold(store: Store) -> list[dict[str, Any]]:
    return store.read(Tables.GOLD) if store.exists(Tables.GOLD) else []
