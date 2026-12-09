"""Right to erasure, in a system whose whole purpose is fusing records.

GDPR Article 17 is straightforward in a system that stores rows. It is hard
here, because entity resolution *dissolves* a row into things that outlive
it:

1. **Golden values.** Their email may be the value the golden record serves.
   Deleting the source row leaves the value sitting in gold with no
   provenance — worse than before, because now it cannot even be traced.
2. **Cluster edges.** Their row may be the only link holding two other
   records together. Remove it and the cluster is no longer justified. An
   erasure that deletes rows but leaves the entity intact has silently
   invented an entity nobody has evidence for.
3. **Bitemporal history.** Every superseded belief about them is still
   queryable, which is precisely what the audit trail was built to do.
4. **Re-ingestion.** Erase them today, re-crawl the same source on Friday,
   and they are back. An erasure that does not survive the next load was a
   deletion, not an erasure.

So erasure here is four operations, and (2) and (4) are the ones usually
missing.

**Propagate.** Find every contribution — source rows, golden fields won *and
lost*, bitemporal rows — and remove them.

**Re-resolve.** Drop the erased records' edges and cluster again. Clusters
that only held together through an erased record *split*, and the report
says which, because that is a change to other people's records caused by
this request and somebody has to be able to see it.

**Suppress.** Leave a tombstone so the next ingest recognises and drops the
subject. The tombstone stores a salted hash, never the identifier.

**Certify.** Emit a hash-chained certificate. The chain is what makes the
log evidence rather than an assertion: each certificate commits to its
predecessor's digest, so removing or back-dating one breaks every link
after it, and `verify` finds exactly where.

**An honest note on the hashes.** A tombstone has to answer "is this
incoming address suppressed?", so it must be testable against a candidate
value by design — which means it is pseudonymisation, not anonymisation.
Anyone holding the salt can test a guessed address, and the salt lives in
the same deployment. What the salt buys is that a leaked tombstone table is
useless on its own: without it, the hashes cannot be enumerated against a
dictionary of common addresses offline. That is a real protection and worth
having, and it is not the same as the table containing no personal data.
Calling it anonymisation would be the kind of claim that fails an audit, so
it is written down here instead.
"""

from __future__ import annotations

import hashlib
import hmac
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any

from signallake.core.cluster import ClusterResult, Thresholds, cluster_pairs
from signallake.core.normalise import normalise_email, normalise_phone
from signallake.core.scoring import PairScore
from signallake.core.survivorship import GoldenRecord
from signallake.core.temporal import DAWN as DAWN_INSTANT
from signallake.core.temporal import BitemporalLog, as_instant

GENESIS = "0" * 64
"""Digest the first certificate chains from. A fixed, public value: the
   chain's first link has nothing before it, and inventing a random anchor
   would make the chain unverifiable by anyone who did not see its birth."""


class Scope(StrEnum):
    """How much of a subject's footprint a request covers."""

    FULL = "full"
    """Everything: rows, golden fields, history, plus a tombstone."""

    HISTORY_ONLY = "history_only"
    """Bitemporal history only, leaving the current record. For a subject
       exercising erasure over past states while remaining a contact."""

    SUPPRESS_ONLY = "suppress_only"
    """Tombstone only, removing nothing. For a do-not-contact request, which
       is a different right and must not quietly delete their record."""

    @property
    def removes_records(self) -> bool:
        return self is Scope.FULL

    @property
    def removes_history(self) -> bool:
        return self in (Scope.FULL, Scope.HISTORY_ONLY)

    @property
    def suppresses(self) -> bool:
        return self in (Scope.FULL, Scope.SUPPRESS_ONLY)


# --------------------------------------------------------------------------
# Hashing
# --------------------------------------------------------------------------


def subject_digest(value: str, *, salt: str) -> str:
    """Salted digest of a subject identifier.

    HMAC rather than a plain `sha256(salt + value)`: the construction is
    built for keyed digests, and length-extension on a bare hash is the
    classic way a home-rolled keyed hash goes wrong. The cost is identical.
    """
    if not salt:
        raise ValueError(
            "an erasure salt is required: unsalted tombstones can be "
            "enumerated against a dictionary of common addresses offline"
        )
    canonical = _canonical(value)
    return hmac.new(
        salt.encode("utf-8"), canonical.encode("utf-8"), hashlib.sha256
    ).hexdigest()


def _canonical(value: str) -> str:
    """Normalise before hashing, or the same person hashes two ways.

    `Priya@Acme.com` must land on the same tombstone as `priya@acme.com`, and
    `+1 415 555 0123` on the same one as `+14155550123`. Hashing the raw
    string instead means a suppression silently stops working the first time
    a source changes its formatting — and silently is the problem: nothing
    fails, the subject simply comes back.

    The same normalisers the resolution path uses, deliberately. A separate
    canonical form for erasure would drift from the one identity is decided
    on, and then the footprint search would miss rows the matcher had
    happily joined.
    """
    text = str(value or "").strip()
    if "@" in text:
        parsed = normalise_email(text)
        # An unparseable address falls through to the plain form rather than
        # hashing an empty string — otherwise every malformed value would
        # collide on one tombstone and suppress unrelated records.
        if parsed.address:
            return parsed.address
    elif any(character.isdigit() for character in text):
        phone = normalise_phone(text)
        if phone.e164:
            return phone.e164
    return " ".join(text.casefold().split())


# --------------------------------------------------------------------------
# Tombstones and suppression
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Tombstone:
    """A marker that a subject must not be re-ingested.

    Holds a digest and nothing else identifying. `reason` is a free-text
    category, never the value.
    """

    digest: str
    created_at: datetime
    reason: str = "article_17_erasure"

    def as_row(self) -> dict[str, Any]:
        """For display. The digest is truncated because nobody reading a
           table needs all 64 characters."""
        return {
            "Digest": self.digest[:16] + "…",
            "Created": self.created_at.isoformat(timespec="seconds"),
            "Reason": self.reason,
        }

    def as_record(self) -> dict[str, Any]:
        """For storage. The FULL digest, because a truncated one cannot be
           matched against and a tombstone that cannot be matched is not a
           tombstone."""
        return {
            "digest": self.digest,
            "created_at": self.created_at.isoformat(),
            "reason": self.reason,
        }

    @classmethod
    def from_record(cls, row: Mapping[str, Any]) -> Tombstone:
        return cls(
            digest=str(row["digest"]),
            created_at=as_instant(row.get("created_at"), default=DAWN_INSTANT),
            reason=str(row.get("reason") or "article_17_erasure"),
        )


@dataclass
class SuppressionList:
    """The set of subjects that must not come back.

    Checked at ingest. Without this, erasure lasts until the next crawl of
    the same source, which is to say it was never an erasure.
    """

    salt: str
    tombstones: dict[str, Tombstone] = field(default_factory=dict)

    def add(
        self,
        value: str,
        *,
        at: datetime | None = None,
        reason: str = "article_17_erasure",
    ) -> Tombstone:
        digest = subject_digest(value, salt=self.salt)
        existing = self.tombstones.get(digest)
        if existing is not None:
            # Idempotent: a repeated request must not reset the original
            # date, which is the one an audit asks about.
            return existing
        tombstone = Tombstone(
            digest=digest,
            created_at=at or datetime.now(timezone.utc),
            reason=reason,
        )
        self.tombstones[digest] = tombstone
        return tombstone

    def is_suppressed(self, value: str) -> bool:
        if not str(value or "").strip():
            return False
        return subject_digest(value, salt=self.salt) in self.tombstones

    def screen(
        self,
        rows: Iterable[Mapping[str, Any]],
        *,
        fields: Sequence[str] = ("email", "phone"),
    ) -> tuple[list[dict[str, Any]], int]:
        """Split an incoming batch into (allowed, suppressed_count).

        A row is dropped if *any* checked field matches. A subject who asked
        to be erased by email should not reappear because the same record
        also carries their phone number.
        """
        allowed: list[dict[str, Any]] = []
        dropped = 0
        for row in rows:
            if any(self.is_suppressed(row.get(name, "")) for name in fields):
                dropped += 1
            else:
                allowed.append(dict(row))
        return allowed, dropped

    def __len__(self) -> int:
        return len(self.tombstones)

    def as_records(self) -> list[dict[str, Any]]:
        """Every tombstone, in full, for persisting."""
        return [
            stone.as_record()
            for stone in sorted(
                self.tombstones.values(), key=lambda s: s.created_at
            )
        ]

    def load(self, rows: Iterable[Mapping[str, Any]]) -> int:
        """Restore tombstones from storage, keeping the earlier date on a clash.

        Without this an erasure lasts only as long as the process that
        carried it out: the tombstone reaches the table, the next run builds
        an empty suppression list, and the subject is re-ingested on the
        following crawl. In-process tests never see it, because the list
        they assert against is the one still in memory.
        """
        restored = 0
        for row in rows:
            if not row.get("digest"):
                continue
            stone = Tombstone.from_record(row)
            existing = self.tombstones.get(stone.digest)
            if existing is None or stone.created_at < existing.created_at:
                self.tombstones[stone.digest] = stone
            restored += 1
        return restored


# --------------------------------------------------------------------------
# Certificates
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Certificate:
    """Evidence that one erasure was carried out.

    Carries counts and digests, never the erased values. A certificate that
    recorded what it deleted would reintroduce exactly the data the request
    asked to remove, which is the most common way an erasure log becomes a
    liability of its own.
    """

    sequence: int
    subject_digest: str
    scope: Scope
    requested_at: datetime
    completed_at: datetime
    records_removed: int
    fields_rewritten: int
    history_rows_removed: int
    clusters_split: int
    previous_digest: str
    digest: str = ""

    def payload(self) -> str:
        """The exact bytes the digest commits to.

        Field order is fixed and explicit. Deriving this from `asdict` would
        make the chain's validity depend on dataclass field ordering, so a
        later refactor that reorders fields would invalidate every historical
        certificate without changing a single value.
        """
        return "|".join([
            str(self.sequence),
            self.subject_digest,
            self.scope.value,
            self.requested_at.isoformat(),
            self.completed_at.isoformat(),
            str(self.records_removed),
            str(self.fields_rewritten),
            str(self.history_rows_removed),
            str(self.clusters_split),
            self.previous_digest,
        ])

    def compute_digest(self) -> str:
        return hashlib.sha256(self.payload().encode("utf-8")).hexdigest()

    @property
    def is_intact(self) -> bool:
        return bool(self.digest) and self.digest == self.compute_digest()

    def as_record(self) -> dict[str, Any]:
        """For storage: every field the digest commits to, untruncated.

        A chain persisted from the display rows cannot be verified — the
        digests are abbreviated and the payload fields are reformatted, so
        recomputing gives a different answer and every certificate reads as
        tampered with.
        """
        return {
            "sequence": self.sequence,
            "subject_digest": self.subject_digest,
            "scope": self.scope.value,
            "requested_at": self.requested_at.isoformat(),
            "completed_at": self.completed_at.isoformat(),
            "records_removed": self.records_removed,
            "fields_rewritten": self.fields_rewritten,
            "history_rows_removed": self.history_rows_removed,
            "clusters_split": self.clusters_split,
            "previous_digest": self.previous_digest,
            "digest": self.digest,
        }

    @classmethod
    def from_record(cls, row: Mapping[str, Any]) -> Certificate:
        return cls(
            sequence=int(row["sequence"]),
            subject_digest=str(row["subject_digest"]),
            scope=Scope(str(row["scope"])),
            requested_at=as_instant(row.get("requested_at"), default=DAWN_INSTANT),
            completed_at=as_instant(row.get("completed_at"), default=DAWN_INSTANT),
            records_removed=int(row.get("records_removed") or 0),
            fields_rewritten=int(row.get("fields_rewritten") or 0),
            history_rows_removed=int(row.get("history_rows_removed") or 0),
            clusters_split=int(row.get("clusters_split") or 0),
            previous_digest=str(row.get("previous_digest") or GENESIS),
            digest=str(row.get("digest") or ""),
        )

    def as_row(self) -> dict[str, Any]:
        return {
            "#": self.sequence,
            "Subject": self.subject_digest[:16] + "…",
            "Scope": self.scope.value,
            "Requested": self.requested_at.date().isoformat(),
            "Completed": self.completed_at.date().isoformat(),
            "Records removed": self.records_removed,
            "Fields rewritten": self.fields_rewritten,
            "History rows removed": self.history_rows_removed,
            "Clusters split": self.clusters_split,
            "Digest": self.digest[:16] + "…",
        }


@dataclass
class CertificateChain:
    """Append-only, tamper-evident log of completed erasures."""

    certificates: list[Certificate] = field(default_factory=list)

    @property
    def head(self) -> str:
        return self.certificates[-1].digest if self.certificates else GENESIS

    def append(
        self,
        *,
        subject_digest: str,
        scope: Scope,
        requested_at: datetime,
        completed_at: datetime,
        records_removed: int,
        fields_rewritten: int,
        history_rows_removed: int,
        clusters_split: int,
    ) -> Certificate:
        draft = Certificate(
            sequence=len(self.certificates) + 1,
            subject_digest=subject_digest,
            scope=scope,
            requested_at=requested_at,
            completed_at=completed_at,
            records_removed=records_removed,
            fields_rewritten=fields_rewritten,
            history_rows_removed=history_rows_removed,
            clusters_split=clusters_split,
            previous_digest=self.head,
        )
        sealed = replace(draft, digest=draft.compute_digest())
        self.certificates.append(sealed)
        return sealed

    def verify(self) -> list[str]:
        """Problems found in the chain, in order. Empty means intact.

        Returns findings rather than raising: an auditor needs the full list,
        and stopping at the first break hides whether the rest of the chain
        is sound.
        """
        problems: list[str] = []
        expected_previous = GENESIS
        for index, certificate in enumerate(self.certificates, start=1):
            if certificate.sequence != index:
                problems.append(
                    f"certificate at position {index} claims sequence "
                    f"{certificate.sequence} — a certificate was removed or "
                    f"reordered"
                )
            if certificate.previous_digest != expected_previous:
                problems.append(
                    f"certificate {certificate.sequence} chains from "
                    f"{certificate.previous_digest[:12]}… but the previous "
                    f"digest is {expected_previous[:12]}…"
                )
            if not certificate.is_intact:
                problems.append(
                    f"certificate {certificate.sequence} has been altered: "
                    f"its contents no longer produce its digest"
                )
            expected_previous = certificate.digest
        return problems

    @property
    def is_intact(self) -> bool:
        return not self.verify()

    def as_rows(self) -> list[dict[str, Any]]:
        """For display."""
        return [c.as_row() for c in self.certificates]

    def as_records(self) -> list[dict[str, Any]]:
        """For storage, untruncated and in the digest's own field order."""
        return [c.as_record() for c in self.certificates]

    def load(self, rows: Iterable[Mapping[str, Any]]) -> int:
        """Restore a chain from storage, in sequence order.

        Replaces rather than appends: a chain is an ordered whole, and
        merging a stored chain into a partly-built one would renumber
        certificates and break every link after the join.
        """
        restored = [Certificate.from_record(row) for row in rows if row.get("digest")]
        restored.sort(key=lambda c: c.sequence)
        self.certificates = restored
        return len(restored)


# --------------------------------------------------------------------------
# Requests and reports
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ErasureRequest:
    """One subject's request."""

    subject_value: str
    requested_at: datetime
    scope: Scope = Scope.FULL
    match_fields: tuple[str, ...] = ("email", "phone")
    reference: str = ""
    """The requester's own ticket reference, for correlating with their
       records. Not a subject identifier, so it is safe to retain."""


@dataclass
class ErasureReport:
    """What one request actually did, including to other people's records."""

    request_reference: str
    subject_digest: str
    scope: Scope
    removed_record_ids: list[str] = field(default_factory=list)
    fields_rewritten: list[str] = field(default_factory=list)
    history_rows_removed: int = 0
    clusters_split: list[tuple[str, int]] = field(default_factory=list)
    """(original cluster id, number of entities it became). The collateral
       effect of the request, surfaced rather than buried."""
    entities_before: int = 0
    entities_after: int = 0
    tombstone: Tombstone | None = None
    certificate: Certificate | None = None
    bronze_rows_removed: int = 0
    """Raw captured rows removed. Append-only is a design principle; Article
       17 outranks it, and an erasure that leaves the raw rows in place is
       undone by the next rebuild."""

    @property
    def records_removed(self) -> int:
        return len(self.removed_record_ids)

    @property
    def is_complete(self) -> bool:
        """A request is complete when it produced a certificate.

        Deliberately not "when nothing failed". An erasure without a
        certificate cannot be proven to a regulator, and an unprovable
        erasure is not a finished one.
        """
        return self.certificate is not None

    def summary(self) -> str:
        lines = [
            f"Erasure {self.scope.value} for subject "
            f"{self.subject_digest[:12]}…"
            + (f" (ref {self.request_reference})" if self.request_reference else ""),
            f"  {self.records_removed} source record(s) removed",
            f"  {self.bronze_rows_removed} raw captured row(s) removed",
            f"  {len(self.fields_rewritten)} golden field(s) needed re-deciding",
            f"  {self.history_rows_removed} bitemporal row(s) removed",
        ]
        if self.clusters_split:
            lines.append(
                f"  {len(self.clusters_split)} cluster(s) no longer hold "
                f"together without the erased record(s):"
            )
            for cluster_id, became in self.clusters_split:
                lines.append(
                    f"    {cluster_id} became {became} separate entit"
                    f"{'y' if became == 1 else 'ies'}"
                )
        lines.append(
            f"  entities {self.entities_before} → {self.entities_after}"
        )
        if self.tombstone is not None:
            lines.append("  tombstone written; re-ingestion will be screened")
        if self.certificate is not None:
            lines.append(
                f"  certificate #{self.certificate.sequence} sealed "
                f"({self.certificate.digest[:12]}…)"
            )
        else:
            lines.append("  NO CERTIFICATE — this erasure cannot be proven")
        return "\n".join(lines)


# --------------------------------------------------------------------------
# Finding the footprint
# --------------------------------------------------------------------------


def find_subject_records(
    rows: Iterable[Mapping[str, Any]],
    request: ErasureRequest,
    *,
    id_field: str = "record_id",
) -> list[str]:
    """Every record id belonging to the subject.

    Matched on canonical forms, not raw strings, so a source that changed
    its capitalisation does not leave a record behind. A record left behind
    is the whole failure mode: erasure is judged on the row that survived,
    not the ninety-nine that went.
    """
    wanted = _canonical(request.subject_value)
    found: list[str] = []
    for row in rows:
        for name in request.match_fields:
            if _canonical(str(row.get(name, ""))) == wanted:
                record_id = str(row.get(id_field, ""))
                if record_id and record_id not in found:
                    found.append(record_id)
                break
    return found


def affected_fields(
    record: GoldenRecord, removed_sources: Iterable[str]
) -> list[str]:
    """Golden fields that must be re-decided once these sources are gone.

    Includes fields where the erased source *lost*. A losing candidate still
    contributed to consensus and to the contest margin, so removing it can
    change both the winner and whether the field is flagged — which is why
    `FieldDecision.sources` keeps the losers.
    """
    gone = set(removed_sources)
    return sorted(
        name for name, decision in record.fields.items()
        if gone & set(decision.sources)
    )


def recluster_without(
    record_ids: Iterable[str],
    scores: Sequence[PairScore],
    removed: Iterable[str],
    *,
    thresholds: Thresholds | None = None,
) -> ClusterResult:
    """Re-resolve with the erased records and all their edges gone.

    Dropping the edges is the step that makes erasure correct rather than
    cosmetic: a cluster justified only by a path through an erased record is
    no longer justified, and leaving it merged would assert an entity for
    which no evidence remains.
    """
    excluded = set(removed)
    kept_ids = [rid for rid in record_ids if rid not in excluded]
    kept_scores = [
        score for score in scores
        if score.left_id not in excluded and score.right_id not in excluded
    ]
    return cluster_pairs(kept_ids, kept_scores, thresholds)


def _split_clusters(
    before: ClusterResult, after: ClusterResult, removed: Iterable[str]
) -> list[tuple[str, int]]:
    """Clusters whose surviving members ended up in more than one entity."""
    excluded = set(removed)
    splits: list[tuple[str, int]] = []
    for cluster in before.clusters:
        survivors = [m for m in cluster.members if m not in excluded]
        if len(survivors) < 2:
            continue
        landed = {
            found.cluster_id
            for found in (after.cluster_of(member) for member in survivors)
            if found is not None
        }
        if len(landed) > 1:
            splits.append((cluster.cluster_id, len(landed)))
    return sorted(splits)


# --------------------------------------------------------------------------
# The orchestrator
# --------------------------------------------------------------------------


def erase(
    request: ErasureRequest,
    *,
    rows: Sequence[Mapping[str, Any]],
    scores: Sequence[PairScore],
    clusters: ClusterResult,
    golden: Mapping[str, GoldenRecord] | None = None,
    history: BitemporalLog | None = None,
    suppression: SuppressionList,
    chain: CertificateChain,
    thresholds: Thresholds | None = None,
    completed_at: datetime | None = None,
    history_keys: Callable[[str], Sequence[str]] | None = None,
    source_label: Callable[[Mapping[str, Any]], str] | None = None,
    id_field: str = "record_id",
) -> tuple[ErasureReport, list[dict[str, Any]], ClusterResult]:
    """Carry out one request and return (report, surviving rows, new clusters).

    Returns the new state rather than mutating the inputs, so a caller can
    diff before committing. An erasure that changes other people's entities
    — and (2) in this module's docstring means it routinely does — is not
    something to apply without the chance to look at it first.
    """
    stamp = completed_at or datetime.now(timezone.utc)
    digest = subject_digest(request.subject_value, salt=suppression.salt)
    report = ErasureReport(
        request_reference=request.reference,
        subject_digest=digest,
        scope=request.scope,
        entities_before=clusters.entity_count,
        entities_after=clusters.entity_count,
    )

    surviving = [dict(row) for row in rows]
    new_clusters = clusters

    if request.scope.removes_records:
        removed_ids = find_subject_records(rows, request, id_field=id_field)
        report.removed_record_ids = removed_ids

        if removed_ids:
            excluded = set(removed_ids)
            surviving = [
                dict(row) for row in rows
                if str(row.get(id_field, "")) not in excluded
            ]
            # How a source is *labelled* in a golden record is the caller's
            # convention — gold writes "crm:s-abc" so provenance can name the
            # exact row, not just the feed. Matching on a bare "source"
            # column here found nothing and silently reported zero affected
            # fields, which is the worst possible failure for an erasure:
            # it looks like a clean result. The caller supplies the labeller.
            label = source_label or (lambda row: str(row.get("source", "")))
            removed_sources = {
                label(row)
                for row in rows
                if str(row.get(id_field, "")) in excluded
            } - {""}
            for record in (golden or {}).values():
                for name in affected_fields(record, removed_sources):
                    report.fields_rewritten.append(f"{record.entity_id}.{name}")

            new_clusters = recluster_without(
                [str(row.get(id_field, "")) for row in rows],
                scores,
                removed_ids,
                thresholds=thresholds,
            )
            report.clusters_split = _split_clusters(
                clusters, new_clusters, removed_ids
            )
            report.entities_after = new_clusters.entity_count

    if request.scope.removes_history and history is not None:
        keys = (
            history_keys(request.subject_value)
            if history_keys is not None
            # `.keys()` is BitemporalLog's own method, not a mapping's —
            # dropping it (as a lint autofix did once) iterates the object
            # itself, which is not iterable.
            else [k for k in history.keys() if _subject_in_key(k, report)]  # noqa: SIM118
        )
        report.history_rows_removed = sum(history.purge(key) for key in keys)

    if request.scope.suppresses:
        report.tombstone = suppression.add(request.subject_value, at=stamp)

    report.certificate = chain.append(
        subject_digest=digest,
        scope=request.scope,
        requested_at=request.requested_at,
        completed_at=stamp,
        records_removed=report.records_removed,
        fields_rewritten=len(report.fields_rewritten),
        history_rows_removed=report.history_rows_removed,
        clusters_split=len(report.clusters_split),
    )
    return report, surviving, new_clusters


def _subject_in_key(key: str, report: ErasureReport) -> bool:
    """Default history-key match: keys prefixed with a removed record id.

    A deliberately narrow default. Bitemporal keys are caller-defined, so
    guessing cleverly would quietly purge the wrong subject's history —
    far worse than purging none. Callers with a real key scheme pass
    `history_keys`.
    """
    return any(key.startswith(f"{rid}:") for rid in report.removed_record_ids)
