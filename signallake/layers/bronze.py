"""Bronze: capture, verbatim, with the metadata that makes it accountable.

Bronze's only promise is that what arrived is what is stored. It validates
almost nothing, because the raw row is the evidence behind every later
decision, and a row rejected here is a row nobody can re-examine when a
golden value is disputed six months from now.

So bronze adds metadata and changes nothing else:

- `ingest_id` — a stable identity for this arrival, derived from the source,
  the batch and the payload. Derived rather than random, so re-running a
  failed batch produces the same ids instead of a second set of rows that
  look like new observations.
- `payload_hash` — what the row said, so an unchanged re-crawl is visibly an
  unchanged re-crawl rather than new evidence.
- `source`, `batch_id`, `ingested_at` — without these a row cannot be
  decayed, audited, or erased, which is why they are the two things the
  bronze contract does insist on.

**Suppression is screened before the write, not after.** Erasure's whole
point is that the subject is not captured again. Screening after would mean
every ingest briefly stores data the platform has undertaken to hold no
copy of, and "we deleted it again shortly afterwards" is not the undertaking
that was given.

Bronze appends. A re-crawl that finds the same value is a new arrival and is
stored as one — it is the *confidence* model that decides a repeat from one
source buys nothing, and collapsing duplicates here would hide the
information that decision depends on.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from signallake.core.contracts import BRONZE_CONTRACT, Contract, GateResult, gate
from signallake.core.erasure import SuppressionList
from signallake.io.store import Store, Tables
from signallake.layers.aliases import identifiers

Row = Mapping[str, Any]

RESERVED = ("ingest_id", "payload_hash", "batch_id", "ingested_at")
"""Columns bronze owns. A source field of the same name is preserved under a
   `src_` prefix rather than overwritten — silently replacing a source's own
   column is the kind of data loss that is never traced back."""


def payload_hash(row: Row) -> str:
    """Stable digest of a row's content, ignoring key order.

    Sorted keys and a canonical separator, because `json.dumps` on a dict
    whose insertion order differs between two crawls would otherwise report
    identical rows as different payloads — and then a stuck crawler would
    look like a stream of fresh evidence.
    """
    payload = {
        key: value for key, value in sorted(row.items())
        if key not in RESERVED
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                         default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def ingest_id(source: str, batch_id: str, digest: str) -> str:
    """Deterministic id for one arrival.

    Deterministic so that re-running a failed batch rewrites the same rows
    rather than appending a parallel set that later looks like independent
    corroboration.
    """
    seed = f"{source}|{batch_id}|{digest}".encode("utf-8")
    return "b-" + hashlib.sha256(seed).hexdigest()[:20]


@dataclass
class BronzeResult:
    """What one ingest did."""

    batch_id: str
    received: int = 0
    suppressed: int = 0
    rows: list[dict[str, Any]] = field(default_factory=list)
    gate_result: GateResult | None = None
    duplicates_within_batch: int = 0
    version: int | None = None

    @property
    def captured(self) -> int:
        return len(self.rows)

    @property
    def passed(self) -> bool:
        return self.gate_result is None or self.gate_result.passed

    def summary(self) -> str:
        lines = [
            f"Bronze batch {self.batch_id}: {self.received} received, "
            f"{self.captured} captured, {self.suppressed} suppressed"
        ]
        if self.duplicates_within_batch:
            lines.append(
                f"  {self.duplicates_within_batch} row(s) repeated the same "
                f"payload inside this batch"
            )
        if self.gate_result is not None:
            lines.append("  " + self.gate_result.summary().replace("\n", "\n  "))
        if self.version is not None:
            lines.append(f"  written at version {self.version}")
        return "\n".join(lines)


def stamp(
    rows: Iterable[Row],
    *,
    source: str,
    batch_id: str,
    ingested_at: datetime | None = None,
) -> list[dict[str, Any]]:
    """Add bronze's metadata without disturbing the payload."""
    at = (ingested_at or datetime.now(timezone.utc)).isoformat()
    stamped: list[dict[str, Any]] = []
    for row in rows:
        kept: dict[str, Any] = {}
        for key, value in row.items():
            # A source column colliding with one of ours keeps its value
            # under a prefix. Overwriting it would lose source data with no
            # trace of having done so.
            kept[f"src_{key}" if key in RESERVED else key] = value
        digest = payload_hash(kept)
        kept.update({
            "ingest_id": ingest_id(source, batch_id, digest),
            "payload_hash": digest,
            "source": kept.get("source") or source,
            "batch_id": batch_id,
            "ingested_at": at,
        })
        stamped.append(kept)
    return stamped


def ingest(
    rows: Sequence[Row],
    *,
    store: Store,
    source: str,
    batch_id: str,
    suppression: SuppressionList | None = None,
    contract: Contract = BRONZE_CONTRACT,
    ingested_at: datetime | None = None,
    screen_fields: Sequence[str] = ("email", "phone"),
) -> BronzeResult:
    """Screen, stamp, gate and append one batch.

    The order is the design. Screening first means a suppressed subject is
    never written; stamping before gating means a row that fails the contract
    still arrives in quarantine with its provenance attached, so it can be
    replayed rather than re-fetched.
    """
    result = BronzeResult(batch_id=batch_id, received=len(rows))

    screened: list[Row] = list(rows)
    if suppression is not None:
        # Screened on the harmonised identifiers, not on literal column
        # names. A feed sending `work_email` or `direct_dial` must be caught
        # here; checking for a column called `email` meant it was not, and
        # the erasure held only because the silver rebuild screened again.
        kept: list[Row] = []
        for row in rows:
            if any(suppression.is_suppressed(v) for v in identifiers(row)):
                result.suppressed += 1
            else:
                kept.append(row)
        screened = kept

    stamped = stamp(
        screened, source=source, batch_id=batch_id, ingested_at=ingested_at
    )

    seen: set[str] = set()
    for row in stamped:
        if row["payload_hash"] in seen:
            result.duplicates_within_batch += 1
        seen.add(row["payload_hash"])

    gated = gate(stamped, contract)
    result.gate_result = gated
    result.rows = gated.accepted

    if gated.quarantined:
        store.append(
            Tables.BRONZE_QUARANTINE,
            [q.as_row() | {"batch_id": batch_id} for q in gated.quarantined],
        )

    # A failed gate stops the write. Bronze's limit is near zero because the
    # only way to fail it is a broken connector, and appending a batch whose
    # provenance is missing would put rows beyond the reach of decay, audit
    # and erasure alike — permanently, since bronze is append-only.
    if gated.passed and result.rows:
        result.version = store.append(Tables.BRONZE, result.rows).version

    return result


def read_bronze(store: Store) -> list[dict[str, Any]]:
    return store.read(Tables.BRONZE) if store.exists(Tables.BRONZE) else []
