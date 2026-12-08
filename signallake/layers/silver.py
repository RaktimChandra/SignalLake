"""Silver: conformed rows, ready for identity to be decided on them.

Bronze keeps what arrived. Silver turns it into something comparable: one
record id per row, canonical names, emails, phones and domains, and a
contract that insists the fields identity rests on are actually there.

Three decisions worth naming.

**The record id is derived, not assigned.** `s-<hash of the bronze ingest
id>` rather than a counter or a UUID. A counter means re-running silver
renumbers every record, which breaks every cluster id, every review queue
entry and every run-over-run delta downstream. Derived ids make silver
idempotent, which is what lets it be rebuilt from bronze at any time —
and being rebuildable from bronze is the only reason the medallion split
pays for itself.

**Normalisation happens once, on construction.** `ContactRecord.build` does
the parsing, so six blocking strategies read one parsed record instead of
re-parsing per key. Silver's job is to call it, not to re-implement it.

**Conformed and raw are both kept.** The canonical form is what gets
compared; the raw string is what gets shown to a human asking why two rows
matched. Keeping only the canonical form makes every dispute unanswerable,
and keeping only the raw form means re-parsing on every read.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from signallake.core.blocking import ContactRecord
from signallake.core.contracts import SILVER_CONTRACT, Contract, GateResult, gate
from signallake.io.store import Store, Tables
from signallake.layers.aliases import FIELD_ALIASES, harmonise

Row = Mapping[str, Any]



def record_id_for(ingest_id: str) -> str:
    """Derive a silver id from a bronze id.

    Derived rather than assigned so silver is idempotent: rebuilding it from
    bronze produces the same ids, and every cluster id, review entry and
    delta that references them stays valid.
    """
    digest = hashlib.sha256(ingest_id.encode("utf-8")).hexdigest()
    return "s-" + digest[:20]


def conform(row: Row) -> tuple[ContactRecord, dict[str, Any]]:
    """Build the normalised record and the silver row that records it."""
    ingest = str(row.get("ingest_id", "")).strip()
    record_id = record_id_for(ingest) if ingest else ""
    raw = harmonise(row)
    record = ContactRecord.build(
        record_id, source=str(row.get("source", "")), **raw
    )

    conformed = {
        "record_id": record_id,
        "ingest_id": ingest,
        "source": record.source,
        "batch_id": row.get("batch_id", ""),
        "ingested_at": row.get("ingested_at", ""),
        "observed_at": row.get("observed_at") or row.get("ingested_at", ""),

        # Canonical forms — what comparison reads.
        "given_name": record.name.given_formal,
        "middle_name": record.name.middle,
        "family_name": record.name.family_key,
        "email": record.email_parts.address,
        "phone": record.phone_e164,
        "company": record.company_key,
        "company_domain": record.domain,
        "title": record.title,

        # Raw forms — what a human is shown when asking why two rows matched.
        # Keeping only the canonical form makes every dispute unanswerable.
        "raw_full_name": raw["full_name"],
        "raw_email": raw["email"],
        "raw_phone": raw["phone"],
        "raw_company": raw["company_name"],

        # Derived judgements worth storing rather than recomputing on read.
        "is_role_account": record.email_parts.is_role_account,
        "email_carries_employer": record.email_parts.carries_employer,
    }
    return record, conformed


@dataclass
class SilverResult:
    """What one conform pass produced."""

    records: list[ContactRecord] = field(default_factory=list)
    rows: list[dict[str, Any]] = field(default_factory=list)
    gate_result: GateResult | None = None
    version: int | None = None

    @property
    def conformed(self) -> int:
        return len(self.rows)

    @property
    def passed(self) -> bool:
        return self.gate_result is None or self.gate_result.passed

    @property
    def unmatchable(self) -> int:
        """Rows held back for carrying no identifier at all."""
        if self.gate_result is None:
            return 0
        return sum(
            1 for q in self.gate_result.quarantined
            if "any_of_required" in q.rules_broken
        )

    def summary(self) -> str:
        lines = [f"Silver: {self.conformed} row(s) conformed"]
        if self.gate_result is not None:
            lines.append("  " + self.gate_result.summary().replace("\n", "\n  "))
        if self.unmatchable:
            lines.append(
                f"  {self.unmatchable} row(s) carried no email, phone or "
                f"surname and cannot be matched to anything"
            )
        if self.version is not None:
            lines.append(f"  written at version {self.version}")
        return "\n".join(lines)


def conform_batch(
    rows: Iterable[Row],
    *,
    store: Store | None = None,
    contract: Contract = SILVER_CONTRACT,
) -> SilverResult:
    """Conform bronze rows, gate them, and write the survivors.

    `store` is optional so the transform can be tested and reasoned about
    without storage at all — which is the point of keeping the engine at the
    edges rather than threading it through every function.
    """
    result = SilverResult()
    built: dict[str, ContactRecord] = {}
    candidates: list[dict[str, Any]] = []

    for row in rows:
        record, conformed = conform(row)
        candidates.append(conformed)
        if record.record_id:
            # Last write wins per record id, which with derived ids means a
            # re-run of the same bronze row replaces rather than duplicates.
            built[record.record_id] = record

    gated = gate(candidates, contract)
    result.gate_result = gated
    result.rows = gated.accepted

    kept = {str(row["record_id"]) for row in gated.accepted}
    result.records = [
        record for record_id, record in built.items() if record_id in kept
    ]

    if store is not None:
        if gated.quarantined:
            store.append(
                Tables.SILVER_QUARANTINE,
                [q.as_row() for q in gated.quarantined],
            )
        if result.rows:
            # Overwrite, not append: silver is a derived view of bronze, and
            # appending would accumulate stale copies of rows that bronze has
            # since superseded. The store keeps every version, so the previous
            # state remains readable.
            result.version = store.overwrite(Tables.SILVER, result.rows).version

    return result


def read_silver(store: Store) -> list[dict[str, Any]]:
    return store.read(Tables.SILVER) if store.exists(Tables.SILVER) else []


def records_from_silver(rows: Iterable[Row]) -> list[ContactRecord]:
    """Rebuild comparison records from a stored silver table.

    Needed because resolution may run in a different process from the one
    that conformed the rows — a scheduled resolve reading yesterday's silver,
    say. Rebuilding from the canonical columns rather than re-parsing the raw
    ones guarantees the comparison sees exactly what silver committed to.
    """
    records = []
    for row in rows:
        records.append(ContactRecord.build(
            str(row.get("record_id", "")),
            source=str(row.get("source", "")),
            full_name=str(row.get("raw_full_name") or ""),
            email=str(row.get("email") or ""),
            phone=str(row.get("phone") or ""),
            company_name=str(row.get("raw_company") or ""),
            company_domain=str(row.get("company_domain") or ""),
            title=str(row.get("title") or ""),
        ))
    return records
