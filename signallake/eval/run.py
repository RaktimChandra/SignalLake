"""Run the seeded dataset through the pipeline and score the result.

The one piece of machinery worth explaining is how a published entity is
traced back to a labelled seed row. Silver assigns its own record ids, so
the labels do not survive the journey on their own — and smuggling a
`seed_key` column through the layers would mean the evaluation runs against
a slightly different pipeline from the real one, which is the fastest way to
a benchmark that flatters.

Instead the correlation is recomputed from the determinism the layers were
built with: bronze's ingest id is a function of (source, batch, payload) and
silver's record id is a function of the ingest id. So the mapping is derived,
not carried — and if either id ever stopped being deterministic, this stops
working loudly rather than scoring the wrong rows quietly.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from dataclasses import replace as replace_dataclass

from signallake.core.contracts import SILVER_CONTRACT, Contract
from signallake.core.erasure import ErasureRequest, SuppressionList
from signallake.eval.benchmark import Benchmark, meets_bar, score
from signallake.eval.seed import SeedRecord, records, source_rows, truth
from signallake.io.store import MemoryStore, Store, Tables
from signallake.layers.bronze import ingest_id, payload_hash, stamp
from signallake.layers.silver import record_id_for
from signallake.resolve.pipeline import Pipeline, RunReport

DEFAULT_SOURCE = "seed"
DEFAULT_BATCH = "seed-001"
DEFAULT_SALT = "signallake-evaluation-salt"
AS_OF = datetime(2026, 12, 8, tzinfo=timezone.utc)

SEED_SILVER_CONTRACT: Contract = replace_dataclass(
    SILVER_CONTRACT, name="silver_conform_seed", quarantine_limit=0.10
)
"""Silver's contract with a looser quarantine limit, for the seed set only.

The seeded dataset is deliberately about 6% unidentifiable — case N exists
precisely to keep the quarantine path exercised — and production silver
stops a batch at 5%. So the first evaluation run tripped the circuit
breaker, which was the contract working correctly on a dataset no real feed
would resemble.

The limit is raised here rather than in SILVER_CONTRACT, and the dataset is
not padded with clean rows to dilute the ratio. Either of those would tune
the production bar to a benchmark, which is backwards: the benchmark exists
to test the pipeline, not the other way round. That this can be overridden
per run at all is why contracts are configuration on the Pipeline.
"""


def key_by_record_id(
    seeded: Sequence[SeedRecord] | None = None,
    *,
    source: str = DEFAULT_SOURCE,
    batch_id: str = DEFAULT_BATCH,
) -> dict[str, str]:
    """Map the silver record id each seed row will get back to its label.

    Derived by replaying the two id functions rather than by threading a
    label through the layers, so the evaluation measures the same pipeline
    that runs in production.
    """
    seeded = list(seeded or records())
    mapping: dict[str, str] = {}
    for record in seeded:
        stamped = stamp(
            [record.as_source_row()], source=source, batch_id=batch_id
        )[0]
        digest = payload_hash(stamped)
        silver_id = record_id_for(ingest_id(source, batch_id, digest))
        mapping[silver_id] = record.key
    return mapping


@dataclass
class EvaluationResult:
    """One scored run of the seeded dataset."""

    report: RunReport
    benchmark: Benchmark
    pipeline: Pipeline
    entity_groups: list[list[str]] = field(default_factory=list)
    unresolved: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return meets_bar(self.benchmark)[0]

    def summary(self) -> str:
        clear, problems = meets_bar(self.benchmark)
        lines = [
            "SignalLake evaluation on the seeded dataset",
            "",
            self.report.summary(),
            "",
            self.benchmark.summary(),
            "",
            f"Thresholds: {'MET' if clear else 'NOT MET'}",
        ]
        lines.extend(f"  {problem}" for problem in problems)
        return "\n".join(lines)


def evaluate(
    *,
    store: Store | None = None,
    source: str = DEFAULT_SOURCE,
    batch_id: str = DEFAULT_BATCH,
    salt: str = DEFAULT_SALT,
    as_of: datetime = AS_OF,
) -> EvaluationResult:
    """Ingest the seeded dataset, resolve it, and score it against the labels."""
    pipeline = Pipeline(
        store=store or MemoryStore(),
        suppression=SuppressionList(salt=salt),
        silver_contract=SEED_SILVER_CONTRACT,
    )
    report = pipeline.run(
        source_rows(), source=source, batch_id=batch_id, now=as_of
    )

    labels = key_by_record_id(source=source, batch_id=batch_id)
    groups: list[list[str]] = []
    scored_keys: list[str] = []

    if report.resolution is not None:
        for cluster in report.resolution.clusters.clusters:
            group = [labels[m] for m in cluster.members if m in labels]
            if group:
                groups.append(sorted(group))
                scored_keys.extend(group)

    benchmark = score(groups, truth(), scored_keys=scored_keys)
    quarantined = sorted(set(truth()) - set(scored_keys))

    return EvaluationResult(
        report=report,
        benchmark=benchmark,
        pipeline=pipeline,
        entity_groups=sorted(groups),
        unresolved=quarantined,
    )


def demonstrate_erasure(
    result: EvaluationResult,
    *,
    subject: str = "a.diallo@kestrel-bank.com",
    as_of: datetime = AS_OF,
) -> dict[str, Any]:
    """Erase the planted bridge record's subject and report what moved.

    Case L exists for this: one record carries the email of a second and the
    phone of a third, so it is the only thing holding the entity together.
    Running it here rather than only in a unit test means the headline claim
    — that erasure propagates through resolution — is demonstrated on the
    same dataset everything else is measured on.
    """
    store = result.pipeline.store
    if not store.exists(Tables.GOLD):
        return {
            "skipped": "nothing was published, so there is nothing to erase",
        }
    before = len(store.read(Tables.GOLD))
    report = result.pipeline.forget(
        ErasureRequest(subject, as_of, reference="SEED-DSR-1"), now=as_of
    )
    after = len(store.read(Tables.GOLD))
    return {
        "subject_digest": report.subject_digest[:16] + "…",
        "records_removed": report.records_removed,
        "raw_rows_removed": report.bronze_rows_removed,
        "golden_fields_rewritten": len(report.fields_rewritten),
        "history_rows_removed": report.history_rows_removed,
        "clusters_split": report.clusters_split,
        "entities_before": before,
        "entities_after": after,
        "certificate_sealed": report.certificate.sequence
        if report.certificate else None,
        "chain_intact": result.pipeline.certificates.is_intact,
        "summary": report.summary(),
    }


def main() -> int:
    """Print the evaluation. Exit non-zero when the thresholds are not met."""
    result = evaluate()
    print(result.summary())
    print()
    print("Entities as resolved (by seed label):")
    for group in result.entity_groups:
        marker = "  " if len(group) == 1 else "* "
        print(f"{marker}{', '.join(group)}")
    if result.unresolved:
        print()
        print("Quarantined before matching: " + ", ".join(result.unresolved))
    print()
    print("Erasure demonstration (case L — the bridge record):")
    erasure = demonstrate_erasure(result)
    print(erasure.get("summary", erasure.get("skipped", "")))
    return 0 if result.passed else 1


if __name__ == "__main__":  # pragma: no cover - entry point
    raise SystemExit(main())
