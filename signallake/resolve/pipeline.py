"""The pipeline: bronze → silver → gold, with one report at the end.

Three things this module is careful about, because they are what makes a
pipeline trustworthy rather than merely runnable.

**It stops where stopping is right.** A bronze gate failure means the
connector is broken, so silver is not attempted — conforming rows whose
provenance is missing would put them beyond decay, audit and erasure for
good, and bronze is append-only. A silver failure likewise stops gold.
Carrying on regardless is how a layer ends up half populated while the run
reports success.

**One report, assembled as it goes.** Not a log to read afterwards: an
object with counts, gate verdicts and the queues, so a scheduled run can be
judged by a person who was not watching. Every stage's own result hangs off
it, so a question about a specific row is answerable without re-running.

**Resolution is separable from publishing.** `run` does everything, but
`resolve_only` exists because changing a survivorship weight should not
require re-blocking and re-scoring a million records. The expensive half and
the opinionated half have different change rates, and a pipeline that
couples them discourages exactly the tuning it should invite.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from signallake.core.cluster import Thresholds
from signallake.core.contracts import (
    BRONZE_CONTRACT,
    GOLD_CONTRACT,
    GOLD_FIELD_CONTRACT,
    SILVER_CONTRACT,
    Contract,
)
from signallake.core.erasure import (
    CertificateChain,
    ErasureReport,
    ErasureRequest,
    SuppressionList,
    erase,
    find_subject_records,
)
from signallake.io.store import Store, Tables, open_store
from signallake.layers import bronze as bronze_layer
from signallake.layers import gold as gold_layer
from signallake.layers import silver as silver_layer
from signallake.layers.aliases import identifiers

Row = Mapping[str, Any]


class Stage(str):
    BRONZE = "bronze"
    SILVER = "silver"
    GOLD = "gold"


@dataclass
class RunReport:
    """Everything a person who was not watching needs to judge the run."""

    batch_id: str
    started_at: datetime
    """Business time: the instant the run is reasoning *about*. Injectable,
       because every bitemporal stamp in the output derives from it."""
    finished_at: datetime | None = None
    elapsed_seconds: float = 0.0
    """Wall-clock cost, measured on a monotonic clock.

    Separate from the timestamps on purpose. Deriving a duration by
    subtracting started_at from the real clock mixes the two and reports
    nonsense whenever business time is injected — which is every test and
    every backfill.
    """
    bronze: bronze_layer.BronzeResult | None = None
    silver: silver_layer.SilverResult | None = None
    resolution: gold_layer.Resolution | None = None
    gold: gold_layer.GoldResult | None = None
    stopped_at: str = ""
    stop_reason: str = ""
    suppressed_on_rebuild: int = 0
    """Bronze rows a tombstone caught during the silver rebuild.

    Non-zero means a subject's bronze rows outlived their erasure — worth
    seeing, because it is the symptom of a purge that did not complete.
    """

    @property
    def completed(self) -> bool:
        return not self.stopped_at and self.gold is not None

    @property
    def duration_seconds(self) -> float:
        return self.elapsed_seconds

    @property
    def entities(self) -> int:
        return self.gold.published if self.gold else 0

    @property
    def needs_attention(self) -> bool:
        """True when a person should look at this run.

        A stop, a contested entity or a non-empty refresh queue all qualify.
        A clean run with nothing queued is the only case that needs no one,
        and saying so explicitly is what makes the other cases visible.
        """
        if self.stopped_at:
            return True
        if self.gold is None:
            return True
        return bool(self.gold.contested_entities or self.gold.refresh)

    def summary(self) -> str:
        lines = [
            f"Run {self.batch_id} "
            f"({'completed' if self.completed else 'STOPPED'}) "
            f"in {self.duration_seconds:.2f}s"
        ]
        for stage in (self.bronze, self.silver, self.resolution, self.gold):
            if stage is not None:
                lines.append(stage.summary())
        if self.stopped_at:
            lines.append(
                f"STOPPED after {self.stopped_at}: {self.stop_reason}"
            )
            lines.append(
                "  later stages were not attempted — a layer built on a "
                "failed one is worse than an empty layer, because nothing "
                "downstream can tell the difference"
            )
        return "\n".join(lines)

    def as_row(self) -> dict[str, Any]:
        return {
            "Batch": self.batch_id,
            "Started": self.started_at.isoformat(timespec="seconds"),
            "Seconds": round(self.duration_seconds, 3),
            "Received": self.bronze.received if self.bronze else 0,
            "Captured": self.bronze.captured if self.bronze else 0,
            "Suppressed": self.bronze.suppressed if self.bronze else 0,
            "Conformed": self.silver.conformed if self.silver else 0,
            "Entities": self.entities,
            "Contested": len(self.gold.contested_entities) if self.gold else 0,
            "Queued for refresh": len(self.gold.refresh) if self.gold else 0,
            "Completed": "Yes" if self.completed else "",
            "Stopped at": self.stopped_at,
        }


@dataclass
class Pipeline:
    """One configured pipeline over one store."""

    store: Store = field(default_factory=open_store)
    suppression: SuppressionList | None = None
    certificates: CertificateChain = field(default_factory=CertificateChain)
    thresholds: Thresholds | None = None
    source_trust: Mapping[str, float] | None = None
    refresh_budget: int | None = 100

    # Contracts live here, not as default arguments inside the layer
    # functions. A default argument is bound once at import, so a deployment
    # could not swap a contract without editing the layer — which contradicts
    # the whole reason contracts are declarative data: loadable from config,
    # diffable in review, and showable to the person who owns the source.
    _loaded: bool = field(default=False, repr=False)
    bronze_contract: Contract = BRONZE_CONTRACT
    silver_contract: Contract = SILVER_CONTRACT
    gold_contract: Contract = GOLD_CONTRACT
    gold_field_contract: Contract = GOLD_FIELD_CONTRACT
    _clock_start: float = field(default_factory=time.monotonic, repr=False)

    def load(self) -> "Pipeline":
        """Restore the suppression list and certificate chain from the store.

        Called before anything that depends on them. Without it, erasure
        lasts exactly as long as the process that performed it: the
        tombstone reaches the table, the next invocation builds an empty
        suppression list, and the subject is re-ingested on the following
        crawl. In-process tests never catch it, because the list they assert
        against is the one still in memory — it took running the CLI twice.

        Idempotent, and a no-op for a store with nothing in it, so the
        in-memory path costs nothing.
        """
        if self._loaded:
            return self
        self._loaded = True
        if self.suppression is not None and self.store.exists(Tables.TOMBSTONES):
            self.suppression.load(self.store.read(Tables.TOMBSTONES))
        if self.store.exists(Tables.ERASURE_CERTIFICATES):
            self.certificates.load(
                self.store.read(Tables.ERASURE_CERTIFICATES)
            )
        return self

    def run(
        self,
        rows: Sequence[Row],
        *,
        source: str,
        batch_id: str | None = None,
        now: datetime | None = None,
    ) -> RunReport:
        """Ingest a batch and carry it through to published entities."""
        self.load()
        started = now or datetime.now(timezone.utc)
        clock = time.monotonic()
        report = RunReport(
            batch_id=batch_id or started.strftime("%Y%m%dT%H%M%S"),
            started_at=started,
        )
        self._clock_start = clock

        report.bronze = bronze_layer.ingest(
            rows,
            store=self.store,
            source=source,
            batch_id=report.batch_id,
            suppression=self.suppression,
            contract=self.bronze_contract,
            ingested_at=started,
        )
        if not report.bronze.passed:
            return self._stop(
                report, Stage.BRONZE,
                "the bronze gate failed, which means the connector is broken "
                "rather than the data being messy; conforming rows whose "
                "provenance is missing would put them permanently beyond "
                "decay, audit and erasure",
            )
        if not report.bronze.rows:
            return self._stop(
                report, Stage.BRONZE,
                "nothing was captured, so there is nothing to conform",
            )

        # Silver is rebuilt from the whole of bronze, not just this batch.
        # Resolution has to see every record to find a match, and a cluster
        # computed over one batch would split the same person across loads.
        #
        # Screened again on the way through. Erasure already removes the
        # subject's bronze rows, so this is the second line: a tombstone
        # written today must also cover rows captured before it existed, and
        # relying on the purge alone would mean one missed purge silently
        # republishes someone who asked to be forgotten.
        captured, resurrected = self._screen_bronze(
            bronze_layer.read_bronze(self.store)
        )
        report.suppressed_on_rebuild = resurrected
        report.silver = silver_layer.conform_batch(
            captured, store=self.store, contract=self.silver_contract
        )
        if not report.silver.passed:
            return self._stop(
                report, Stage.SILVER,
                "the silver gate failed, so the fields identity is decided "
                "on cannot be trusted for this batch",
            )
        if not report.silver.records:
            return self._stop(
                report, Stage.SILVER, "no records survived conforming"
            )

        report.resolution = gold_layer.resolve(
            report.silver.records, thresholds=self.thresholds
        )
        report.gold = gold_layer.publish(
            report.resolution,
            report.silver.rows,
            store=self.store,
            trust=self.source_trust,
            contract=self.gold_contract,
            field_contract=self.gold_field_contract,
            as_of=started,
            refresh_budget=self.refresh_budget,
        )
        if not report.gold.passed:
            return self._stop(
                report, Stage.GOLD,
                "the gold gate failed; a partial gold table is worse than a "
                "stale one because nothing downstream can tell the difference",
            )

        self._finish(report)
        return report

    def _finish(self, report: RunReport) -> RunReport:
        report.finished_at = datetime.now(timezone.utc)
        report.elapsed_seconds = time.monotonic() - self._clock_start
        return report

    def resolve_only(
        self, *, now: datetime | None = None
    ) -> tuple[gold_layer.Resolution, gold_layer.GoldResult]:
        """Re-resolve and re-publish from stored silver, skipping ingest.

        The reason this exists: changing a survivorship weight or a cluster
        threshold should not require re-crawling or re-conforming anything.
        """
        self.load()
        instant = now or datetime.now(timezone.utc)
        rows = silver_layer.read_silver(self.store)
        records = silver_layer.records_from_silver(rows)
        resolution = gold_layer.resolve(records, thresholds=self.thresholds)
        published = gold_layer.publish(
            resolution, rows, store=self.store,
            trust=self.source_trust,
            contract=self.gold_contract,
            field_contract=self.gold_field_contract,
            as_of=instant,
            refresh_budget=self.refresh_budget,
        )
        return resolution, published

    def forget(
        self,
        request: ErasureRequest,
        *,
        now: datetime | None = None,
    ) -> ErasureReport:
        """Carry out an erasure and re-publish what it changed.

        Re-publishing is not optional. Erasure can split a cluster, so the
        gold table that existed a moment ago asserts an entity for which no
        evidence remains — and leaving it there is the difference between
        erasing someone and merely deleting their rows.
        """
        self.load()
        instant = now or datetime.now(timezone.utc)
        if self.suppression is None:
            raise ValueError(
                "this pipeline has no suppression list, so an erasure could "
                "not be made to survive the next ingest"
            )

        rows = silver_layer.read_silver(self.store)
        records = silver_layer.records_from_silver(rows)
        resolution = gold_layer.resolve(records, thresholds=self.thresholds)
        published = gold_layer.publish(
            resolution, rows, trust=self.source_trust,
            contract=self.gold_contract,
            field_contract=self.gold_field_contract,
            as_of=instant,
            refresh_budget=self.refresh_budget,
        )

        # Gold labels a survivorship source as "<feed>:<record id>" so
        # provenance can name the exact row. Erasure has to match on the same
        # label or it reports no affected fields at all — which looks like a
        # clean erasure and is the opposite of one.
        def label(row: Mapping[str, Any]) -> str:
            return f"{row.get('source', '')}:{row.get('record_id', '')}"

        report, surviving, _ = erase(
            request,
            rows=rows,
            scores=resolution.scores,
            clusters=resolution.clusters,
            golden=published.records,
            history=published.history,
            suppression=self.suppression,
            chain=self.certificates,
            thresholds=self.thresholds,
            completed_at=instant,
            source_label=label,
            history_keys=self._history_keys_for(request, rows, resolution),
        )

        if report.removed_record_ids:
            self.store.overwrite(Tables.SILVER, surviving)
            # Bronze too. Bronze is append-only as a design principle, and
            # Article 17 outranks the principle — the same concession the
            # bitemporal log makes with purge(). Without this the erasure is
            # undone by the next run: silver is rebuilt from the whole of
            # bronze, so the subject's rows would be re-conformed and
            # re-resolved, and the only visible trace would be the entity
            # count going back up.
            #
            # It goes through the store's overwrite path rather than a
            # mutation, so the commit log still records that rows left and
            # when.
            report.bronze_rows_removed = self._purge_bronze()
            self.resolve_only(now=instant)

        # Full records, not the display rows. A chain persisted from
        # as_rows() cannot be verified on reload — the digests are
        # abbreviated and the payload fields reformatted — and a tombstone
        # persisted from as_row() holds a truncated digest that can never be
        # matched against an incoming value.
        self.store.overwrite(
            Tables.ERASURE_CERTIFICATES, self.certificates.as_records()
        )
        self.store.overwrite(Tables.TOMBSTONES, self.suppression.as_records())
        return report

    def _screen_bronze(
        self, rows: Sequence[Row]
    ) -> tuple[list[dict[str, Any]], int]:
        """Drop suppressed subjects from bronze rows.

        Screening happens on the *harmonised* view, not the raw columns. A
        source calling the field `work_email` or `direct_dial` must still be
        screened, and a suppression that only recognised one spelling would
        be a suppression that works for some feeds and not others — the kind
        of gap nobody notices until the subject complains a second time.
        """
        if self.suppression is None:
            return [dict(row) for row in rows], 0
        allowed: list[dict[str, Any]] = []
        dropped = 0
        for row in rows:
            if any(
                self.suppression.is_suppressed(value)
                for value in identifiers(row)
            ):
                dropped += 1
            else:
                allowed.append(dict(row))
        return allowed, dropped

    def _purge_bronze(self) -> int:
        """Rewrite bronze without any suppressed subject."""
        existing = bronze_layer.read_bronze(self.store)
        if not existing:
            return 0
        allowed, dropped = self._screen_bronze(existing)
        if dropped:
            self.store.overwrite(Tables.BRONZE, allowed)
        return dropped

    @staticmethod
    def _history_keys_for(
        request: ErasureRequest,
        rows: Sequence[Row],
        resolution: gold_layer.Resolution,
    ) -> Callable[[str], Sequence[str]]:
        """Map a subject onto the gold history keys that must be purged.

        Gold keys history by `<entity id>:<field>`, and a golden value is a
        *fusion* of several members' evidence — so there is no way to redact
        one contributor's share of a fused value. The whole entity's history
        is purged and rebuilt from the survivors by the re-publish that
        follows.

        That is a real cost and it is the right trade: the alternative is
        leaving history rows standing whose values were computed partly from
        the erased subject, which is exactly what Article 17 asks to be rid
        of. Members who were not erased lose their history depth, not their
        data, and the next publish re-establishes it.
        """
        subject_ids = set(
            find_subject_records(rows, request, id_field="record_id")
        )

        def keys(_value: str) -> Sequence[str]:
            entities: set[str] = set()
            for cluster in resolution.clusters.clusters:
                if subject_ids & set(cluster.members):
                    entities.add(gold_layer.entity_id_for(cluster.members))
            return [
                f"{entity_id}:{field_name}"
                for entity_id in sorted(entities)
                for field_name in gold_layer.GOLD_FIELDS
            ]

        return keys

    def _stop(self, report: RunReport, stage: str, reason: str) -> RunReport:
        report.stopped_at = stage
        report.stop_reason = reason
        return self._finish(report)
