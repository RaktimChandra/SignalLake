"""Captures a resolved run as JSON for the console to render.

This used to emit a whole HTML page. It emits data now, and the console
owns presentation — which is the right split for a reason beyond taste:
the page is the one artefact a person actually interacts with, and
generating it from a Python string template meant every change to a hover
state went through a `.format()` call with doubled braces. Data here,
rendering there.

The console embeds this snapshot at build time and renders it immediately,
then refetches from a live API when one is configured. A dashboard that
only works against a running service shows an error page in the one meeting
that matters.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from signallake.eval.run import EvaluationResult, demonstrate_erasure, evaluate
from signallake.eval.seed import CASE_DESCRIPTIONS, summary_rows
from signallake.io.store import Tables

BAND_ORDER = ("fresh", "adequate", "stale", "expired")
"""Ordered best to worst. An ordinal scale, not a set of categories — the
   console renders it as a single-hue ramp for that reason."""

BAND_MEANING = {
    "fresh": "well corroborated, served without qualification",
    "adequate": "above the serve line, heading for the refresh queue",
    "stale": "withheld from serving until re-verified",
    "expired": "evidence has decayed past the point of usefulness",
}

SERVE_LINE_AFTER = "adequate"
"""The band after which values stop being served. The console draws the
   divider here rather than hard-coding an index."""


@dataclass(frozen=True)
class Snapshot:
    """One resolved run, as plain data."""

    built_at: str
    benchmark: dict[str, Any]
    coverage: dict[str, Any]
    entities: list[dict[str, Any]]
    fields: list[dict[str, Any]]
    pairs: list[dict[str, Any]]
    review: list[dict[str, Any]]
    refresh: list[dict[str, Any]]
    cases: list[dict[str, Any]]
    erasure: dict[str, Any]
    run: dict[str, Any]
    bands: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def as_json(self, *, indent: int | None = None) -> str:
        return json.dumps(self.as_dict(), indent=indent, default=str)


def _coverage_from(fields: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    bands = dict.fromkeys(BAND_ORDER, 0)
    servable = 0
    for row in fields:
        confidence = float(row.get("confidence") or 0.0)
        if confidence >= 0.75:
            bands["fresh"] += 1
        elif confidence >= 0.50:
            bands["adequate"] += 1
        elif confidence >= 0.25:
            bands["stale"] += 1
        else:
            bands["expired"] += 1
        servable += 1 if confidence >= 0.50 else 0
    total = len(fields)
    return {
        "total": total,
        "servable": servable,
        "servable_share": round(servable / total, 4) if total else 0.0,
        **bands,
    }


def _cases_from(result: EvaluationResult) -> list[dict[str, Any]]:
    failed = set(result.benchmark.cases_failed)
    return [
        {
            "case": row["Case"],
            "plants": CASE_DESCRIPTIONS[row["Case"]],
            "records": row["Records"],
            "people": row["Real people"],
            "must_merge": row["Must merge"],
            "passed": row["Case"] not in failed,
        }
        for row in summary_rows()
    ]


def _pairs_from(result: EvaluationResult) -> list[dict[str, Any]]:
    """Every scored pair, decomposed feature by feature.

    The console draws these as a signed waterfall, which is the only view
    that makes a Fellegi-Sunter score arguable rather than merely reported:
    a total of +18.13 says nothing, while "+9.27 domain, +8.26 surname,
    −6.64 generation" is a claim somebody can disagree with.
    """
    if result.report.resolution is None:
        return []

    labels = {}
    for cluster in result.report.resolution.clusters.clusters:
        for member in cluster.members:
            labels[member] = cluster.cluster_id

    pairs = []
    for score in result.report.resolution.scores:
        pairs.append({
            "left": score.left_id,
            "right": score.right_id,
            "score": round(score.score, 4),
            "vetoed": score.is_vetoed,
            "vetoes": list(score.vetoes),
            "thin": score.evidence_is_thin,
            "agreeing_groups": score.agreeing_groups,
            "cluster": labels.get(score.left_id, ""),
            "features": [
                {
                    "feature": feature.feature,
                    "agreement": feature.agreement.value,
                    "weight": round(feature.weight, 4),
                    "left": feature.left,
                    "right": feature.right,
                    "note": feature.note,
                }
                for feature in score.features
            ],
        })
    return sorted(pairs, key=lambda row: -row["score"])


def build(result: EvaluationResult | None = None) -> Snapshot:
    """Resolve the seeded dataset and capture everything the console shows."""
    result = result or evaluate()
    store = result.pipeline.store
    entities = store.read(Tables.GOLD) if store.exists(Tables.GOLD) else []
    fields = (
        store.read(Tables.GOLD_FIELDS)
        if store.exists(Tables.GOLD_FIELDS) else []
    )
    pairs = _pairs_from(result)

    # Last, because it mutates the store — its before/after counts are
    # captured rather than recomputed.
    erasure = demonstrate_erasure(result)

    return Snapshot(
        built_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        benchmark={
            **result.benchmark.as_row(),
            "passed": result.passed,
            "mistakes": result.benchmark.mistake_rows(),
        },
        coverage=_coverage_from(fields),
        entities=[dict(row) for row in entities],
        fields=[dict(row) for row in fields],
        pairs=pairs,
        review=store.read(Tables.REVIEW) if store.exists(Tables.REVIEW) else [],
        refresh=(
            store.read(Tables.REFRESH) if store.exists(Tables.REFRESH) else []
        ),
        cases=_cases_from(result),
        erasure=erasure,
        run={
            "received": result.report.bronze.received if result.report.bronze else 0,
            "captured": result.report.bronze.captured if result.report.bronze else 0,
            "conformed": result.report.silver.conformed if result.report.silver else 0,
            "quarantined": result.benchmark.records_quarantined,
            "entities": len(entities),
            "scored_pairs": len(pairs),
            "seconds": round(result.report.duration_seconds, 3),
        },
        bands={
            "order": list(BAND_ORDER),
            "meaning": dict(BAND_MEANING),
            "serve_line_after": SERVE_LINE_AFTER,
        },
    )


DEFAULT_PATH = Path("frontend/src/data/snapshot.json")


def write(path: str | Path = DEFAULT_PATH, *, indent: int | None = None) -> Path:
    """Write the snapshot where the console's build will pick it up."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(build().as_json(indent=indent) + "\n", encoding="utf-8")
    return target


def main() -> int:  # pragma: no cover - entry point
    import sys

    target = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PATH
    written = write(target)
    print(f"wrote {written} ({written.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":  # pragma: no cover - entry point
    raise SystemExit(main())
