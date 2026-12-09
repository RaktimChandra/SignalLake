"""The serving layer.

Most of this is ordinary read endpoints over the gold tables. Three are the
reason the project exists, and they are the ones a buyer should be shown:

``GET /entities/{id}/explain``
    Why these records are one person, and why each published value won.
    Every competitor can return a contact record; being able to answer
    "why do you think she is CFO?" with the sources, the policy and the
    rejected alternatives is the differentiator.

``GET /entities/{id}/history``
    Two independent time axes. `valid_at` asks what was true in the world;
    `known_at` asks what we believed at the time. The pair answers "what did
    we tell you in October about her June title, and when did we find out we
    were wrong" — which single-timestamp storage physically cannot
    reconstruct.

``POST /erasure``
    Article 17, propagated through resolution: rows removed, golden fields
    re-decided, entities split where they no longer hold together, a
    tombstone so the subject does not return on the next ingest, and a
    hash-chained certificate.

Two design notes.

**Writes require a token; reads do not.** Erasure and ingest change state,
and erasure is irreversible by design. The token comes from the environment
and the service refuses to start a write path without one rather than
defaulting to open — a demo that ships with authentication disabled is a
demo that gets deployed with authentication disabled.

**Responses carry their own provenance.** Every entity response includes the
confidence, the contributing sources and whether a field is contested.
Returning a bare value and keeping the uncertainty in an internal dashboard
is how a customer ends up acting on a number nobody told them to distrust.
"""

from __future__ import annotations

import os
import secrets
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, status
from pydantic import BaseModel, Field

from signallake.core.erasure import ErasureRequest, Scope, SuppressionList
from signallake.core.temporal import as_instant
from signallake.eval.run import evaluate
from signallake.io.store import Store, Tables, open_store
from signallake.resolve.pipeline import Pipeline

API_TITLE = "SignalLake"
API_VERSION = "0.1.0"

WRITE_TOKEN_ENV = "SIGNALLAKE_WRITE_TOKEN"
STORE_ROOT_ENV = "SIGNALLAKE_STORE"
SALT_ENV = "SIGNALLAKE_ERASURE_SALT"


# --------------------------------------------------------------------------
# State
# --------------------------------------------------------------------------


@dataclass
class Service:
    """The pipeline and store one process serves from."""

    pipeline: Pipeline
    write_token: str
    token_was_generated: bool = False
    """True when no token was configured and one was minted at startup.

    Surfaced on /health so an operator can see that nobody can write to this
    instance — far better than silently allowing everybody to.
    """

    @property
    def store(self) -> Store:
        return self.pipeline.store


def build_service(
    *,
    store_root: str | None = None,
    write_token: str | None = None,
    salt: str | None = None,
) -> Service:
    """Assemble the service from the environment, with safe defaults.

    A missing write token mints a random one rather than disabling
    authentication. The failure mode of the alternative is a demo deployed
    with its write endpoints open, which is the single most common way a
    prototype becomes an incident.
    """
    root = store_root if store_root is not None else os.environ.get(STORE_ROOT_ENV)
    token = write_token or os.environ.get(WRITE_TOKEN_ENV) or ""
    generated = not token
    if generated:
        token = secrets.token_urlsafe(32)

    erasure_salt = salt or os.environ.get(SALT_ENV) or secrets.token_urlsafe(24)
    pipeline = Pipeline(
        store=open_store(root),
        suppression=SuppressionList(salt=erasure_salt),
    )
    return Service(
        pipeline=pipeline, write_token=token, token_was_generated=generated
    )


def get_service() -> Service:
    """The default service, built from the environment on first use.

    A dependency rather than a module global. The first version cached one
    service in a module-level variable, which meant two applications in one
    process shared it — so a test that built an empty service silently
    replaced the one another test was reading from, and nineteen tests
    failed in ways that pointed everywhere except the cause.

    `create_app` overrides this per application, so each app owns its
    service and nothing is shared except the environment.
    """
    return build_service()


def require_write_token(
    service: Annotated[Service, Depends(get_service)],
    x_signallake_token: Annotated[str | None, Header()] = None,
) -> Service:
    """Guard the state-changing endpoints.

    Compared with `compare_digest`, not `==`. The timing difference on a
    string comparison is small but it is free to avoid, and a token check is
    exactly the place where "small" has a habit of being enough.
    """
    supplied = x_signallake_token or ""
    if not secrets.compare_digest(supplied, service.write_token):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=(
                f"a valid {WRITE_TOKEN_ENV} must be supplied in the "
                f"X-SignalLake-Token header for write operations"
            ),
        )
    return service


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------


class FieldProvenance(BaseModel):
    field_name: str
    value: Any = None
    source: str = ""
    confidence: float = 0.0
    merit: float = 0.0
    contested: bool = False
    policy: str = ""
    candidates_considered: int = 0
    contributing_sources: list[str] = Field(default_factory=list)
    valid_from: str = ""
    recorded_from: str = ""


class EntitySummary(BaseModel):
    entity_id: str
    full_name: Any = None
    title: Any = None
    company: Any = None
    company_domain: Any = None
    email: Any = None
    phone: Any = None
    confidence: float = 0.0
    member_count: int = 0
    contested_fields: list[str] = Field(default_factory=list)
    resolution_method: str = ""

    @property
    def needs_review(self) -> bool:
        return bool(self.contested_fields)


class EntityDetail(EntitySummary):
    members: list[str] = Field(default_factory=list)
    cohesion: float | None = None
    density: float = 0.0
    valid_from: str = ""
    valid_to: str = ""
    recorded_from: str = ""
    fields: list[FieldProvenance] = Field(default_factory=list)


class Explanation(BaseModel):
    entity_id: str
    merged: bool
    """False for a single-record entity. Stated explicitly rather than left
       to an empty evidence list, because "no merge was made" and "a merge
       was made but cannot be explained" are opposite answers and must not
       render the same way."""
    member_count: int = 0
    why_one_entity: list[str] = Field(default_factory=list)
    """The clustering evidence: which pairs justified the merge, and how
       strongly. A merge nobody can account for is a merge nobody should
       trust."""
    fields: list[FieldProvenance] = Field(default_factory=list)
    contested_fields: list[str] = Field(default_factory=list)


class HistoryRow(BaseModel):
    field_name: str
    value: Any = None
    valid_from: str
    valid_to: str
    recorded_from: str
    recorded_to: str
    is_current_belief: bool
    days_stale: int | None = None


class IngestRequest(BaseModel):
    source: str = Field(min_length=1, max_length=200)
    rows: list[dict[str, Any]] = Field(min_length=1, max_length=10_000)
    batch_id: str | None = None


class IngestResponse(BaseModel):
    batch_id: str
    received: int
    captured: int
    suppressed: int
    conformed: int
    entities: int
    completed: bool
    stopped_at: str = ""
    stop_reason: str = ""
    needs_attention: bool = False
    seconds: float = 0.0


class ErasureBody(BaseModel):
    subject: str = Field(min_length=1, max_length=400)
    scope: Scope = Scope.FULL
    reference: str = Field(default="", max_length=200)


class ErasureResponse(BaseModel):
    subject_digest: str
    scope: str
    records_removed: int
    raw_rows_removed: int
    golden_fields_rewritten: int
    history_rows_removed: int
    clusters_split: list[tuple[str, int]] = Field(default_factory=list)
    entities_before: int
    entities_after: int
    certificate_sequence: int | None = None
    certificate_digest: str = ""
    chain_intact: bool = True
    tombstone_written: bool = False


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _rows(store: Store, table: str) -> list[dict[str, Any]]:
    return store.read(table) if store.exists(table) else []


def _as_list(value: Any) -> list[str]:
    """Coerce a stored list column back to a list.

    Delta stores nested values as JSON text, so the same logical column
    arrives as a list from MemoryStore and as a string from DeltaStore.
    Normalising here rather than in each endpoint keeps the responses
    identical whichever store is configured — the port's promise, honoured
    at the last mile.
    """
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    text = str(value).strip()
    if not text or text in ("[]", "null"):
        return []
    if text.startswith("["):
        import json

        try:
            parsed = json.loads(text)
        except ValueError:
            return [text]
        return [str(item) for item in parsed] if isinstance(parsed, list) else [text]
    return [part.strip() for part in text.split(",") if part.strip()]


def _entity_rows(store: Store) -> list[dict[str, Any]]:
    return _rows(store, Tables.GOLD)


def _find_entity(store: Store, entity_id: str) -> dict[str, Any]:
    for row in _entity_rows(store):
        if str(row.get("entity_id")) == entity_id:
            return row
    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"no entity {entity_id!r} is published",
    )


def _fields_for(store: Store, entity_id: str) -> list[FieldProvenance]:
    return [
        FieldProvenance(
            field_name=str(row.get("field_name", "")),
            value=row.get("value"),
            source=str(row.get("source", "")),
            confidence=float(row.get("confidence") or 0.0),
            merit=float(row.get("merit") or 0.0),
            contested=bool(row.get("contested")),
            policy=str(row.get("policy", "")),
            candidates_considered=int(row.get("candidates_considered") or 0),
            contributing_sources=_as_list(row.get("contributing_sources")),
            valid_from=str(row.get("valid_from", "")),
            recorded_from=str(row.get("recorded_from", "")),
        )
        for row in _rows(store, Tables.GOLD_FIELDS)
        if str(row.get("entity_id")) == entity_id
    ]


def _summary(row: dict[str, Any]) -> EntitySummary:
    return EntitySummary(
        entity_id=str(row.get("entity_id", "")),
        full_name=row.get("full_name"),
        title=row.get("title"),
        company=row.get("company"),
        company_domain=row.get("company_domain"),
        email=row.get("email"),
        phone=row.get("phone"),
        confidence=float(row.get("confidence") or 0.0),
        member_count=int(row.get("member_count") or 0),
        contested_fields=_as_list(row.get("contested_fields")),
        resolution_method=str(row.get("resolution_method", "")),
    )


# --------------------------------------------------------------------------
# The application
# --------------------------------------------------------------------------


def create_app(service: Service | None = None) -> FastAPI:
    """Build the application, optionally around a supplied service."""
    app = FastAPI(
        title=API_TITLE,
        version=API_VERSION,
        summary="Entity resolution with provenance, bitemporal history and "
                "propagated erasure.",
    )

    # ---- health and metadata -------------------------------------------

    @app.get("/health", tags=["meta"])
    def health(
        service: Annotated[Service, Depends(get_service)]
    ) -> dict[str, Any]:
        store = service.store
        return {
            "status": "ok",
            "version": API_VERSION,
            "store": type(store).__name__,
            "tables": store.tables(),
            "entities": len(_entity_rows(store)),
            "write_token_configured": not service.token_was_generated,
            "note": (
                None if not service.token_was_generated else
                f"no {WRITE_TOKEN_ENV} was set, so a random token was minted "
                f"at startup and write endpoints are effectively closed"
            ),
        }

    @app.get("/coverage", tags=["meta"])
    def coverage(
        service: Annotated[Service, Depends(get_service)]
    ) -> dict[str, Any]:
        """Freshness as band counts, not one average.

        A population half fresh and half expired averages to the same figure
        as one that is uniformly adequate, and only one of those is sellable.
        """
        rows = _rows(service.store, Tables.GOLD_FIELDS)
        if not rows:
            return {"total": 0, "servable": 0, "servable_share": 0.0}
        bands = {"fresh": 0, "adequate": 0, "stale": 0, "expired": 0}
        servable = 0
        for row in rows:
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
        return {
            "total": len(rows),
            "servable": servable,
            "servable_share": round(servable / len(rows), 4),
            **bands,
        }

    # ---- entities --------------------------------------------------------

    @app.get("/entities", tags=["entities"], response_model=list[EntitySummary])
    def list_entities(
        service: Annotated[Service, Depends(get_service)],
        limit: Annotated[int, Query(ge=1, le=500)] = 50,
        offset: Annotated[int, Query(ge=0)] = 0,
        domain: str | None = None,
        contested_only: bool = False,
        min_confidence: Annotated[float, Query(ge=0.0, le=1.0)] = 0.0,
    ) -> list[EntitySummary]:
        rows = _entity_rows(service.store)
        selected = []
        for row in rows:
            summary = _summary(row)
            if domain and str(summary.company_domain or "") != domain:
                continue
            if contested_only and not summary.contested_fields:
                continue
            if summary.confidence < min_confidence:
                continue
            selected.append(summary)
        selected.sort(key=lambda item: (-item.confidence, item.entity_id))
        return selected[offset:offset + limit]

    @app.get("/entities/{entity_id}", tags=["entities"],
             response_model=EntityDetail)
    def get_entity(
        entity_id: str,
        service: Annotated[Service, Depends(get_service)],
    ) -> EntityDetail:
        row = _find_entity(service.store, entity_id)
        cohesion = row.get("cohesion")
        return EntityDetail(
            **_summary(row).model_dump(),
            members=_as_list(row.get("members")),
            cohesion=float(cohesion) if cohesion is not None else None,
            density=float(row.get("density") or 0.0),
            valid_from=str(row.get("valid_from", "")),
            valid_to=str(row.get("valid_to", "")),
            recorded_from=str(row.get("recorded_from", "")),
            fields=_fields_for(service.store, entity_id),
        )

    @app.get("/entities/{entity_id}/explain", tags=["entities"],
             response_model=Explanation)
    def explain_entity(
        entity_id: str,
        service: Annotated[Service, Depends(get_service)],
    ) -> Explanation:
        """Why these records are one person, and why each value won.

        The endpoint a competitor cannot answer. Returning a contact record
        is commodity; accounting for it is not.
        """
        row = _find_entity(service.store, entity_id)
        fields = _fields_for(service.store, entity_id)
        members = int(row.get("member_count") or 0)
        evidence = _as_list(row.get("evidence"))
        if members < 2:
            evidence = [
                "one record, so no merge was made — this entity asserts "
                "nothing beyond what its single source said"
            ]
        return Explanation(
            entity_id=entity_id,
            merged=members > 1,
            member_count=members,
            why_one_entity=evidence,
            fields=fields,
            contested_fields=[f.field_name for f in fields if f.contested],
        )

    @app.get("/entities/{entity_id}/history", tags=["entities"],
             response_model=list[HistoryRow])
    def entity_history(
        entity_id: str,
        service: Annotated[Service, Depends(get_service)],
        valid_at: str | None = Query(
            None,
            description="What was true in the world at this instant.",
        ),
        known_at: str | None = Query(
            None,
            description="What we believed at this instant. Set both to ask "
                        "what we used to think about a past state.",
        ),
    ) -> list[HistoryRow]:
        """The bitemporal view, filtered on either axis.

        Published gold rows are the current belief, so every row returned
        here is open on both axes until a correction closes it. The filters
        are applied rather than ignored so that a query against a past
        instant returns nothing instead of silently returning the present —
        answering a question about October with today's data is worse than
        answering it with nothing.
        """
        _find_entity(service.store, entity_id)
        now = datetime.now(timezone.utc)
        valid_instant = as_instant(valid_at, default=now)
        known_instant = as_instant(known_at, default=now)

        rows: list[HistoryRow] = []
        for row in _rows(service.store, Tables.GOLD_FIELDS):
            if str(row.get("entity_id")) != entity_id:
                continue
            valid_from = as_instant(row.get("valid_from"), default=now)
            valid_to = as_instant(row.get("valid_to"), default=now)
            recorded_from = as_instant(row.get("recorded_from"), default=now)
            recorded_to = as_instant(row.get("recorded_to"), default=now)
            if not (valid_from <= valid_instant < valid_to):
                continue
            if not (recorded_from <= known_instant < recorded_to):
                continue
            rows.append(HistoryRow(
                field_name=str(row.get("field_name", "")),
                value=row.get("value"),
                valid_from=str(row.get("valid_from", "")),
                valid_to=str(row.get("valid_to", "")),
                recorded_from=str(row.get("recorded_from", "")),
                recorded_to=str(row.get("recorded_to", "")),
                is_current_belief=True,
            ))
        return sorted(rows, key=lambda item: item.field_name)

    # ---- queues ----------------------------------------------------------

    @app.get("/review", tags=["queues"])
    def review_queue(
        service: Annotated[Service, Depends(get_service)],
        limit: Annotated[int, Query(ge=1, le=500)] = 50,
    ) -> list[dict[str, Any]]:
        """Fields where two credible sources disagree, narrowest margin first.

        Surfaced rather than resolved. Quietly picking one of two credible
        answers ships the wrong value with the confidence of a sure one, and
        nobody finds out until it is in front of a prospect.
        """
        return _rows(service.store, Tables.REVIEW)[:limit]

    @app.get("/refresh", tags=["queues"])
    def refresh_queue(
        service: Annotated[Service, Depends(get_service)],
        limit: Annotated[int, Query(ge=1, le=500)] = 50,
    ) -> list[dict[str, Any]]:
        """What to re-verify next, highest cost of being wrong first."""
        return _rows(service.store, Tables.REFRESH)[:limit]

    # ---- benchmark -------------------------------------------------------

    @app.get("/benchmark", tags=["meta"])
    def benchmark() -> dict[str, Any]:
        """Run the labelled seed set and report precision and recall.

        Served rather than kept in CI so the claim is checkable by whoever
        is being shown the system, on the spot.
        """
        result = evaluate()
        return {
            **result.benchmark.as_row(),
            "passed": result.passed,
            "mistakes": result.benchmark.mistake_rows(),
        }

    # ---- writes ----------------------------------------------------------

    @app.post("/ingest", tags=["writes"], response_model=IngestResponse,
              status_code=status.HTTP_202_ACCEPTED)
    def ingest(
        body: IngestRequest,
        service: Annotated[Service, Depends(require_write_token)],
    ) -> IngestResponse:
        report = service.pipeline.run(
            body.rows, source=body.source, batch_id=body.batch_id
        )
        return IngestResponse(
            batch_id=report.batch_id,
            received=report.bronze.received if report.bronze else 0,
            captured=report.bronze.captured if report.bronze else 0,
            suppressed=report.bronze.suppressed if report.bronze else 0,
            conformed=report.silver.conformed if report.silver else 0,
            entities=report.entities,
            completed=report.completed,
            stopped_at=report.stopped_at,
            stop_reason=report.stop_reason,
            needs_attention=report.needs_attention,
            seconds=round(report.duration_seconds, 3),
        )

    @app.post("/erasure", tags=["writes"], response_model=ErasureResponse)
    def erasure(
        body: ErasureBody,
        service: Annotated[Service, Depends(require_write_token)],
    ) -> ErasureResponse:
        """Article 17, propagated through resolution.

        Irreversible by design, which is why it sits behind the write token
        and why the response reports what it changed to *other* entities: an
        erasure routinely splits a cluster, and that is a change to other
        people's records made on this request.
        """
        store = service.store
        before = len(_entity_rows(store))
        report = service.pipeline.forget(
            ErasureRequest(
                body.subject,
                datetime.now(timezone.utc),
                scope=body.scope,
                reference=body.reference,
            )
        )
        return ErasureResponse(
            subject_digest=report.subject_digest[:16] + "…",
            scope=report.scope.value,
            records_removed=report.records_removed,
            raw_rows_removed=report.bronze_rows_removed,
            golden_fields_rewritten=len(report.fields_rewritten),
            history_rows_removed=report.history_rows_removed,
            clusters_split=report.clusters_split,
            entities_before=before,
            entities_after=len(_entity_rows(store)),
            certificate_sequence=(
                report.certificate.sequence if report.certificate else None
            ),
            certificate_digest=(
                report.certificate.digest[:16] + "…"
                if report.certificate else ""
            ),
            chain_intact=service.pipeline.certificates.is_intact,
            tombstone_written=report.tombstone is not None,
        )

    @app.get("/erasure/certificates", tags=["writes"])
    def certificates(
        service: Annotated[Service, Depends(get_service)]
    ) -> dict[str, Any]:
        """The erasure log and its verification.

        Readable without the write token on purpose: the point of a
        tamper-evident log is that anyone can check it, and the certificates
        carry counts and digests rather than any erased value.
        """
        chain = service.pipeline.certificates
        problems = chain.verify()
        return {
            "count": len(chain.certificates),
            "intact": not problems,
            "problems": problems,
            "certificates": chain.as_rows(),
        }

    if service is not None:
        # Scoped to this application, so two apps in one process cannot
        # reach into each other's state.
        app.dependency_overrides[get_service] = lambda: service

    return app


app = create_app()
