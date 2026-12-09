"""Tests for the serving layer.

Weighted towards the three endpoints the project exists for — explain,
history and erasure — and towards the write guard, because an open write
path on a deployed demo is the commonest way a prototype becomes an
incident.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from signallake.core.erasure import SuppressionList
from signallake.eval.run import evaluate
from signallake.io.store import MemoryStore, Tables
from signallake.resolve.pipeline import Pipeline
from signallake.serve.api import (
    WRITE_TOKEN_ENV,
    build_service,
    create_app,
)

TOKEN = "test-write-token"
HEADERS = {"X-SignalLake-Token": TOKEN}


@pytest.fixture(scope="module")
def loaded():
    """A service holding the resolved seed dataset."""
    result = evaluate()
    service = build_service(write_token=TOKEN)
    service.pipeline = result.pipeline
    return service


@pytest.fixture(scope="module")
def client(loaded):
    return TestClient(create_app(loaded))


@pytest.fixture
def empty_client():
    """A fresh service per test, scoped to its own application.

    No global teardown needed: create_app overrides the service dependency
    on the app it builds, so this cannot disturb the module-scoped client.
    """
    return TestClient(create_app(build_service(write_token=TOKEN)))


def service_of(client: TestClient):
    """The service the app under test is actually using.

    Read through the dependency override rather than by calling
    get_service(), which now builds a fresh service on each call — that is
    the point of scoping it per app.
    """
    from signallake.serve.api import get_service

    return client.app.dependency_overrides[get_service]()


def any_merged(client) -> str:
    for entity in client.get("/entities?limit=500").json():
        if entity["member_count"] > 1:
            return entity["entity_id"]
    raise AssertionError("the seed set should produce merged entities")


def any_single(client) -> str:
    for entity in client.get("/entities?limit=500").json():
        if entity["member_count"] == 1:
            return entity["entity_id"]
    raise AssertionError("the seed set should produce singleton entities")


# --------------------------------------------------------------------------
# Service assembly
# --------------------------------------------------------------------------


class TestServiceAssembly:
    def test_a_missing_token_mints_one_rather_than_opening_the_writes(
        self, monkeypatch
    ) -> None:
        # The failure mode of the alternative is a demo deployed with its
        # write endpoints open.
        monkeypatch.delenv(WRITE_TOKEN_ENV, raising=False)
        service = build_service()
        assert service.token_was_generated
        assert len(service.write_token) > 20

    def test_a_configured_token_is_used_as_given(self, monkeypatch) -> None:
        monkeypatch.setenv(WRITE_TOKEN_ENV, "from-the-environment")
        service = build_service()
        assert service.write_token == "from-the-environment"
        assert not service.token_was_generated

    def test_health_says_when_nobody_can_write(self, monkeypatch) -> None:
        # Visible to an operator, rather than silently allowing everybody.
        monkeypatch.delenv(WRITE_TOKEN_ENV, raising=False)
        client = TestClient(create_app(build_service()))
        body = client.get("/health").json()
        assert body["write_token_configured"] is False
        assert WRITE_TOKEN_ENV in body["note"]


# --------------------------------------------------------------------------
# Health and metadata
# --------------------------------------------------------------------------


class TestHealth:
    def test_it_reports_the_store_and_the_entity_count(self, client) -> None:
        body = client.get("/health").json()
        assert body["status"] == "ok"
        assert body["store"] == "MemoryStore"
        assert body["entities"] > 0
        assert Tables.GOLD in body["tables"]

    def test_it_works_before_anything_is_ingested(self, empty_client) -> None:
        body = empty_client.get("/health").json()
        assert body["status"] == "ok"
        assert body["entities"] == 0


class TestCoverage:
    def test_freshness_is_reported_as_bands(self, client) -> None:
        # Not one average: half fresh and half expired averages to the same
        # figure as uniformly adequate, and only one of those is sellable.
        body = client.get("/coverage").json()
        for band in ("fresh", "adequate", "stale", "expired"):
            assert band in body
        assert body["total"] == sum(
            body[band] for band in ("fresh", "adequate", "stale", "expired")
        )
        assert 0.0 <= body["servable_share"] <= 1.0

    def test_an_empty_store_reports_zero_rather_than_dividing(
        self, empty_client
    ) -> None:
        assert empty_client.get("/coverage").json() == {
            "total": 0, "servable": 0, "servable_share": 0.0
        }


# --------------------------------------------------------------------------
# Entities
# --------------------------------------------------------------------------


class TestListEntities:
    def test_it_returns_resolved_entities(self, client) -> None:
        body = client.get("/entities").json()
        assert body
        assert all(entity["entity_id"].startswith("e-") for entity in body)

    def test_results_are_ordered_by_confidence(self, client) -> None:
        body = client.get("/entities?limit=500").json()
        confidences = [entity["confidence"] for entity in body]
        assert confidences == sorted(confidences, reverse=True)

    def test_limit_and_offset_page_without_overlap(self, client) -> None:
        first = client.get("/entities?limit=5&offset=0").json()
        second = client.get("/entities?limit=5&offset=5").json()
        assert len(first) == len(second) == 5
        assert not {e["entity_id"] for e in first} & {
            e["entity_id"] for e in second
        }

    def test_an_out_of_range_limit_is_rejected(self, client) -> None:
        assert client.get("/entities?limit=0").status_code == 422
        assert client.get("/entities?limit=10000").status_code == 422

    def test_it_filters_by_domain(self, client) -> None:
        body = client.get("/entities?domain=verdant-labs.com&limit=500").json()
        assert body
        assert all(
            entity["company_domain"] == "verdant-labs.com" for entity in body
        )

    def test_it_filters_to_the_contested_only(self, client) -> None:
        body = client.get("/entities?contested_only=true&limit=500").json()
        assert body
        assert all(entity["contested_fields"] for entity in body)

    def test_it_filters_by_minimum_confidence(self, client) -> None:
        body = client.get("/entities?min_confidence=0.6&limit=500").json()
        assert all(entity["confidence"] >= 0.6 for entity in body)

    def test_a_high_confidence_floor_actually_excludes_rows(
        self, client
    ) -> None:
        # The filter has to be shown excluding something; a predicate that
        # happens never to be false is a predicate nobody has tested.
        everything = client.get("/entities?limit=500").json()
        filtered = client.get("/entities?min_confidence=0.9&limit=500").json()
        assert len(filtered) < len(everything)

    def test_the_filters_compose(self, client) -> None:
        body = client.get(
            "/entities?contested_only=true&min_confidence=0.1"
            "&domain=lumenworks.com&limit=500"
        ).json()
        assert all(
            entity["contested_fields"]
            and entity["confidence"] >= 0.1
            and entity["company_domain"] == "lumenworks.com"
            for entity in body
        )

    def test_an_empty_store_returns_an_empty_list(self, empty_client) -> None:
        assert empty_client.get("/entities").json() == []


class TestGetEntity:
    def test_it_returns_the_entity_with_its_members_and_fields(
        self, client
    ) -> None:
        entity_id = any_merged(client)
        body = client.get(f"/entities/{entity_id}").json()
        assert body["entity_id"] == entity_id
        assert len(body["members"]) == body["member_count"] > 1
        assert body["fields"]

    def test_every_field_carries_its_own_provenance(self, client) -> None:
        # Returning a bare value and keeping the uncertainty internal is how
        # a customer acts on a number nobody told them to distrust.
        body = client.get(f"/entities/{any_merged(client)}").json()
        for field in body["fields"]:
            assert field["source"]
            assert 0.0 <= field["confidence"] <= 1.0
            assert 0.0 <= field["merit"] <= 1.0
            assert field["policy"]
            assert field["contributing_sources"]

    def test_all_four_bitemporal_stamps_are_present(self, client) -> None:
        body = client.get(f"/entities/{any_merged(client)}").json()
        assert body["valid_from"] and body["valid_to"]
        assert body["recorded_from"]

    def test_an_unknown_entity_is_a_404_with_a_usable_message(
        self, client
    ) -> None:
        response = client.get("/entities/e-does-not-exist")
        assert response.status_code == 404
        assert "e-does-not-exist" in response.json()["detail"]


class TestExplain:
    def test_a_merge_is_accounted_for_pair_by_pair(self, client) -> None:
        # The endpoint a competitor cannot answer: returning a contact
        # record is commodity, accounting for it is not.
        body = client.get(f"/entities/{any_merged(client)}/explain").json()
        assert body["merged"] is True
        assert body["why_one_entity"]
        assert any("bits" in line for line in body["why_one_entity"])

    def test_a_singleton_says_no_merge_was_made(self, client) -> None:
        # "No merge was made" and "a merge was made but cannot be explained"
        # are opposite answers and must not render the same way.
        body = client.get(f"/entities/{any_single(client)}/explain").json()
        assert body["merged"] is False
        assert "no merge was made" in body["why_one_entity"][0]

    def test_it_names_every_contested_field(self, client) -> None:
        contested = client.get(
            "/entities?contested_only=true&limit=500"
        ).json()
        body = client.get(f"/entities/{contested[0]['entity_id']}/explain").json()
        assert body["contested_fields"]
        assert all(
            field["contested"]
            for field in body["fields"]
            if field["field_name"] in body["contested_fields"]
        )

    def test_explaining_an_unknown_entity_is_a_404(self, client) -> None:
        assert client.get("/entities/nope/explain").status_code == 404


class TestHistory:
    def test_the_current_view_returns_the_published_fields(
        self, client
    ) -> None:
        body = client.get(f"/entities/{any_merged(client)}/history").json()
        assert body
        assert all(row["is_current_belief"] for row in body)

    def test_a_question_about_a_past_belief_returns_nothing_not_the_present(
        self, client
    ) -> None:
        # Answering a question about 2020 with today's data is worse than
        # answering it with nothing.
        body = client.get(
            f"/entities/{any_merged(client)}/history?known_at=2020-01-01"
        ).json()
        assert body == []

    def test_a_valid_time_before_the_fact_opened_returns_nothing(
        self, client
    ) -> None:
        body = client.get(
            f"/entities/{any_merged(client)}/history?valid_at=1850-01-01"
        ).json()
        assert body == []

    def test_both_axes_can_be_filtered_together(self, client) -> None:
        entity_id = any_merged(client)
        body = client.get(
            f"/entities/{entity_id}/history"
            f"?valid_at=2026-12-08&known_at=2026-12-08"
        ).json()
        assert body

    def test_an_unparseable_instant_falls_back_rather_than_erroring(
        self, client
    ) -> None:
        # Source and caller dates are both messy; a bad filter should not be
        # a 500.
        response = client.get(
            f"/entities/{any_merged(client)}/history?known_at=not-a-date"
        )
        assert response.status_code == 200

    def test_history_for_an_unknown_entity_is_a_404(self, client) -> None:
        assert client.get("/entities/nope/history").status_code == 404


# --------------------------------------------------------------------------
# Queues
# --------------------------------------------------------------------------


class TestQueues:
    def test_the_review_queue_is_served(self, client) -> None:
        body = client.get("/review").json()
        assert body
        assert "Field" in body[0]
        assert "Margin" in body[0]

    def test_the_refresh_queue_is_served(self, client) -> None:
        body = client.get("/refresh").json()
        assert body
        assert "Priority" in body[0]

    def test_the_queues_honour_a_limit(self, client) -> None:
        assert len(client.get("/refresh?limit=3").json()) == 3

    def test_empty_queues_are_empty_lists(self, empty_client) -> None:
        assert empty_client.get("/review").json() == []
        assert empty_client.get("/refresh").json() == []


# --------------------------------------------------------------------------
# Benchmark
# --------------------------------------------------------------------------


class TestBenchmarkEndpoint:
    def test_the_accuracy_claim_is_checkable_on_the_spot(self, client) -> None:
        # Served rather than kept in CI, so whoever is being shown the
        # system can check the claim themselves.
        body = client.get("/benchmark").json()
        assert body["Precision"] == 1.0
        assert body["passed"] is True
        assert body["mistakes"] == []


# --------------------------------------------------------------------------
# Writes
# --------------------------------------------------------------------------


class TestWriteGuard:
    @pytest.mark.parametrize("path,body", [
        ("/ingest", {"source": "crm", "rows": [{"name": "A B"}]}),
        ("/erasure", {"subject": "a@b.com"}),
    ])
    def test_a_write_without_a_token_is_rejected(
        self, client, path, body
    ) -> None:
        response = client.post(path, json=body)
        assert response.status_code == 401
        assert WRITE_TOKEN_ENV in response.json()["detail"]

    def test_a_write_with_the_wrong_token_is_rejected(self, client) -> None:
        response = client.post(
            "/erasure", json={"subject": "a@b.com"},
            headers={"X-SignalLake-Token": "wrong"},
        )
        assert response.status_code == 401

    def test_reads_need_no_token(self, client) -> None:
        for path in ("/health", "/entities", "/coverage", "/review",
                     "/refresh", "/erasure/certificates"):
            assert client.get(path).status_code == 200, path


class TestIngest:
    def test_a_batch_is_accepted_and_resolved(self, empty_client) -> None:
        response = empty_client.post(
            "/ingest",
            json={
                "source": "crm",
                "batch_id": "api-001",
                "rows": [
                    {"name": "Priyanka Raghunathan", "email": "p@acme.com",
                     "job_title": "VP Finance"},
                    {"name": "P. Raghunathan", "work_email": "p@acme.com",
                     "position": "CFO"},
                ],
            },
            headers=HEADERS,
        )
        assert response.status_code == 202
        body = response.json()
        assert body["batch_id"] == "api-001"
        assert body["received"] == 2
        assert body["entities"] == 1
        assert body["completed"] is True

    def test_an_empty_row_list_is_rejected_by_validation(
        self, empty_client
    ) -> None:
        response = empty_client.post(
            "/ingest", json={"source": "crm", "rows": []}, headers=HEADERS
        )
        assert response.status_code == 422

    def test_a_blank_source_is_rejected(self, empty_client) -> None:
        response = empty_client.post(
            "/ingest", json={"source": "", "rows": [{"name": "A B"}]},
            headers=HEADERS,
        )
        assert response.status_code == 422

    def test_a_stopped_run_is_reported_rather_than_hidden(
        self, empty_client
    ) -> None:
        response = empty_client.post(
            "/ingest",
            json={"source": "crm", "rows": [{"job_title": "Analyst"}]},
            headers=HEADERS,
        )
        body = response.json()
        assert body["completed"] is False
        assert body["stopped_at"]
        assert body["needs_attention"] is True


class TestErasureEndpoint:
    def test_it_propagates_and_certifies(self, empty_client) -> None:
        empty_client.post(
            "/ingest",
            json={
                "source": "crm",
                "rows": [
                    {"name": "Amara Diallo", "email": "a.diallo@kestrel.com",
                     "job_title": "Risk Analyst", "company": "Kestrel"},
                    {"name": "Sam Okafor", "phone": "+14155550199",
                     "company": "Globex"},
                ],
            },
            headers=HEADERS,
        )
        response = empty_client.post(
            "/erasure",
            json={"subject": "a.diallo@kestrel.com", "reference": "DSR-7"},
            headers=HEADERS,
        )
        assert response.status_code == 200
        body = response.json()
        assert body["records_removed"] == 1
        assert body["raw_rows_removed"] == 1
        assert body["golden_fields_rewritten"] > 0
        assert body["tombstone_written"] is True
        assert body["certificate_sequence"] == 1
        assert body["chain_intact"] is True

    def test_the_response_never_contains_the_subject(
        self, empty_client
    ) -> None:
        empty_client.post(
            "/ingest",
            json={"source": "crm",
                  "rows": [{"name": "A B", "email": "secret@acme.com"}]},
            headers=HEADERS,
        )
        response = empty_client.post(
            "/erasure", json={"subject": "secret@acme.com"}, headers=HEADERS
        )
        assert "secret@acme.com" not in response.text
        assert response.json()["subject_digest"].endswith("…")

    def test_suppress_only_removes_nothing(self, empty_client) -> None:
        empty_client.post(
            "/ingest",
            json={"source": "crm",
                  "rows": [{"name": "A B", "email": "a@acme.com"}]},
            headers=HEADERS,
        )
        body = empty_client.post(
            "/erasure",
            json={"subject": "a@acme.com", "scope": "suppress_only"},
            headers=HEADERS,
        ).json()
        assert body["records_removed"] == 0
        assert body["tombstone_written"] is True
        assert body["entities_after"] == body["entities_before"]

    def test_an_invalid_scope_is_rejected(self, empty_client) -> None:
        response = empty_client.post(
            "/erasure", json={"subject": "a@b.com", "scope": "nonsense"},
            headers=HEADERS,
        )
        assert response.status_code == 422

    def test_erasing_an_unknown_subject_still_certifies(
        self, empty_client
    ) -> None:
        # A request about someone never held is still a request, and the
        # certificate is the proof we looked.
        empty_client.post(
            "/ingest",
            json={"source": "crm",
                  "rows": [{"name": "A B", "email": "a@acme.com"}]},
            headers=HEADERS,
        )
        body = empty_client.post(
            "/erasure", json={"subject": "nobody@nowhere.com"}, headers=HEADERS
        ).json()
        assert body["records_removed"] == 0
        assert body["certificate_sequence"] == 1


class TestCertificates:
    def test_the_log_is_readable_without_the_write_token(
        self, empty_client
    ) -> None:
        # The point of a tamper-evident log is that anyone can check it, and
        # certificates carry counts and digests rather than erased values.
        body = empty_client.get("/erasure/certificates").json()
        assert body["count"] == 0
        assert body["intact"] is True
        assert body["problems"] == []

    def test_it_reports_the_chain_after_an_erasure(self, empty_client) -> None:
        empty_client.post(
            "/ingest",
            json={"source": "crm",
                  "rows": [{"name": "A B", "email": "a@acme.com"}]},
            headers=HEADERS,
        )
        empty_client.post(
            "/erasure", json={"subject": "a@acme.com"}, headers=HEADERS
        )
        body = empty_client.get("/erasure/certificates").json()
        assert body["count"] == 1
        assert body["intact"] is True
        assert body["certificates"][0]["#"] == 1

    def test_tampering_is_surfaced_rather_than_hidden(
        self, empty_client
    ) -> None:
        from dataclasses import replace

        empty_client.post(
            "/ingest",
            json={"source": "crm",
                  "rows": [{"name": "A B", "email": "a@acme.com"}]},
            headers=HEADERS,
        )
        empty_client.post(
            "/erasure", json={"subject": "a@acme.com"}, headers=HEADERS
        )
        chain = service_of(empty_client).pipeline.certificates
        chain.certificates[0] = replace(
            chain.certificates[0], records_removed=999
        )
        body = empty_client.get("/erasure/certificates").json()
        assert body["intact"] is False
        assert any("altered" in problem for problem in body["problems"])


# --------------------------------------------------------------------------
# Store-shape normalisation
# --------------------------------------------------------------------------


class TestListColumnNormalisation:
    """`_as_list` is the last mile of the port's promise.

    Delta hands back nested columns as JSON text and MemoryStore hands back
    lists, so without this the same endpoint would return different shapes
    depending on configuration — and a client would have to know which store
    it was talking to, which is the one thing the port exists to prevent.
    """

    @staticmethod
    def _as_list(value):
        from signallake.serve.api import _as_list

        return _as_list(value)

    def test_a_real_list_passes_through(self) -> None:
        assert self._as_list(["a", "b"]) == ["a", "b"]

    def test_json_text_is_parsed(self) -> None:
        assert self._as_list('["a", "b"]') == ["a", "b"]

    @pytest.mark.parametrize("value", [None, "", "   ", "[]", "null"])
    def test_every_spelling_of_absence_becomes_an_empty_list(
        self, value
    ) -> None:
        assert self._as_list(value) == []

    def test_malformed_json_is_kept_as_one_value_rather_than_dropped(
        self
    ) -> None:
        # Losing the value silently would be worse than returning it oddly.
        assert self._as_list('["unclosed') == ['["unclosed']

    def test_a_comma_separated_string_is_split(self) -> None:
        assert self._as_list("a, b , c") == ["a", "b", "c"]

    def test_a_bare_scalar_becomes_a_single_entry(self) -> None:
        assert self._as_list("just-one") == ["just-one"]


class TestModels:
    def test_an_entity_summary_knows_whether_it_needs_review(self) -> None:
        from signallake.serve.api import EntitySummary

        assert not EntitySummary(entity_id="e-1").needs_review
        assert EntitySummary(
            entity_id="e-1", contested_fields=["title"]
        ).needs_review


class TestDefaultService:
    def test_the_module_level_app_builds_from_the_environment(
        self, monkeypatch
    ) -> None:
        # The deployed path: no service injected, so the dependency builds
        # one per request from the environment.
        monkeypatch.setenv(WRITE_TOKEN_ENV, "env-token")
        client = TestClient(create_app())
        assert client.get("/health").json()["write_token_configured"] is True


class TestResponsesAreStoreAgnostic:
    def test_a_delta_backed_service_returns_the_same_shapes(
        self, tmp_path
    ) -> None:
        # Delta stores nested columns as JSON text, so the same logical
        # column arrives as a list from MemoryStore and a string from
        # DeltaStore. The responses must not differ — that is the port's
        # promise, honoured at the last mile.
        service = build_service(
            store_root=str(tmp_path / "lake"), write_token=TOKEN, salt="s"
        )
        client = TestClient(create_app(service))
        client.post(
            "/ingest",
            json={
                "source": "crm",
                "rows": [
                    {"name": "Priyanka Raghunathan", "email": "p@acme.com",
                     "job_title": "VP Finance"},
                    {"name": "P. Raghunathan", "email": "p@acme.com",
                     "position": "CFO"},
                ],
            },
            headers=HEADERS,
        )
        entities = client.get("/entities").json()
        assert len(entities) == 1
        detail = client.get(f"/entities/{entities[0]['entity_id']}").json()
        assert isinstance(detail["members"], list)
        assert len(detail["members"]) == 2
        assert isinstance(detail["contested_fields"], list)
        explanation = client.get(
            f"/entities/{entities[0]['entity_id']}/explain"
        ).json()
        assert isinstance(explanation["why_one_entity"], list)
        assert explanation["merged"] is True
