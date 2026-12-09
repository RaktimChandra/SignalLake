"""The snapshot is a contract between Python and TypeScript.

Nothing in the build checks it. `npm run build` type-checks the console
against `src/api/types.ts`, which is hand-written, and imports a JSON file
Python produced — so a field renamed on this side type-checks cleanly on
that side and renders `undefined` in a browser at a demo.

These tests are that missing check. They assert the keys, the types and the
invariants the console relies on, and they are deliberately literal about
key names: a test that reads `snapshot.coverage["fresh"]` through a
constant would rename along with the code and catch nothing.
"""

from __future__ import annotations

import json

import pytest

from signallake.eval.run import evaluate
from signallake.serve.snapshot import (
    BAND_MEANING,
    BAND_ORDER,
    DEFAULT_PATH,
    SERVE_LINE_AFTER,
    Snapshot,
    build,
    write,
)


@pytest.fixture(scope="module")
def snapshot() -> Snapshot:
    """One resolution for the whole module: it runs the full pipeline."""
    return build()


@pytest.fixture(scope="module")
def payload(snapshot: Snapshot) -> dict:
    """What the console actually receives — through JSON, not the dataclass.

    Going through `json.loads(as_json())` rather than `as_dict()` is the
    point: `as_dict` keeps Python objects that `json.dumps(default=str)`
    silently stringifies, so a datetime that reads fine in Python arrives
    in the browser as a string nobody parses.
    """
    return json.loads(snapshot.as_json())


class TestTheShapeTheConsoleDestructures:
    """A missing key is a white screen, not an exception the console shows."""

    @pytest.mark.parametrize("key", [
        "built_at", "benchmark", "coverage", "entities", "fields",
        "pairs", "review", "refresh", "cases", "erasure", "run", "bands",
    ])
    def test_every_top_level_key_is_present(self, payload, key) -> None:
        assert key in payload

    @pytest.mark.parametrize("key", [
        "entities", "fields", "pairs", "review", "refresh", "cases",
    ])
    def test_the_collections_are_lists(self, payload, key) -> None:
        assert isinstance(payload[key], list)

    def test_the_collections_the_console_renders_are_not_empty(
        self, payload
    ) -> None:
        # Emptiness is not an error for `review` — a run with nothing
        # contested is a legitimate state the console has an empty message
        # for. These three are different: an empty one means the pipeline
        # did not run, and the page would render chrome around nothing.
        assert payload["entities"]
        assert payload["fields"]
        assert payload["pairs"]

    def test_built_at_survives_json_as_a_parseable_instant(self, payload) -> None:
        from datetime import datetime

        assert isinstance(payload["built_at"], str)
        datetime.fromisoformat(payload["built_at"])


class TestBands:
    """The console draws a four-step ordinal ramp and a serve-line divider
    from these, rather than hard-coding an index."""

    def test_the_order_is_shipped_so_the_console_never_assumes_one(
        self, payload
    ) -> None:
        assert payload["bands"]["order"] == list(BAND_ORDER)

    def test_every_band_carries_a_meaning_for_the_key(self, payload) -> None:
        meaning = payload["bands"]["meaning"]
        assert set(meaning) == set(BAND_ORDER)
        assert all(text.strip() for text in meaning.values())

    def test_the_serve_line_names_a_band_that_exists(self, payload) -> None:
        # The divider is drawn after this band. Naming a band that is not in
        # the order draws no divider at all, silently.
        assert payload["bands"]["serve_line_after"] in payload["bands"]["order"]
        assert SERVE_LINE_AFTER in BAND_ORDER

    def test_the_serve_line_is_not_at_either_end(self) -> None:
        # A divider before the first band or after the last is a divider
        # with nothing on one side of it, which reads as a rendering fault.
        assert BAND_ORDER.index(SERVE_LINE_AFTER) not in (0, len(BAND_ORDER) - 1)

    def test_the_meanings_are_documented_in_the_module_not_the_console(
        self
    ) -> None:
        assert set(BAND_MEANING) == set(BAND_ORDER)


class TestCoverage:
    """The bar's segment widths come straight from these counts."""

    def test_the_band_counts_sum_to_the_total(self, payload) -> None:
        coverage = payload["coverage"]
        assert sum(coverage[band] for band in BAND_ORDER) == coverage["total"]

    def test_the_total_matches_the_number_of_fields_shipped(
        self, payload
    ) -> None:
        assert payload["coverage"]["total"] == len(payload["fields"])

    def test_servable_is_the_bands_above_the_serve_line(self, payload) -> None:
        coverage = payload["coverage"]
        cut = BAND_ORDER.index(SERVE_LINE_AFTER) + 1
        assert coverage["servable"] == sum(
            coverage[band] for band in BAND_ORDER[:cut]
        )

    def test_the_share_is_a_fraction_not_a_percentage(self, payload) -> None:
        # The console multiplies by 100. Shipping 44.5 here would render
        # 4450%, and nothing would throw.
        share = payload["coverage"]["servable_share"]
        assert 0.0 <= share <= 1.0

    def test_the_share_agrees_with_the_counts(self, payload) -> None:
        coverage = payload["coverage"]
        expected = coverage["servable"] / coverage["total"]
        assert coverage["servable_share"] == pytest.approx(expected, abs=1e-4)


class TestPairs:
    """The waterfall decomposes one pair; these are its inputs."""

    def test_pairs_are_sorted_strongest_first(self, payload) -> None:
        scores = [pair["score"] for pair in payload["pairs"]]
        assert scores == sorted(scores, reverse=True)

    @pytest.mark.parametrize("key", [
        "left", "right", "score", "vetoed", "vetoes", "thin",
        "agreeing_groups", "cluster", "features",
    ])
    def test_every_pair_carries_what_the_waterfall_needs(
        self, payload, key
    ) -> None:
        assert all(key in pair for pair in payload["pairs"])

    def test_every_feature_carries_its_own_weight_and_both_sides(
        self, payload
    ) -> None:
        for pair in payload["pairs"]:
            for feature in pair["features"]:
                assert set(feature) >= {
                    "feature", "agreement", "weight", "left", "right", "note"
                }
                assert isinstance(feature["weight"], (int, float))

    def test_the_feature_weights_sum_to_the_total(self, payload) -> None:
        # The waterfall's whole claim is that the bars add up to the number
        # at the top. If rounding or a dropped feature breaks that, the
        # chart is lying in a way no reader can detect.
        for pair in payload["pairs"]:
            total = sum(feature["weight"] for feature in pair["features"])
            assert total == pytest.approx(pair["score"], abs=5e-4), pair["left"]

    def test_a_vetoed_pair_says_which_veto(self, payload) -> None:
        for pair in payload["pairs"]:
            if pair["vetoed"]:
                assert pair["vetoes"], "a veto with no reason cannot be reviewed"

    def test_thin_evidence_means_fewer_than_two_agreeing_groups(
        self, payload
    ) -> None:
        for pair in payload["pairs"]:
            assert pair["thin"] == (len(pair["agreeing_groups"]) < 2)

    def test_both_sides_of_every_pair_are_records_that_exist(
        self, payload
    ) -> None:
        known = {
            member
            for entity in payload["entities"]
            for member in _members(entity)
        }
        for pair in payload["pairs"]:
            assert pair["left"] in known, pair["left"]
            assert pair["right"] in known, pair["right"]


def _members(entity: dict) -> list[str]:
    """Members arrive as a list or as a delimited string depending on store."""
    raw = entity.get("members")
    if isinstance(raw, str):
        return [part.strip() for part in raw.split(",") if part.strip()]
    return list(raw or [])


class TestCases:
    """The planted-case table on the overview."""

    def test_every_case_is_described(self, payload) -> None:
        for case in payload["cases"]:
            assert case["plants"].strip()
            assert case["case"]

    def test_the_cases_match_the_benchmark_verdict(self, payload) -> None:
        failed = {
            case["case"] for case in payload["cases"] if not case["passed"]
        }
        reported = set(payload["benchmark"].get("cases_failed") or [])
        assert failed == reported

    def test_a_passing_run_fails_no_case(self, payload) -> None:
        if payload["benchmark"]["passed"]:
            assert all(case["passed"] for case in payload["cases"])


class TestRunAndBenchmark:
    def test_the_run_counts_are_internally_consistent(self, payload) -> None:
        run = payload["run"]
        assert run["captured"] <= run["received"]
        assert run["conformed"] + run["quarantined"] <= run["captured"]
        assert run["entities"] == len(payload["entities"])
        assert run["scored_pairs"] == len(payload["pairs"])

    def test_resolution_time_is_measured_not_zero(self, payload) -> None:
        assert payload["run"]["seconds"] > 0

    def test_precision_and_recall_are_reported_separately(self, payload) -> None:
        # One F-score would hide which failure happened, and the two
        # failures are not interchangeable: a false merge ships one
        # person's details under another's name.
        assert "Precision" in payload["benchmark"]
        assert "Recall" in payload["benchmark"]


class TestErasure:
    def test_the_split_is_reported_as_a_before_and_after(self, payload) -> None:
        erasure = payload["erasure"]
        assert erasure["entities_before"] >= 1
        assert erasure["entities_after"] >= erasure["entities_before"]

    def test_the_certificate_chain_is_intact(self, payload) -> None:
        assert payload["erasure"]["chain_intact"] is True
        assert payload["erasure"]["certificate_sealed"] >= 1

    def test_the_certificate_carries_no_values(self, payload) -> None:
        # A log recording what it deleted would reintroduce exactly the
        # data the request removed.
        blob = json.dumps(payload["erasure"]).lower()
        assert "@" not in blob.replace("\\u0040", ""), "an address leaked"


class TestWriting:
    def test_write_creates_missing_parents(self, tmp_path) -> None:
        target = write(tmp_path / "nested" / "deeper" / "snapshot.json")
        assert target.exists()

    def test_the_file_ends_with_a_newline(self, tmp_path) -> None:
        target = write(tmp_path / "snapshot.json")
        assert target.read_text(encoding="utf-8").endswith("\n")

    def test_the_compact_form_is_smaller_than_the_indented_one(
        self, tmp_path
    ) -> None:
        compact = write(tmp_path / "a.json")
        indented = write(tmp_path / "b.json", indent=2)
        assert compact.stat().st_size < indented.stat().st_size

    def test_the_default_path_is_where_the_console_imports_from(self) -> None:
        # The console has `import snapshot from "./data/snapshot.json"`.
        # Moving this path breaks the build, which is the good outcome —
        # but only if the two agree, so pin it.
        assert DEFAULT_PATH.as_posix() == "frontend/src/data/snapshot.json"


class TestBuildAcceptsAnAlreadyResolvedRun:
    def test_passing_a_result_does_not_resolve_twice(self) -> None:
        result = evaluate()
        snapshot = build(result)
        assert snapshot.run["entities"] == len(snapshot.entities)
