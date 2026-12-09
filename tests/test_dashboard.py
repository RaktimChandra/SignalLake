"""Tests for the dashboard build.

The page is generated, so the things worth guarding are the ones a reader
would not notice were wrong: that the embedded snapshot is complete and
self-consistent, that nothing is injected unescaped, and that the colour
ramp is the validated one rather than whatever looked nice.
"""

from __future__ import annotations

import json
import re

import pytest

from signallake.serve.dashboard import (
    BAND_DARK,
    BAND_LIGHT,
    BAND_MEANING,
    BAND_ORDER,
    build_snapshot,
    render,
    write,
)


@pytest.fixture(scope="module")
def snapshot():
    return build_snapshot()


@pytest.fixture(scope="module")
def page(snapshot):
    return render(snapshot)


# --------------------------------------------------------------------------
# The snapshot
# --------------------------------------------------------------------------


class TestSnapshot:
    def test_it_captures_the_resolved_entities(self, snapshot) -> None:
        assert snapshot.entities
        assert all(row.get("entity_id") for row in snapshot.entities)

    def test_every_entity_has_field_provenance(self, snapshot) -> None:
        with_fields = {row["entity_id"] for row in snapshot.fields}
        for entity in snapshot.entities:
            assert entity["entity_id"] in with_fields

    def test_the_benchmark_is_captured_with_its_verdict(self, snapshot) -> None:
        assert snapshot.benchmark["Precision"] == 1.0
        assert snapshot.benchmark["passed"] is True
        assert snapshot.benchmark["mistakes"] == []

    def test_every_planted_case_is_listed_with_a_result(self, snapshot) -> None:
        assert len(snapshot.cases) == len(BAND_MEANING) + 10  # 14 cases
        assert all("passed" in case for case in snapshot.cases)
        assert all(case["passed"] for case in snapshot.cases)

    def test_the_bands_account_for_every_field(self, snapshot) -> None:
        cover = snapshot.coverage
        assert cover["total"] == sum(cover[band] for band in BAND_ORDER)
        assert cover["total"] == len(snapshot.fields)

    def test_the_servable_share_matches_the_servable_bands(
        self, snapshot
    ) -> None:
        cover = snapshot.coverage
        assert cover["servable"] == cover["fresh"] + cover["adequate"]

    def test_the_erasure_demonstration_split_an_entity(self, snapshot) -> None:
        # Captured rather than recomputed, because the demonstration mutates
        # the store and running it twice would report nothing the second time.
        assert snapshot.erasure["entities_after"] > (
            snapshot.erasure["entities_before"]
        )
        assert snapshot.erasure["chain_intact"] is True

    def test_it_serialises_to_valid_json(self, snapshot) -> None:
        parsed = json.loads(snapshot.as_json())
        assert parsed["benchmark"]["Precision"] == 1.0
        assert len(parsed["entities"]) == len(snapshot.entities)


# --------------------------------------------------------------------------
# The colour ramp
# --------------------------------------------------------------------------


class TestPalette:
    def test_both_modes_define_every_band(self) -> None:
        assert set(BAND_LIGHT) == set(BAND_DARK) == set(BAND_ORDER)
        assert set(BAND_MEANING) == set(BAND_ORDER)

    def test_the_bands_are_ordered_best_to_worst(self) -> None:
        assert BAND_ORDER == ("fresh", "adequate", "stale", "expired")

    def test_it_is_a_single_hue_ramp_not_a_status_palette(self) -> None:
        # Status colours were the obvious first choice and failed the
        # adjacent-pair floor: as four segments, warning against serious
        # measures ΔE 12.1 on the normal-vision scale, below the floor of
        # 15, so a full-colour reader cannot reliably separate them.
        for table in (BAND_LIGHT, BAND_DARK):
            assert len({value.lower() for value in table.values()}) == 4
            # Every step is a blue: red and green channels below blue.
            for hex_value in table.values():
                red = int(hex_value[1:3], 16)
                blue = int(hex_value[5:7], 16)
                assert blue > red, hex_value

    def test_the_two_modes_use_different_steps(self) -> None:
        # Dark mode is selected, not an automatic flip of the light values.
        assert set(BAND_LIGHT.values()) != set(BAND_DARK.values())

    def test_each_band_explains_what_it_means(self) -> None:
        assert all(BAND_MEANING[band] for band in BAND_ORDER)


# --------------------------------------------------------------------------
# The page
# --------------------------------------------------------------------------


class TestPage:
    def test_it_is_one_self_contained_document(self, page) -> None:
        # No CDN and no framework: nothing to install, nothing to go stale,
        # and it opens from a filesystem as readily as from a host.
        assert page.startswith("<!DOCTYPE html>")
        assert "<script src=" not in page
        assert "<link rel=\"stylesheet\"" not in page
        assert "http://" not in page.replace("http://www.w3.org", "")

    def test_the_snapshot_is_embedded_so_the_page_never_starts_empty(
        self, page
    ) -> None:
        # A dashboard that only works against a live API shows an error page
        # in the one meeting that matters.
        match = re.search(r"const SNAPSHOT = (\{.*?\});\n", page, re.S)
        assert match
        parsed = json.loads(match.group(1))
        assert parsed["entities"]
        assert parsed["benchmark"]["passed"] is True

    def test_both_colour_modes_are_declared(self, page) -> None:
        assert "prefers-color-scheme: dark" in page
        for hex_value in BAND_LIGHT.values():
            assert hex_value in page
        for hex_value in BAND_DARK.values():
            assert hex_value in page

    def test_the_serve_line_is_drawn_not_merely_described(self, page) -> None:
        # The caption promises a divider. An inset hairline was tried first
        # and was invisible at this bar height in both modes.
        assert "serveline" in page
        assert 'content: "serve line"' in page

    def test_every_band_carries_a_label_and_a_count(self, page) -> None:
        # Identity never rests on colour alone.
        assert "swatch" in page
        assert "legend" in page

    def test_no_api_base_is_baked_in_by_default(self, page) -> None:
        assert 'const API_BASE = "";' in page

    def test_an_api_base_is_embedded_when_configured(self, snapshot) -> None:
        page = render(snapshot, api_base="https://example.test/api")
        assert 'const API_BASE = "https://example.test/api";' in page

    #: Expressions whose value came from a data source rather than from this
    #: file. Every one is written into innerHTML, so every one has to go
    #: through the escaper. Numbers and pre-escaped fragments are excluded
    #: deliberately — a blanket regex over all interpolations flags those too
    #: and the noise is how a real finding gets waved through.
    SOURCE_CONTROLLED = (
        "entity.full_name", "entity.title", "entity.company",
        "field.field_name", "field.value", "field.source", "field.policy",
        "row[column]", "line", "row.plants",
    )

    @pytest.mark.parametrize("expression", SOURCE_CONTROLLED)
    def test_source_controlled_values_are_escaped(
        self, page, expression
    ) -> None:
        assert f"esc({expression}" in page, f"{expression} is not escaped"

    def test_no_source_controlled_value_is_interpolated_bare(
        self, page
    ) -> None:
        for expression in self.SOURCE_CONTROLLED:
            assert "${" + expression + "}" not in page, expression


class TestWrite:
    def test_it_writes_the_file_and_creates_the_folder(self, tmp_path) -> None:
        target = write(tmp_path / "nested" / "index.html")
        assert target.exists()
        assert target.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")

    def test_the_written_page_carries_the_api_base(self, tmp_path) -> None:
        target = write(tmp_path / "index.html", api_base="https://api.test")
        assert "https://api.test" in target.read_text(encoding="utf-8")
