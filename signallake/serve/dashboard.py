"""Builds the dashboard as one self-contained HTML file.

Two decisions worth stating.

**The snapshot is baked in, and the page also runs live.** A dashboard that
only works when pointed at a running API is a dashboard that shows an error
page in the one meeting that matters. So the seeded evaluation is embedded at
build time and rendered immediately; if an API base URL is configured the
page refetches and replaces it, and says which of the two it is showing. The
alternative — a loading spinner that depends on a free-tier service being
awake — is not a demo.

**No CDN, no framework.** One file, inline CSS and JS. Nothing to install,
nothing to go stale, and it opens from a filesystem as readily as from a
host.

On the colour: the coverage bands are an *ordinal* scale — four ordered
quality steps — so they use a single-hue ramp, monotone in lightness, and
both modes were put through the palette validator. Status colours were the
obvious first choice and were wrong: as four adjacent segments, warning
against serious measures ΔE 12.1 on the normal-vision scale, below the floor
of 15, so a full-colour reader cannot reliably tell the two apart. Polarity
is carried by the ordering, the labels and an explicit serve-line divider
rather than by hue.
"""

from __future__ import annotations

import html
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from signallake.eval.run import EvaluationResult, demonstrate_erasure, evaluate
from signallake.eval.seed import CASE_DESCRIPTIONS, summary_rows
from signallake.io.store import Tables

# Ordinal ramp, blue, light→dark. Validated with scripts/validate_palette.js
# --ordinal in both modes: monotone lightness, adjacent ΔL ≥ 0.06, light end
# clears 2:1 against its surface, single hue.
BAND_ORDER = ("fresh", "adequate", "stale", "expired")
BAND_LIGHT = {
    "fresh": "#0f4a96",
    "adequate": "#2370cd",
    "stale": "#519ced",
    "expired": "#84b9f3",
}
BAND_DARK = {
    "fresh": "#cce3fd",
    "adequate": "#6aabf1",
    "stale": "#2370cd",
    "expired": "#1757ac",
}
BAND_MEANING = {
    "fresh": "well corroborated, served without qualification",
    "adequate": "above the serve line, heading for the refresh queue",
    "stale": "withheld from serving until re-verified",
    "expired": "evidence has decayed past the point of usefulness",
}


@dataclass(frozen=True)
class Snapshot:
    """Everything the page renders, as plain data."""

    built_at: str
    benchmark: dict[str, Any]
    coverage: dict[str, Any]
    entities: list[dict[str, Any]]
    fields: list[dict[str, Any]]
    review: list[dict[str, Any]]
    refresh: list[dict[str, Any]]
    cases: list[dict[str, Any]]
    erasure: dict[str, Any]
    run: dict[str, Any]

    def as_json(self) -> str:
        return json.dumps(
            {
                "built_at": self.built_at,
                "benchmark": self.benchmark,
                "coverage": self.coverage,
                "entities": self.entities,
                "fields": self.fields,
                "review": self.review,
                "refresh": self.refresh,
                "cases": self.cases,
                "erasure": self.erasure,
                "run": self.run,
            },
            indent=None,
            separators=(",", ":"),
            default=str,
        )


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
    """Each planted case, and whether it resolved as intended."""
    failed = set(result.benchmark.cases_failed)
    rows = []
    for row in summary_rows():
        case = row["Case"]
        rows.append({
            "case": case,
            "plants": CASE_DESCRIPTIONS[case],
            "records": row["Records"],
            "people": row["Real people"],
            "must_merge": row["Must merge"],
            "passed": case not in failed,
        })
    return rows


def build_snapshot(result: EvaluationResult | None = None) -> Snapshot:
    """Resolve the seeded dataset and capture everything the page shows."""
    result = result or evaluate()
    store = result.pipeline.store
    entities = store.read(Tables.GOLD) if store.exists(Tables.GOLD) else []
    fields = (
        store.read(Tables.GOLD_FIELDS)
        if store.exists(Tables.GOLD_FIELDS) else []
    )

    # The erasure demonstration mutates the store, so it runs last and its
    # before/after counts are captured rather than recomputed.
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
        review=(
            store.read(Tables.REVIEW) if store.exists(Tables.REVIEW) else []
        ),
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
            "seconds": round(result.report.duration_seconds, 3),
        },
    )


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------

_TEMPLATE = """<!DOCTYPE html>
<html lang="en" data-palette="{palette}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SignalLake</title>
<style>
  :root {{
    color-scheme: light dark;
    --plane: #f9f9f9;
    --surface: #ffffff;
    --ink: #191919;
    --ink-2: #666666;
    --rule: #e7e7e7;
    --baseline: #c2c2c2;
    --ring: rgba(11,11,11,0.10);
    --good: #006c10;
    --bad: #dc3c3d;
    --band-fresh: {bl_fresh};
    --band-adequate: {bl_adequate};
    --band-stale: {bl_stale};
    --band-expired: {bl_expired};
  }}
  @media (prefers-color-scheme: dark) {{
    :root:where(:not([data-theme="light"])) {{
      --plane: #0b0b0b;
      --surface: #191919;
      --ink: #efefef;
      --ink-2: #9c9c9c;
      --rule: #303030;
      --baseline: #474747;
      --ring: rgba(255,255,255,0.10);
      --good: #53c556;
      --bad: #eb6263;
      --band-fresh: {bd_fresh};
      --band-adequate: {bd_adequate};
      --band-stale: {bd_stale};
      --band-expired: {bd_expired};
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; background: var(--plane); color: var(--ink);
    font: 15px/1.55 ui-sans-serif, -apple-system, "Segoe UI", system-ui, sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  .wrap {{ max-width: 1180px; margin: 0 auto; padding: 40px 24px 72px; }}
  header {{ margin-bottom: 8px; }}
  h1 {{ font-size: 30px; letter-spacing: -0.02em; margin: 0 0 6px; }}
  .lede {{ color: var(--ink-2); max-width: 70ch; margin: 0 0 4px; }}
  .meta {{ color: var(--ink-2); font-size: 13px; margin-top: 10px; }}
  .meta code {{
    background: var(--surface); border: 1px solid var(--ring);
    border-radius: 4px; padding: 1px 5px; font-size: 12px;
  }}
  h2 {{
    font-size: 13px; text-transform: uppercase; letter-spacing: 0.07em;
    color: var(--ink-2); margin: 40px 0 12px; font-weight: 600;
  }}
  .note {{ color: var(--ink-2); font-size: 13px; margin: -4px 0 14px; max-width: 78ch; }}
  .card {{
    background: var(--surface); border: 1px solid var(--ring);
    border-radius: 10px; padding: 18px 20px;
  }}
  .tiles {{ display: grid; gap: 12px; grid-template-columns: repeat(auto-fit, minmax(176px, 1fr)); }}
  .tile .k {{ color: var(--ink-2); font-size: 12px; text-transform: uppercase; letter-spacing: 0.06em; }}
  .tile .v {{ font-size: 32px; font-variant-numeric: tabular-nums; letter-spacing: -0.02em; margin-top: 4px; }}
  .tile .s {{ color: var(--ink-2); font-size: 12.5px; margin-top: 2px; }}
  .ok {{ color: var(--good); }} .no {{ color: var(--bad); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; }}
  th {{
    text-align: left; font-weight: 600; color: var(--ink-2); font-size: 12px;
    text-transform: uppercase; letter-spacing: 0.05em;
    padding: 0 10px 8px 0; border-bottom: 1px solid var(--rule);
  }}
  td {{ padding: 8px 10px 8px 0; border-bottom: 1px solid var(--rule); vertical-align: top; }}
  tr:last-child td {{ border-bottom: 0; }}
  td.n, th.n {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12.5px; }}
  .pill {{
    display: inline-block; font-size: 11.5px; padding: 1px 7px; border-radius: 999px;
    border: 1px solid var(--ring); color: var(--ink-2);
  }}
  .pill.warn {{ color: var(--bad); border-color: var(--bad); }}
  .bar {{ display: flex; align-items: stretch; height: 30px; margin: 6px 0 4px; }}
  .bar .seg {{
    display: block; border-radius: 3px; min-width: 3px;
    margin-right: 2px; cursor: default;
  }}
  /* The serve line, drawn rather than implied: a labelled gutter between the
     bands that ship and the bands that are withheld. An inset hairline was
     tried first and was invisible at this bar height in both modes. */
  .bar .serveline {{
    flex: none; width: 1px; background: var(--baseline);
    margin: -4px 13px -4px 11px; position: relative;
  }}
  .bar .serveline::after {{
    content: "serve line"; position: absolute; top: 100%; left: 50%;
    transform: translateX(-50%); white-space: nowrap;
    font-size: 11px; color: var(--ink-2); padding-top: 3px;
  }}
  .barfoot {{ height: 24px; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 18px; font-size: 13px; }}
  .legend div {{ display: flex; gap: 7px; align-items: baseline; }}
  .swatch {{
    width: 11px; height: 11px; border-radius: 3px; flex: none;
    transform: translateY(1px);
  }}
  .legend b {{ font-variant-numeric: tabular-nums; }}
  .legend em {{ color: var(--ink-2); font-style: normal; }}
  .row {{ display: grid; gap: 16px; grid-template-columns: 1fr 1fr; }}
  @media (max-width: 860px) {{ .row {{ grid-template-columns: 1fr; }} }}
  details {{ border-top: 1px solid var(--rule); padding: 9px 0; }}
  details:first-of-type {{ border-top: 0; }}
  summary {{ cursor: pointer; display: flex; gap: 12px; align-items: baseline; }}
  summary::-webkit-details-marker {{ display: none; }}
  summary .who {{ font-weight: 600; }}
  summary .what {{ color: var(--ink-2); font-size: 13px; }}
  summary .cf {{ margin-left: auto; font-variant-numeric: tabular-nums; color: var(--ink-2); font-size: 13px; }}
  .why {{
    margin: 10px 0 4px; padding: 10px 12px; border-radius: 7px;
    background: var(--plane); border: 1px solid var(--ring);
    font-size: 12.5px; color: var(--ink-2);
  }}
  .why p {{ margin: 0 0 5px; }}
  .why p:last-child {{ margin-bottom: 0; }}
  footer {{ margin-top: 48px; color: var(--ink-2); font-size: 13px; }}
  a {{ color: inherit; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>SignalLake</h1>
    <p class="lede">
      Entity resolution that can account for itself: every published value
      names its sources and the policy that chose it, every fact carries both
      when it was true and when we believed it, and an erasure propagates
      through the resolution that fused the records rather than only deleting
      rows.
    </p>
    <p class="meta" id="provenance"></p>
  </header>

  <h2>Measured, not asserted</h2>
  <p class="note">
    Scored against a labelled set of {case_count} planted cases &mdash; each one a
    shape where a plausible matcher gets the wrong answer. Precision and recall
    are kept apart because they are different failures: a false merge sends one
    person&rsquo;s details out under another&rsquo;s name, while a missed merge
    leaves a duplicate.
  </p>
  <div class="tiles" id="tiles"></div>

  <h2>Freshness</h2>
  <p class="note">
    Reported as band counts rather than one average: a population half fresh and
    half expired averages to the same figure as one that is uniformly adequate,
    and only one of those is sellable. The divider marks the serve line &mdash;
    below it a value is withheld rather than shipped with a caveat.
  </p>
  <div class="card">
    <div class="bar" id="bar"></div>
    <div class="barfoot"></div>
    <div class="legend" id="legend"></div>
  </div>

  <h2>The planted cases</h2>
  <p class="note">
    Each row is a trap. Five of these broke on the first run, every one a
    conditional-independence error &mdash; features the model treats as
    independent that in fact measure the same underlying thing.
  </p>
  <div class="card"><table id="cases"></table></div>

  <h2>Resolved entities</h2>
  <p class="note">
    Open one to see why its records are a single person, and why each field
    value won. A contested field is surfaced rather than quietly resolved.
  </p>
  <div class="card" id="entities"></div>

  <div class="row">
    <div>
      <h2>Needs a human</h2>
      <p class="note">Two credible sources disagree; narrowest margin first.</p>
      <div class="card"><table id="review"></table></div>
    </div>
    <div>
      <h2>Needs re-verifying</h2>
      <p class="note">Ranked by what it costs to leave it unchecked, before it crosses the line.</p>
      <div class="card"><table id="refresh"></table></div>
    </div>
  </div>

  <h2>Erasure, propagated</h2>
  <p class="note">
    Article&nbsp;17 on a record that was the only link holding an entity
    together. Deleting the rows is the easy half; the entity it held together
    no longer has evidence, so it splits &mdash; and the certificate chain
    makes the whole thing provable without retaining anything that was erased.
  </p>
  <div class="tiles" id="erasure"></div>

  <footer id="footer"></footer>
</div>

<script>
const SNAPSHOT = {snapshot};
const API_BASE = {api_base};
const BANDS = {bands};
const BAND_MEANING = {band_meaning};

const esc = (value) => String(value ?? "").replace(/[&<>"']/g,
  (ch) => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}})[ch]);
const num = (value, places = 0) =>
  Number(value ?? 0).toLocaleString(undefined,
    {{minimumFractionDigits: places, maximumFractionDigits: places}});
const pct = (value) => (Number(value ?? 0) * 100).toFixed(1) + "%";

// Delta stores nested columns as JSON text and the in-memory store returns
// lists, so the same column arrives in two shapes. Normalise once.
function asList(value) {{
  if (value == null) return [];
  if (Array.isArray(value)) return value.map(String);
  const text = String(value).trim();
  if (!text || text === "[]" || text === "null") return [];
  if (text.startsWith("[")) {{
    try {{ const parsed = JSON.parse(text);
      return Array.isArray(parsed) ? parsed.map(String) : [text]; }}
    catch {{ return [text]; }}
  }}
  return text.split(",").map((part) => part.trim()).filter(Boolean);
}}

function tiles(data) {{
  const bench = data.benchmark || {{}};
  const run = data.run || {{}};
  const cover = data.coverage || {{}};
  const pass = bench.passed;
  return [
    {{k: "Entities resolved", v: num(run.entities),
      s: `from ${{num(run.conformed)}} conformed records`}},
    {{k: "Precision", v: num(bench.Precision, 3),
      s: `${{num(bench["False merges"])}} false merge(s)`,
      cls: Number(bench.Precision) === 1 ? "ok" : "no"}},
    {{k: "Recall", v: num(bench.Recall, 3),
      s: `${{num(bench["Missed merges"])}} missed merge(s)`}},
    {{k: "Servable fields", v: pct(cover.servable_share),
      s: `${{num(cover.servable)}} of ${{num(cover.total)}} above the serve line`}},
    {{k: "Thresholds", v: pass ? "met" : "not met",
      s: pass ? "every planted case resolved as intended"
              : "a planted case broke \\u2014 see the table below",
      cls: pass ? "ok" : "no"}},
    {{k: "Resolve time", v: num(run.seconds, 2) + "s",
      s: `${{num(run.quarantined)}} record(s) quarantined before matching`}},
  ].map((tile) => `<div class="card tile"><div class="k">${{esc(tile.k)}}</div>
      <div class="v ${{tile.cls || ""}}">${{esc(tile.v)}}</div>
      <div class="s">${{esc(tile.s)}}</div></div>`).join("");
}}

function coverage(data) {{
  const cover = data.coverage || {{}};
  const total = Number(cover.total || 0) || 1;
  // A 2px surface gap between segments, per the mark spec: adjacent fills
  // need a gap or the boundary reads as a third colour.
  const segments = BANDS.map((band) => {{
    const count = Number(cover[band] || 0);
    // The serve line is drawn where values stop shipping, so the two halves
    // of the bar answer different questions and should not touch.
    const gutter = band === "stale" ? '<i class="serveline"></i>' : "";
    return gutter + `<span class="seg" style="flex:${{count}} 1 0;background:var(--band-${{band}})"
      title="${{esc(band)}}: ${{num(count)}} field(s) \\u2014 ${{esc(BAND_MEANING[band])}}"></span>`;
  }}).join("");
  const bar = segments;
  // Direct labels with counts, so identity never rests on colour alone.
  const legend = BANDS.map((band) => {{
    const count = Number(cover[band] || 0);
    return `<div><span class="swatch" style="background:var(--band-${{band}})"></span>
      <span><b>${{num(count)}}</b> ${{esc(band)}}
      <em>&mdash; ${{Math.round(count / total * 100)}}%</em></span></div>`;
  }}).join("");
  document.getElementById("bar").innerHTML = bar;
  document.getElementById("legend").innerHTML = legend;
}}

function cases(data) {{
  const rows = (data.cases || []).map((row) => `<tr>
    <td class="mono">${{esc(row.case)}}</td>
    <td>${{esc(row.plants)}}</td>
    <td class="n">${{num(row.records)}}</td>
    <td class="n">${{num(row.people)}}</td>
    <td>${{row.records < 2 ? "\\u2014" : (row.must_merge === "yes" ? "merge" : "keep apart")}}</td>
    <td class="${{row.passed ? "ok" : "no"}}">${{row.passed ? "\\u2713 as intended" : "\\u2717 broke"}}</td>
  </tr>`).join("");
  document.getElementById("cases").innerHTML =
    `<thead><tr><th>Case</th><th>What it plants</th><th class="n">Records</th>
      <th class="n">People</th><th>Expected</th><th>Result</th></tr></thead>
     <tbody>${{rows}}</tbody>`;
}}

function entities(data) {{
  const byEntity = {{}};
  for (const field of data.fields || []) {{
    (byEntity[field.entity_id] = byEntity[field.entity_id] || []).push(field);
  }}
  const sorted = [...(data.entities || [])]
    .sort((a, b) => (b.member_count - a.member_count)
                 || (b.confidence - a.confidence));
  document.getElementById("entities").innerHTML = sorted.map((entity) => {{
    const fields = byEntity[entity.entity_id] || [];
    const contested = asList(entity.contested_fields);
    const members = asList(entity.members);
    const evidence = asList(entity.evidence);
    const why = members.length > 1
      ? evidence.map((line) => `<p>${{esc(line)}}</p>`).join("")
      : `<p>One record, so no merge was made &mdash; this entity asserts
          nothing beyond what its single source said.</p>`;
    const rows = fields.map((field) => `<tr>
      <td>${{esc(field.field_name)}}</td>
      <td>${{esc(field.value)}}</td>
      <td class="mono">${{esc(field.source)}}</td>
      <td class="n">${{num(field.confidence, 3)}}</td>
      <td class="n">${{num(field.merit, 3)}}</td>
      <td>${{field.contested ? '<span class="pill warn">contested</span>' : ""}}</td>
      <td>${{esc(field.policy)}}</td>
    </tr>`).join("");
    return `<details>
      <summary>
        <span class="who">${{esc(entity.full_name || "(no name)")}}</span>
        <span class="what">${{esc(entity.title || "\\u2014")}}
          &middot; ${{esc(entity.company || "\\u2014")}}</span>
        <span class="cf">${{members.length}} record${{members.length === 1 ? "" : "s"}}
          &middot; ${{num(entity.confidence, 3)}}
          ${{contested.length ? ' &middot; <span class="pill warn">' + contested.length
            + ' contested</span>' : ""}}</span>
      </summary>
      <div class="why"><p><b>Why these records are one person</b></p>${{why}}</div>
      <table><thead><tr><th>Field</th><th>Value</th><th>Winning source</th>
        <th class="n">Confidence</th><th class="n">Merit</th><th></th>
        <th>Policy</th></tr></thead><tbody>${{rows}}</tbody></table>
    </details>`;
  }}).join("");
}}

function queue(elementId, rows, columns, empty) {{
  const element = document.getElementById(elementId);
  if (!rows || !rows.length) {{
    element.innerHTML = `<tbody><tr><td>${{esc(empty)}}</td></tr></tbody>`;
    return;
  }}
  const head = columns.map((column) => `<th>${{esc(column)}}</th>`).join("");
  const body = rows.slice(0, 12).map((row) => `<tr>${{
    columns.map((column) => `<td>${{esc(row[column])}}</td>`).join("")
  }}</tr>`).join("");
  element.innerHTML = `<thead><tr>${{head}}</tr></thead><tbody>${{body}}</tbody>`;
}}

function erasure(data) {{
  const result = data.erasure || {{}};
  if (result.skipped) {{
    document.getElementById("erasure").innerHTML =
      `<div class="card tile"><div class="k">Erasure</div>
        <div class="v">&mdash;</div><div class="s">${{esc(result.skipped)}}</div></div>`;
    return;
  }}
  const split = (result.clusters_split || [])
    .map((pair) => `${{pair[0]}} \\u2192 ${{pair[1]}}`).join(", ");
  document.getElementById("erasure").innerHTML = [
    {{k: "Subject", v: "hashed", s: esc(result.subject_digest || "")}},
    {{k: "Rows removed", v: num(result.records_removed),
      s: `${{num(result.raw_rows_removed)}} raw captured row(s) too`}},
    {{k: "Golden fields re-decided", v: num(result.golden_fields_rewritten),
      s: "including fields the erased source merely contested"}},
    {{k: "History purged", v: num(result.history_rows_removed),
      s: "a fused value cannot be partly redacted"}},
    {{k: "Entities", v: `${{num(result.entities_before)}} \\u2192 ${{num(result.entities_after)}}`,
      s: split ? `split: ${{esc(split)}}` : "nothing split",
      cls: result.entities_after > result.entities_before ? "ok" : ""}},
    {{k: "Certificate", v: result.chain_intact ? "verified" : "BROKEN",
      s: `#${{num(result.certificate_sealed)}} \\u00b7 chain intact`,
      cls: result.chain_intact ? "ok" : "no"}},
  ].map((tile) => `<div class="card tile"><div class="k">${{esc(tile.k)}}</div>
      <div class="v ${{tile.cls || ""}}">${{tile.v}}</div>
      <div class="s">${{tile.s}}</div></div>`).join("");
}}

function render(data, live) {{
  document.getElementById("tiles").innerHTML = tiles(data);
  coverage(data);
  cases(data);
  entities(data);
  queue("review", data.review,
        ["Entity", "Field", "Chosen", "Alternative", "Margin"],
        "Nothing contested.");
  queue("refresh", data.refresh,
        ["Rank", "Field", "Value", "Confidence", "Band"],
        "Nothing needs refreshing.");
  erasure(data);
  document.getElementById("provenance").innerHTML = live
    ? `Live from <code>${{esc(API_BASE)}}</code>.`
    : `Snapshot built <code>${{esc(data.built_at)}}</code> from the seeded
       dataset. ${{API_BASE ? "The API was unreachable, so this is the embedded snapshot."
       : "Point this page at a running API to see live data."}}`;
  document.getElementById("footer").innerHTML =
    `${{num((data.entities || []).length)}} entities &middot;
     ${{num((data.fields || []).length)}} field decisions &middot;
     every value above traceable to its sources and the policy that chose it.`;
}}

render(SNAPSHOT, false);

// Replace the snapshot with live data when an API is configured and awake.
// The snapshot renders first so the page is never blank or erroring.
if (API_BASE) {{
  (async () => {{
    try {{
      const get = async (path) => {{
        const response = await fetch(API_BASE.replace(/\\/$/, "") + path);
        if (!response.ok) throw new Error(path + " " + response.status);
        return response.json();
      }};
      const [bench, cover, ents] = await Promise.all([
        get("/benchmark"), get("/coverage"), get("/entities?limit=500"),
      ]);
      const details = await Promise.all(
        ents.map((entity) => get("/entities/" + entity.entity_id))
      );
      const fields = [];
      for (const detail of details) {{
        for (const field of detail.fields || []) {{
          fields.push({{...field, entity_id: detail.entity_id}});
        }}
      }}
      render({{
        ...SNAPSHOT,
        benchmark: bench, coverage: cover,
        entities: details, fields,
        review: await get("/review"), refresh: await get("/refresh"),
        run: {{...SNAPSHOT.run, entities: ents.length,
               conformed: SNAPSHOT.run.conformed}},
      }}, true);
    }} catch (error) {{
      console.warn("API unreachable, keeping the embedded snapshot:", error);
    }}
  }})();
}}
</script>
</body>
</html>
"""


def render(
    snapshot: Snapshot | None = None, *, api_base: str | None = None
) -> str:
    """Produce the dashboard HTML."""
    snapshot = snapshot or build_snapshot()
    palette = ",".join(BAND_LIGHT[band] for band in BAND_ORDER)
    return _TEMPLATE.format(
        palette=html.escape(palette, quote=True),
        snapshot=snapshot.as_json(),
        api_base=json.dumps(api_base or ""),
        bands=json.dumps(list(BAND_ORDER)),
        band_meaning=json.dumps(BAND_MEANING),
        case_count=len(snapshot.cases),
        **{f"bl_{band}": BAND_LIGHT[band] for band in BAND_ORDER},
        **{f"bd_{band}": BAND_DARK[band] for band in BAND_ORDER},
    )


def write(
    path: str | Path = "dashboard/index.html",
    *,
    api_base: str | None = None,
) -> Path:
    """Write the dashboard to disk and return where it landed."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render(api_base=api_base), encoding="utf-8")
    return target


def main() -> int:  # pragma: no cover - entry point
    import os
    import sys

    target = sys.argv[1] if len(sys.argv) > 1 else "dashboard/index.html"
    written = write(target, api_base=os.environ.get("SIGNALLAKE_API_BASE"))
    print(f"wrote {written} ({written.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":  # pragma: no cover - entry point
    raise SystemExit(main())
