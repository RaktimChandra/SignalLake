import type { Bands, Coverage } from "../api/types";
import { num } from "../lib/format";

/**
 * The freshness bands.
 *
 * Counts rather than one average: a population half fresh and half expired
 * averages to the same figure as one that is uniformly adequate, and only
 * one of those is sellable.
 *
 * The ramp is ordinal — four ordered quality steps, one hue, monotone in
 * lightness — not a status palette. Status colours were the obvious first
 * choice and fail the adjacent-pair floor as four segments: warning against
 * serious measures ΔE 12.1 on the normal-vision scale, under the floor of
 * 15, so a full-colour reader cannot reliably tell them apart. Polarity is
 * carried by the ordering, the labels and the serve-line divider.
 */

interface Props {
  coverage: Coverage;
  bands: Bands;
}

export function CoverageBar({ coverage, bands }: Props) {
  const total = Math.max(1, coverage.total);
  const order = bands.order.length ? bands.order : ["fresh", "adequate", "stale", "expired"];

  return (
    <div className="coverage">
      <div className="coverage-bar">
        {order.map((band, index) => {
          const count = Number((coverage as unknown as Record<string, number>)[band] ?? 0);
          return (
            <span className="coverage-seg-wrap" key={band} style={{ flex: `${count} 1 0` }}>
              <span
                className="coverage-seg"
                data-step={index + 1}
                title={`${band}: ${count} field(s) — ${bands.meaning[band] ?? ""}`}
              />
              {band === bands.serve_line_after && (
                <span className="coverage-serveline" aria-hidden="true">
                  <span className="coverage-serveline-label">serve line</span>
                </span>
              )}
            </span>
          );
        })}
      </div>

      <ul className="coverage-key">
        {order.map((band, index) => {
          const count = Number((coverage as unknown as Record<string, number>)[band] ?? 0);
          return (
            <li key={band}>
              <span className="coverage-swatch" data-step={index + 1} aria-hidden="true" />
              <span className="num coverage-count">{num(count)}</span>
              <span className="coverage-name">{band}</span>
              <span className="coverage-share num">
                {Math.round((count / total) * 100)}%
              </span>
              <span className="coverage-meaning">{bands.meaning[band]}</span>
            </li>
          );
        })}
      </ul>
    </div>
  );
}
