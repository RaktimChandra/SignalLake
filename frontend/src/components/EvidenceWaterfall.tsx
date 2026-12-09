import { useMemo } from "react";
import type { PairScore } from "../api/types";
import { bits, shortId } from "../lib/format";

/**
 * One scored pair, decomposed.
 *
 * A total of +18.13 bits is not a claim anybody can argue with. "+9.27
 * domain, +8.26 surname, −6.64 generation" is. So each feature is drawn as
 * a signed bar from a centre line, ordered by magnitude, with the merge
 * threshold marked — and the decision reads off the picture rather than
 * being asserted beside it.
 *
 * Signed length is the encoding; colour is a redundant second channel and
 * each row carries its own label and value, so nothing here depends on
 * telling blue from red.
 */

const MERGE_AT = 12;
const REVIEW_AT = 4;

interface Props {
  pair: PairScore;
  /** Map a record id to something a person recognises, where one exists. */
  label?: (id: string) => string;
}

export function EvidenceWaterfall({ pair, label }: Props) {
  const rows = useMemo(
    () =>
      [...pair.features]
        .filter((feature) => feature.agreement !== "not_comparable")
        .sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight)),
    [pair.features],
  );

  const skipped = pair.features.length - rows.length;
  const widest = Math.max(1, ...rows.map((row) => Math.abs(row.weight)));
  const band = pair.score >= MERGE_AT ? "merge" : pair.score >= REVIEW_AT ? "review" : "reject";
  const outcome = pair.vetoed
    ? "held for review"
    : pair.thin
      ? "held for review"
      : band === "merge"
        ? "merged"
        : band === "review"
          ? "held for review"
          : "kept apart";

  return (
    <figure className="waterfall">
      <figcaption className="waterfall-head">
        <span className="mono waterfall-ids">
          {label ? label(pair.left) : shortId(pair.left)}
          <span aria-hidden="true"> ~ </span>
          <span className="sr"> compared with </span>
          {label ? label(pair.right) : shortId(pair.right)}
        </span>
        <span className="waterfall-total num" data-band={band}>
          {bits(pair.score)} bits
        </span>
        <span className="tag" data-kind={outcome === "merged" ? "good" : "alert"}>
          {outcome}
        </span>
      </figcaption>

      <ol className="waterfall-rows">
        {rows.map((row) => {
          const share = (Math.abs(row.weight) / widest) * 50;
          const positive = row.weight >= 0;
          return (
            <li className="waterfall-row" key={row.feature}>
              <span className="waterfall-label">{row.feature.replace(/_/g, " ")}</span>
              <span className="waterfall-track">
                <span className="waterfall-axis" aria-hidden="true" />
                <span
                  className="waterfall-bar"
                  data-sign={positive ? "pos" : "neg"}
                  style={
                    positive
                      ? { left: "50%", width: `${share}%` }
                      : { right: "50%", width: `${share}%` }
                  }
                />
              </span>
              <span className="waterfall-weight num" data-sign={positive ? "pos" : "neg"}>
                {bits(row.weight)}
              </span>
              <span className="waterfall-note">
                {row.agreement.replace("_", " ")}
                {row.note ? ` — ${row.note}` : ""}
              </span>
            </li>
          );
        })}
      </ol>

      <div className="waterfall-foot">
        <span className="eyebrow">
          merge at +{MERGE_AT} &middot; review at +{REVIEW_AT}
        </span>
        {skipped > 0 && (
          <span className="eyebrow">{skipped} feature(s) not comparable</span>
        )}
        {pair.thin && (
          <span className="waterfall-flag">
            held: one kind of evidence only ({pair.agreeing_groups.join(", ") || "none"}) —
            an absence of contradiction is not a match
          </span>
        )}
        {pair.vetoes.map((veto) => (
          <span className="waterfall-flag" key={veto}>
            veto: {veto}
          </span>
        ))}
      </div>
    </figure>
  );
}
