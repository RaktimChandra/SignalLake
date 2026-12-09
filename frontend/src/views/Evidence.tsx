import { useMemo, useState } from "react";
import type { Dataset, PairScore } from "../api/types";
import { EvidenceWaterfall } from "../components/EvidenceWaterfall";
import { bits, num, shortId } from "../lib/format";

type Band = "all" | "merged" | "held" | "apart";

const MERGE_AT = 12;
const REVIEW_AT = 4;

function bandOf(pair: PairScore): Exclude<Band, "all"> {
  if (pair.vetoed || pair.thin) return "held";
  if (pair.score >= MERGE_AT) return "merged";
  if (pair.score >= REVIEW_AT) return "held";
  return "apart";
}

/**
 * Every scored pair in the run, and the arithmetic behind each one.
 *
 * This is the view that would be opened in a dispute, so it shows the
 * rejections as prominently as the merges. A matcher that can only explain
 * what it joined is half an explanation: most of the interesting decisions
 * here are refusals — a father and son, two colleagues sharing a surname,
 * eight people behind one switchboard.
 */
export function Evidence({ data }: { data: Dataset }) {
  const [band, setBand] = useState<Band>("all");
  const [cursor, setCursor] = useState(0);

  const counts = useMemo(() => {
    const tally = { all: data.pairs.length, merged: 0, held: 0, apart: 0 };
    for (const pair of data.pairs) tally[bandOf(pair)] += 1;
    return tally;
  }, [data.pairs]);

  const rows = useMemo(() => {
    const filtered =
      band === "all" ? data.pairs : data.pairs.filter((p) => bandOf(p) === band);
    return filtered;
  }, [data.pairs, band]);

  const selected = rows[Math.min(cursor, Math.max(0, rows.length - 1))];

  const options: Array<{ id: Band; label: string }> = [
    { id: "all", label: "All pairs" },
    { id: "merged", label: "Joined" },
    { id: "held", label: "Held for review" },
    { id: "apart", label: "Kept apart" },
  ];

  return (
    <div className="view">
      <section className="section">
        <header className="section-head">
          <h2 className="title section-title">Pair evidence</h2>
          <p className="section-note">
            Every candidate pair the run scored, decomposed feature by
            feature in bits. The refusals matter as much as the merges — a
            matcher that can only explain what it joined has explained half
            of what it did.
          </p>
        </header>

        <div className="filterbar">
          <div className="filterset" role="group" aria-label="Filter pairs">
            {options.map((option) => (
              <button
                key={option.id}
                type="button"
                className="filterbtn"
                data-active={band === option.id}
                aria-pressed={band === option.id}
                onClick={() => {
                  setBand(option.id);
                  setCursor(0);
                }}
              >
                {option.label}
                <span className="num filtercount">{counts[option.id]}</span>
              </button>
            ))}
          </div>
        </div>

        <div className="evidence-split">
          <ol className="pairlist">
            {rows.map((pair, index) => {
              const kind = bandOf(pair);
              return (
                <li key={`${pair.left}|${pair.right}`}>
                  <button
                    type="button"
                    className="pairrow"
                    data-active={index === cursor}
                    onClick={() => setCursor(index)}
                  >
                    <span className="pairrow-score num" data-band={kind}>
                      {bits(pair.score)}
                    </span>
                    <span className="pairrow-ids mono">
                      {shortId(pair.left, 7)} ~ {shortId(pair.right, 7)}
                    </span>
                    <span className="pairrow-band">{kind}</span>
                  </button>
                </li>
              );
            })}
            {rows.length === 0 && (
              <li className="table-empty">No pair in that band.</li>
            )}
          </ol>

          <div className="panel pairdetail">
            <div className="panel-body">
              {selected ? (
                <EvidenceWaterfall pair={selected} />
              ) : (
                <p className="table-empty">Select a pair.</p>
              )}
            </div>
            {selected && (
              <div className="panel-foot">
                <span className="eyebrow">
                  agreeing evidence:{" "}
                  {selected.agreeing_groups.join(", ") || "none"}
                </span>
                <span className="eyebrow">
                  {num(selected.features.length)} features compared
                </span>
              </div>
            )}
          </div>
        </div>
      </section>
    </div>
  );
}
