import { useState } from "react";
import type { Dataset } from "../api/types";
import { DataTable } from "../components/DataTable";
import type { Column } from "../components/DataTable";
import { num } from "../lib/format";

type Row = Record<string, string | number>;

/** A work queue is worked from the top. Rendering all 218 rows at once
 *  makes a page nobody scrolls and hides the ordering that is the point. */
const QUEUE_HEAD = 25;

/**
 * The two queues a person actually works.
 *
 * Review is ordered by narrowest margin, refresh by what it costs to leave
 * a field unchecked. Both orderings are the product of a decision made
 * upstream, which is why neither table re-sorts on a header click.
 */
export function Queues({ data }: { data: Dataset }) {
  const [showAll, setShowAll] = useState(false);
  const refreshRows = data.refresh as Row[];
  const shown = showAll ? refreshRows : refreshRows.slice(0, QUEUE_HEAD);

  const review: Array<Column<Row>> = [
    { key: "Entity", head: "Entity", render: (r) => <span className="mono">{r["Entity"]}</span> },
    { key: "Field", head: "Field", render: (r) => String(r["Field"] ?? "") },
    { key: "Chosen", head: "Chosen", render: (r) => String(r["Chosen"] ?? "") },
    { key: "Chosen source", head: "From", render: (r) => <span className="mono cell-source">{r["Chosen source"]}</span> },
    { key: "Alternative", head: "Alternative", render: (r) => String(r["Alternative"] ?? "") },
    { key: "Alternative source", head: "From", render: (r) => <span className="mono cell-source">{r["Alternative source"]}</span> },
    { key: "Margin", head: "Margin", numeric: true, width: "6rem", render: (r) => <span className="num">{num(r["Margin"], 4)}</span> },
  ];

  const refresh: Array<Column<Row>> = [
    { key: "Rank", head: "#", numeric: true, width: "3.5rem", render: (r) => <span className="num">{r["Rank"]}</span> },
    { key: "Entity", head: "Entity", render: (r) => <span className="mono">{r["Entity"]}</span> },
    { key: "Field", head: "Field", render: (r) => String(r["Field"] ?? "") },
    { key: "Value", head: "Value", render: (r) => String(r["Value"] ?? "") },
    { key: "Confidence", head: "Conf.", numeric: true, width: "5.5rem", render: (r) => <span className="num">{num(r["Confidence"], 3)}</span> },
    { key: "Band", head: "Band", width: "6rem", render: (r) => <span className="tag">{r["Band"]}</span> },
    { key: "Days to stale", head: "Days left", numeric: true, width: "6rem", render: (r) => <span className="num">{r["Days to stale"] === "" ? "—" : r["Days to stale"]}</span> },
    { key: "Priority", head: "Priority", numeric: true, width: "6rem", render: (r) => <span className="num">{num(r["Priority"], 3)}</span> },
  ];

  return (
    <div className="view">
      <section className="section">
        <header className="section-head">
          <h2 className="title section-title">Needs a human</h2>
          <p className="section-note">
            Two credible sources disagree and the margin between them is
            narrow. Quietly picking one ships the wrong value with the
            confidence of a sure one, and nobody finds out until it is in
            front of a prospect. Narrowest margin first.
          </p>
        </header>
        <div className="panel">
          <DataTable
            columns={review}
            rows={data.review as Row[]}
            rowKey={(_, index) => `review-${index}`}
            empty="Nothing contested."
            caption="Contested fields, narrowest margin first"
          />
        </div>
      </section>

      <section className="section">
        <header className="section-head">
          <h2 className="title section-title">Needs re-verifying</h2>
          <p className="section-note">
            Ranked by what it costs to leave a field unchecked, not by how
            stale it already is. Ranking on current confidence alone only
            ever queues records that are already shipping wrong.
          </p>
        </header>
        <div className="panel">
          <DataTable
            columns={refresh}
            rows={shown}
            rowKey={(_, index) => `refresh-${index}`}
            empty="Nothing needs refreshing."
            caption="Refresh queue, highest cost of being wrong first"
          />
          {refreshRows.length > QUEUE_HEAD && (
            <div className="queue-more">
              <span className="queue-count">
                {shown.length} of {refreshRows.length} queued
              </span>
              <button
                type="button"
                className="filterbtn"
                onClick={() => setShowAll((value) => !value)}
              >
                {showAll ? "Show the first 25" : `Show all ${refreshRows.length}`}
              </button>
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
