import type { Dataset } from "../api/types";
import { CoverageBar } from "../components/CoverageBar";
import { StatTile } from "../components/StatTile";
import { DataTable } from "../components/DataTable";
import type { Column } from "../components/DataTable";
import type { PlantedCase } from "../api/types";
import { num, pct } from "../lib/format";

interface Props {
  data: Dataset;
  onCase: () => void;
}

export function Overview({ data, onCase }: Props) {
  const { benchmark, coverage, run, cases, bands } = data;

  const caseColumns: Array<Column<PlantedCase>> = [
    {
      key: "case",
      head: "",
      width: "2.2rem",
      render: (row) => <span className="mono case-letter">{row.case}</span>,
    },
    { key: "plants", head: "What it plants", render: (row) => row.plants },
    {
      key: "records",
      head: "Records",
      numeric: true,
      width: "5rem",
      render: (row) => <span className="num">{row.records}</span>,
    },
    {
      key: "people",
      head: "People",
      numeric: true,
      width: "5rem",
      render: (row) => <span className="num">{row.people}</span>,
    },
    {
      key: "expected",
      head: "Expected",
      width: "7rem",
      render: (row) =>
        row.records < 2 ? "—" : row.must_merge === "yes" ? "merge" : "keep apart",
    },
    {
      key: "result",
      head: "Result",
      width: "9rem",
      render: (row) => (
        <span className="verdict" data-ok={row.passed}>
          <span aria-hidden="true">{row.passed ? "✓" : "✗"}</span>{" "}
          {row.passed ? "as intended" : "broke"}
        </span>
      ),
    },
  ];

  return (
    <div className="view">
      <section className="section">
        <header className="section-head">
          <h2 className="title section-title">Measured, not asserted</h2>
          <p className="section-note">
            Scored against a labelled set of {cases.length} planted cases, each
            one a shape where a plausible matcher gets the wrong answer.
            Precision and recall are kept apart because they are different
            failures: a false merge sends one person&rsquo;s details out under
            another&rsquo;s name, while a missed merge leaves a duplicate.
          </p>
        </header>

        <div className="tiles">
          <StatTile
            label="Entities resolved"
            value={num(run.entities)}
            note={`from ${num(run.conformed)} conformed records`}
          />
          <StatTile
            label="Precision"
            value={num(benchmark.Precision, 3)}
            tone={benchmark.Precision === 1 ? "good" : "bad"}
            note={`${num(benchmark["False merges"])} false merge(s)`}
          />
          <StatTile
            label="Recall"
            value={num(benchmark.Recall, 3)}
            note={`${num(benchmark["Missed merges"])} missed merge(s)`}
          />
          <StatTile
            label="Servable fields"
            value={pct(coverage.servable_share)}
            note={`${num(coverage.servable)} of ${num(coverage.total)} above the serve line`}
          />
          <StatTile
            label="Thresholds"
            value={benchmark.passed ? "met" : "not met"}
            tone={benchmark.passed ? "good" : "bad"}
            note={
              benchmark.passed
                ? "every planted case resolved as intended"
                : "a planted case broke"
            }
          />
          <StatTile
            label="Resolve time"
            value={`${num(run.seconds, 2)}s`}
            note={`${num(run.quarantined)} record(s) quarantined before matching`}
          />
        </div>
      </section>

      <section className="section">
        <header className="section-head">
          <h2 className="title section-title">Freshness</h2>
          <p className="section-note">
            Band counts rather than one average: a population half fresh and
            half expired averages to the same figure as one that is uniformly
            adequate, and only one of those is sellable. Below the serve line
            a value is withheld, not shipped with a caveat.
          </p>
        </header>
        <div className="panel">
          <div className="panel-body">
            <CoverageBar coverage={coverage} bands={bands} />
          </div>
        </div>
      </section>

      <section className="section">
        <header className="section-head">
          <h2 className="title section-title">The planted cases</h2>
          <p className="section-note">
            Five of these broke on the first run, every one a
            conditional-independence error — features the model treats as
            independent that in fact measure the same underlying thing.{" "}
            <button type="button" className="inline-link" onClick={onCase}>
              See what the benchmark found →
            </button>
          </p>
        </header>
        <div className="panel">
          <DataTable
            columns={caseColumns}
            rows={cases}
            rowKey={(row) => row.case}
            empty="No cases."
            caption="Each planted case and whether it resolved as intended"
          />
        </div>
      </section>
    </div>
  );
}
