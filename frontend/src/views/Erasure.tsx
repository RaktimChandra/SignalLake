import type { Dataset } from "../api/types";
import { StatTile } from "../components/StatTile";
import { num } from "../lib/format";

/**
 * What an Article 17 request actually did.
 *
 * The headline is the entity count going *up*: the erased record was the
 * only link holding two others together, so removing it split the entity.
 * That is the part a deletion script does not do, and leaving the entity
 * merged would assert a person for whom no evidence remains.
 */
export function Erasure({ data }: { data: Dataset }) {
  const result = data.erasure;

  if (result.skipped) {
    return (
      <div className="view">
        <p className="table-empty">{result.skipped}</p>
      </div>
    );
  }

  const before = Number(result.entities_before ?? 0);
  const after = Number(result.entities_after ?? 0);
  const split = result.clusters_split ?? [];

  const steps = [
    {
      head: "Find the footprint",
      body: `${num(result.records_removed)} conformed record(s) and ${num(
        result.raw_rows_removed,
      )} raw captured row(s). Bronze is append-only as a design principle, and Article 17 outranks the principle — without this the next rebuild would re-conform the subject straight back.`,
    },
    {
      head: "Re-decide what they touched",
      body: `${num(
        result.golden_fields_rewritten,
      )} golden field(s) had to be decided again — including fields the erased source merely contested, because a losing candidate still shaped the consensus and the contest margin.`,
    },
    {
      head: "Re-resolve, and let it split",
      body:
        split.length > 0
          ? `${split
              .map(([cluster, into]) => `${cluster} became ${into} entities`)
              .join("; ")}. Nothing else connected those records; leaving them merged would assert a person for whom no evidence remains.`
          : "No cluster depended on the erased records, so nothing split.",
    },
    {
      head: "Purge the history",
      body: `${num(
        result.history_rows_removed,
      )} bitemporal row(s) removed. A fused golden value cannot be partly redacted, so the entity's history is purged and rebuilt from the survivors.`,
    },
    {
      head: "Suppress the subject",
      body: "A tombstone is screened at ingest, matching on any identifying field. An erasure that does not survive the next crawl was a deletion, not an erasure.",
    },
    {
      head: "Certify it",
      body: `Certificate #${num(
        result.certificate_sealed ?? 0,
      )} sealed into a hash chain that ${
        result.chain_intact ? "verifies" : "DOES NOT VERIFY"
      }. It carries counts and digests, never values — a log recording what it deleted would reintroduce exactly the data the request removed.`,
    },
  ];

  return (
    <div className="view">
      <section className="section">
        <header className="section-head">
          <h2 className="title section-title">Erasure, propagated</h2>
          <p className="section-note">
            Article 17 against the planted bridge record. Resolution has
            dissolved that row into golden values, cluster edges and history,
            so deleting it is roughly a quarter of the job.
          </p>
        </header>

        <div className="tiles">
          <StatTile
            label="Subject"
            value="hashed"
            note={<span className="mono">{result.subject_digest}</span>}
          />
          <StatTile
            label="Records removed"
            value={num(result.records_removed)}
            note={`${num(result.raw_rows_removed)} raw captured row(s) too`}
          />
          <StatTile
            label="Fields re-decided"
            value={num(result.golden_fields_rewritten)}
            note="including ones the source only contested"
          />
          <StatTile
            label="History purged"
            value={num(result.history_rows_removed)}
            note="a fused value cannot be partly redacted"
          />
          <StatTile
            label="Entities"
            value={
              <>
                {num(before)}
                <span className="tile-arrow" aria-label=" became "> → </span>
                {num(after)}
              </>
            }
            tone={after > before ? "signal" : undefined}
            note={after > before ? "an entity split apart" : "nothing split"}
          />
          <StatTile
            label="Certificate"
            value={result.chain_intact ? "verified" : "broken"}
            tone={result.chain_intact ? "good" : "bad"}
            note={`#${num(result.certificate_sealed ?? 0)} · chain intact`}
          />
        </div>
      </section>

      <section className="section">
        <ol className="steps">
          {steps.map((step, index) => (
            <li className="step" key={step.head}>
              <span className="step-index num">{index + 1}</span>
              <div>
                <h3 className="step-head">{step.head}</h3>
                <p className="step-body">{step.body}</p>
              </div>
            </li>
          ))}
        </ol>
      </section>

      <section className="section">
        <div className="panel">
          <div className="panel-head">
            <h3 className="title panel-title">An honest limit</h3>
          </div>
          <div className="panel-body">
            <p className="prose">
              A tombstone has to be testable against a candidate value to do
              its job, so it is pseudonymisation, not anonymisation. The salt
              means a leaked tombstone table cannot be enumerated offline
              against a dictionary of common addresses — a real protection,
              and not the same as the table holding no personal data. Calling
              it anonymisation is the kind of claim that fails an audit, so it
              is written into the module instead.
            </p>
          </div>
        </div>
      </section>
    </div>
  );
}
