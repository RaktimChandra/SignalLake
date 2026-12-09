import { useEffect, useMemo, useState } from "react";
import type { Dataset, FieldRow } from "../api/types";
import { asList } from "../api/client";
import { ClusterGraph } from "../components/ClusterGraph";
import { EvidenceWaterfall } from "../components/EvidenceWaterfall";
import { BitemporalScrubber, bounds, visibleAt } from "../components/BitemporalScrubber";
import { DataTable } from "../components/DataTable";
import type { Column } from "../components/DataTable";
import { isoDate, num, shortId } from "../lib/format";

interface Props {
  data: Dataset;
  entityId: string;
  onBack: () => void;
}

/**
 * One entity, answered three ways.
 *
 * Why these records are one person (the graph and the pair evidence), what
 * each field says and on whose authority (the provenance table), and what
 * we believed when (the two time axes). Those are the three questions a
 * customer disputing a record actually asks, in the order they ask them.
 */
export function EntityDetail({ data, entityId, onBack }: Props) {
  const entity = data.entities.find((row) => row.entity_id === entityId);
  const members = useMemo(() => asList(entity?.members), [entity]);
  const fields = useMemo(
    () => data.fields.filter((row) => row.entity_id === entityId),
    [data.fields, entityId],
  );

  const [selectedPair, setSelectedPair] = useState<string | null>(null);
  // The scrubber derives its own lower bound from the same rows; only the
  // upper bound is needed here, as the instant both axes reset to.
  const { max } = useMemo(() => bounds(fields), [fields]);
  const [validAt, setValidAt] = useState(max);
  const [knownAt, setKnownAt] = useState(max);

  useEffect(() => {
    // A new entity means a new axis range; keeping the old instant would
    // silently show an empty table for a reason nobody could see.
    setValidAt(max);
    setKnownAt(max);
    setSelectedPair(null);
  }, [entityId, max]);

  const inCluster = useMemo(() => {
    const set = new Set(members);
    return data.pairs.filter((pair) => set.has(pair.left) && set.has(pair.right));
  }, [data.pairs, members]);

  const shown = useMemo(
    () => visibleAt(fields, validAt, knownAt),
    [fields, validAt, knownAt],
  );

  if (!entity) {
    return (
      <div className="view">
        <p className="table-empty">
          No entity <span className="mono">{entityId}</span> is published.{" "}
          <button type="button" className="inline-link" onClick={onBack}>
            Back to the register
          </button>
        </p>
      </div>
    );
  }

  const contested = asList(entity.contested_fields);
  const activePair =
    inCluster.find((pair) => `${pair.left}|${pair.right}` === selectedPair) ??
    inCluster[0];

  const columns: Array<Column<FieldRow>> = [
    {
      key: "field",
      head: "Field",
      width: "9rem",
      render: (row) => <span className="cell-field">{row.field_name.replace(/_/g, " ")}</span>,
    },
    {
      key: "value",
      head: "Published value",
      render: (row) => (
        <span className="cell-value">
          {row.value ?? <span className="cell-absent">—</span>}
          {row.contested && (
            <span className="tag" data-kind="alert">
              contested
            </span>
          )}
        </span>
      ),
    },
    {
      key: "source",
      head: "Winning source",
      render: (row) => <span className="mono cell-source">{row.source}</span>,
    },
    {
      key: "confidence",
      head: "Conf.",
      numeric: true,
      width: "5.5rem",
      render: (row) => <span className="num">{num(row.confidence, 3)}</span>,
    },
    {
      key: "merit",
      head: "Merit",
      numeric: true,
      width: "5.5rem",
      render: (row) => <span className="num">{num(row.merit, 3)}</span>,
    },
    {
      key: "considered",
      head: "Cands.",
      numeric: true,
      width: "5rem",
      render: (row) => <span className="num">{row.candidates_considered}</span>,
    },
    {
      key: "policy",
      head: "Policy that chose it",
      render: (row) => <span className="cell-policy">{row.policy}</span>,
    },
  ];

  return (
    <div className="view">
      <nav className="crumbs">
        <button type="button" className="inline-link" onClick={onBack}>
          ← Register
        </button>
        <span className="mono crumbs-id">{entity.entity_id}</span>
      </nav>

      <header className="entityhead">
        <div>
          <h2 className="title entityname">
            {entity.full_name ?? "(no name resolved)"}
          </h2>
          <p className="entitysub">
            {[entity.title, entity.company].filter(Boolean).join(" · ") || "—"}
            {entity.company_domain && (
              <span className="mono entitydomain"> {entity.company_domain}</span>
            )}
          </p>
        </div>
        <dl className="entityfacts">
          <div>
            <dt className="eyebrow">Records</dt>
            <dd className="num">{entity.member_count}</dd>
          </div>
          <div>
            <dt className="eyebrow">Confidence</dt>
            <dd className="num">{num(entity.confidence, 3)}</dd>
          </div>
          <div>
            <dt className="eyebrow">Cohesion</dt>
            <dd className="num">
              {entity.cohesion === null ? "—" : num(entity.cohesion, 2)}
            </dd>
          </div>
          <div>
            <dt className="eyebrow">Density</dt>
            <dd className="num">{num(entity.density, 2)}</dd>
          </div>
          <div>
            <dt className="eyebrow">Method</dt>
            <dd className="mono entitymethod">{entity.resolution_method}</dd>
          </div>
        </dl>
      </header>

      {contested.length > 0 && (
        <p className="banner" data-kind="alert" role="status">
          {contested.length} field{contested.length === 1 ? "" : "s"} contested —{" "}
          {contested.join(", ")}. Two credible sources disagree, so the value is
          flagged rather than quietly resolved.
        </p>
      )}

      <section className="section split">
        <div className="panel">
          <div className="panel-head">
            <h3 className="title panel-title">Why these records are one person</h3>
            <span className="eyebrow">click an edge</span>
          </div>
          <div className="panel-body">
            <ClusterGraph
              members={members}
              pairs={data.pairs}
              selected={selectedPair}
              onSelect={setSelectedPair}
            />
          </div>
        </div>

        <div className="panel">
          <div className="panel-head">
            <h3 className="title panel-title">Evidence, decomposed</h3>
            <span className="eyebrow">Fellegi-Sunter, in bits</span>
          </div>
          <div className="panel-body">
            {activePair ? (
              <EvidenceWaterfall pair={activePair} />
            ) : (
              <p className="table-empty">
                One record, so nothing was compared. This entity asserts
                nothing beyond what its single source said.
              </p>
            )}
          </div>
        </div>
      </section>

      <section className="section">
        <div className="panel">
          <div className="panel-head">
            <h3 className="title panel-title">What we believed, and when</h3>
            <span className="eyebrow">two independent axes</span>
          </div>
          <div className="panel-body">
            <BitemporalScrubber
              rows={fields}
              validAt={validAt}
              knownAt={knownAt}
              onValidAt={setValidAt}
              onKnownAt={setKnownAt}
            />
          </div>
          <DataTable
            columns={columns}
            rows={shown}
            rowKey={(row) => row.field_name}
            empty="Nothing was believed at that instant to be true at that instant."
            caption="Published fields with their provenance"
          />
          <div className="panel-foot">
            <span className="eyebrow">
              valid {isoDate(entity.valid_from)} → {isoDate(entity.valid_to)}
              {" · "}
              recorded {isoDate(entity.recorded_from)} → {isoDate(entity.recorded_to)}
            </span>
            <span className="eyebrow">
              members: {members.map((id) => shortId(id, 7)).join(", ")}
            </span>
          </div>
        </div>
      </section>
    </div>
  );
}
