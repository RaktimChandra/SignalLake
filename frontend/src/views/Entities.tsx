import { useMemo, useState } from "react";
import type { Dataset, EntityRow } from "../api/types";
import { asList } from "../api/client";
import { DataTable } from "../components/DataTable";
import type { Column } from "../components/DataTable";
import { num, shortId } from "../lib/format";

interface Props {
  data: Dataset;
  onOpen: (entityId: string) => void;
}

type Filter = "all" | "merged" | "contested" | "singleton";

/**
 * The register.
 *
 * Filters sit in one row above the table and are mutually exclusive
 * buttons rather than a dropdown, because there are four of them and the
 * count of what each would show is itself information worth having on
 * screen before you click.
 */
export function Entities({ data, onOpen }: Props) {
  const [filter, setFilter] = useState<Filter>("all");
  const [query, setQuery] = useState("");

  const counts = useMemo(() => {
    const merged = data.entities.filter((e) => e.member_count > 1).length;
    const contested = data.entities.filter(
      (e) => asList(e.contested_fields).length > 0,
    ).length;
    return {
      all: data.entities.length,
      merged,
      contested,
      singleton: data.entities.length - merged,
    };
  }, [data.entities]);

  const rows = useMemo(() => {
    const needle = query.trim().toLowerCase();
    return data.entities
      .filter((entity) => {
        if (filter === "merged" && entity.member_count < 2) return false;
        if (filter === "singleton" && entity.member_count > 1) return false;
        if (filter === "contested" && asList(entity.contested_fields).length === 0)
          return false;
        if (!needle) return true;
        return [
          entity.full_name,
          entity.title,
          entity.company,
          entity.company_domain,
          entity.email,
          entity.entity_id,
        ]
          .filter(Boolean)
          .some((value) => String(value).toLowerCase().includes(needle));
      })
      .sort(
        (a, b) => b.member_count - a.member_count || b.confidence - a.confidence,
      );
  }, [data.entities, filter, query]);

  const columns: Array<Column<EntityRow>> = [
    {
      key: "name",
      head: "Resolved as",
      render: (row) => (
        <span className="cell-name">
          {row.full_name ?? <span className="cell-absent">no name</span>}
        </span>
      ),
    },
    {
      key: "title",
      head: "Title",
      render: (row) => row.title ?? <span className="cell-absent">—</span>,
    },
    {
      key: "company",
      head: "Company",
      render: (row) => (
        <span>
          {row.company ?? <span className="cell-absent">—</span>}
          {row.company_domain && (
            <span className="cell-sub mono"> {row.company_domain}</span>
          )}
        </span>
      ),
    },
    {
      key: "members",
      head: "Records",
      numeric: true,
      width: "6rem",
      render: (row) => (
        <span className="num" data-merged={row.member_count > 1 || undefined}>
          {row.member_count}
        </span>
      ),
    },
    {
      key: "confidence",
      head: "Confidence",
      numeric: true,
      width: "7rem",
      render: (row) => <span className="num">{num(row.confidence, 3)}</span>,
    },
    {
      key: "flags",
      head: "",
      width: "9rem",
      render: (row) => {
        const contested = asList(row.contested_fields);
        return contested.length > 0 ? (
          <span className="tag" data-kind="alert">
            {contested.length} contested
          </span>
        ) : null;
      },
    },
    {
      key: "id",
      head: "Entity",
      width: "8rem",
      render: (row) => <span className="mono cell-id">{shortId(row.entity_id, 8)}</span>,
    },
  ];

  const filters: Array<{ id: Filter; label: string }> = [
    { id: "all", label: "All" },
    { id: "merged", label: "Merged" },
    { id: "singleton", label: "Single record" },
    { id: "contested", label: "Contested" },
  ];

  return (
    <div className="view">
      <section className="section">
        <header className="section-head">
          <h2 className="title section-title">Resolved entities</h2>
          <p className="section-note">
            Open one to see which records were joined, how strongly, and why
            each published value won.
          </p>
        </header>

        <div className="filterbar">
          <div className="filterset" role="group" aria-label="Filter entities">
            {filters.map((option) => (
              <button
                key={option.id}
                type="button"
                className="filterbtn"
                data-active={filter === option.id}
                aria-pressed={filter === option.id}
                onClick={() => setFilter(option.id)}
              >
                {option.label}
                <span className="num filtercount">{counts[option.id]}</span>
              </button>
            ))}
          </div>
          <label className="searchfield">
            <span className="sr">Search entities</span>
            <input
              type="search"
              value={query}
              placeholder="name, company, domain…"
              onChange={(event) => setQuery(event.target.value)}
            />
          </label>
        </div>

        <div className="panel">
          <DataTable
            columns={columns}
            rows={rows}
            rowKey={(row) => row.entity_id}
            onRow={(row) => onOpen(row.entity_id)}
            empty="No entity matches that."
            caption="Resolved entities, most records first"
          />
        </div>
      </section>
    </div>
  );
}
