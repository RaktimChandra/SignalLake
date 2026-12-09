import { useEffect, useMemo, useRef, useState } from "react";
import type { EntityRow } from "../api/types";
import { asList } from "../api/client";
import { num, shortId } from "../lib/format";

/**
 * Jump to anything, from the keyboard.
 *
 * A console with twenty-six entities does not strictly need a palette. One
 * with twenty-six thousand does, and a navigation model that only works at
 * demo scale is a navigation model that gets rewritten. It also happens to
 * be how anyone who uses this sort of tool all day actually moves around.
 *
 * Matching is a plain subsequence test over name, company, domain and id —
 * so "prac" finds "Priyanka Raghunathan at Acme" — ranked by where the
 * match lands rather than by a score nobody can predict.
 */

export type Destination =
  | { kind: "view"; view: string; label: string; hint: string }
  | { kind: "entity"; id: string; label: string; hint: string };

interface Props {
  open: boolean;
  entities: EntityRow[];
  views: Array<{ view: string; label: string; hint: string }>;
  onClose: () => void;
  onGo: (destination: Destination) => void;
}

function subsequenceRank(haystack: string, needle: string): number | null {
  if (!needle) return 0;
  const text = haystack.toLowerCase();
  let index = 0;
  let first = -1;
  let gaps = 0;
  let previous = -1;
  for (const character of needle.toLowerCase()) {
    const found = text.indexOf(character, index);
    if (found === -1) return null;
    if (first === -1) first = found;
    if (previous !== -1) gaps += found - previous - 1;
    previous = found;
    index = found + 1;
  }
  // Earlier matches and tighter runs rank first; length breaks ties so the
  // shortest thing that matches wins.
  return first * 4 + gaps * 2 + haystack.length * 0.01;
}

export function CommandPalette({ open, entities, views, onClose, onGo }: Props) {
  const [query, setQuery] = useState("");
  const [cursor, setCursor] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);
  const listRef = useRef<HTMLUListElement>(null);

  useEffect(() => {
    if (open) {
      setQuery("");
      setCursor(0);
      // Deferred: the dialog is not focusable until it has painted.
      requestAnimationFrame(() => inputRef.current?.focus());
    }
  }, [open]);

  const results = useMemo<Destination[]>(() => {
    const candidates: Array<{ item: Destination; haystack: string }> = [
      ...views.map((view) => ({
        item: { kind: "view", ...view } as Destination,
        haystack: `${view.label} ${view.hint}`,
      })),
      ...entities.map((entity) => ({
        item: {
          kind: "entity",
          id: entity.entity_id,
          label: entity.full_name ?? "(no name)",
          hint: [entity.title, entity.company, entity.company_domain]
            .filter(Boolean)
            .join(" · "),
        } as Destination,
        haystack: [
          entity.full_name,
          entity.title,
          entity.company,
          entity.company_domain,
          entity.email,
          entity.entity_id,
          ...asList(entity.members),
        ]
          .filter(Boolean)
          .join(" "),
      })),
    ];

    return candidates
      .map((candidate) => ({
        ...candidate,
        rank: subsequenceRank(candidate.haystack, query),
      }))
      .filter((candidate): candidate is typeof candidate & { rank: number } =>
        candidate.rank !== null,
      )
      .sort((a, b) => a.rank - b.rank)
      .slice(0, 40)
      .map((candidate) => candidate.item);
  }, [entities, views, query]);

  useEffect(() => {
    setCursor((current) => Math.min(current, Math.max(0, results.length - 1)));
  }, [results.length]);

  useEffect(() => {
    listRef.current
      ?.querySelector<HTMLElement>(`[data-index="${cursor}"]`)
      ?.scrollIntoView({ block: "nearest" });
  }, [cursor]);

  if (!open) return null;

  const choose = (destination: Destination | undefined) => {
    if (!destination) return;
    onGo(destination);
    onClose();
  };

  return (
    <div
      className="palette-backdrop"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <div className="palette" role="dialog" aria-modal="true" aria-label="Go to">
        <input
          ref={inputRef}
          className="palette-input"
          value={query}
          placeholder="Go to an entity or a view…"
          aria-label="Search entities and views"
          onChange={(event) => setQuery(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "ArrowDown") {
              event.preventDefault();
              setCursor((c) => Math.min(c + 1, results.length - 1));
            } else if (event.key === "ArrowUp") {
              event.preventDefault();
              setCursor((c) => Math.max(c - 1, 0));
            } else if (event.key === "Enter") {
              event.preventDefault();
              choose(results[cursor]);
            }
          }}
        />
        <ul className="palette-list" ref={listRef}>
          {results.length === 0 && (
            <li className="palette-empty">Nothing matches “{query}”.</li>
          )}
          {results.map((item, index) => (
            <li key={`${item.kind}-${item.kind === "view" ? item.view : item.id}`}>
              <button
                type="button"
                data-index={index}
                data-active={index === cursor}
                className="palette-row"
                onMouseMove={() => setCursor(index)}
                onClick={() => choose(item)}
              >
                <span className="palette-kind eyebrow">
                  {item.kind === "view" ? "view" : "entity"}
                </span>
                <span className="palette-label">{item.label}</span>
                <span className="palette-hint">{item.hint}</span>
                {item.kind === "entity" && (
                  <span className="palette-id mono">{shortId(item.id, 10)}</span>
                )}
              </button>
            </li>
          ))}
        </ul>
        <footer className="palette-foot eyebrow">
          <span>
            <kbd>↑</kbd> <kbd>↓</kbd> move
          </span>
          <span>
            <kbd>↵</kbd> open
          </span>
          <span>
            <kbd>esc</kbd> close
          </span>
          <span className="palette-count num">{num(results.length)} result(s)</span>
        </footer>
      </div>
    </div>
  );
}
