import { useMemo } from "react";
import type { FieldRow } from "../api/types";

/**
 * Two independent time axes, both draggable.
 *
 * `valid` asks what was true in the world; `known` asks what we believed at
 * the time. The pair is the whole argument for bitemporal storage, and it
 * only lands if you can *move* them — a static table of four timestamps
 * looks like bookkeeping, while dragging "what we knew" back to last March
 * and watching rows disappear is the thing itself.
 *
 * Rows vanish rather than grey out when a filter excludes them, deliberately.
 * Answering a question about March with today's data is worse than
 * answering it with nothing, so the view shows nothing.
 */

interface Props {
  rows: FieldRow[];
  validAt: number;
  knownAt: number;
  onValidAt: (value: number) => void;
  onKnownAt: (value: number) => void;
}

const DAY = 86_400_000;

export function bounds(rows: FieldRow[]): { min: number; max: number } {
  const stamps: number[] = [];
  for (const row of rows) {
    for (const key of ["valid_from", "recorded_from"] as const) {
      const at = Date.parse(String(row[key]));
      // 1900 is the "as far back as we know" sentinel and would stretch the
      // axis over a century of nothing.
      if (Number.isFinite(at) && at > Date.parse("1990-01-01")) stamps.push(at);
    }
  }
  const now = Date.now();
  if (stamps.length === 0) return { min: now - 365 * DAY, max: now };
  const min = Math.min(...stamps) - 30 * DAY;
  const max = Math.max(now, ...stamps) + 30 * DAY;
  return { min, max };
}

export function visibleAt(
  rows: FieldRow[],
  validAt: number,
  knownAt: number,
): FieldRow[] {
  return rows.filter((row) => {
    const validFrom = Date.parse(String(row.valid_from));
    const validTo = Date.parse(String(row.valid_to));
    const recordedFrom = Date.parse(String(row.recorded_from));
    const recordedTo = Date.parse(String(row.recorded_to));
    const inValid =
      (!Number.isFinite(validFrom) || validFrom <= validAt) &&
      (!Number.isFinite(validTo) || validAt < validTo);
    const inKnown =
      (!Number.isFinite(recordedFrom) || recordedFrom <= knownAt) &&
      (!Number.isFinite(recordedTo) || knownAt < recordedTo);
    return inValid && inKnown;
  });
}

const stamp = (value: number) =>
  new Date(value).toISOString().slice(0, 10);

export function BitemporalScrubber({
  rows,
  validAt,
  knownAt,
  onValidAt,
  onKnownAt,
}: Props) {
  const { min, max } = useMemo(() => bounds(rows), [rows]);
  const shown = useMemo(
    () => visibleAt(rows, validAt, knownAt).length,
    [rows, validAt, knownAt],
  );

  const axes = [
    {
      id: "valid",
      label: "Valid time",
      hint: "when it was true in the world",
      value: validAt,
      onChange: onValidAt,
    },
    {
      id: "known",
      label: "System time",
      hint: "when we believed it",
      value: knownAt,
      onChange: onKnownAt,
    },
  ] as const;

  return (
    <div className="scrubber">
      {axes.map((axis) => (
        <div className="scrubber-axis" key={axis.id}>
          <label className="scrubber-label" htmlFor={`axis-${axis.id}`}>
            <span className="eyebrow">{axis.label}</span>
            <span className="scrubber-hint">{axis.hint}</span>
          </label>
          <input
            id={`axis-${axis.id}`}
            type="range"
            min={min}
            max={max}
            step={DAY}
            value={Math.min(Math.max(axis.value, min), max)}
            onChange={(event) => axis.onChange(Number(event.target.value))}
            className="scrubber-range"
            data-axis={axis.id}
          />
          <output className="scrubber-value num" htmlFor={`axis-${axis.id}`}>
            {stamp(axis.value)}
          </output>
        </div>
      ))}
      <p className="scrubber-readout">
        <span className="num">{shown}</span> of{" "}
        <span className="num">{rows.length}</span> field
        {rows.length === 1 ? "" : "s"} were believed on{" "}
        <span className="num">{stamp(knownAt)}</span> to be true on{" "}
        <span className="num">{stamp(validAt)}</span>.
        {shown === 0 && (
          <span className="scrubber-empty">
            {" "}
            Nothing — rather than today&rsquo;s answer to a question about
            then.
          </span>
        )}
      </p>
    </div>
  );
}
