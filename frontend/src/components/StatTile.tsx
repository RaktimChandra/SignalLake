import type { ReactNode } from "react";

/**
 * A single figure with its unit and one line of context.
 *
 * No sparkline, no delta chevron: there is no previous period to compare
 * against here, and an arrow pointing nowhere is decoration pretending to
 * be information.
 */

interface Props {
  label: string;
  value: ReactNode;
  note?: ReactNode;
  tone?: "good" | "bad" | "signal";
  wide?: boolean;
}

export function StatTile({ label, value, note, tone, wide }: Props) {
  return (
    <div className="tile" data-wide={wide || undefined}>
      <span className="eyebrow">{label}</span>
      <span className="tile-value num" data-tone={tone}>
        {value}
      </span>
      {note && <span className="tile-note">{note}</span>}
    </div>
  );
}
