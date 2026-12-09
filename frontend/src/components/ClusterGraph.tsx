import { useMemo, useState } from "react";
import type { PairScore } from "../api/types";
import { bits, shortId } from "../lib/format";

/**
 * The records inside one entity, and the scored pairs that joined them.
 *
 * Laid out on a circle rather than by force simulation, for two reasons
 * that both matter more than prettiness. A force layout is non-deterministic,
 * so the same entity looks different on every render and two screenshots
 * cannot be compared. And at these sizes — two to eight records — a circle
 * puts every possible edge on screen without crossings doing any work,
 * which is exactly what you want when the question is "which pair is
 * holding this together?"
 *
 * Edge weight is thickness; a pair that was scored and rejected is drawn
 * dashed rather than omitted, because an absent line and a line nobody
 * drew are different facts and the second is the one that explains a split.
 */

const MERGE_AT = 12;

interface Node {
  x: number;
  y: number;
  labelX: number;
  labelY: number;
  anchor: "start" | "middle" | "end";
}

interface Props {
  members: string[];
  pairs: PairScore[];
  selected?: string | null;
  onSelect?: (pairKey: string | null) => void;
  label?: (id: string) => string;
}

const SIZE = 320;
const RADIUS = 88;
const NODE = 7;
/** Clearance from the node edge to the label baseline box. */
const LABEL_GAP = 10;

export function ClusterGraph({ members, pairs, selected, onSelect, label }: Props) {
  const [hover, setHover] = useState<string | null>(null);

  const positions = useMemo(() => {
    const map = new Map<string, Node>();
    const ordered = [...members].sort();
    const centre = SIZE / 2;
    ordered.forEach((id, index) => {
      // Start at the top and go clockwise, so the ordering is readable and
      // stable: sorted ids mean the same entity draws identically forever.
      const angle = (index / ordered.length) * Math.PI * 2 - Math.PI / 2;
      const r = ordered.length === 1 ? 0 : RADIUS;
      const cos = Math.cos(angle);
      const sin = Math.sin(angle);
      const out = r + NODE + LABEL_GAP;

      // The label goes radially outward, never above by default: above is
      // *inside* the ring for every node in the lower half, which is how a
      // label ends up sitting on top of its own node and on an edge. The
      // anchor follows the same angle, so a label on the right grows right
      // and one on the left grows left, and neither crosses the figure.
      const anchor: "start" | "middle" | "end" =
        cos > 0.3 ? "start" : cos < -0.3 ? "end" : "middle";
      map.set(id, {
        x: centre + cos * r,
        y: centre + sin * r,
        labelX: centre + cos * out + (anchor === "start" ? 2 : anchor === "end" ? -2 : 0),
        // A middle-anchored label sits fully above or below the node, so it
        // needs the extra line-height; a side-anchored one only needs its
        // baseline centred on the node.
        labelY:
          anchor === "middle"
            ? centre + sin * out + (sin < 0 ? -2 : 9)
            : centre + sin * out * 0.72 + 3,
        anchor,
      });
    });
    return map;
  }, [members]);

  const inside = useMemo(() => {
    const set = new Set(members);
    return pairs.filter((pair) => set.has(pair.left) && set.has(pair.right));
  }, [members, pairs]);

  const strongest = Math.max(1, ...inside.map((pair) => Math.abs(pair.score)));
  const keyOf = (pair: PairScore) => `${pair.left}|${pair.right}`;
  const active = hover ?? selected ?? null;

  if (members.length === 0) return null;

  return (
    <div className="graph">
      <svg
        viewBox={`0 0 ${SIZE} ${SIZE}`}
        className="graph-canvas"
        role="img"
        aria-label={`${members.length} records and ${inside.length} scored pairs`}
      >
        {inside.map((pair) => {
          const from = positions.get(pair.left);
          const to = positions.get(pair.right);
          if (!from || !to) return null;
          const key = keyOf(pair);
          const merged = pair.score >= MERGE_AT && !pair.vetoed && !pair.thin;
          const width = 1 + (Math.abs(pair.score) / strongest) * 4;
          return (
            <g key={key}>
              {/* A wide transparent line so the hit target is bigger than
                  the mark — a 2px edge is not a thing anyone can point at. */}
              <line
                x1={from.x} y1={from.y} x2={to.x} y2={to.y}
                className="graph-hit"
                onMouseEnter={() => setHover(key)}
                onMouseLeave={() => setHover(null)}
                onClick={() => onSelect?.(selected === key ? null : key)}
              />
              <line
                x1={from.x} y1={from.y} x2={to.x} y2={to.y}
                className="graph-edge"
                data-merged={merged}
                data-active={active === key}
                strokeWidth={width}
              />
            </g>
          );
        })}

        {[...positions.entries()].map(([id, point]) => {
          const touching =
            active !== null && (active.startsWith(id) || active.endsWith(id));
          return (
            <g key={id} className="graph-node" data-active={touching}>
              <circle cx={point.x} cy={point.y} r={NODE} className="graph-dot" />
              <text
                x={point.labelX}
                y={point.labelY}
                className="graph-label mono"
                textAnchor={point.anchor}
              >
                {label ? label(id) : shortId(id, 6)}
              </text>
            </g>
          );
        })}
      </svg>

      <ul className="graph-key">
        {inside.length === 0 && (
          <li className="graph-key-empty">
            One record. Nothing was merged, so this entity asserts nothing
            beyond what its single source said.
          </li>
        )}
        {inside.map((pair) => {
          const key = keyOf(pair);
          const merged = pair.score >= MERGE_AT && !pair.vetoed && !pair.thin;
          return (
            <li key={key}>
              <button
                type="button"
                className="graph-key-row"
                data-active={active === key}
                onMouseEnter={() => setHover(key)}
                onMouseLeave={() => setHover(null)}
                onFocus={() => setHover(key)}
                onBlur={() => setHover(null)}
                onClick={() => onSelect?.(selected === key ? null : key)}
              >
                <span className="mono graph-key-ids">
                  {shortId(pair.left, 6)} ~ {shortId(pair.right, 6)}
                </span>
                <span className="num graph-key-score" data-merged={merged}>
                  {bits(pair.score)}
                </span>
                <span className="graph-key-verdict">
                  {merged ? "joined" : pair.vetoed ? "vetoed" : pair.thin ? "thin" : "below bar"}
                </span>
              </button>
            </li>
          );
        })}
      </ul>
    </div>
  );
}
