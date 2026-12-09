import embedded from "../data/snapshot.json";
import type {
  Dataset,
  EntityRow,
  FieldRow,
  Snapshot,
} from "./types";

/**
 * The console renders the embedded snapshot first, every time, and only
 * then tries a live API.
 *
 * The alternative — a spinner that resolves into either data or an error —
 * makes the page's usefulness depend on a service being awake, which on a
 * free tier it frequently is not. Showing real resolved data immediately
 * and upgrading it quietly is strictly better, provided the page is honest
 * about which it is showing. It says so in the status strip.
 */

export const SNAPSHOT = embedded as unknown as Snapshot;

const BASE_KEY = "signallake.apiBase";

export function configuredBase(): string {
  const fromUrl = new URLSearchParams(window.location.search).get("api");
  if (fromUrl !== null) {
    // A URL parameter wins and is remembered, so a link can carry the
    // pointer to a running service without anyone editing a build.
    window.localStorage.setItem(BASE_KEY, fromUrl);
    return fromUrl;
  }
  return (
    window.localStorage.getItem(BASE_KEY) ??
    (import.meta.env.VITE_API_BASE as string | undefined) ??
    ""
  );
}

export function rememberBase(base: string): void {
  if (base) window.localStorage.setItem(BASE_KEY, base);
  else window.localStorage.removeItem(BASE_KEY);
}

/** Delta stores nested columns as JSON text while the in-memory store keeps
 *  lists, so the same logical column arrives in two shapes. Normalising here
 *  means no component has to know which store answered. */
export function asList(value: string[] | string | null | undefined): string[] {
  if (value == null) return [];
  if (Array.isArray(value)) return value.map(String);
  const text = String(value).trim();
  if (!text || text === "[]" || text === "null") return [];
  if (text.startsWith("[")) {
    try {
      const parsed: unknown = JSON.parse(text);
      return Array.isArray(parsed) ? parsed.map(String) : [text];
    } catch {
      return [text];
    }
  }
  return text
    .split(",")
    .map((part) => part.trim())
    .filter(Boolean);
}

class HttpError extends Error {
  constructor(path: string, status: number) {
    super(`${path} responded ${status}`);
  }
}

async function get<T>(base: string, path: string, signal: AbortSignal): Promise<T> {
  const response = await fetch(base.replace(/\/$/, "") + path, { signal });
  if (!response.ok) throw new HttpError(path, response.status);
  return (await response.json()) as T;
}

/**
 * Pull a live dataset. Entities are fetched in parallel but capped, because
 * a console that opens 500 requests to show one page is a console that gets
 * rate-limited by its own front door.
 */
export async function fetchLive(
  base: string,
  signal: AbortSignal,
): Promise<Dataset> {
  const [benchmark, coverage, summaries, review, refresh] = await Promise.all([
    get<Snapshot["benchmark"]>(base, "/benchmark", signal),
    get<Snapshot["coverage"]>(base, "/coverage", signal),
    get<EntityRow[]>(base, "/entities?limit=500", signal),
    get<Snapshot["review"]>(base, "/review?limit=200", signal),
    get<Snapshot["refresh"]>(base, "/refresh?limit=200", signal),
  ]);

  const details = await inBatches(summaries, 8, (entity) =>
    get<EntityRow & { fields: FieldRow[] }>(
      base,
      `/entities/${encodeURIComponent(entity.entity_id)}`,
      signal,
    ),
  );

  const fields: FieldRow[] = [];
  const entities: EntityRow[] = [];
  for (const detail of details) {
    const { fields: own, ...rest } = detail;
    entities.push(rest as EntityRow);
    for (const field of own ?? []) {
      fields.push({ ...field, entity_id: detail.entity_id });
    }
  }

  return {
    ...SNAPSHOT,
    origin: "live",
    benchmark,
    coverage,
    entities,
    fields,
    review,
    refresh,
    // Pair-level evidence is not served by the API — it belongs to one run,
    // not to the published tables — so the snapshot's own pairs stay.
    pairs: SNAPSHOT.pairs,
    run: { ...SNAPSHOT.run, entities: entities.length },
  };
}

/** Resolve a list of promises `width` at a time. */
async function inBatches<T, R>(
  items: T[],
  width: number,
  work: (item: T) => Promise<R>,
): Promise<R[]> {
  const out: R[] = [];
  for (let index = 0; index < items.length; index += width) {
    const slice = items.slice(index, index + width);
    out.push(...(await Promise.all(slice.map(work))));
  }
  return out;
}

export function snapshotDataset(liveError?: string): Dataset {
  return liveError
    ? { ...SNAPSHOT, origin: "snapshot", liveError }
    : { ...SNAPSHOT, origin: "snapshot" };
}
