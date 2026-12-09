/** Formatting that keeps columns alignable. */

const nf = (places: number) =>
  new Intl.NumberFormat(undefined, {
    minimumFractionDigits: places,
    maximumFractionDigits: places,
  });

export const num = (value: number | string | null | undefined, places = 0) =>
  nf(places).format(Number(value ?? 0));

export const pct = (value: number | null | undefined, places = 1) =>
  `${nf(places).format(Number(value ?? 0) * 100)}%`;

/** Signed, with a real minus sign rather than a hyphen — a column of
 *  evidence weights is read for its sign before its magnitude. */
export const bits = (value: number) =>
  `${value >= 0 ? "+" : "−"}${nf(2).format(Math.abs(value))}`;

export const shortId = (id: string, keep = 8) =>
  id.length <= keep + 2 ? id : `${id.slice(0, keep)}…`;

export const isoDate = (value: string | null | undefined) => {
  if (!value) return "—";
  const text = String(value);
  // 9999-12-31 is the open-ended sentinel; showing it as a date implies a
  // precision the model does not claim.
  if (text.startsWith("9999")) return "open";
  if (text.startsWith("1900")) return "unstated";
  return text.slice(0, 10);
};

export const titleCase = (value: string) =>
  value.replace(/_/g, " ").replace(/^\w/, (c) => c.toUpperCase());
