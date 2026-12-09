import type { ReactNode } from "react";

/**
 * A table with the numeric columns right-aligned and tabular.
 *
 * Deliberately not sortable-by-default: every table here arrives in a
 * meaningful order — narrowest margin first, highest refresh priority
 * first — and a column header that invites a click to destroy that order
 * is a header that invites losing the point of the view.
 */

export interface Column<Row> {
  key: string;
  head: string;
  numeric?: boolean;
  width?: string;
  render: (row: Row) => ReactNode;
}

interface Props<Row> {
  columns: Array<Column<Row>>;
  rows: Row[];
  empty: string;
  rowKey: (row: Row, index: number) => string;
  onRow?: (row: Row) => void;
  caption?: string;
}

export function DataTable<Row>({
  columns,
  rows,
  empty,
  rowKey,
  onRow,
  caption,
}: Props<Row>) {
  if (rows.length === 0) {
    return <p className="table-empty">{empty}</p>;
  }
  return (
    <div className="table-scroll">
      <table className="table">
        {caption && <caption className="sr">{caption}</caption>}
        <thead>
          <tr>
            {columns.map((column) => (
              <th
                key={column.key}
                scope="col"
                data-numeric={column.numeric || undefined}
                style={column.width ? { width: column.width } : undefined}
              >
                {column.head}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, index) => (
            <tr
              key={rowKey(row, index)}
              onClick={onRow ? () => onRow(row) : undefined}
              data-clickable={onRow ? true : undefined}
            >
              {columns.map((column) => (
                <td key={column.key} data-numeric={column.numeric || undefined}>
                  {column.render(row)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
