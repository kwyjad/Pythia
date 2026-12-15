"use client";

import { useMemo, useState } from "react";

import { InsideInteractive } from "./InfoTooltip";

export type SortDirection = "asc" | "desc";

export type SortableColumn<T> = {
  key: string;
  label: React.ReactNode;
  headerClassName?: string;
  cellClassName?: string;
  sortValue?: (row: T) => number | string | null | undefined;
  render?: (row: T) => React.ReactNode;
  sortable?: boolean;
  isVisible?: boolean;
  defaultSortDirection?: SortDirection;
};

type SortableTableProps<T> = {
  columns: Array<SortableColumn<T>>;
  rows: Array<T>;
  rowKey: (row: T) => string;
  initialSortKey?: string;
  initialSortDirection?: SortDirection;
  emptyMessage?: string;
  /** "auto" (the default) sizes columns to their content; "fixed" squeezes
   *  every column into the container width, which is unreadable on a phone. */
  tableLayout?: "fixed" | "auto";
  /** Keep every cell on one line; pair with a scrolling wrapper. */
  nowrap?: boolean;
  /** Minimum table width (a Tailwind class such as "min-w-[640px]") so a
   *  narrow screen scrolls the wrapper instead of overlapping headers. */
  minWidthClassName?: string;
  dense?: boolean;
  colGroup?: React.ReactNode;
  stickyHeader?: boolean;
  rowClassName?: (row: T) => string | undefined;
  /** Optional group rank applied before the column sort (lower first), so a
   *  group such as "active models" stays on top whatever column is sorted. */
  pinnedOrder?: (row: T) => number;
};

const compareValues = (
  a: number | string | null | undefined,
  b: number | string | null | undefined,
  direction: SortDirection
) => {
  if (a == null && b == null) {
    return 0;
  }
  if (a == null) {
    return 1;
  }
  if (b == null) {
    return -1;
  }
  if (typeof a === "number" && typeof b === "number") {
    const base = a - b;
    return direction === "asc" ? base : -base;
  }
  const base = String(a).localeCompare(String(b));
  return direction === "asc" ? base : -base;
};

export default function SortableTable<T>({
  columns,
  rows,
  rowKey,
  initialSortKey,
  initialSortDirection = "desc",
  emptyMessage = "No rows returned.",
  tableLayout = "auto",
  nowrap = false,
  minWidthClassName = "",
  dense = false,
  colGroup,
  stickyHeader = false,
  rowClassName,
  pinnedOrder,
}: SortableTableProps<T>) {
  const [sortKey, setSortKey] = useState<string | undefined>(initialSortKey);
  const [sortDirection, setSortDirection] =
    useState<SortDirection>(initialSortDirection);

  const visibleColumns = useMemo(
    () => columns.filter((column) => column.isVisible !== false),
    [columns]
  );

  const sortedRows = useMemo(() => {
    const pin = (a: T, b: T) => (pinnedOrder ? pinnedOrder(a) - pinnedOrder(b) : 0);
    const column = sortKey ? columns.find((col) => col.key === sortKey) : undefined;
    if (!sortKey || !column || column.sortable === false) {
      return pinnedOrder ? [...rows].sort(pin) : rows;
    }
    const valueFor = (row: T) =>
      column.sortValue ? column.sortValue(row) : (row as Record<string, unknown>)[sortKey];
    return [...rows].sort(
      (a, b) =>
        pin(a, b) ||
        compareValues(
          valueFor(a) as number | string | null | undefined,
          valueFor(b) as number | string | null | undefined,
          sortDirection
        )
    );
  }, [columns, rows, sortDirection, sortKey, pinnedOrder]);

  const handleSort = (column: SortableColumn<T>) => {
    if (column.sortable === false) {
      return;
    }
    setSortKey((prevKey) => {
      if (prevKey === column.key) {
        setSortDirection((prevDirection) =>
          prevDirection === "asc" ? "desc" : "asc"
        );
        return prevKey;
      }
      setSortDirection(column.defaultSortDirection ?? "asc");
      return column.key;
    });
  };

  const paddingClass = dense ? "py-1" : "py-2";
  const layoutClass = tableLayout === "auto" ? "table-auto" : "table-fixed";
  const wrapClass = nowrap ? "whitespace-nowrap" : "";

  return (
    <table
      className={`w-full ${layoutClass} ${minWidthClassName} ${wrapClass} border-collapse text-sm`}
    >
      {colGroup ? <colgroup>{colGroup}</colgroup> : null}
      <thead
        className={`bg-fred-bg text-fred-primary ${
          stickyHeader ? "sticky top-0 z-10" : ""
        }`}
      >
        <tr>
          {visibleColumns.map((column) => (
            <th
              key={column.key}
              className={`px-2 ${paddingClass} text-left ${
                column.headerClassName ?? ""
              }`}
            >
              <button
                className={`inline-flex items-center gap-1 ${
                  column.sortable === false ? "cursor-default" : "cursor-pointer"
                }`}
                type="button"
                onClick={() => handleSort(column)}
              >
                <span>
                  <InsideInteractive>{column.label}</InsideInteractive>
                </span>
                {sortKey === column.key ? (
                  <span className="text-xs">
                    {sortDirection === "asc" ? "▲" : "▼"}
                  </span>
                ) : null}
              </button>
            </th>
          ))}
        </tr>
      </thead>
      <tbody className="divide-y divide-fred-border text-fred-text">
        {sortedRows.map((row) => (
          <tr key={rowKey(row)} className={`hover:bg-fred-bg/60 ${rowClassName?.(row) ?? ""}`}>
            {visibleColumns.map((column) => (
              <td
                key={column.key}
                className={`px-2 ${paddingClass} ${column.cellClassName ?? ""}`}
              >
                {column.render ? column.render(row) : null}
              </td>
            ))}
          </tr>
        ))}
        {sortedRows.length === 0 ? (
          <tr>
            <td className="px-3 py-3 text-fred-muted" colSpan={visibleColumns.length}>
              {emptyMessage}
            </td>
          </tr>
        ) : null}
      </tbody>
    </table>
  );
}
