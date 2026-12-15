"use client";
// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// "Every question for {country}": plain title (full wording on hover),
// hazard, window, track and status, with hazard filter chips. Shows the
// latest run's questions by default; "Show past runs" adds the rest.

import Link from "next/link";
import { useMemo, useState } from "react";

import { Term } from "../../../components/InfoTooltip";
import SortableTable, { SortableColumn } from "../../../components/SortableTable";
import {
  HAZARD_FILTER_LABELS,
  HAZARD_FILTER_ORDER,
  plainTitle,
} from "../../../lib/plain_titles";
import { windowLabel } from "../../_home/format";
import { ymIndex } from "../../interpreter/lib";

export type CountryQuestionRow = {
  question_id: string;
  hs_run_id?: string | null;
  hazard_code: string;
  metric: string;
  target_month: string;
  status?: string | null;
  wording?: string | null;
  first_forecast_month?: string | null;
  last_forecast_month?: string | null;
  track?: number | null;
};

const trackCell = (track?: number | null) => {
  if (track === 1) return <Term term="track1">Full panel</Term>;
  if (track === 2) return <Term term="track2">Single model</Term>;
  return "—";
};

const COLUMNS: Array<SortableColumn<CountryQuestionRow>> = [
  {
    key: "question",
    label: "Question",
    sortValue: (row) => plainTitle(row.hazard_code, row.metric),
    defaultSortDirection: "asc",
    render: (row) => (
      <Link
        className="font-medium text-fred-primary underline-offset-2 hover:underline"
        href={`/questions/${encodeURIComponent(row.question_id)}?hs_run_id=${encodeURIComponent(
          row.hs_run_id ?? ""
        )}`}
        title={row.wording ?? row.question_id}
      >
        {plainTitle(row.hazard_code, row.metric)}
      </Link>
    ),
  },
  {
    key: "hazard_code",
    label: "Hazard",
    sortValue: (row) => HAZARD_FILTER_LABELS[row.hazard_code] ?? row.hazard_code ?? "",
    defaultSortDirection: "asc",
    render: (row) => HAZARD_FILTER_LABELS[row.hazard_code] ?? row.hazard_code ?? "—",
  },
  {
    key: "window",
    label: "Window",
    sortValue: (row) => ymIndex(row.first_forecast_month) ?? null,
    defaultSortDirection: "desc",
    render: (row) => windowLabel(row.first_forecast_month, row.last_forecast_month) ?? "—",
  },
  {
    key: "track",
    label: "Track",
    sortValue: (row) => row.track ?? null,
    defaultSortDirection: "asc",
    render: (row) => trackCell(row.track),
  },
  {
    key: "status",
    label: "Status",
    sortValue: (row) => row.status ?? "",
    defaultSortDirection: "asc",
    render: (row) => row.status ?? "—",
  },
];

/** The latest run's window: the newest first forecast month among the rows. */
export function latestWindowStart(rows: CountryQuestionRow[]): string | null {
  let best: string | null = null;
  for (const r of rows) {
    const idx = ymIndex(r.first_forecast_month);
    if (idx != null && (best == null || idx > (ymIndex(best) as number))) {
      best = r.first_forecast_month as string;
    }
  }
  return best;
}

export default function CountryQuestionsTable({ rows }: { rows: CountryQuestionRow[] }) {
  const [hazard, setHazard] = useState<string>("ALL");
  const [showPast, setShowPast] = useState(false);
  const latest = useMemo(() => latestWindowStart(rows), [rows]);
  const present = useMemo(() => new Set(rows.map((r) => r.hazard_code)), [rows]);
  const visible = useMemo(
    () =>
      rows.filter(
        (r) =>
          (hazard === "ALL" || r.hazard_code === hazard) &&
          (showPast || latest == null || r.first_forecast_month === latest)
      ),
    [rows, hazard, showPast, latest]
  );
  const chips = ["ALL", ...HAZARD_FILTER_ORDER.filter((h) => present.has(h))];
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-2">
        {chips.map((h) => {
          const active = hazard === h;
          return (
            <button
              key={h}
              type="button"
              aria-pressed={active}
              onClick={() => setHazard(h)}
              className={`rounded-full border px-3 py-1 text-sm ${
                active
                  ? "border-fred-primary bg-fred-primary text-white"
                  : "border-fred-border bg-fred-surface text-fred-text hover:border-fred-primary"
              }`}
            >
              {h === "ALL" ? "All" : HAZARD_FILTER_LABELS[h]}
            </button>
          );
        })}
        <label className="ml-auto inline-flex items-center gap-2 text-sm text-fred-text">
          <input
            type="checkbox"
            checked={showPast}
            onChange={(e) => setShowPast(e.target.checked)}
          />
          Show past runs
        </label>
      </div>
      <SortableTable
        columns={COLUMNS}
        rows={visible}
        rowKey={(row) => row.question_id}
        initialSortKey="window"
        initialSortDirection="desc"
        tableLayout="auto"
        emptyMessage="No questions match this filter."
      />
    </div>
  );
}
