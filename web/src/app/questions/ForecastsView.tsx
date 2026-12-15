"use client";
// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// "All forecasts": every question one run answered, a map, plain filters and
// a table. The run is chosen on the server (?run=); the filters are applied
// here and written back to the URL so a view can be shared.

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useMemo, useState } from "react";

import InfoTooltip, { Term } from "../../components/InfoTooltip";
import RiskIndexMap from "../../components/RiskIndexMap";
import { compactFigure, percentLabel } from "../../lib/forecast_format";
import { plainTitle } from "../../lib/plain_titles";
import type { ForecastOverviewResponse, ForecastOverviewRow } from "../../lib/types";
import { ratioLabel, windowLabel, withTest } from "../_home/format";
import { forecastRunDate, longDate } from "../interpreter/lib";
import {
  DEFAULT_FILTERS,
  Filters,
  HAZARD_OPTIONS,
  MEASURES,
  SCALES,
  SORT_OPTIONS,
  VERDICT_WORDS,
  applyFilters,
  countAdvanced,
  filtersToQuery,
  mapValues,
  sortRows,
} from "./filters";
import { mapScale } from "./map_scale";

const PAGE_SIZE = 25;

export type ForecastsViewProps = {
  data: ForecastOverviewResponse | null;
  /** The run the URL asked for ("latest", "all" or a run id). */
  requestedRun: string;
  initialFilters: Filters;
  includeTest?: boolean;
  degraded?: string[];
};

export function runOptionLabel(run: { run_id: string; window_first?: string | null; window_last?: string | null }): string {
  const made = longDate(forecastRunDate(run.run_id));
  const win = windowLabel(run.window_first, run.window_last);
  return [made ? `Made ${made}` : run.run_id, win].filter(Boolean).join(" · ");
}

export function verdictText(row: ForecastOverviewRow): string {
  const v = row.score?.verdict;
  return v ? VERDICT_WORDS[v] : "Not checked yet";
}

function verdictTooltip(row: ForecastOverviewRow): string {
  const s = row.score;
  if (!s || s.model_error == null || s.usual_error == null) {
    return "No month of this forecast has been scored against an outcome yet, or none could be compared with the country's usual level.";
  }
  const n = s.months.length;
  return `Fred's error ${s.model_error.toFixed(3)} against the usual level's ${s.usual_error.toFixed(3)}, averaged over ${n} scored month${n === 1 ? "" : "s"}. Lower is better; within 5% of each other counts as close.`;
}

export function expectedCell(row: ForecastOverviewRow): string {
  if (row.expected_peak == null) return "—";
  if (row.is_binary) return `${percentLabel(row.expected_peak)} chance`;
  return compactFigure(row.expected_peak) ?? "—";
}

export function changeCell(row: ForecastOverviewRow): { text: string; direction: "up" | "down" | "none" | null } {
  if (row.change_p50 == null) return { text: "—", direction: null };
  if (Math.abs(row.change_p50) < 0.5) return { text: "No change", direction: "none" };
  const up = row.change_p50 > 0;
  return { text: `${up ? "▲" : "▼"} ${compactFigure(Math.abs(row.change_p50))}`, direction: up ? "up" : "down" };
}

function trackCell(track?: number | null) {
  if (track === 1) return <Term term="track1">Full panel</Term>;
  if (track === 2) return <Term term="track2">Single model</Term>;
  return <span className="text-fred-muted">—</span>;
}

function csvEscape(value: unknown): string {
  const text = value == null ? "" : String(value);
  return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

export function rowsToCsv(rows: ForecastOverviewRow[], withScore: boolean): string {
  const header = [
    "question_id", "country", "iso3", "forecast", "hazard_code", "metric", "window_start", "window_end",
    "track", "flagged", "expected_peak", "peak_month", "usual_level_ratio", "most_likely_peak",
    "change_since_last_run", "run_id",
  ];
  if (withScore) header.push("how_it_did", "fred_error", "usual_level_error");
  const lines = [header.join(",")];
  rows.forEach((r) => {
    const cells: unknown[] = [
      r.question_id, r.country_name ?? "", r.iso3, plainTitle(r.hazard_code, r.metric), r.hazard_code,
      r.metric, r.window_start, r.window_end, r.track, r.flagged ? "yes" : "no", r.expected_peak,
      r.peak_month, r.usual_level_ratio, r.p50_peak, r.change_p50, r.run_id,
    ];
    if (withScore) cells.push(verdictText(r), r.score?.model_error ?? "", r.score?.usual_error ?? "");
    lines.push(cells.map(csvEscape).join(","));
  });
  return lines.join("\n");
}

function download(filename: string, text: string) {
  const blob = new Blob([text], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

const selectClass =
  "rounded-md border border-fred-border bg-white px-2 py-1.5 text-sm text-fred-text focus:outline-none focus:ring-2 focus:ring-fred-primary";

export default function ForecastsView({
  data,
  requestedRun,
  initialFilters,
  includeTest = false,
  degraded = [],
}: ForecastsViewProps) {
  const router = useRouter();
  const [filters, setFilters] = useState<Filters>(initialFilters);
  const [shown, setShown] = useState(PAGE_SIZE);
  const [moreOpen, setMoreOpen] = useState(countAdvanced(initialFilters) > 0);

  const runs = data?.runs ?? [];
  const rows = useMemo(() => data?.rows ?? [], [data]);
  const isAll = data?.run === "all";
  const showScore = Boolean(data) && !data?.is_latest;
  const selectedRun = runs.find((r) => r.run_id === data?.run) ?? null;

  // Filters live in the URL; replaceState keeps it in step without a reload.
  useEffect(() => {
    const query = filtersToQuery(requestedRun, filters, includeTest);
    const url = `${window.location.pathname}${query}`;
    if (url !== `${window.location.pathname}${window.location.search}`) {
      window.history.replaceState(window.history.state, "", url);
    }
  }, [filters, requestedRun, includeTest]);

  useEffect(() => setShown(PAGE_SIZE), [filters]);

  const update = (patch: Partial<Filters>) => setFilters((prev) => ({ ...prev, ...patch }));

  const chooseRun = (run: string) => {
    router.push(`/questions${filtersToQuery(run, { ...filters, country: "" }, includeTest)}`);
  };

  const filtered = useMemo(() => sortRows(applyFilters(rows, filters), filters.sort), [rows, filters]);
  const countries = useMemo(() => new Set(rows.map((r) => r.iso3)).size, [rows]);
  const countryName = useMemo(() => {
    const hit = rows.find((r) => r.iso3 === filters.country);
    return hit?.country_name ?? filters.country;
  }, [rows, filters.country]);

  const values = useMemo(() => mapValues(rows, filters.measure, filters.scale), [rows, filters.measure, filters.scale]);
  const scale = useMemo(
    () => mapScale(filters.measure, filters.scale, Object.values(values)),
    [filters.measure, filters.scale, values]
  );

  const stamp = isAll
    ? (() => {
        const dates = runs.map((r) => forecastRunDate(r.run_id)).filter(Boolean) as string[];
        const last = dates[0];
        const first = dates[dates.length - 1];
        return `Each question's latest forecast · runs made ${longDate(first) ?? "?"} to ${longDate(last) ?? "?"}`;
      })()
    : selectedRun
      ? [
          `Made ${longDate(forecastRunDate(selectedRun.run_id)) ?? selectedRun.run_id}`,
          windowLabel(selectedRun.window_first, selectedRun.window_last)
            ? `looks ahead to ${windowLabel(selectedRun.window_first, selectedRun.window_last)}`
            : null,
        ]
          .filter(Boolean)
          .join(" · ")
      : null;

  const intro = isAll
    ? `Every question Fred has answered, each at its most recent forecast: ${rows.length.toLocaleString("en-GB")} forecasts for ${countries} countries.`
    : `Every question Fred answered in this run: ${rows.length.toLocaleString("en-GB")} forecasts for ${countries} countries.`;

  const measureDisablesScale = filters.measure === "alert";

  return (
    <div className="mx-auto max-w-[1240px] space-y-6">
      {degraded.length ? (
        <div role="status" className="rounded-lg border border-fred-secondary/40 bg-[#FBF3EE] px-4 py-3 text-sm text-fred-secondary">
          <span className="font-semibold">Live data unavailable.</span> The API did not answer for:{" "}
          {degraded.join(", ")}. What you see may be incomplete.
        </div>
      ) : null}

      <section className="flex flex-col gap-4 md:flex-row md:items-start md:justify-between">
        <div className="space-y-3">
          {stamp ? (
            <p className="flex flex-wrap items-center gap-2 text-sm text-fred-muted" data-testid="forecast-stamp">
              <span className="rounded bg-fred-primary px-2 py-0.5 text-xs font-semibold uppercase tracking-wide text-white">
                Forecast
              </span>
              {stamp}
            </p>
          ) : null}
          <h1 className="text-3xl font-semibold text-fred-primary">All forecasts</h1>
          <p className="max-w-3xl text-base text-fred-text">
            {intro} Each gives the chance of each outcome, month by month. Open a forecast to see its full range,
            the evidence and every model step.
          </p>
        </div>
        <label className="flex shrink-0 flex-col gap-1 text-sm text-fred-muted md:items-end">
          <span>Run</span>
          <select
            className={selectClass}
            value={isAll ? "all" : data?.is_latest || !data?.run ? "latest" : data.run}
            onChange={(e) => chooseRun(e.target.value)}
            aria-label="Choose a forecast run"
          >
            {runs.map((r, i) => (
              <option key={r.run_id} value={i === 0 ? "latest" : r.run_id}>
                {i === 0 ? "Latest: " : ""}
                {runOptionLabel(r)}
                {r.is_test ? " (test)" : ""}
              </option>
            ))}
            <option value="all">All runs</option>
          </select>
        </label>
      </section>

      {/* Map card */}
      <section className="rounded-lg border border-fred-border bg-fred-surface p-4">
        <div className="flex flex-wrap gap-2" role="group" aria-label="Measure shown on the map">
          {MEASURES.map((m) => (
            <button
              key={m.value}
              type="button"
              aria-pressed={filters.measure === m.value}
              onClick={() => update({ measure: m.value })}
              className={`rounded-full border px-3 py-1 text-sm ${
                filters.measure === m.value
                  ? "border-fred-primary bg-fred-primary text-white"
                  : "border-fred-border bg-white text-fred-text hover:border-fred-primary"
              }`}
            >
              {m.label}
            </button>
          ))}
        </div>
        <div className="mt-3 flex flex-wrap items-center gap-2 text-sm" role="group" aria-label="Scale">
          <span className="text-fred-muted">Show:</span>
          {SCALES.map((s) => (
            <button
              key={s.value}
              type="button"
              disabled={measureDisablesScale}
              aria-pressed={!measureDisablesScale && filters.scale === s.value}
              onClick={() => update({ scale: s.value })}
              className={`rounded-md border px-2 py-1 ${
                !measureDisablesScale && filters.scale === s.value
                  ? "border-fred-primary bg-[#E8F1F5] text-fred-primary"
                  : "border-fred-border bg-white text-fred-text"
              } disabled:cursor-not-allowed disabled:opacity-50`}
            >
              {s.label}
            </button>
          ))}
          {measureDisablesScale ? (
            <span className="text-xs text-fred-muted">An alert is a yes/no question: the map shows the chance.</span>
          ) : null}
        </div>
        <div className="mt-3">
          {Object.keys(values).length ? (
            <RiskIndexMap
              riskRows={[]}
              countriesRows={[]}
              view="PA_EIV"
              valuesByIso3={values}
              colorFor={scale.colorFor}
              valueLabelFor={scale.labelFor}
              measureLabel={MEASURES.find((m) => m.value === filters.measure)?.label}
              legendItems={scale.legend}
              onCountryClick={(iso3) => update({ country: iso3.toUpperCase() })}
              showRcOverlay={false}
              heightClassName="h-[260px] sm:h-[360px]"
            />
          ) : (
            <p className="rounded border border-dashed border-fred-border px-3 py-8 text-center text-sm text-fred-muted">
              No forecast in this run measures this. Pick another measure or run.
            </p>
          )}
          <p className="mt-2 text-xs text-fred-muted">
            Click a country to list its forecasts below. Where a country has more than one forecast for a measure
            (floods and cyclones, or several alerts), the larger figure is shown.
          </p>
        </div>
      </section>

      {/* Filters */}
      <section className="space-y-3">
        <div className="flex flex-wrap items-end gap-3">
          <label className="flex min-w-[220px] flex-1 flex-col gap-1 text-sm text-fred-muted">
            Search
            <input
              type="search"
              value={filters.q}
              onChange={(e) => update({ q: e.target.value })}
              placeholder="Country, question or ID"
              className={selectClass}
            />
          </label>
          <label className="flex flex-col gap-1 text-sm text-fred-muted">
            Hazard
            <select className={selectClass} value={filters.hazard} onChange={(e) => update({ hazard: e.target.value as Filters["hazard"] })}>
              {HAZARD_OPTIONS.map((o) => (
                <option key={o.value} value={o.value}>
                  {o.label}
                </option>
              ))}
            </select>
          </label>
          <div className="flex flex-col gap-1 text-sm text-fred-muted">
            <span className="inline-flex items-center gap-2">
              Track
              <InfoTooltip
                label="Track"
                plain="Questions where a break from the usual pattern looks possible go to a panel of five AI models (Track 1); the rest go to one model (Track 2)."
                technical="Track 1: break-check level 1 or above, the full panel of five models. Track 2: questions rated serious by triage at break-check level 0, one model."
              />
            </span>
            <select className={selectClass} value={filters.track} onChange={(e) => update({ track: e.target.value as Filters["track"] })}>
              <option value="both">Both</option>
              <option value="1">Full panel (Track 1)</option>
              <option value="2">Single model (Track 2)</option>
            </select>
          </div>
          <label className="flex flex-col gap-1 text-sm text-fred-muted">
            Sort by
            <select className={selectClass} value={filters.sort} onChange={(e) => update({ sort: e.target.value as Filters["sort"] })}>
              {SORT_OPTIONS.map((o) => (
                <option key={o.value} value={o.value}>
                  {o.label}
                </option>
              ))}
            </select>
          </label>
          <label className="flex items-center gap-2 pb-1.5 text-sm text-fred-text">
            <input
              type="checkbox"
              checked={filters.flagged}
              onChange={(e) => update({ flagged: e.target.checked })}
              className="h-4 w-4"
            />
            Flagged only
          </label>
          <button
            type="button"
            aria-expanded={moreOpen}
            onClick={() => setMoreOpen((v) => !v)}
            className="rounded-md border border-fred-border bg-white px-3 py-1.5 text-sm text-fred-primary hover:border-fred-primary"
          >
            More filters{countAdvanced(filters) ? ` (${countAdvanced(filters)})` : ""}
          </button>
        </div>
        {moreOpen ? (
          <div className="grid gap-3 rounded-lg border border-fred-border bg-[#FAFAF8] p-3 text-sm sm:grid-cols-2 lg:grid-cols-4">
            <label className="flex flex-col gap-1 text-fred-muted">
              Measure
              <select className={selectClass} value={filters.metric} onChange={(e) => update({ metric: e.target.value })}>
                <option value="">Any</option>
                <option value="PHASE3PLUS_IN_NEED">People in crisis-level hunger</option>
                <option value="PA">People affected or displaced</option>
                <option value="FATALITIES">Conflict deaths</option>
                <option value="EVENT_OCCURRENCE">Chance of an alert</option>
              </select>
            </label>
            <label className="flex flex-col gap-1 text-fred-muted">
              Status
              <select className={selectClass} value={filters.status} onChange={(e) => update({ status: e.target.value })}>
                <option value="">Any</option>
                {Array.from(new Set(rows.map((r) => r.status).filter(Boolean)))
                  .sort()
                  .map((s) => (
                    <option key={String(s)} value={String(s)}>
                      {String(s)}
                    </option>
                  ))}
              </select>
            </label>
            <label className="flex flex-col gap-1 text-fred-muted">
              Window starts from
              <input type="month" className={selectClass} value={filters.windowFrom} onChange={(e) => update({ windowFrom: e.target.value })} />
            </label>
            <label className="flex flex-col gap-1 text-fred-muted">
              Window starts by
              <input type="month" className={selectClass} value={filters.windowTo} onChange={(e) => update({ windowTo: e.target.value })} />
            </label>
            <label className="flex flex-col gap-1 text-fred-muted">
              Made from
              <input type="month" className={selectClass} value={filters.madeFrom} onChange={(e) => update({ madeFrom: e.target.value })} />
            </label>
            <label className="flex flex-col gap-1 text-fred-muted">
              Made by
              <input type="month" className={selectClass} value={filters.madeTo} onChange={(e) => update({ madeTo: e.target.value })} />
            </label>
            <label className="flex flex-col gap-1 text-fred-muted">
              Expected figure at least
              <input type="number" min={0} className={selectClass} value={filters.expectedMin} onChange={(e) => update({ expectedMin: e.target.value })} />
            </label>
            <label className="flex flex-col gap-1 text-fred-muted">
              Expected figure at most
              <input type="number" min={0} className={selectClass} value={filters.expectedMax} onChange={(e) => update({ expectedMax: e.target.value })} />
            </label>
            <div className="sm:col-span-2 lg:col-span-4">
              <button
                type="button"
                className="text-sm text-fred-primary underline"
                onClick={() => setFilters({ ...DEFAULT_FILTERS, measure: filters.measure, scale: filters.scale })}
              >
                Clear all filters
              </button>
            </div>
          </div>
        ) : null}
        {filters.country ? (
          <p className="flex items-center gap-2 text-sm">
            <span className="rounded-full border border-fred-primary bg-[#E8F1F5] px-3 py-1 text-fred-primary">
              Showing {countryName} ·{" "}
              <button type="button" className="underline" onClick={() => update({ country: "" })}>
                Clear
              </button>
            </span>
          </p>
        ) : null}
      </section>

      {/* Table */}
      <section className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2 text-sm text-fred-muted">
          <span>
            {filtered.length.toLocaleString("en-GB")} of {rows.length.toLocaleString("en-GB")} forecasts
            {data?.truncated ? " (the list was cut at the server's row limit)" : ""}
          </span>
          <button
            type="button"
            className="rounded-md border border-fred-border bg-white px-3 py-1.5 text-fred-primary hover:border-fred-primary"
            onClick={() =>
              download(`fred_forecasts_${isAll ? "all_runs" : data?.run ?? "latest"}.csv`, rowsToCsv(filtered, showScore))
            }
            disabled={!filtered.length}
          >
            Download as CSV
          </button>
        </div>
        <div className="overflow-x-auto rounded-lg border border-fred-border bg-white">
          <table className="w-full min-w-[760px] text-left text-sm text-fred-text" data-testid="forecasts-table">
            <thead className="bg-[#F2F7F9] text-xs uppercase tracking-wide text-fred-muted">
              <tr>
                <th className="px-3 py-2">Country</th>
                <th className="px-3 py-2">Forecast question</th>
                <th className="px-3 py-2 text-right">
                  <span className="inline-flex items-center gap-1">
                    Expected, peak month
                    <InfoTooltip
                      label="Expected, peak month"
                      plain="The figure Fred expects in the month it sees as the peak, weighting every possible outcome by its chance. For a yes/no question, the chance of an alert in the riskiest month."
                      technical="Expected value: the sum over ranges of each range's chance times a typical figure for it, in the peak month (else the month with the largest expected value), from the forecast the pipeline publishes."
                    />
                  </span>
                </th>
                <th className="px-3 py-2 text-right">
                  <span className="inline-flex items-center gap-1">
                    vs usual
                    <InfoTooltip term="usual_level" />
                  </span>
                </th>
                <th className="px-3 py-2 text-right">
                  <span className="inline-flex items-center gap-1">
                    Change since last run
                    <InfoTooltip
                      label="Change since last run"
                      plain="How much the most likely figure moved since the previous run that forecast the same question, each at its own peak month."
                      technical="This run's most likely figure in its peak month minus the same figure from the latest earlier run for the same country, hazard and measure. Not shown for yes-or-no questions."
                    />
                  </span>
                </th>
                <th className="px-3 py-2">Track</th>
                {showScore ? (
                  <th className="px-3 py-2">
                    <span className="inline-flex items-center gap-1">
                      How it did
                      <InfoTooltip
                        label="How it did"
                        plain="Whether this forecast was closer to what happened than the country's usual level, over the months scored so far."
                        technical="Mean Brier score of the published forecast over the months already checked, against the country's usual level on the same months; better or worse when the skill is at least 5% either way, else close. Months that cannot be marked are left out."
                      />
                    </span>
                  </th>
                ) : null}
              </tr>
            </thead>
            <tbody className="divide-y divide-fred-border/60">
              {filtered.slice(0, shown).map((row) => {
                const change = changeCell(row);
                const href = withTest(
                  `/questions/${encodeURIComponent(row.question_id)}${row.hs_run_id ? `?hs_run_id=${encodeURIComponent(row.hs_run_id)}` : ""}`,
                  includeTest
                );
                return (
                  <tr key={`${row.run_id}-${row.question_id}`} className="align-top hover:bg-[#FAFAF8]">
                    <td className="px-3 py-2 whitespace-nowrap">
                      <Link className="text-fred-primary underline-offset-2 hover:underline" href={withTest(`/countries/${row.iso3}`, includeTest)}>
                        {row.country_name ?? row.iso3}
                      </Link>
                    </td>
                    <td className="px-3 py-2">
                      <Link className="font-medium text-fred-primary underline-offset-2 hover:underline" href={href} title={row.wording ?? undefined}>
                        {plainTitle(row.hazard_code, row.metric)}
                      </Link>
                      {isAll && row.window_start ? (
                        <span className="ml-1 text-xs text-fred-muted">{windowLabel(row.window_start, row.window_end)}</span>
                      ) : null}
                      {row.flagged ? (
                        <div className="mt-0.5 text-xs font-semibold text-fred-secondary">Flagged for attention</div>
                      ) : null}
                    </td>
                    <td className="px-3 py-2 text-right tabular-nums whitespace-nowrap">{expectedCell(row)}</td>
                    <td className="px-3 py-2 text-right tabular-nums">
                      {ratioLabel(row.usual_level_ratio) ?? "—"}
                      {row.usual_level_small && ratioLabel(row.usual_level_ratio) ? (
                        <span
                          className="ml-1 text-xs text-fred-muted"
                          title="The usual level here is near zero, so the multiple is large and says little. Sort by people above usual instead."
                          data-testid="small-usual-level"
                        >
                          (usual near zero)
                        </span>
                      ) : null}
                    </td>
                    <td
                      className={`px-3 py-2 text-right tabular-nums whitespace-nowrap ${
                        change.direction === "up" ? "text-fred-secondary" : change.direction === "down" ? "text-fred-primary" : ""
                      }`}
                    >
                      {change.text}
                    </td>
                    <td className="px-3 py-2 whitespace-nowrap">{trackCell(row.track)}</td>
                    {showScore ? (
                      <td className="px-3 py-2 whitespace-nowrap" data-testid="score-cell">
                        <span className="inline-flex items-center gap-1">
                          {verdictText(row)}
                          <InfoTooltip label="How it did" plain={verdictTooltip(row)} />
                        </span>
                      </td>
                    ) : null}
                  </tr>
                );
              })}
              {!filtered.length ? (
                <tr>
                  <td colSpan={showScore ? 7 : 6} className="px-3 py-8 text-center text-fred-muted">
                    {rows.length ? "No forecast matches these filters." : "No forecasts to show for this run."}
                  </td>
                </tr>
              ) : null}
            </tbody>
          </table>
        </div>
        {filtered.length > shown ? (
          <div className="text-center">
            <button
              type="button"
              className="rounded-md border border-fred-border bg-white px-4 py-2 text-sm text-fred-primary hover:border-fred-primary"
              onClick={() => setShown((n) => n + PAGE_SIZE)}
            >
              Show more ({filtered.length - shown} more)
            </button>
          </div>
        ) : null}
      </section>
    </div>
  );
}
