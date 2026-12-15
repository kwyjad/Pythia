"use client";

import { useEffect, useMemo, useState } from "react";

import { apiGet } from "../../../lib/api";
import InfoTooltip from "../../../components/InfoTooltip";
import SortableTable, { SortableColumn } from "../../../components/SortableTable";

type HsRunRow = {
  run_id: string;
  triage_date?: string | null;
  countries_triaged?: number | null;
};

type HsTriageRow = {
  triage_date: string | null;
  run_id: string;
  iso3: string;
  hazard_code: string | null;
  hazard_label: string | null;
  country: string | null;
  triage_tier: string | null;
  triage_model: string | null;
  triage_score_1: number | null;
  triage_score_2: number | null;
  triage_score_avg: number | null;
  regime_change_likelihood?: number | null;
  regime_change_direction?: string | null;
  regime_change_magnitude?: number | null;
  regime_change_score?: number | null;
  track?: number | null;
};

type HsTriageResponse = {
  rows: HsTriageRow[];
  diagnostics?: {
    parsed_scores?: number;
    null_scores?: number;
    total_calls?: number;
    rows_with_avg?: number;
    rows_returned?: number;
    avg_from_hs_triage_score?: number;
    countries_with_two_calls?: number;
    countries_with_one_call?: number;
    score_avg_from_calls?: number;
    score_avg_from_hs_triage?: number;
  };
};

type HsTriageClientProps = {
  initialRuns: HsRunRow[];
  initialRunId: string;
  initialError: string | null;
};

const formatScore = (value: number | null) =>
  value == null ? "—" : value.toFixed(2);

const formatDirection = (value: string | null | undefined) =>
  value == null || value === "" ? "—" : value;

// Each break-check column carries a plain and a technical explanation.
const RC_PROB_TIP = {
  label: "break chance",
  plain: "How likely the model thinks it is that the next six months break from the usual pattern (0 to 1).",
  technical: "Regime-change likelihood (0–1) that an out-of-pattern shift occurs in the 1–6 month window.",
};
const RC_DIR_TIP = {
  label: "break direction",
  plain: "Which way a break would go: up (worse), down (better), mixed or unclear.",
  technical: "Regime-change direction: up / down / mixed / unclear.",
};
const RC_MAG_TIP = {
  label: "break size",
  plain: "How large a break would be if it happened (0 to 1).",
  technical: "Regime-change magnitude (0–1), conditional on the shift occurring.",
};
const RC_SCORE_TIP = {
  label: "break score",
  plain: "Chance times size: the higher it is, the more the break check flags the hazard.",
  technical: "RC score = likelihood × magnitude (0–1); the RC level (0–3) is set by likelihood thresholds.",
};

const monthNames = [
  "January",
  "February",
  "March",
  "April",
  "May",
  "June",
  "July",
  "August",
  "September",
  "October",
  "November",
  "December",
];

const formatYearMonth = (value: string) => {
  const parts = value.split("-");
  if (parts.length !== 2) {
    return value;
  }
  const year = parts[0];
  const monthIndex = Number(parts[1]) - 1;
  if (!year || monthIndex < 0 || monthIndex >= monthNames.length) {
    return value;
  }
  return `${monthNames[monthIndex]} ${year}`;
};

const extractYearMonth = (run: HsRunRow) => {
  if (run.triage_date && run.triage_date.length >= 7) {
    return run.triage_date.slice(0, 7);
  }
  const runIdMatch = run.run_id.match(/hs_(\d{4})(\d{2})/i);
  if (runIdMatch) {
    return `${runIdMatch[1]}-${runIdMatch[2]}`;
  }
  return null;
};

export default function HsTriageClient({
  initialRuns,
  initialRunId,
  initialError,
}: HsTriageClientProps) {
  const [selectedMonth, setSelectedMonth] = useState("");
  const [selectedRun, setSelectedRun] = useState(initialRunId);
  const [iso3Filter, setIso3Filter] = useState("");
  const [countryFilter, setCountryFilter] = useState("");
  const [hazardFilter, setHazardFilter] = useState("");
  const [rows, setRows] = useState<HsTriageRow[]>([]);
  const [diagnostics, setDiagnostics] = useState<HsTriageResponse["diagnostics"]>(
    undefined
  );
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(initialError);

  const runsByMonth = useMemo(() => {
    const monthMap = new Map<string, HsRunRow[]>();
    initialRuns.forEach((run) => {
      const yearMonth = extractYearMonth(run);
      if (!yearMonth) {
        return;
      }
      const runs = monthMap.get(yearMonth) ?? [];
      runs.push(run);
      monthMap.set(yearMonth, runs);
    });
    const months = Array.from(monthMap.keys()).sort((a, b) =>
      b.localeCompare(a)
    );
    months.forEach((month) => {
      const runs = monthMap.get(month) ?? [];
      runs.sort((a, b) => {
        const aDate = a.triage_date ?? a.run_id;
        const bDate = b.triage_date ?? b.run_id;
        return bDate.localeCompare(aDate);
      });
      monthMap.set(month, runs);
    });
    return { months, monthMap };
  }, [initialRuns]);

  useEffect(() => {
    if (!runsByMonth.months.length) {
      return;
    }
    if (!selectedMonth) {
      setSelectedMonth(runsByMonth.months[0]);
    }
  }, [runsByMonth.months, selectedMonth]);

  useEffect(() => {
    if (!selectedMonth) {
      return;
    }
    const runsForMonth = runsByMonth.monthMap.get(selectedMonth) ?? [];
    const nextRunId = runsForMonth[0]?.run_id ?? "";
    if (nextRunId && nextRunId !== selectedRun) {
      setSelectedRun(nextRunId);
    }
  }, [runsByMonth.monthMap, selectedMonth, selectedRun]);

  useEffect(() => {
    if (!selectedRun) return;
    let active = true;
    const fetchRows = async () => {
      setIsLoading(true);
      setError(null);
      try {
        const data = await apiGet<HsTriageResponse>("/hs_triage/all", {
          run_id: selectedRun,
          iso3: iso3Filter.trim() || null,
          hazard_code: hazardFilter.trim() || null,
          limit: 2000,
        });
        if (!active) return;
        setRows(data.rows ?? []);
        setDiagnostics(data.diagnostics);
      } catch (fetchError) {
        if (!active) return;
        setError(
          fetchError instanceof Error
            ? fetchError.message
            : "Failed to load HS triage rows."
        );
      } finally {
        if (active) {
          setIsLoading(false);
        }
      }
    };
    void fetchRows();
    return () => {
      active = false;
    };
  }, [selectedRun, iso3Filter, hazardFilter]);

  const filteredRows = useMemo(() => {
    const normalizedCountry = countryFilter.trim().toLowerCase();
    const visibleRows = rows.filter((row) =>
      normalizedCountry
        ? row.country?.toLowerCase().includes(normalizedCountry)
        : true
    );
    return [...visibleRows].sort((a, b) => {
      const isoCompare = a.iso3.localeCompare(b.iso3);
      if (isoCompare !== 0) {
        return isoCompare;
      }
      return (a.hazard_code ?? "").localeCompare(b.hazard_code ?? "");
    });
  }, [countryFilter, rows]);

  const columns = useMemo<Array<SortableColumn<HsTriageRow>>>(
    () => [
      {
        key: "triage_date",
        label: "Scan date",
        headerClassName: "text-xs uppercase tracking-wide",
        cellClassName: "text-xs truncate",
        render: (row) => row.triage_date ?? "",
        sortValue: (row) => row.triage_date ?? "",
      },
      {
        key: "run_id",
        label: "Run",
        headerClassName: "text-xs uppercase tracking-wide",
        cellClassName: "text-xs truncate",
        render: (row) => row.run_id,
      },
      {
        key: "iso3",
        label: "Code",
        headerClassName: "text-xs uppercase tracking-wide",
        cellClassName: "text-xs font-semibold truncate",
        render: (row) => row.iso3,
      },
      {
        key: "country",
        label: "Country",
        headerClassName: "text-xs uppercase tracking-wide",
        cellClassName: "text-xs truncate",
        render: (row) => row.country ?? "",
      },
      {
        key: "hazard_code",
        label: "Hazard code",
        headerClassName: "text-xs uppercase tracking-wide",
        cellClassName: "text-xs truncate",
        render: (row) => row.hazard_code ?? "",
      },
      {
        key: "hazard_label",
        label: "Hazard",
        headerClassName: "text-xs uppercase tracking-wide",
        cellClassName: "text-xs truncate",
        render: (row) => row.hazard_label ?? "",
      },
      {
        key: "triage_tier",
        label: "Triage level",
        headerClassName: "text-xs uppercase tracking-wide",
        cellClassName: "text-xs truncate",
        render: (row) => row.triage_tier ?? "",
      },
      {
        key: "triage_model",
        label: "Model",
        headerClassName: "text-xs uppercase tracking-wide",
        cellClassName: "text-xs truncate",
        render: (row) => row.triage_model ?? "",
      },
      {
        key: "triage_score_1",
        label: "Triage score 1",
        headerClassName: "text-xs uppercase tracking-wide text-right",
        cellClassName: "text-xs tabular-nums text-right",
        render: (row) => formatScore(row.triage_score_1),
        sortValue: (row) => row.triage_score_1,
      },
      {
        key: "triage_score_2",
        label: "Triage score 2",
        headerClassName: "text-xs uppercase tracking-wide text-right",
        cellClassName: "text-xs tabular-nums text-right",
        render: (row) => formatScore(row.triage_score_2),
        sortValue: (row) => row.triage_score_2,
      },
      {
        key: "triage_score_avg",
        label: "Triage score (average)",
        headerClassName: "text-xs uppercase tracking-wide text-right",
        cellClassName: "text-xs tabular-nums text-right",
        render: (row) => formatScore(row.triage_score_avg),
        sortValue: (row) => row.triage_score_avg,
        defaultSortDirection: "desc",
      },
      {
        key: "regime_change_likelihood",
        label: (
          <span className="inline-flex items-center gap-1">
            Break chance <InfoTooltip {...RC_PROB_TIP} />
          </span>
        ),
        headerClassName: "text-xs uppercase tracking-wide text-right",
        cellClassName: "text-xs tabular-nums text-right",
        render: (row) => formatScore(row.regime_change_likelihood ?? null),
        sortValue: (row) => row.regime_change_likelihood,
      },
      {
        key: "regime_change_direction",
        label: (
          <span className="inline-flex items-center gap-1">
            Break direction <InfoTooltip {...RC_DIR_TIP} />
          </span>
        ),
        headerClassName: "text-xs uppercase tracking-wide",
        cellClassName: "text-xs truncate",
        render: (row) => formatDirection(row.regime_change_direction),
        sortValue: (row) => row.regime_change_direction ?? "",
      },
      {
        key: "regime_change_magnitude",
        label: (
          <span className="inline-flex items-center gap-1">
            Break size <InfoTooltip {...RC_MAG_TIP} />
          </span>
        ),
        headerClassName: "text-xs uppercase tracking-wide text-right",
        cellClassName: "text-xs tabular-nums text-right",
        render: (row) => formatScore(row.regime_change_magnitude ?? null),
        sortValue: (row) => row.regime_change_magnitude,
      },
      {
        key: "regime_change_score",
        label: (
          <span className="inline-flex items-center gap-1">
            Break score <InfoTooltip {...RC_SCORE_TIP} />
          </span>
        ),
        headerClassName: "text-xs uppercase tracking-wide text-right",
        cellClassName: "text-xs tabular-nums text-right",
        render: (row) => formatScore(row.regime_change_score ?? null),
        sortValue: (row) => row.regime_change_score,
      },
      {
        key: "track",
        label: (
          <span className="inline-flex items-center gap-1">
            Track <InfoTooltip term="track1" />
          </span>
        ),
        headerClassName: "text-xs uppercase tracking-wide text-right",
        cellClassName: "text-xs tabular-nums text-right",
        render: (row) => (row.track != null ? String(row.track) : "—"),
        sortValue: (row) => row.track,
      },
    ],
    []
  );

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end gap-3">
        <label className="flex flex-col gap-1 text-xs text-fred-text">
          Scan month
          <select
            className="rounded border border-fred-secondary bg-fred-surface px-2 py-1 text-xs text-fred-text"
            value={selectedMonth}
            onChange={(event) => setSelectedMonth(event.target.value)}
          >
            {runsByMonth.months.map((month) => (
              <option key={month} value={month}>
                {formatYearMonth(month)}
              </option>
            ))}
          </select>
          <span className="text-[11px] text-fred-muted">
            Using run: {selectedRun || "—"}
          </span>
          <span className="text-[11px] text-fred-muted">
            Available months: {runsByMonth.months.length} • Runs this month:{" "}
            {runsByMonth.monthMap.get(selectedMonth)?.length ?? 0}
          </span>
        </label>
        <label className="flex flex-col gap-1 text-xs text-fred-text">
          Country code
          <input
            className="w-[10ch] rounded border border-fred-secondary bg-fred-surface px-2 py-1 text-xs text-fred-text"
            placeholder="e.g. UKR"
            value={iso3Filter}
            onChange={(event) => setIso3Filter(event.target.value)}
          />
        </label>
        <label className="flex flex-col gap-1 text-xs text-fred-text">
          Country
          <input
            className="w-[18ch] rounded border border-fred-secondary bg-fred-surface px-2 py-1 text-xs text-fred-text"
            placeholder="e.g. Ukraine"
            value={countryFilter}
            onChange={(event) => setCountryFilter(event.target.value)}
          />
        </label>
        <label className="flex flex-col gap-1 text-xs text-fred-text">
          Hazard
          <input
            className="w-[10ch] rounded border border-fred-secondary bg-fred-surface px-2 py-1 text-xs text-fred-text"
            placeholder="e.g. FL"
            value={hazardFilter}
            onChange={(event) => setHazardFilter(event.target.value)}
          />
        </label>
      </div>

      {diagnostics ? (
        <div className="text-xs text-fred-muted">
          Parsed scores: {diagnostics.parsed_scores ?? 0} • Null scores: {" "}
          {diagnostics.null_scores ?? 0} • Calls scanned: {" "}
          {diagnostics.total_calls ?? 0}
          <div>
            Rows with avg: {diagnostics.rows_with_avg ?? 0} /{" "}
            {diagnostics.rows_returned ?? rows.length} • Avg from hs_triage:{" "}
            {diagnostics.avg_from_hs_triage_score ?? 0}
          </div>
          <div>
            Countries with two calls: {diagnostics.countries_with_two_calls ?? 0} •{" "}
            one call: {diagnostics.countries_with_one_call ?? 0}
          </div>
          <div>
            Avg from calls: {diagnostics.score_avg_from_calls ?? 0} • avg from
            hs_triage: {diagnostics.score_avg_from_hs_triage ?? 0}
          </div>
        </div>
      ) : null}

      {error ? (
        <div className="rounded-lg border border-amber-300 bg-amber-50 px-4 py-3 text-sm text-amber-900">
          {error}
        </div>
      ) : null}

      <div className="overflow-x-auto rounded-lg border border-fred-secondary bg-fred-surface">
        <SortableTable
          columns={columns}
          rows={isLoading ? [] : filteredRows}
          rowKey={(row) =>
            `${row.run_id}-${row.iso3}-${row.hazard_code ?? "unknown"}-${
              row.triage_date ?? ""
            }`
          }
          initialSortKey="triage_score_avg"
          initialSortDirection="desc"
          dense
          tableLayout="fixed"
          emptyMessage={
            isLoading
              ? "Loading HS triage rows..."
              : "No HS triage rows found for this run."
          }
          colGroup={
            <>
              <col style={{ width: "9ch" }} />
              <col style={{ width: "14ch" }} />
              <col style={{ width: "6ch" }} />
              <col style={{ width: "16ch" }} />
              <col style={{ width: "6ch" }} />
              <col style={{ width: "12ch" }} />
              <col style={{ width: "10ch" }} />
              <col style={{ width: "12ch" }} />
              <col style={{ width: "7ch" }} />
              <col style={{ width: "7ch" }} />
              <col style={{ width: "8ch" }} />
              <col style={{ width: "7ch" }} />
              <col style={{ width: "8ch" }} />
              <col style={{ width: "7ch" }} />
              <col style={{ width: "7ch" }} />
              <col style={{ width: "10ch" }} />
              <col style={{ width: "10ch" }} />
              <col style={{ width: "14ch" }} />
            </>
          }
        />
      </div>
    </div>
  );
}
