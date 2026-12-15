"use client";

import Link from "next/link";
import { useMemo } from "react";

import type { CountriesRow, RiskIndexRow } from "../lib/types";
import InfoTooltip from "./InfoTooltip";
import SortableTable, { SortableColumn } from "./SortableTable";

const EIV_PLAIN =
  "The number of people (or deaths) the forecast expects in a month: each range's chance times a typical figure for it, added up. The total is the worst month of the six.";
const EIV_TOOLTIP =
  "Expected impact value (EIV) = sum over buckets of p(bucket) × centroid(bucket). Monthly values use surge aggregation across hazards (max hazard + 10% of the remainder) and Total is the worst month across months 1–6. 6-month Total = peak month (duration D is recorded but not applied yet).";
const PER_CAPITA_PLAIN =
  "The expected figure as a share of the country's population, so small and large countries can be compared.";
const PER_CAPITA_TOOLTIP =
  "Per-capita = surge-adjusted EIV ÷ population. Displayed as percent of population (worst month across months 1–6). 6-month Total = peak month (duration D is recorded but not applied yet).";
const POPULATION_TOOLTIP = "Population missing for this country in the current snapshot.";
const RC_SCORE_PLAIN =
  "The strongest break-check result across this country's hazards in the latest scan: how likely and how large a break from the usual pattern looks.";
const RC_SCORE_TOOLTIP =
  "Highest break-check score (likelihood × magnitude) across this country's hazards in the latest scan.";

const formatNumber = (value: number | null | undefined) =>
  typeof value === "number" ? Math.round(value).toLocaleString() : null;

const formatProbability = (value: number | null | undefined) =>
  typeof value === "number"
    ? `${(value * 100).toFixed(1)}%`
    : null;

const parseTargetMonth = (targetMonth?: string | null): Date | null => {
  if (!targetMonth) {
    return null;
  }
  const [year, month] = targetMonth.split("-").map((value) => Number(value));
  if (!year || !month) {
    return null;
  }
  return new Date(Date.UTC(year, month - 1, 1));
};

const addMonthsUTC = (date: Date, months: number): Date =>
  new Date(Date.UTC(date.getUTCFullYear(), date.getUTCMonth() + months, 1));

const formatMonthLabel = (date: Date): string =>
  date.toLocaleString("en-US", {
    month: "short",
    year: "numeric",
    timeZone: "UTC",
  });

type RiskIndexTableProps = {
  rows: RiskIndexRow[];
  countriesRows?: CountriesRow[];
  targetMonth?: string | null;
  mode: "raw" | "percap";
  metric?: string | null;
  stickyHeader?: boolean;
};

const renderEivHeader = (label: string) => (
  <span className="inline-flex items-center gap-1">
    {label}
    <InfoTooltip label="the expected figure" plain={EIV_PLAIN} technical={EIV_TOOLTIP} />
  </span>
);

const renderPerCapitaHeader = (label: string) => (
  <span className="inline-flex items-center gap-1">
    {label}
    <InfoTooltip label="the per-capita figure" plain={PER_CAPITA_PLAIN} technical={PER_CAPITA_TOOLTIP} />
  </span>
);

export default function RiskIndexTable({
  rows,
  countriesRows = [],
  targetMonth,
  mode,
  metric,
  stickyHeader = false,
}: RiskIndexTableProps) {
  const metricUpper = (metric ?? "").toUpperCase();
  const isBinary = metricUpper === "EVENT_OCCURRENCE";
  const perCapitaDigits =
    metricUpper === "FATALITIES" ? 5 : isBinary ? 1 : 2;
  const perCapitaFormatter = useMemo(
    () =>
      new Intl.NumberFormat(undefined, {
        style: "percent",
        minimumFractionDigits: perCapitaDigits,
        maximumFractionDigits: perCapitaDigits,
      }),
    [perCapitaDigits]
  );
  const formatPerCapita = (value: number | null | undefined) =>
    typeof value === "number" ? perCapitaFormatter.format(value) : null;
  const totalLabel = isBinary
    ? "Peak event probability"
    : metricUpper === "FATALITIES"
      ? "Expected deaths over six months"
      : metricUpper === "PHASE3PLUS_IN_NEED"
        ? "People in crisis-level hunger (peak month)"
        : "Expected figure (peak month)";
  const endMonth = parseTargetMonth(targetMonth);
  const baseMonth = endMonth ? addMonthsUTC(endMonth, -5) : null;
  const monthLabel = (index: number) =>
    baseMonth
      ? formatMonthLabel(addMonthsUTC(baseMonth, index - 1))
      : `M${index}`;
  const rcByIso3 = useMemo(() => {
    const map = new Map<string, CountriesRow>();
    countriesRows.forEach((row) => {
      const iso3 = row.iso3?.toUpperCase?.();
      if (iso3) {
        map.set(iso3, row);
      }
    });
    return map;
  }, [countriesRows]);

  const perCapitaCell = (
    value: number | null | undefined,
    population: number | null | undefined
  ) => {
    const formatted = formatPerCapita(value);
    if (formatted) {
      return formatted;
    }
    return <span title={population == null ? POPULATION_TOOLTIP : undefined}>-</span>;
  };

  const columns = useMemo<Array<SortableColumn<RiskIndexRow>>>(() => {
    const eivColLabel = isBinary ? "chance of alert" : "expected";
    const formatValue = isBinary ? formatProbability : formatNumber;
    const eivColumns: Array<SortableColumn<RiskIndexRow>> = [
      {
        key: "m1",
        label: renderEivHeader(`${monthLabel(1)} ${eivColLabel}`),
        headerClassName: "w-32 text-right",
        cellClassName: "w-32 text-right tabular-nums whitespace-nowrap",
        sortValue: (row) => row.m1 ?? null,
        render: (row) => formatValue(row.m1) ?? "-",
        defaultSortDirection: "desc",
      },
      {
        key: "m2",
        label: renderEivHeader(`${monthLabel(2)} ${eivColLabel}`),
        headerClassName: "w-32 text-right",
        cellClassName: "w-32 text-right tabular-nums whitespace-nowrap",
        sortValue: (row) => row.m2 ?? null,
        render: (row) => formatValue(row.m2) ?? "-",
        defaultSortDirection: "desc",
      },
      {
        key: "m3",
        label: renderEivHeader(`${monthLabel(3)} ${eivColLabel}`),
        headerClassName: "w-32 text-right",
        cellClassName: "w-32 text-right tabular-nums whitespace-nowrap",
        sortValue: (row) => row.m3 ?? null,
        render: (row) => formatValue(row.m3) ?? "-",
        defaultSortDirection: "desc",
      },
      {
        key: "m4",
        label: renderEivHeader(`${monthLabel(4)} ${eivColLabel}`),
        headerClassName: "w-32 text-right",
        cellClassName: "w-32 text-right tabular-nums whitespace-nowrap",
        sortValue: (row) => row.m4 ?? null,
        render: (row) => formatValue(row.m4) ?? "-",
        defaultSortDirection: "desc",
      },
      {
        key: "m5",
        label: renderEivHeader(`${monthLabel(5)} ${eivColLabel}`),
        headerClassName: "w-32 text-right",
        cellClassName: "w-32 text-right tabular-nums whitespace-nowrap",
        sortValue: (row) => row.m5 ?? null,
        render: (row) => formatValue(row.m5) ?? "-",
        defaultSortDirection: "desc",
      },
      {
        key: "m6",
        label: renderEivHeader(`${monthLabel(6)} ${eivColLabel}`),
        headerClassName: "w-32 text-right",
        cellClassName: "w-32 text-right tabular-nums whitespace-nowrap",
        sortValue: (row) => row.m6 ?? null,
        render: (row) => formatValue(row.m6) ?? "-",
        defaultSortDirection: "desc",
      },
      {
        key: "total",
        label: renderEivHeader(totalLabel),
        headerClassName: "w-32 text-right",
        cellClassName: "w-32 text-right tabular-nums whitespace-nowrap",
        sortValue: (row) => row.total ?? null,
        render: (row) => formatValue(row.total) ?? "-",
        defaultSortDirection: "desc",
      },
    ];

    const perCapitaColumns: Array<SortableColumn<RiskIndexRow>> = [
      {
        key: "m1_pc",
        label: renderPerCapitaHeader(`${monthLabel(1)} % pop`),
        headerClassName: "w-32 text-right",
        cellClassName: "w-32 text-right tabular-nums whitespace-nowrap",
        sortValue: (row) => row.m1_pc ?? null,
        render: (row) => perCapitaCell(row.m1_pc, row.population),
        defaultSortDirection: "desc",
      },
      {
        key: "m2_pc",
        label: renderPerCapitaHeader(`${monthLabel(2)} % pop`),
        headerClassName: "w-32 text-right",
        cellClassName: "w-32 text-right tabular-nums whitespace-nowrap",
        sortValue: (row) => row.m2_pc ?? null,
        render: (row) => perCapitaCell(row.m2_pc, row.population),
        defaultSortDirection: "desc",
      },
      {
        key: "m3_pc",
        label: renderPerCapitaHeader(`${monthLabel(3)} % pop`),
        headerClassName: "w-32 text-right",
        cellClassName: "w-32 text-right tabular-nums whitespace-nowrap",
        sortValue: (row) => row.m3_pc ?? null,
        render: (row) => perCapitaCell(row.m3_pc, row.population),
        defaultSortDirection: "desc",
      },
      {
        key: "m4_pc",
        label: renderPerCapitaHeader(`${monthLabel(4)} % pop`),
        headerClassName: "w-32 text-right",
        cellClassName: "w-32 text-right tabular-nums whitespace-nowrap",
        sortValue: (row) => row.m4_pc ?? null,
        render: (row) => perCapitaCell(row.m4_pc, row.population),
        defaultSortDirection: "desc",
      },
      {
        key: "m5_pc",
        label: renderPerCapitaHeader(`${monthLabel(5)} % pop`),
        headerClassName: "w-32 text-right",
        cellClassName: "w-32 text-right tabular-nums whitespace-nowrap",
        sortValue: (row) => row.m5_pc ?? null,
        render: (row) => perCapitaCell(row.m5_pc, row.population),
        defaultSortDirection: "desc",
      },
      {
        key: "m6_pc",
        label: renderPerCapitaHeader(`${monthLabel(6)} % pop`),
        headerClassName: "w-32 text-right",
        cellClassName: "w-32 text-right tabular-nums whitespace-nowrap",
        sortValue: (row) => row.m6_pc ?? null,
        render: (row) => perCapitaCell(row.m6_pc, row.population),
        defaultSortDirection: "desc",
      },
      {
        key: "total_pc",
        label: renderPerCapitaHeader("Total % pop"),
        headerClassName: "w-32 text-right",
        cellClassName: "w-32 text-right tabular-nums whitespace-nowrap",
        sortValue: (row) => row.total_pc ?? null,
        render: (row) => perCapitaCell(row.total_pc, row.population),
        defaultSortDirection: "desc",
      },
    ];

    const metricColumns = mode === "percap" ? perCapitaColumns : eivColumns;

    return [
      {
        key: "iso3",
        label: "ISO3",
        headerClassName: "w-16",
        cellClassName: "w-16 whitespace-nowrap",
        sortValue: (row) => row.iso3,
        render: (row) => (
          <Link className="font-medium text-fred-primary underline underline-offset-2" href={`/countries/${row.iso3}`}>
            {row.iso3}
          </Link>
        ),
        defaultSortDirection: "asc",
      },
      {
        key: "country_name",
        label: "Country",
        headerClassName: "w-56",
        cellClassName: "w-56 whitespace-nowrap",
        sortValue: (row) => row.country_name ?? "",
        render: (row) => row.country_name || "-",
        defaultSortDirection: "asc",
      },
      {
        key: "highest_rc_score",
        label: (
          <span className="inline-flex items-center gap-1">
            Strongest break check{" "}
            <InfoTooltip label="the break-check score" plain={RC_SCORE_PLAIN} technical={RC_SCORE_TOOLTIP} />
          </span>
        ),
        headerClassName: "w-32 text-right",
        cellClassName: "w-32 text-right tabular-nums whitespace-nowrap",
        sortValue: (row) => {
          const rcRow = rcByIso3.get(row.iso3.toUpperCase());
          const score = rcRow?.highest_rc_score;
          if (typeof score !== "number") {
            return null;
          }
          const level = rcRow?.highest_rc_level ?? 0;
          return score + level / 100;
        },
        render: (row) => {
          const rcRow = rcByIso3.get(row.iso3.toUpperCase());
          const score = rcRow?.highest_rc_score;
          if (typeof score !== "number") {
            return "—";
          }
          const level = rcRow?.highest_rc_level;
          const levelLabel = typeof level === "number" ? `L${level} • ` : "";
          return `${levelLabel}${score.toFixed(2)}`;
        },
        defaultSortDirection: "desc",
      },
      {
        key: "n_hazards_forecasted",
        label: "Hazards forecasted",
        headerClassName: "w-24 text-right",
        cellClassName: "w-24 text-right tabular-nums whitespace-nowrap",
        sortValue: (row) => row.n_hazards_forecasted ?? null,
        render: (row) =>
          row.n_hazards_forecasted != null
            ? row.n_hazards_forecasted.toLocaleString()
            : "-",
        defaultSortDirection: "desc",
      },
      ...metricColumns,
    ];
  }, [mode, monthLabel, perCapitaFormatter, rcByIso3, isBinary, totalLabel]);

  const emptyMessage = targetMonth
    ? `No rows returned for ${targetMonth}.`
    : "No rows returned. (no month)";

  return (
    <SortableTable
      columns={columns}
      emptyMessage={emptyMessage}
      initialSortKey={mode === "percap" ? "total_pc" : "total"}
      initialSortDirection="desc"
      rowKey={(row) => row.iso3}
      rows={rows}
      stickyHeader={stickyHeader}
      tableLayout="auto"
      minWidthClassName="min-w-[1100px]"
    />
  );
}
