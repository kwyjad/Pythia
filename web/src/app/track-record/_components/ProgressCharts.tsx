"use client";

// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// "Is Fred getting better?" (Track record page, Dec 2026 prompt 4): two line
// charts by forecast month, counts and yes-or-no alerts, sharing one Track
// selector. Each line covers every question it scored that month (unpaired);
// the paired comparisons are in the Benchmarks tab. Data shaping is in
// web/src/lib/track_record.ts.

import { useEffect, useMemo, useState } from "react";

import { Term } from "../../../components/InfoTooltip";
import { apiGet } from "../../../lib/api";
import { niceTicks, yDomain } from "../../../lib/performance_data";
import {
  ALERT_OPTIONS,
  LINE_COLORS,
  COUNT_OPTIONS,
  chartSeries,
  shortMonth,
  trendSentence,
  type ChartPoint,
  type ChartTypeOption,
  type Line,
  type MonthSumRow,
  type TrackRecordResponse,
} from "../../../lib/track_record";
import {
  AxisBottom,
  AxisLeft,
  ChartFrame,
  ChartLegend,
  ChartTooltip,
  SegmentedToggle,
  Skeleton,
} from "./chart_kit";

const LINE_LABELS: Record<Line, string> = {
  fred: "Fred's forecast",
  history: "History-based reference",
  usual: "Country's usual level",
};

type TrackChoice = "both" | "1" | "2";

const W = 520;
const H = 280;
const M = { t: 14, r: 28, b: 40, l: 48 };

function LineChart({
  title,
  options,
  optionKey,
  onOption,
  byMonth,
  lines,
  termKey,
}: {
  title: string;
  options: ChartTypeOption[];
  optionKey: string;
  onOption: (k: string) => void;
  byMonth: MonthSumRow[];
  lines: Line[];
  termKey: "counts_forecast" | "alert_forecast";
}) {
  const [hover, setHover] = useState<number | null>(null);
  const option = options.find((o) => o.key === optionKey) ?? options[0];
  const series = useMemo(() => {
    const out = {} as Record<Line, ChartPoint[]>;
    for (const l of lines) out[l] = chartSeries(byMonth, option.types, l);
    return out;
  }, [byMonth, option, lines]);

  const months = Array.from(new Set(lines.flatMap((l) => series[l].map((p) => p.month)))).sort();
  const iw = W - M.l - M.r;
  const ih = H - M.t - M.b;
  const values = lines.flatMap((l) => series[l].map((p) => p.value));
  const [lo, hi] = yDomain(values);
  const ticks = niceTicks(lo, hi, 4);
  const sy = (v: number) => M.t + ih - ((v - lo) / (hi - lo || 1)) * ih;
  const sx = (i: number) => (months.length <= 1 ? M.l + iw / 2 : M.l + (i / (months.length - 1)) * iw);
  const idx = new Map(months.map((m, i) => [m, i]));
  const labelEvery = Math.max(1, Math.ceil(months.length / 6));
  const xTicks = months.map((_, i) => i).filter((i) => i % labelEvery === 0 || i === months.length - 1);
  const sentence = trendSentence(series.fred ?? [], series.usual ?? [], series.history ?? []);
  const hoverMonth = hover != null ? months[hover] : null;

  const drawLine = (line: Line) => {
    const pts = series[line];
    const color = LINE_COLORS[line];
    const dashedLine = line === "usual";
    return (
      <g key={line}>
        {pts.slice(1).map((p, k) => {
          const a = pts[k];
          const lowSeg = line !== "usual" && p.lowN;
          return (
            <line
              key={`${line}-${p.month}`}
              x1={sx(idx.get(a.month) as number)}
              y1={sy(a.value)}
              x2={sx(idx.get(p.month) as number)}
              y2={sy(p.value)}
              stroke={color}
              strokeWidth={2}
              strokeDasharray={dashedLine ? "6 4" : lowSeg ? "2 4" : undefined}
            />
          );
        })}
        {pts.map((p) => (
          <circle
            key={`${line}-pt-${p.month}`}
            cx={sx(idx.get(p.month) as number)}
            cy={sy(p.value)}
            r={line === "usual" ? 3 : 4.5}
            fill={p.lowN ? "#fff" : color}
            stroke={p.lowN ? color : "#fff"}
            strokeWidth={2}
          />
        ))}
      </g>
    );
  };

  return (
    <div className="min-w-0 flex-1 space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-base font-semibold text-fred-text">
          <Term term={termKey}>{title}</Term>
        </h3>
      </div>
      <div className="max-w-full overflow-x-auto">
      <SegmentedToggle
        label={`${title}: forecast type`}
        value={option.key}
        onChange={onOption}
        options={options.map((o) => ({ value: o.key, label: o.label }))}
      />
      </div>
      {months.length < 1 ? (
        <p className="py-10 text-center text-sm text-fred-muted">Nothing of this kind has been checked yet.</p>
      ) : (
        <div className="relative" onMouseLeave={() => setHover(null)}>
          <ChartFrame
            width={W}
            height={H}
            label={`${title}: error by forecast month for ${lines.map((l) => LINE_LABELS[l]).join(", ")}. Lower is better. ${sentence}`}
          >
            <AxisLeft ticks={ticks} scale={sy} margin={M} innerWidth={iw} innerHeight={ih}
                      format={(v) => v.toFixed(2)} title="Error (lower is better)" />
            <AxisBottom ticks={xTicks} scale={sx} y={H - 22}
                        labels={xTicks.map((i) => shortMonth(months[i]).replace(/ \d{2}(\d{2})$/, " $1"))}
                        title="Month the forecast was made" titleY={H - 4} centerX={M.l + iw / 2} />
            {lines.slice().reverse().map(drawLine)}
            {months.map((m, i) => {
              const half = months.length > 1 ? iw / (months.length - 1) / 2 : iw / 2;
              return (
                <rect key={`hit-${m}`} x={sx(i) - half} y={M.t} width={half * 2} height={ih}
                      fill="transparent" tabIndex={0} aria-label={shortMonth(m)}
                      onMouseEnter={() => setHover(i)} onFocus={() => setHover(i)}
                      onBlur={() => setHover(null)} />
              );
            })}
          </ChartFrame>
          {hoverMonth ? (
            <ChartTooltip
              xPct={(sx(hover as number) / W) * 100}
              yPct={(sy(series.fred.find((p) => p.month === hoverMonth)?.value ?? lo) / H) * 100}
            >
              <div className="font-semibold">{shortMonth(hoverMonth)}</div>
              {lines.map((l) => {
                const p = series[l].find((x) => x.month === hoverMonth);
                return p ? (
                  <div key={l}>
                    {LINE_LABELS[l]}: {p.value.toFixed(3)}{" "}
                    <span className="text-fred-muted">({p.n} question{p.n === 1 ? "" : "s"})</span>
                  </div>
                ) : null;
              })}
            </ChartTooltip>
          ) : null}
        </div>
      )}
      <ChartLegend
        items={[
          ...lines.map((l) => ({
            label: LINE_LABELS[l],
            color: LINE_COLORS[l],
            kind: (l === "usual" ? "dashed" : "line") as "dashed" | "line",
          })),
          { label: "Fewer than 10 questions", color: LINE_COLORS.fred, kind: "hollow" as const },
        ]}
      />
      <p className="text-sm text-fred-text" data-testid="trend-sentence">{sentence}</p>
    </div>
  );
}

export default function ProgressCharts({
  initial,
  includeTest,
}: {
  initial: TrackRecordResponse | null;
  includeTest?: boolean;
}) {
  const [track, setTrack] = useState<TrackChoice>("both");
  const [countType, setCountType] = useState("all");
  const [alertType, setAlertType] = useState("all");
  const [data, setData] = useState<TrackRecordResponse | null>(initial);
  const [loading, setLoading] = useState(false);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    if (track === "both") {
      setData(initial);
      setFailed(false);
      return;
    }
    let live = true;
    setLoading(true);
    apiGet<TrackRecordResponse>("/performance/track_record", {
      track,
      include_test: includeTest || undefined,
    })
      .then((r) => {
        if (live) {
          setData(r);
          setFailed(false);
        }
      })
      .catch(() => live && setFailed(true))
      .finally(() => live && setLoading(false));
    return () => {
      live = false;
    };
  }, [track, initial, includeTest]);

  const byMonth = data?.by_month ?? [];

  return (
    <section
      className="space-y-4 rounded-lg border border-fred-border bg-fred-surface p-4 shadow-fredCard"
      aria-labelledby="getting-better"
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 id="getting-better" className="text-xl font-semibold text-fred-text">
          Is Fred getting better?
        </h2>
        <div className="flex max-w-full items-center gap-2 overflow-x-auto">
          <span className="text-sm text-fred-muted">Track</span>
          <SegmentedToggle
            label="Track"
            value={track}
            onChange={(v) => setTrack(v as TrackChoice)}
            options={[
              { value: "both", label: "Both" },
              { value: "1", label: "Full panel (Track 1)" },
              { value: "2", label: "Single model (Track 2)" },
            ]}
          />
        </div>
      </div>
      <p className="text-sm text-fred-muted">Error by the month each forecast was made. Lower is better.</p>
      {failed ? (
        <p className="text-sm text-amber-800">
          The scores for this track could not be loaded. Showing both tracks instead is still possible.
        </p>
      ) : null}
      {loading ? (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <Skeleton className="h-72" />
          <Skeleton className="h-72" />
        </div>
      ) : !data ? (
        <p className="text-sm text-amber-800">
          The scores could not be loaded from the API, so these charts are empty.
        </p>
      ) : (
        <div className="flex flex-col gap-6 lg:flex-row">
          <LineChart
            title="How many people (counts)"
            options={COUNT_OPTIONS}
            optionKey={countType}
            onOption={setCountType}
            byMonth={byMonth}
            lines={["fred", "history", "usual"]}
            termKey="counts_forecast"
          />
          <LineChart
            title="Yes-or-no alerts"
            options={ALERT_OPTIONS}
            optionKey={alertType}
            onOption={setAlertType}
            byMonth={byMonth}
            lines={["fred", "usual"]}
            termKey="alert_forecast"
          />
        </div>
      )}
      <p className="text-xs text-fred-muted">
        Months are when the forecast was made. Each line uses every question it scored that month, so
        the lines can cover different questions; the comparisons on identical questions are under
        Benchmarks, below. The history-based reference exists for conflict deaths only.
      </p>
    </section>
  );
}
