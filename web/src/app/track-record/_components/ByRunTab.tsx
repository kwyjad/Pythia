"use client";

// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// The By run tab of the Track record page (Dec 2026 prompt 4): one row per
// forecast run, newest first, Fred's error beside the history-based
// reference (counts) and the usual level (alerts). A cell is bold blue where
// Fred beat the comparison on the questions both scored. Rows come from
// lib/track_record.runRows over /v1/performance/track_record.

import Link from "next/link";
import { useEffect, useMemo, useState } from "react";

import InfoTooltip, { Term } from "../../../components/InfoTooltip";
import { apiGet } from "../../../lib/api";
import {
  runRows,
  shortMonth,
  sortRunsByError,
  type RunRow,
  type TrackRecordResponse,
} from "../../../lib/track_record";
import { HeaderSelect } from "./chart_kit";

const HAZARDS = [
  { value: "", label: "All hazards" },
  { value: "DR", label: "Drought and hunger" },
  { value: "ACE", label: "Conflict" },
  { value: "FL", label: "Floods" },
  { value: "TC", label: "Cyclones" },
];

const SCORE_LABELS: Record<string, string> = {
  brier: "Error (Brier)",
  log: "Log score",
  crps: "CRPS",
};

const fmt = (v: number | null) => (v == null ? "—" : v.toFixed(3));

const longDate = (iso: string | null): string => {
  if (!iso) return "";
  const d = new Date(`${iso}T00:00:00Z`);
  return d.toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
};

const BEAT = "font-semibold text-[#156082]";

export default function ByRunTab({
  initial,
  includeTest,
  reviewLinks,
  initialSort = "newest",
}: {
  initial: TrackRecordResponse | null;
  includeTest?: boolean;
  /** fc_run_id -> the forecast pipeline review's report id. */
  reviewLinks: Record<string, string>;
  initialSort?: "newest" | "error";
}) {
  const [track, setTrack] = useState("");
  const [hazard, setHazard] = useState("");
  const [scoreType, setScoreType] = useState("brier");
  const [sort, setSort] = useState<"newest" | "error">(initialSort);
  const [data, setData] = useState<TrackRecordResponse | null>(initial);
  const [loading, setLoading] = useState(false);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    if (!track && scoreType === "brier") {
      setData(initial);
      setFailed(false);
      return;
    }
    let live = true;
    setLoading(true);
    apiGet<TrackRecordResponse>("/performance/track_record", {
      track: track || undefined,
      score_type: scoreType,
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
  }, [track, scoreType, initial, includeTest]);

  const rows = useMemo(() => {
    const base = runRows(data?.by_run ?? [], data?.runs ?? [], hazard ? [hazard] : []);
    return sort === "error" ? sortRunsByError(base) : base;
  }, [data, hazard, sort]);

  const scoreLabel = SCORE_LABELS[scoreType];
  const alertsNote = scoreType !== "brier" ? " (yes-or-no alerts carry the Brier score only)" : "";

  const cell = (v: number | null, beat: boolean, r: RunRow) =>
    r.checked === 0 ? (
      "—"
    ) : (
      <span className={beat ? BEAT : undefined}>{fmt(v)}</span>
    );

  return (
    <section className="space-y-3 rounded-lg border border-fred-border bg-fred-surface p-4 shadow-fredCard">
      <div className="flex flex-wrap items-end gap-3">
        <h3 className="mr-auto text-base font-semibold text-fred-text">By run</h3>
        <HeaderSelect
          id="byrun-track"
          label="Track"
          value={track}
          onChange={setTrack}
          options={[
            { value: "", label: "Both" },
            { value: "1", label: "Full panel (Track 1)" },
            { value: "2", label: "Single model (Track 2)" },
          ]}
        />
        <HeaderSelect id="byrun-hazard" label="Hazard" value={hazard} onChange={setHazard} options={HAZARDS} />
        <HeaderSelect
          id="byrun-score"
          label="Score"
          value={scoreType}
          onChange={setScoreType}
          options={Object.entries(SCORE_LABELS).map(([value, label]) => ({ value, label }))}
        />
        <HeaderSelect
          id="byrun-sort"
          label="Order"
          value={sort}
          onChange={(v) => setSort(v as "newest" | "error")}
          options={[
            { value: "newest", label: "Newest first" },
            { value: "error", label: "Largest error first" },
          ]}
        />
      </div>
      <p className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-fred-muted">
        <span>Scores:</span>
        <Term term="brier">Error (Brier)</Term>
        <Term term="log_score">Log score</Term>
        <Term term="crps">CRPS</Term>
        <span>
          Lower is better. <strong className={BEAT}>Bold blue</strong> marks where Fred beat the
          comparison on the questions both scored.{alertsNote}
        </span>
      </p>
      {failed ? (
        <p className="text-sm text-amber-800">These scores could not be loaded from the API.</p>
      ) : null}
      <div className="overflow-x-auto rounded-lg border border-fred-border" aria-busy={loading}>
        <table className="w-full min-w-[720px] text-sm" data-testid="by-run-table">
          <thead className="bg-fred-bg text-left text-xs uppercase tracking-wide text-fred-muted">
            <tr>
              <th className="px-3 py-2">Forecast run</th>
              <th className="px-3 py-2">
                <span className="inline-flex items-center gap-1">
                  Fred, counts
                  <InfoTooltip
                    label={`Fred, counts (${scoreLabel})`}
                    plain="Fred's average error on forecasts of how many people, for this run. Lower is better."
                    technical={`Mean ${scoreLabel} of the simple average of the panel (the single model on Track 2) over every checked month of the run's range questions, counting each question's latest forecast only.`}
                  />
                </span>
              </th>
              <th className="px-3 py-2">
                <span className="inline-flex items-center gap-1">
                  History-based reference, counts
                  <InfoTooltip
                    label="History-based reference, counts"
                    plain="The statistical forecast built from past data, on the same run's questions where it exists (conflict deaths)."
                    technical={`Mean ${scoreLabel} of the history-based reference on the run's questions it scored. Fred is bold where its mean on those same months is lower.`}
                  />
                </span>
              </th>
              <th className="px-3 py-2">
                <span className="inline-flex items-center gap-1">
                  Fred, alerts
                  <InfoTooltip
                    label="Fred, alerts"
                    plain="Fred's average error on the yes-or-no alert forecasts of this run. Lower is better."
                    technical="Mean yes-or-no Brier score of Fred's forecast over every checked month of the run's alert questions."
                  />
                </span>
              </th>
              <th className="px-3 py-2">
                <span className="inline-flex items-center gap-1">
                  Usual level, alerts
                  <InfoTooltip
                    label="Usual level, alerts"
                    plain="What the country's own alert history would have scored on the same questions."
                    technical="Mean yes-or-no Brier score of the country's usual level on the run's alert questions. Fred is bold where its mean on the same months is lower."
                  />
                </span>
              </th>
              <th className="px-3 py-2">Checked (n)</th>
              <th className="px-3 py-2">Detail</th>
            </tr>
          </thead>
          <tbody>
            {rows.length === 0 ? (
              <tr>
                <td colSpan={7} className="px-3 py-6 text-center text-fred-muted">
                  No forecast runs yet.
                </td>
              </tr>
            ) : (
              rows.map((r) => {
                const review = reviewLinks[r.runId];
                return (
                  <tr key={r.runId} className="border-t border-fred-border">
                    <td className="px-3 py-2 font-medium text-fred-text">
                      {r.runDate ? shortMonth(r.runDate.slice(0, 7)) : r.runId}
                      {r.runDate ? (
                        <span className="block text-xs font-normal text-fred-muted">{longDate(r.runDate)}</span>
                      ) : null}
                    </td>
                    <td className="px-3 py-2">{cell(r.fredCounts, r.beatHistory, r)}</td>
                    <td className="px-3 py-2">{r.checked === 0 ? "—" : fmt(r.historyCounts)}</td>
                    <td className="px-3 py-2">{cell(r.fredAlerts, r.beatUsual, r)}</td>
                    <td className="px-3 py-2">{r.checked === 0 ? "—" : fmt(r.usualAlerts)}</td>
                    <td className="px-3 py-2">
                      {r.checked === 0 ? (
                        <span className="text-fred-muted">
                          {r.checksFrom ? `Checks from ${shortMonth(r.checksFrom)}` : "—"}
                        </span>
                      ) : (
                        r.checked
                      )}
                    </td>
                    <td className="px-3 py-2">
                      {review ? (
                        <Link
                          href={`/track-record/reports/${encodeURIComponent(review)}`}
                          className="text-fred-primary underline underline-offset-2"
                        >
                          Pipeline review
                        </Link>
                      ) : (
                        <span className="text-fred-muted">—</span>
                      )}
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
}
