// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// One cell per month, from two months before the forecast run to the end of
// the forecast window, marking today, the expected peak and the decision
// point. Pure: every month comes from the caller.

import {
  addMonths,
  shortMonth,
  ymIndex,
} from "../app/interpreter/lib";

export type TimelineMarks = {
  runMonth: string;
  windowLast: string;
  todayMonth?: string | null;
  peakMonth?: string | null;
  decisionMonth?: string | null;
  decisionPassed?: boolean;
};

export function timelineMonths(runMonth: string, windowLast: string): string[] {
  const start = ymIndex(addMonths(runMonth, -2));
  const end = ymIndex(windowLast);
  if (start == null || end == null || end < start || end - start > 24) return [];
  const out: string[] = [];
  for (let i = 0; i <= end - start; i += 1) out.push(addMonths(addMonths(runMonth, -2), i) as string);
  return out;
}

export function TimelineLegend() {
  return (
    <div className="flex flex-wrap items-center gap-4 text-xs text-fred-muted" data-testid="timeline-legend">
      <span className="inline-flex items-center gap-1">
        <span className="inline-block h-3 w-4 rounded-sm border-2 border-fred-text bg-white" /> Today
      </span>
      <span className="inline-flex items-center gap-1">
        <span className="inline-block h-3 w-4 rounded-sm bg-[#80350E]" /> Expected peak
      </span>
      <span className="inline-flex items-center gap-1">
        <span className="inline-block h-3 w-4 rounded-sm border-2 border-[#156082] bg-white" /> Decision point
      </span>
      <span className="inline-flex items-center gap-1">
        <span className="inline-block h-3 w-4 rounded-sm border-2 border-dashed border-[#156082] bg-white" />
        Decision point already passed
      </span>
    </div>
  );
}

export default function MiniTimeline(props: TimelineMarks) {
  const months = timelineMonths(props.runMonth, props.windowLast);
  if (!months.length) return null;
  return (
    <ol className="flex gap-1" aria-label="Forecast timeline" data-testid="mini-timeline">
      {months.map((ym) => {
        const isPeak = props.peakMonth === ym;
        const isToday = props.todayMonth === ym;
        const isDecision = props.decisionMonth === ym;
        const border = isDecision
          ? `border-2 border-[#156082] ${props.decisionPassed ? "border-dashed" : ""}`
          : isToday
            ? "border-2 border-fred-text"
            : "border border-fred-border";
        const fill = isPeak ? "bg-[#80350E] text-white" : "bg-white text-fred-muted";
        const notes = [
          isToday ? "today" : null,
          isPeak ? "expected peak" : null,
          isDecision ? (props.decisionPassed ? "decision point, passed" : "decision point") : null,
        ].filter(Boolean);
        return (
          <li
            key={ym}
            className={`flex h-7 min-w-0 flex-1 items-center justify-center rounded-sm text-[10px] ${border} ${fill}`}
            title={notes.length ? `${ym}: ${notes.join(", ")}` : ym}
            data-month={ym}
            data-marks={notes.join(",")}
          >
            {shortMonth(ym)}
          </li>
        );
      })}
    </ol>
  );
}
