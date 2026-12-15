// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// The decision box shared by the home page, the country page and the full
// report: the label (from decisionTiming, so a passed deadline reads "now"),
// the action as a question, and one line saying why the date is what it is.

import {
  decisionExplanation,
  decisionLabel,
  decisionTiming,
} from "../app/interpreter/lib";
import { hazardWord } from "../lib/plain_titles";
import { Term } from "./InfoTooltip";

/**
 * The model's action, as a question for the reader. Only the common
 * "Decide whether to X" shape is rewritten; anything else is shown as written.
 */
export function actionAsQuestion(action?: string | null): string {
  const text = String(action ?? "").trim();
  if (!text) return "";
  if (text.endsWith("?")) return text;
  const match = /^decide\s+(?:whether|if)\s+to\s+(.+?)[.!]*$/i.exec(text);
  if (match) return `Should responders ${match[1]}?`;
  return text;
}

export default function DecisionBox({
  action,
  deadlineMonth,
  leadTimeMonths,
  issuedMonth,
  hazardCode,
  compact = false,
}: {
  action?: string | null;
  deadlineMonth?: string | null;
  leadTimeMonths?: number | null;
  issuedMonth?: string | null;
  hazardCode?: string | null;
  compact?: boolean;
}) {
  const timing = decisionTiming(deadlineMonth, leadTimeMonths, issuedMonth);
  const label = decisionLabel(timing, issuedMonth);
  const explanation = decisionExplanation(timing, hazardWord(hazardCode));
  const question = actionAsQuestion(action);
  if (!label && !question) return null;
  if (compact) {
    return (
      <p className="text-sm text-fred-text" data-testid="decision-line">
        {label ? <span className="font-semibold text-fred-primary">{label}.</span> : null}{" "}
        {question}
      </p>
    );
  }
  return (
    <div
      className="rounded-md border border-[#C9DCE5] bg-[#F2F7F9] px-4 py-3"
      data-testid="decision-box"
    >
      {label ? (
        <p className="text-xs font-semibold uppercase tracking-wide text-fred-primary">
          <Term term="decision_point">{label}</Term>
        </p>
      ) : null}
      {question ? <p className="mt-1 text-sm font-medium text-fred-text">{question}</p> : null}
      {explanation ? <p className="mt-1 text-xs text-fred-muted">{explanation}</p> : null}
    </div>
  );
}
