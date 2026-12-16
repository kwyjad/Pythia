// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// Plain text with a tooltip on the first mention of a term a newcomer may
// not know: IPC, FEWS NET and "crisis-level hunger" (which is IPC Phase 3
// or worse). Used on the home, country and question pages. Never inside a
// link: a tooltip trigger is a button, and a button inside a link is
// invalid markup; next to a link, use <InfoTooltip term="ipc" />.

import type { ReactNode } from "react";

import type { GlossaryKey } from "../lib/public_names";
import { Term } from "./InfoTooltip";

/** The phrases wrapped, longest first so "FEWS NET" wins over a shorter match. */
export const GLOSSARY_PHRASES: { phrase: string; term: GlossaryKey }[] = [
  { phrase: "crisis-level hunger", term: "ipc" },
  { phrase: "FEWS NET", term: "fews_net" },
  { phrase: "IPC", term: "ipc" },
];

/** Whether a plain string mentions any of the phrases above. */
export function mentionsGlossaryPhrase(text: string | null | undefined): boolean {
  const t = String(text ?? "");
  return GLOSSARY_PHRASES.some((p) => t.includes(p.phrase));
}

/**
 * Split ``text`` at the first mention of each term and wrap that mention in
 * <Term>. Later mentions stay plain, and "crisis-level hunger" and "IPC"
 * share one tooltip, so only whichever comes first is wrapped. A phrase
 * counts only at a word boundary: "IPC" inside "IPCC" is left alone.
 */
export function withGlossaryTerms(text: string): ReactNode {
  const candidates: { start: number; end: number; term: GlossaryKey }[] = [];
  for (const { phrase, term } of GLOSSARY_PHRASES) {
    const re = new RegExp(`(^|[^A-Za-z])(${phrase})(?![A-Za-z])`);
    const m = re.exec(text);
    if (!m) continue;
    const start = m.index + m[1].length;
    candidates.push({ start, end: start + phrase.length, term });
  }
  candidates.sort((a, b) => a.start - b.start);
  const hits: typeof candidates = [];
  for (const c of candidates) {
    if (hits.some((h) => h.term === c.term || (c.start < h.end && c.end > h.start))) continue;
    hits.push(c);
  }
  if (!hits.length) return text;
  const out: ReactNode[] = [];
  let pos = 0;
  hits.forEach((h, i) => {
    if (h.start > pos) out.push(text.slice(pos, h.start));
    out.push(
      <Term key={`${h.term}-${i}`} term={h.term}>
        {text.slice(h.start, h.end)}
      </Term>,
    );
    pos = h.end;
  });
  if (pos < text.length) out.push(text.slice(pos));
  return <>{out}</>;
}

export default function GlossaryText({ text }: { text: string }) {
  return <>{withGlossaryTerms(text)}</>;
}
