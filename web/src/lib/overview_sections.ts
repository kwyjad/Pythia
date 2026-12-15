// Pythia
// Copyright (c) 2025 Kevin Wyjad
// Licensed under the Pythia Non-Commercial Public License v1.0.
// See the LICENSE file in the project root for details.

import { readFile } from "node:fs/promises";
import path from "node:path";

/**
 * Pieces of docs/fred_overview.md that the How it works page renders, so the
 * page stays in step with the document: the monthly cycle, the "what gets
 * forecast and how it is graded" table and "What Fred cannot see yet", all
 * from the "Fred in brief" section. Each reader returns null (or []) when
 * the document has changed shape, and the page then falls back or leaves the
 * block out; it never invents text.
 */

/** Read the current docs/fred_overview.md; null when it cannot be read. */
export async function loadCurrentOverview(): Promise<string | null> {
  const candidates = [
    path.join(process.cwd(), "..", "docs", "fred_overview.md"),
    path.join(process.cwd(), "docs", "fred_overview.md"),
  ];
  for (const p of candidates) {
    try {
      return await readFile(p, "utf-8");
    } catch {
      // keep trying
    }
  }
  return null;
}

/** The body of a `###` subsection (heading text matched exactly, trimmed),
 *  up to the next `##` or `###` heading. */
export function subsection(md: string, heading: string): string | null {
  const lines = md.split(/\r?\n/);
  const start = lines.findIndex((l) => /^###\s/.test(l) && l.replace(/^###\s+/, "").trim() === heading);
  if (start < 0) return null;
  let end = lines.length;
  for (let i = start + 1; i < lines.length; i += 1) {
    if (/^#{2,3}\s/.test(lines[i])) {
      end = i;
      break;
    }
  }
  return lines.slice(start + 1, end).join("\n").trim();
}

/** Drop "(Section 3)", "(Sections 2, 7 and 8)", "(Sections 3 to 5)". */
export function stripSectionRefs(text: string): string {
  return text
    .replace(/\s*\((?:see\s+)?Sections?\s+[^)]*\)/gi, "")
    .replace(/\s+([.,;])/g, "$1")
    .trim();
}

/** Remove Markdown bold/italic markers. */
export function plainText(text: string): string {
  return text.replace(/\*\*(.+?)\*\*/g, "$1").replace(/(^|\s)\*(.+?)\*/g, "$1$2").trim();
}

export interface CycleItem {
  label: string;
  text: string;
}

/** The numbered items of "The monthly cycle": bold label, then the text. */
export function parseCycle(md: string): CycleItem[] {
  const body = subsection(md, "The monthly cycle");
  if (!body) return [];
  const out: CycleItem[] = [];
  for (const line of body.split(/\r?\n/)) {
    const m = /^\d+\.\s+\*\*(.+?)\*\*\s*(.*)$/.exec(line.trim());
    if (!m) continue;
    out.push({ label: m[1].replace(/[.:]\s*$/, "").trim(), text: stripSectionRefs(plainText(m[2])) });
  }
  return out;
}

/** A Markdown pipe table as header plus rows of cell text. */
export function parseTable(body: string): { header: string[]; rows: string[][] } | null {
  const lines = body
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.startsWith("|"));
  if (lines.length < 3) return null;
  const cells = (l: string) =>
    l
      .replace(/^\|/, "")
      .replace(/\|$/, "")
      .split("|")
      .map((c) => plainText(c.trim()));
  const header = cells(lines[0]);
  if (!/^[\s|:-]+$/.test(lines[1])) return null;
  const rows = lines.slice(2).map(cells).filter((r) => r.some((c) => c));
  return { header, rows };
}

export interface ForecastRow {
  forecast: string;
  question: string;
  checkedAgainst: string;
}

/** "What gets forecast and how it is graded", as Forecast / The question /
 *  Checked against. Columns are found by header name, so a reordered table
 *  still reads; a table missing a needed column gives []. */
export function parseForecastTable(md: string): ForecastRow[] {
  const body = subsection(md, "What gets forecast and how it is graded");
  if (!body) return [];
  const table = parseTable(body);
  if (!table) return [];
  const find = (re: RegExp) => table.header.findIndex((h) => re.test(h));
  const q = find(/^question$/i);
  const asked = find(/asked/i);
  const graded = find(/grade/i);
  if (q < 0 || asked < 0 || graded < 0) return [];
  return table.rows.map((r) => ({
    forecast: r[q] ?? "",
    question: r[asked] ?? "",
    checkedAgainst: r[graded] ?? "",
  }));
}

/** The body of "What Fred cannot see yet" as Markdown, or null. */
export function limitsMarkdown(md: string): string | null {
  return subsection(md, "What Fred cannot see yet");
}

/** How many experiments "Fred in brief" lists under "Experiments running
 *  now" (one table row each). The overview counts an experiment once; the
 *  register (docs/experiments_register.yml) counts every comparison it
 *  judges, several per experiment, so pages that show both say which is
 *  which (Dec 2026 post-redesign review). Null when the table is absent. */
export function countOverviewExperiments(md: string): number | null {
  const body = subsection(md, "Experiments running now");
  if (!body) return null;
  const table = parseTable(body);
  return table ? table.rows.length : null;
}

/** "17 experiments, 68 registered comparisons": the overview's unit first,
 *  the register's beside it, either alone when the other is unknown. */
export function experimentsFigure(experiments: number | null, comparisons: number | null): string | null {
  const e = experiments != null ? `${experiments} experiment${experiments === 1 ? "" : "s"}` : null;
  const c = comparisons != null ? `${comparisons} registered comparison${comparisons === 1 ? "" : "s"}` : null;
  if (e && c) return `${e}, ${c}`;
  return e ?? c;
}
