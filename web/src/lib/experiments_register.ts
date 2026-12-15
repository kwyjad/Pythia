// Pythia
// Copyright (c) 2025 Kevin Wyjad
// Licensed under the Pythia Non-Commercial Public License v1.0.
// See the LICENSE file in the project root for details.

import { readFile } from "node:fs/promises";
import path from "node:path";

/**
 * The experiments register (docs/experiments_register.yml), read for the
 * How it works / Experiments page and the "tests running now" count.
 *
 * The dashboard carries no YAML library, so this is a narrow reader for the
 * shape the register is written in: `experiments:` is a list of entries
 * opened by `  - id:`, each field sits at four spaces, a field is a plain or
 * quoted scalar (which may run on to deeper-indented lines), a block scalar
 * (`|`, `>-`), an inline map (`{a: b, c: "d, e"}`) or a block map one level
 * deep (`stopping_rule:`). Anything it cannot read is left out of the entry,
 * never guessed.
 */

export type RegisterValue = string | number | boolean | null | RegisterValue[] | RegisterMap;
export interface RegisterMap {
  [key: string]: RegisterValue;
}

export type ExperimentStatus = "planned" | "running" | "decide" | "decided" | "abandoned";

export interface Experiment {
  id: string;
  title: string;
  status: string;
  hypothesis: string | null;
  comparison: string | null;
  scope: RegisterMap;
  minPerArm: number | null;
  reviewBy: string | null;
  stoppingNote: string | null;
  proposed: boolean;
  watch: boolean;
  decisionDate: string | null;
  decisionOutcome: string | null;
}

/** Statuses shown by default: work that is live or waiting on a decision. */
export const ACTIVE_STATUSES = new Set(["running", "decide", "planned"]);
/** Statuses behind "Show finished experiments". */
export const FINISHED_STATUSES = new Set(["decided", "abandoned"]);

export const STATUS_LABELS: Record<string, string> = {
  running: "Running",
  decide: "Awaiting a decision",
  planned: "Starting soon",
  decided: "Decided",
  abandoned: "Abandoned",
};

function unquote(raw: string): string {
  const s = raw.trim();
  if (s.length >= 2 && ((s[0] === '"' && s.endsWith('"')) || (s[0] === "'" && s.endsWith("'")))) {
    const inner = s.slice(1, -1);
    return s[0] === '"' ? inner.replace(/\\"/g, '"').replace(/\\\\/g, "\\") : inner.replace(/''/g, "'");
  }
  return s;
}

function stripComment(raw: string): string {
  // A " #" outside quotes starts a comment.
  let quote: string | null = null;
  for (let i = 0; i < raw.length; i += 1) {
    const ch = raw[i];
    if (quote) {
      if (ch === quote) quote = null;
    } else if (ch === '"' || ch === "'") {
      quote = ch;
    } else if (ch === "#" && (i === 0 || raw[i - 1] === " ")) {
      return raw.slice(0, i).trimEnd();
    }
  }
  return raw;
}

/** Split at top-level commas, respecting quotes and brackets. */
function splitTopLevel(body: string): string[] {
  const parts: string[] = [];
  let depth = 0;
  let quote: string | null = null;
  let cur = "";
  for (const ch of body) {
    if (quote) {
      cur += ch;
      if (ch === quote) quote = null;
      continue;
    }
    if (ch === '"' || ch === "'") {
      quote = ch;
      cur += ch;
    } else if (ch === "{" || ch === "[") {
      depth += 1;
      cur += ch;
    } else if (ch === "}" || ch === "]") {
      depth -= 1;
      cur += ch;
    } else if (ch === "," && depth === 0) {
      parts.push(cur);
      cur = "";
    } else {
      cur += ch;
    }
  }
  if (cur.trim()) parts.push(cur);
  return parts.map((p) => p.trim()).filter((p) => p.length > 0);
}

export function parseScalar(raw: string): RegisterValue {
  const s = raw.trim();
  if (s.startsWith("{") && s.endsWith("}")) return parseFlowMap(s);
  if (s.startsWith("[") && s.endsWith("]")) {
    return splitTopLevel(s.slice(1, -1)).map(parseScalar);
  }
  if (s === "null" || s === "~" || s === "") return null;
  if (s === "true") return true;
  if (s === "false") return false;
  if (/^-?\d+(\.\d+)?$/.test(s)) return Number(s);
  return unquote(s);
}

export function parseFlowMap(raw: string): RegisterMap {
  const out: RegisterMap = {};
  const body = raw.trim().replace(/^\{/, "").replace(/\}$/, "");
  for (const part of splitTopLevel(body)) {
    const idx = part.indexOf(":");
    if (idx < 0) continue;
    out[part.slice(0, idx).trim()] = parseScalar(part.slice(idx + 1));
  }
  return out;
}

const indentOf = (line: string) => line.length - line.trimStart().length;

/**
 * Read the fields of one entry. `lines` are the entry's lines with the
 * opening "  - " replaced by four spaces, so every field sits at `indent`.
 */
function parseBlock(lines: string[], indent: number): RegisterMap {
  const out: RegisterMap = {};
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim() || line.trim().startsWith("#") || indentOf(line) !== indent) {
      i += 1;
      continue;
    }
    const text = line.trim();
    const idx = text.indexOf(":");
    if (idx < 0) {
      i += 1;
      continue;
    }
    const key = text.slice(0, idx).trim();
    const rest = stripComment(text.slice(idx + 1)).trim();
    // Collect the deeper-indented lines that belong to this field.
    const child: string[] = [];
    let j = i + 1;
    while (j < lines.length && (!lines[j].trim() || indentOf(lines[j]) > indent)) {
      child.push(lines[j]);
      j += 1;
    }
    while (child.length && !child[child.length - 1].trim()) child.pop();
    if (rest === "|" || rest === "|-" || rest === ">" || rest === ">-") {
      const childIndent = Math.min(...child.filter((l) => l.trim()).map(indentOf));
      const texts = child.map((l) => (l.trim() ? l.slice(childIndent) : ""));
      out[key] = rest.startsWith("|")
        ? texts.join("\n").trim()
        : texts.join(" ").replace(/\s+/g, " ").trim();
    } else if (rest === "") {
      const nonEmpty = child.filter((l) => l.trim());
      if (nonEmpty.length) {
        out[key] = parseBlock(child, Math.min(...nonEmpty.map(indentOf)));
      } else {
        out[key] = null;
      }
    } else {
      // A plain or quoted scalar may run on to deeper lines.
      const joined = [rest, ...child.map((l) => l.trim()).filter(Boolean)].join(" ");
      out[key] = parseScalar(joined);
    }
    i = j;
  }
  return out;
}

const asString = (v: RegisterValue | undefined): string | null =>
  typeof v === "string" ? v : typeof v === "number" ? String(v) : null;
const asMap = (v: RegisterValue | undefined): RegisterMap =>
  v && typeof v === "object" && !Array.isArray(v) ? (v as RegisterMap) : {};

/** The experiments in the register's text, in file order. */
export function parseRegister(text: string): Experiment[] {
  const lines = text.split(/\r?\n/);
  const start = lines.findIndex((l) => /^experiments:\s*$/.test(l));
  if (start < 0) return [];
  const entries: string[][] = [];
  let cur: string[] | null = null;
  for (let i = start + 1; i < lines.length; i += 1) {
    const line = lines[i];
    if (/^\S/.test(line) && !line.startsWith("#")) break; // next top-level key
    if (/^  - /.test(line)) {
      cur = [`    ${line.slice(4)}`];
      entries.push(cur);
    } else if (cur) {
      cur.push(line);
    }
  }
  const out: Experiment[] = [];
  for (const entry of entries) {
    const m = parseBlock(entry, 4);
    const id = asString(m.id);
    if (!id) continue;
    const stop = asMap(m.stopping_rule);
    const decision = asMap(m.decision);
    const minN = stop.min_n_per_arm;
    out.push({
      id,
      title: asString(m.title) ?? id,
      status: asString(m.status) ?? "unknown",
      hypothesis: asString(m.hypothesis),
      comparison: asString(m.comparison),
      scope: asMap(m.scope),
      minPerArm: typeof minN === "number" ? minN : null,
      reviewBy: asString(stop.review_by),
      stoppingNote: asString(stop.note),
      proposed: stop.proposed === true,
      watch: stop.watch === true,
      decisionDate: asString(decision.date),
      decisionOutcome: asString(decision.outcome),
    });
  }
  return out;
}

/** How many experiments are running now (status running or decide). */
export function countRunning(experiments: Experiment[]): number {
  return experiments.filter((e) => e.status === "running" || e.status === "decide").length;
}

/** Scope in words: "Conflict deaths, ensemble track". */
export function scopeInWords(scope: RegisterMap): string {
  const parts: string[] = [];
  const hazard = asString(scope.hazard);
  const metric = asString(scope.metric);
  const track = scope.track;
  const HAZARD: Record<string, string> = {
    ACE: "Conflict",
    DR: "Drought",
    FL: "Floods",
    TC: "Cyclones",
    all: "All hazards",
  };
  const METRIC: Record<string, string> = {
    FATALITIES: "deaths",
    PA: "people affected or displaced",
    PHASE3PLUS_IN_NEED: "people in crisis-level hunger",
    EVENT_OCCURRENCE: "alerts",
  };
  if (hazard) parts.push(HAZARD[hazard] ?? hazard);
  if (metric && metric !== "all") parts.push(METRIC[metric] ?? metric);
  const head = parts.join(" ").trim();
  let trackText = "";
  if (track === 1 || track === "1") trackText = "ensemble track";
  else if (track === 2 || track === "2") trackText = "single-model track";
  else if (track === "both") trackText = "both tracks";
  return [head, trackText].filter(Boolean).join(", ");
}

/** Read docs/experiments_register.yml; [] when it cannot be read. */
export async function loadRegister(): Promise<{ experiments: Experiment[]; ok: boolean }> {
  const candidates = [
    path.join(process.cwd(), "..", "docs", "experiments_register.yml"),
    path.join(process.cwd(), "docs", "experiments_register.yml"),
  ];
  for (const p of candidates) {
    try {
      const text = await readFile(p, "utf-8");
      return { experiments: parseRegister(text), ok: true };
    } catch {
      // keep trying
    }
  }
  return { experiments: [], ok: false };
}
