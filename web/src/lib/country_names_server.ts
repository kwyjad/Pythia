// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// Server-only: ISO3 -> country name from resolver/data/countries.csv, for
// page titles. Missing file = empty map (the title falls back to the code).

import { readFile } from "node:fs/promises";
import path from "node:path";

let cache: Map<string, string> | null = null;

function parseCsvLine(line: string): string[] {
  const out: string[] = [];
  let cur = "";
  let inQuotes = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        cur += '"';
        i++;
      } else {
        inQuotes = !inQuotes;
      }
      continue;
    }
    if (ch === "," && !inQuotes) {
      out.push(cur);
      cur = "";
      continue;
    }
    cur += ch;
  }
  out.push(cur);
  return out.map((v) => v.trim());
}

export async function countryName(iso3: string): Promise<string | null> {
  if (!cache) {
    const map = new Map<string, string>();
    for (const p of [
      path.join(process.cwd(), "..", "resolver", "data", "countries.csv"),
      path.join(process.cwd(), "resolver", "data", "countries.csv"),
    ]) {
      try {
        const lines = (await readFile(p, "utf-8")).replace(/^﻿/, "").split(/\r?\n/).filter((l) => l.trim());
        const header = parseCsvLine(lines[0]).map((h) => h.toLowerCase());
        const isoIdx = header.indexOf("iso3");
        const nameIdx = header.indexOf("country_name");
        if (isoIdx === -1 || nameIdx === -1) continue;
        for (const line of lines.slice(1)) {
          const cols = parseCsvLine(line);
          const code = (cols[isoIdx] ?? "").toUpperCase();
          if (code) map.set(code, cols[nameIdx] ?? "");
        }
        break;
      } catch {
        // try the next candidate
      }
    }
    cache = map;
  }
  return cache.get(String(iso3 ?? "").toUpperCase()) || null;
}
