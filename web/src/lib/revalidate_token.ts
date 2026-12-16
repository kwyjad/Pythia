// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// The /api/revalidate token check, apart from the route so it can be tested.

import { timingSafeEqual } from "node:crypto";

/** Constant-time comparison; false for any length mismatch or empty value. */
export function tokenMatches(given: string | null | undefined, expected: string | null | undefined): boolean {
  if (!given || !expected) return false;
  const a = Buffer.from(given, "utf8");
  const b = Buffer.from(expected, "utf8");
  if (a.length !== b.length) return false;
  return timingSafeEqual(a, b);
}
