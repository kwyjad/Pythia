"use client";
// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// The home page's attention map: the interpreter map, where a click opens the
// country's page.

import { useRouter } from "next/navigation";
import { useMemo } from "react";

import RiskIndexMap from "../../components/RiskIndexMap";
import { plainTitle } from "../../lib/plain_titles";
import type { InterpreterAttentionMapRow } from "../../lib/types";
import { movementColor, movementLabel, movementLegend } from "../interpreter/lib";

export default function HomeMap({
  rows,
  includeTest = false,
}: {
  rows: InterpreterAttentionMapRow[];
  includeTest?: boolean;
}) {
  const router = useRouter();
  const valuesByIso3 = useMemo(() => {
    const out: Record<string, number> = {};
    rows.forEach((row) => {
      if (row.movement != null) out[row.iso3] = row.movement;
    });
    return out;
  }, [rows]);
  // The measure each country is coloured by, for the hover box.
  const measureByIso3 = useMemo(() => {
    const out: Record<string, string> = {};
    rows.forEach((row) => {
      if (row.movement != null && row.hazard_code && row.metric) {
        out[row.iso3.toUpperCase()] = plainTitle(row.hazard_code, row.metric);
      }
    });
    return out;
  }, [rows]);
  const legend = useMemo(() => movementLegend(), []);
  return (
    <RiskIndexMap
      riskRows={[]}
      countriesRows={[]}
      view="PA_EIV"
      valuesByIso3={valuesByIso3}
      colorFor={movementColor}
      valueLabelFor={movementLabel}
      measureLabel={(iso3) => measureByIso3[iso3]}
      legendItems={legend}
      onCountryClick={(iso3) =>
        router.push(
          `/countries/${encodeURIComponent(iso3)}${includeTest ? "?include_test=true" : ""}`
        )
      }
      showRcOverlay={false}
      heightClassName="h-[260px] sm:h-[300px]"
    />
  );
}
