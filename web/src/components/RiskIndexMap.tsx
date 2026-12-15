"use client";
import { memo, useEffect, useMemo, useRef, useState } from "react";
import { withDisplacementNote } from "../lib/conflict_displacement";

import { classifyJenks, jenksBreaks } from "../lib/jenks";
import type { CountriesRow, RiskIndexRow, RiskView } from "../lib/types";

type RiskIndexMapProps = {
  riskRows: RiskIndexRow[];
  countriesRows: CountriesRow[];
  view: RiskView;
  heightClassName?: string;
  // --- Optional injected-value mode (interpreter attention map etc.) ---
  // All optional so every existing call site is untouched. When provided:
  // valuesByIso3 overrides the riskRows-derived values; colorFor overrides
  // the Jenks/binary color fork; valueLabelFor overrides the tooltip value
  // formatting; legendItems replaces the built-in legend; onCountryClick
  // adds a click handler (cursor: pointer); showRcOverlay=false suppresses
  // the RC circles.
  valuesByIso3?: Record<string, number>;
  colorFor?: (value: number) => string;
  valueLabelFor?: (value: number) => string;
  legendItems?: Array<{ label: string; color: string }>;
  onCountryClick?: (iso3: string) => void;
  showRcOverlay?: boolean;
  // Countries whose conflict displacement is not forecast (no ACE/PA
  // question); their tooltip says so rather than reading as no risk.
  displacementNotForecast?: Set<string>;
  // What the colour measures, in plain words, for the hover box ("People in
  // crisis-level hunger"); a function when it differs by country (the
  // attention map shows each country's largest movement).
  measureLabel?: string | ((iso3: string) => string | null | undefined);
};

/** The grey every map gives a country with no forecast in view. */
export const NOT_FORECAST_LEGEND = {
  label: "Not forecast this month",
  color: "var(--risk-map-no-questions)",
} as const;

/** A legend with the grey "Not forecast this month" entry last, so a reader
 *  never takes grey for normal (Dec 2026 post-redesign review). */
export function withNotForecastEntry(
  items: Array<{ label: string; color: string }>
): Array<{ label: string; color: string }> {
  const has = items.some(
    (i) => i.color === NOT_FORECAST_LEGEND.color || i.label === NOT_FORECAST_LEGEND.label
  );
  return has ? items : [...items, { ...NOT_FORECAST_LEGEND }];
}

/** The hover box's one line: "Sudan · People in crisis-level hunger · 1.4×
 *  usual level". */
export function hoverText(country: string, measure: string | null | undefined, value: string): string {
  return [country, measure, value].filter((x) => x && String(x).trim()).join(" · ");
}

const SENTINEL_ISO3 = ["AFG", "AUS"] as const;

type DebugSample = {
  dLen: number;
  fillAttr: string | null;
  styleAttr: string | null;
  computedFill: string;
  computedOpacity: string;
  computedDisplay: string;
};

type FetchDiagnostics = {
  fetchUrl: string;
  fetchOk: boolean | null;
  fetchStatus: number | null;
  fetchContentType: string | null;
  fetchBytes: number | null;
  fetchError: string | null;
};

type BBoxDiagnostics = {
  x: number;
  y: number;
  width: number;
  height: number;
  maxX: number;
  maxY: number;
};

type SamplePathBboxStats = {
  count: number;
  wMin: number | null;
  wP50: number | null;
  wP90: number | null;
  wMax: number | null;
  hMin: number | null;
  hP50: number | null;
  hP90: number | null;
  hMax: number | null;
  tinyCount: number;
};

type SampleComputedStyle = {
  computedFill: string;
  computedStroke: string;
  computedOpacity: string;
  computedDisplay: string;
  computedVisibility: string;
};

type SentinelSvgCenter = {
  found: boolean;
  cx: number | null;
  cy: number | null;
  w: number | null;
  h: number | null;
};

type DebugInfo = {
  svgLoaded: boolean;
  originalViewBox: string | null;
  finalViewBox: string | null;
  preserveAspectRatio: string | null;
  widthAttr: string | null;
  heightAttr: string | null;
  taggedNodes: number;
  targetPaths: number;
  svgHasPathsWithD: boolean;
  firstIso3: string | null;
  requestedHeightClassName: string | null;
  medianBboxWidth: number | null;
  medianBboxHeight: number | null;
  firstPathSample: DebugSample | null;
  samplePathBboxStats: SamplePathBboxStats | null;
  sampleComputedStyle: SampleComputedStyle | null;
  sentinelSvgCenters: Record<string, SentinelSvgCenter>;
  lastApplyStatus: string;
  contentBBox: BBoxDiagnostics | null;
  coverageW: number | null;
  coverageH: number | null;
  autoFitApplied: boolean;
  autoFitViewBox: string | null;
  palette: Record<string, string>;
  svgNodeVersion: number;
  domReplaceCount: number;
  svgIsConnected: boolean;
  containerClientRect: { w: number; h: number } | null;
  svgClientRect: { w: number; h: number } | null;
  svgComputed: { display: string; visibility: string; opacity: string } | null;
  ancestorOpacityProduct: number | null;
  matchCounts: {
    riskRows: number;
    valueByIso3: number;
    iso3Elements: number;
    matchedIso3: number;
    unmatchedIso3: number;
  };
};

const eivFormatter = new Intl.NumberFormat(undefined, {
  maximumFractionDigits: 0,
});

const parseViewBox = (viewBox: string | null) => {
  if (!viewBox) return null;
  const parts = viewBox
    .trim()
    .split(/[\s,]+/)
    .map((value) => Number(value));
  if (parts.length !== 4 || parts.some((value) => Number.isNaN(value))) {
    return null;
  }
  const [vbX, vbY, vbW, vbH] = parts;
  return { vbX, vbY, vbW, vbH };
};

const SvgMarkup = memo(function SvgMarkup({ svgText }: { svgText: string }) {
  const html = useMemo(() => ({ __html: svgText }), [svgText]);
  return (
    <div
      aria-label="Forecast index world map"
      className="h-full w-full [&_svg]:h-full [&_svg]:w-full"
      dangerouslySetInnerHTML={html}
    />
  );
});

export type TooltipStyle = {
  left?: number;
  right?: number;
  top?: number;
  bottom?: number;
};

/**
 * Where the hover box goes for a pointer at (x, y) in a w x h map. It opens
 * away from the nearest edges: to the left of the pointer in the right half,
 * above it in the lower half. The legend sits in the bottom-right corner, so
 * a box opening down and right from there covered it (Dec 2026 review); now a
 * box near the legend always opens up and to the left, clear of it.
 */
export function tooltipPlacement(x: number, y: number, w: number, h: number, gap = 12): TooltipStyle {
  const style: TooltipStyle = {};
  if (x > w / 2) style.right = Math.max(0, w - x + gap);
  else style.left = Math.max(0, x + gap);
  if (y > h / 2) style.bottom = Math.max(0, h - y + gap);
  else style.top = Math.max(0, y + gap);
  return style;
}

export default function RiskIndexMap({
  riskRows,
  countriesRows,
  view,
  heightClassName,
  valuesByIso3,
  colorFor,
  valueLabelFor,
  legendItems,
  onCountryClick,
  showRcOverlay = true,
  displacementNotForecast,
  measureLabel,
}: RiskIndexMapProps) {
  const [svgText, setSvgText] = useState<string>("");
  const [svgWarnings, setSvgWarnings] = useState<string[]>([]);
  const [debugInfo, setDebugInfo] = useState<DebugInfo | null>(null);
  const [fetchDiagnostics, setFetchDiagnostics] = useState<FetchDiagnostics>({
    fetchUrl: "/maps/world.svg",
    fetchOk: null,
    fetchStatus: null,
    fetchContentType: null,
    fetchBytes: null,
    fetchError: null,
  });
  const [tooltip, setTooltip] = useState<{
    style: TooltipStyle;
    title: string;
    value: string;
  } | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const svgHostRef = useRef<HTMLDivElement | null>(null);
  const svgNodeRef = useRef<SVGSVGElement | null>(null);
  const domReplaceCountRef = useRef<number>(0);
  const svgNodeVersionRef = useRef<number>(0);
  const resolvedHeightClassName = heightClassName ?? "h-[360px]";
  const perCapitaDigits =
    view === "FATALITIES_PC" ? 5 : view === "EVENT_OCCURRENCE" ? 1 : 2;
  const perCapitaFormatter = useMemo(
    () =>
      new Intl.NumberFormat(undefined, {
        style: "percent",
        minimumFractionDigits: perCapitaDigits,
        maximumFractionDigits: perCapitaDigits,
      }),
    [perCapitaDigits]
  );
  const [debugEnabled] = useState<boolean>(() => {
    if (typeof window === "undefined") return false;
    const debugQuery =
      new URLSearchParams(window.location.search).get("debug_map") === "1";
    const stored = window.localStorage.getItem("pythia_debug_map_deep");
    const legacy = window.localStorage.getItem("pythia_debug_map");
    return debugQuery || stored === "1" || legacy === "1";
  });

  useEffect(() => {
    let active = true;
    fetch("/maps/world.svg")
      .then(async (res) => {
        const contentType = res.headers.get("content-type");
        const text = await res.text();
        return {
          ok: res.ok,
          status: res.status,
          contentType,
          text,
        };
      })
      .then((data) => {
        if (!active) return;
        setFetchDiagnostics({
          fetchUrl: "/maps/world.svg",
          fetchOk: data.ok,
          fetchStatus: data.status,
          fetchContentType: data.contentType,
          fetchBytes: data.text.length,
          fetchError: data.ok ? null : "HTTP error",
        });
        setSvgText(data.text);
      })
      .catch((error) => {
        console.warn("Failed to load world map:", error);
        if (!active) return;
        setFetchDiagnostics({
          fetchUrl: "/maps/world.svg",
          fetchOk: false,
          fetchStatus: null,
          fetchContentType: null,
          fetchBytes: null,
          fetchError: error instanceof Error ? error.message : "unknown error",
        });
      });
    return () => {
      active = false;
    };
  }, []);

  const isBinary = view === "EVENT_OCCURRENCE";
  const isPerCapita =
    view === "PA_PC" || view === "FATALITIES_PC" || view === "PHASE3PLUS_PC" || isBinary;

  const inCountryListIso3 = useMemo(() => {
    const set = new Set<string>();
    countriesRows.forEach((row) => {
      const iso3 = (row.iso3 ?? "").toUpperCase();
      if (iso3) {
        set.add(iso3);
      }
    });
    return set;
  }, [countriesRows]);

  const rcByIso3 = useMemo(() => {
    const map = new Map<string, number>();
    countriesRows.forEach((row) => {
      const iso3 = (row.iso3 ?? "").toUpperCase();
      const level = row.highest_rc_level;
      if (iso3 && (level === 1 || level === 2 || level === 3)) {
        map.set(iso3, level);
      }
    });
    return map;
  }, [countriesRows]);

  const valueByIso3 = useMemo(() => {
    const map = new Map<string, number>();
    if (valuesByIso3) {
      Object.entries(valuesByIso3).forEach(([iso3, value]) => {
        const key = (iso3 ?? "").toUpperCase();
        if (key && typeof value === "number" && Number.isFinite(value)) {
          map.set(key, value);
        }
      });
      return map;
    }
    riskRows.forEach((row) => {
      const iso3 = (row.iso3 ?? "").toUpperCase();
      const value = isPerCapita ? row.total_pc : row.total;
      if (iso3 && typeof value === "number" && Number.isFinite(value)) {
        map.set(iso3, value);
      }
    });
    return map;
  }, [riskRows, isPerCapita, valuesByIso3]);

  const values = useMemo(
    () => Array.from(valueByIso3.values()).filter((value) => Number.isFinite(value)),
    [valueByIso3]
  );

  const breaks = useMemo(() => jenksBreaks(values, 5), [values]);

  useEffect(() => {
    const css = getComputedStyle(document.documentElement);
    const palette = {
      c1: css.getPropertyValue("--risk-map-c1").trim() || "#7fd3dd",
      c2: css.getPropertyValue("--risk-map-c2").trim() || "#4bb5c4",
      c3: css.getPropertyValue("--risk-map-c3").trim() || "#1e92a3",
      c4: css.getPropertyValue("--risk-map-c4").trim() || "#0f7183",
      c5: css.getPropertyValue("--risk-map-c5").trim() || "#0b5563",
      noEiv: css.getPropertyValue("--risk-map-no-eiv").trim() || "#6b7280",
      noQ: css.getPropertyValue("--risk-map-no-questions").trim() || "#cbd5f5",
      triagedNoForecast:
        css.getPropertyValue("--risk-map-no-eiv").trim() || "#6b7280",
      notTriaged:
        css.getPropertyValue("--risk-map-no-questions").trim() || "#cbd5f5",
    };
    if (!svgText) {
      setTooltip(null);
      setSvgWarnings([]);
      const emptySentinelCenters = Object.fromEntries(
        SENTINEL_ISO3.map((iso3) => [
          iso3,
          {
            found: false,
            cx: null,
            cy: null,
            w: null,
            h: null,
          },
        ])
      );
      setDebugInfo({
        svgLoaded: false,
        originalViewBox: null,
        finalViewBox: null,
        preserveAspectRatio: null,
        widthAttr: null,
        heightAttr: null,
        taggedNodes: 0,
        targetPaths: 0,
        svgHasPathsWithD: false,
        firstIso3: null,
        requestedHeightClassName: resolvedHeightClassName,
        medianBboxWidth: null,
        medianBboxHeight: null,
        firstPathSample: null,
        samplePathBboxStats: null,
        sampleComputedStyle: null,
        sentinelSvgCenters: emptySentinelCenters,
        lastApplyStatus: "no svg",
        contentBBox: null,
        coverageW: null,
        coverageH: null,
        autoFitApplied: false,
        autoFitViewBox: null,
        palette,
        svgNodeVersion: svgNodeVersionRef.current,
        domReplaceCount: domReplaceCountRef.current,
        svgIsConnected: false,
        containerClientRect: null,
        svgClientRect: null,
        svgComputed: null,
        ancestorOpacityProduct: null,
        matchCounts: {
          riskRows: riskRows.length,
          valueByIso3: valueByIso3.size,
          iso3Elements: 0,
          matchedIso3: 0,
          unmatchedIso3: 0,
        },
      });
      return;
    }
    const container = containerRef.current;
    const svgHost = svgHostRef.current;
    if (!container || !svgHost) return;
    const svgEl = svgHost.querySelector("svg");
    if (svgEl) {
      svgEl.setAttribute("width", "100%");
      svgEl.setAttribute("height", "100%");
      svgEl.setAttribute("preserveAspectRatio", "xMidYMid meet");
    }
    if (svgEl !== svgNodeRef.current) {
      svgNodeRef.current = svgEl;
      svgNodeVersionRef.current += 1;
    }
    const originalViewBox = svgEl?.getAttribute("viewBox") ?? null;
    let contentBBox: BBoxDiagnostics | null = null;
    let coverageW: number | null = null;
    let coverageH: number | null = null;
    let autoFitApplied = false;
    let autoFitViewBox: string | null = null;
    const iso3Elements = Array.from(
      svgHost.querySelectorAll<SVGElement>("[data-iso3]")
    );
    const iso3ElementMap = new Map<string, SVGElement[]>();
    iso3Elements.forEach((element) => {
      const iso3 = (element.getAttribute("data-iso3") || "").toUpperCase();
      if (!iso3) {
        return;
      }
      const existing = iso3ElementMap.get(iso3) ?? [];
      existing.push(element);
      iso3ElementMap.set(iso3, existing);
    });
    const paths = iso3Elements.flatMap((el) => {
      if (el.tagName.toLowerCase() === "path") {
        return [el as SVGPathElement];
      }
      return Array.from(el.querySelectorAll<SVGPathElement>("path"));
    });
    const formatValueLabel = (value: number, isPerCapitaValue: boolean) =>
      isPerCapitaValue
        ? perCapitaFormatter.format(value)
        : eivFormatter.format(value);
    const warnings: string[] = [];
    const colorScale = [
      palette.c1,
      palette.c2,
      palette.c3,
      palette.c4,
      palette.c5,
    ];
    // Fixed probability thresholds for binary EVENT_OCCURRENCE
    const binaryColorScale = [
      "#86efac", // 0-5% very light green
      "#4ade80", // 5-15% light green
      "#facc15", // 15-30% yellow
      "#fb923c", // 30-50% orange
      "#ef4444", // 50-100% red
    ];
    const classifyBinaryProb = (prob: number): number => {
      if (prob < 0.05) return 0;
      if (prob < 0.15) return 1;
      if (prob < 0.30) return 2;
      if (prob < 0.50) return 3;
      return 4;
    };
    if (svgEl) {
      const existingOverlay = svgEl.querySelector("#rc-overlay");
      if (existingOverlay && existingOverlay.parentNode) {
        existingOverlay.parentNode.removeChild(existingOverlay);
      }
      if (showRcOverlay && rcByIso3.size > 0) {
        const overlay = document.createElementNS(
          "http://www.w3.org/2000/svg",
          "g"
        );
        overlay.setAttribute("id", "rc-overlay");
        svgEl.appendChild(overlay);
        const rcColors: Record<number, string> = {
          1: "#facc15",
          2: "#fb923c",
          3: "#ef4444",
        };
        // Centroid overrides for countries whose SVG bounding-box center
        // is misleading (multi-part geometry spanning dateline, overseas
        // territories, etc.). Coordinates are in the SVG viewBox (0-1000 x 0-500).
        const centroidOverrides: Record<string, { cx: number; cy: number }> = {
          RUS: { cx: 560, cy: 115 },  // European Russia (not Siberian center)
          USA: { cx: 150, cy: 175 },  // CONUS (not mid-Pacific with Alaska/Hawaii)
          FRA: { cx: 468, cy: 162 },  // Metropolitan France (not mid-Atlantic with overseas)
        };

        // Only show RC circles for countries represented in the current metric view
        const riskIso3Set = new Set(
          riskRows.map((r) => (r.iso3 ?? "").toUpperCase()).filter(Boolean)
        );

        // Compute EIV range across all risk rows for radius normalization
        const eivValues = riskRows
          .map((r) => r.expected_value ?? r.total ?? 0)
          .filter((v) => Number.isFinite(v) && v > 0);
        const minEiv = eivValues.length > 0 ? Math.min(...eivValues) : 1;
        const maxEiv = eivValues.length > 0 ? Math.max(...eivValues) : 1;
        const eivRange = Math.max(maxEiv - minEiv, 1);

        rcByIso3.forEach((level, iso3) => {
          // Skip countries not in the current metric's risk data
          if (!riskIso3Set.has(iso3.toUpperCase())) return;

          const elements = iso3ElementMap.get(iso3) ?? [];
          if (!elements.length) {
            return;
          }
          let minX: number | null = null;
          let minY: number | null = null;
          let maxX: number | null = null;
          let maxY: number | null = null;
          elements.forEach((element) => {
            const targetPaths =
              element.tagName.toLowerCase() === "path"
                ? [element as SVGPathElement]
                : Array.from(element.querySelectorAll<SVGPathElement>("path"));
            targetPaths.forEach((path) => {
              try {
                const bbox = path.getBBox();
                if (
                  Number.isFinite(bbox.x) &&
                  Number.isFinite(bbox.y) &&
                  Number.isFinite(bbox.width) &&
                  Number.isFinite(bbox.height)
                ) {
                  const nextMinX = bbox.x;
                  const nextMinY = bbox.y;
                  const nextMaxX = bbox.x + bbox.width;
                  const nextMaxY = bbox.y + bbox.height;
                  minX = minX == null ? nextMinX : Math.min(minX, nextMinX);
                  minY = minY == null ? nextMinY : Math.min(minY, nextMinY);
                  maxX = maxX == null ? nextMaxX : Math.max(maxX, nextMaxX);
                  maxY = maxY == null ? nextMaxY : Math.max(maxY, nextMaxY);
                }
              } catch {
                // getBBox can throw if element isn't rendered.
              }
            });
          });
          if (minX == null || minY == null || maxX == null || maxY == null) {
            return;
          }
          const width = maxX - minX;
          const height = maxY - minY;
          if (!Number.isFinite(width) || !Number.isFinite(height)) {
            return;
          }
          // Scale radius by EIV relative to the range across all countries
          const countryRow = riskRows.find(
            (r) => r.iso3?.toUpperCase() === iso3.toUpperCase()
          );
          const eiv = countryRow?.expected_value ?? countryRow?.total ?? null;
          let radius: number;
          if (eiv != null && Number.isFinite(eiv) && eiv > 0) {
            // Linear interpolation within 3-12 range based on EIV position
            const t = Math.min(1, Math.max(0, (eiv - minEiv) / eivRange));
            radius = 3 + t * 9;
          } else {
            radius = 3;
          }
          const circle = document.createElementNS(
            "http://www.w3.org/2000/svg",
            "circle"
          );
          const override = centroidOverrides[iso3.toUpperCase()];
          circle.setAttribute("cx", String(override ? override.cx : minX + width / 2));
          circle.setAttribute("cy", String(override ? override.cy : minY + height / 2));
          circle.setAttribute("r", String(radius));
          circle.setAttribute("fill", rcColors[level] ?? rcColors[1]);
          circle.setAttribute("stroke", "rgba(15, 23, 42, 0.75)");
          circle.setAttribute("stroke-width", "0.8");
          circle.setAttribute("vector-effect", "non-scaling-stroke");
          circle.setAttribute("opacity", "0.9");
          const title = document.createElementNS(
            "http://www.w3.org/2000/svg",
            "title"
          );
          title.textContent = `${iso3} • RC Level ${level}`;
          circle.appendChild(title);
          overlay.appendChild(circle);
        });
      }
    }
    if (iso3Elements.length < 150) {
      warnings.push(
        "World map asset invalid: expected 150+ country paths with data-iso3. Check web/public/maps/world.svg."
      );
    }
    const firstPath = svgHost.querySelector("path");
    const firstPathDLen = (firstPath?.getAttribute("d") || "").length;
    const svgHasPathsWithD = firstPathDLen > 20;
    const normalizeVisibility = (path: SVGPathElement) => {
      path.style.setProperty("display", "inline", "important");
      path.style.setProperty("visibility", "visible", "important");
      path.style.setProperty("opacity", "1", "important");
      path.style.setProperty("stroke", "rgba(148,163,184,0.55)", "important");
      path.style.setProperty("stroke-width", "0.6", "important");
      path.style.setProperty("vector-effect", "non-scaling-stroke", "important");
    };
    const listeners: Array<() => void> = [];
    let lastApplyStatus = "ok";
    let debugSample: DebugSample[] = [];
    let medianBboxWidth: number | null = null;
    let medianBboxHeight: number | null = null;
    let samplePathBboxStats: SamplePathBboxStats | null = null;
    let sampleComputedStyle: SampleComputedStyle | null = null;
    const sentinelSvgCenters: Record<string, SentinelSvgCenter> =
      Object.fromEntries(
        SENTINEL_ISO3.map((iso3) => [
          iso3,
          { found: false, cx: null, cy: null, w: null, h: null },
        ])
      );
    try {
      iso3Elements.forEach((element) => {
        const targets =
          element.tagName.toLowerCase() === "path"
            ? [element as SVGPathElement]
            : Array.from(element.querySelectorAll<SVGPathElement>("path"));
        targets.forEach((path) => normalizeVisibility(path));
      });
    } catch (error) {
      lastApplyStatus = `failed: ${
        error instanceof Error ? error.message : "unknown error"
      }`;
    }
    iso3Elements.forEach((element) => {
      const iso3 = (element.getAttribute("data-iso3") || "").toUpperCase();
      if (!iso3) {
        return;
      }
      const targets =
        element.tagName.toLowerCase() === "path"
          ? [element as SVGPathElement]
          : Array.from(element.querySelectorAll<SVGPathElement>("path"));
      if (!targets.length) {
        return;
      }
      const value = valueByIso3.get(iso3);
      let fillColor = palette.noQ;
      if (typeof value === "number" && Number.isFinite(value)) {
        if (colorFor) {
          fillColor = colorFor(value);
        } else if (isBinary) {
          const classIndex = classifyBinaryProb(value);
          fillColor = binaryColorScale[classIndex] ?? binaryColorScale[0];
        } else {
          const classIndex = classifyJenks(value, breaks);
          fillColor = colorScale[classIndex] ?? palette.c1;
        }
      } else if (inCountryListIso3.has(iso3)) {
        fillColor = palette.noEiv;
      }
      targets.forEach((path) => {
        normalizeVisibility(path);
        path.style.setProperty("fill", fillColor, "important");
        path.style.setProperty("stroke", "rgba(148,163,184,0.55)", "important");
        path.style.setProperty("stroke-width", "0.6", "important");
        path.style.setProperty("vector-effect", "non-scaling-stroke", "important");
        if (onCountryClick) {
          path.style.setProperty("cursor", "pointer", "important");
        }
      });

      const handleMouseMove = (event: MouseEvent) => {
        const target = event.currentTarget as SVGElement | null;
        const name =
          target?.getAttribute("data-name")?.trim() || iso3.toUpperCase();
        let valueLabel = "In country list, not forecasted";
        if (typeof value === "number") {
          valueLabel = valueLabelFor
            ? valueLabelFor(value)
            : formatValueLabel(value, isPerCapita);
        } else if (!inCountryListIso3.has(iso3)) {
          valueLabel = "Not in country list";
        }
        valueLabel = withDisplacementNote(valueLabel, iso3, displacementNotForecast);
        const measure =
          typeof value === "number"
            ? typeof measureLabel === "function"
              ? measureLabel(iso3.toUpperCase())
              : measureLabel
            : null;
        const rect = container.getBoundingClientRect();
        setTooltip({
          style: tooltipPlacement(
            event.clientX - rect.left,
            event.clientY - rect.top,
            rect.width,
            rect.height
          ),
          title: hoverText(name, measure, valueLabel),
          value: "",
        });
      };

      const handleMouseLeave = () => setTooltip(null);

      const handleClick = onCountryClick
        ? () => onCountryClick(iso3)
        : null;

      targets.forEach((path) => {
        path.addEventListener("mousemove", handleMouseMove);
        path.addEventListener("mouseleave", handleMouseLeave);
        if (handleClick) {
          path.addEventListener("click", handleClick);
        }
      });

      listeners.push(() => {
        targets.forEach((path) => {
          path.removeEventListener("mousemove", handleMouseMove);
          path.removeEventListener("mouseleave", handleMouseLeave);
          if (handleClick) {
            path.removeEventListener("click", handleClick);
          }
        });
      });
    });
    if (debugEnabled) {
      const sampledLengths = paths
        .slice(0, 20)
        .map((path) => (path.getAttribute("d") || "").length)
        .filter((length) => length > 0)
        .sort((a, b) => a - b);
      if (sampledLengths.length) {
        const mid = Math.floor(sampledLengths.length / 2);
        const median =
          sampledLengths.length % 2 === 0
            ? (sampledLengths[mid - 1] + sampledLengths[mid]) / 2
            : sampledLengths[mid];
        if (median < 150) {
          warnings.push(
            "World map asset looks non-polygonal (paths too small). Replace web/public/maps/world.svg with real country outlines."
          );
        }
      }
      const parsedViewBox = parseViewBox(originalViewBox);
      if (svgEl) {
        try {
          const bbox = svgEl.getBBox();
          if (
            Number.isFinite(bbox.x) &&
            Number.isFinite(bbox.y) &&
            Number.isFinite(bbox.width) &&
            Number.isFinite(bbox.height)
          ) {
            contentBBox = {
              x: bbox.x,
              y: bbox.y,
              width: bbox.width,
              height: bbox.height,
              maxX: bbox.x + bbox.width,
              maxY: bbox.y + bbox.height,
            };
          }
        } catch {
          // getBBox can throw if the SVG is not rendered yet.
        }
      }
      if (contentBBox && parsedViewBox) {
        coverageW = contentBBox.width / parsedViewBox.vbW;
        coverageH = contentBBox.height / parsedViewBox.vbH;
        if (coverageW < 0.35 || coverageH < 0.35) {
          const pad = Math.max(
            2,
            Math.min(contentBBox.width, contentBBox.height) * 0.05
          );
          const nextViewBox = [
            contentBBox.x - pad,
            contentBBox.y - pad,
            contentBBox.width + pad * 2,
            contentBBox.height + pad * 2,
          ];
          svgEl?.setAttribute("viewBox", nextViewBox.join(" "));
          autoFitApplied = true;
          autoFitViewBox = nextViewBox.join(" ");
        }
      }
      const samplePaths = paths.slice(0, 50);
      const bboxSamples: Array<{ width: number; height: number }> = [];
      let tinyCount = 0;
      samplePaths.forEach((path) => {
        try {
          const bbox = path.getBBox();
          if (Number.isFinite(bbox.width) && Number.isFinite(bbox.height)) {
            bboxSamples.push({ width: bbox.width, height: bbox.height });
            if (bbox.width < 2 && bbox.height < 2) {
              tinyCount += 1;
            }
          }
        } catch {
          // getBBox can throw if element isn't rendered.
        }
      });
      if (bboxSamples.length) {
        const widths = bboxSamples
          .map((sample) => sample.width)
          .sort((a, b) => a - b);
        const heights = bboxSamples
          .map((sample) => sample.height)
          .sort((a, b) => a - b);
        const pickPercentile = (values: number[], percentile: number) => {
          const idx = Math.max(
            0,
            Math.min(values.length - 1, Math.round((values.length - 1) * percentile))
          );
          return values[idx];
        };
        samplePathBboxStats = {
          count: bboxSamples.length,
          wMin: widths[0] ?? null,
          wP50: pickPercentile(widths, 0.5),
          wP90: pickPercentile(widths, 0.9),
          wMax: widths[widths.length - 1] ?? null,
          hMin: heights[0] ?? null,
          hP50: pickPercentile(heights, 0.5),
          hP90: pickPercentile(heights, 0.9),
          hMax: heights[heights.length - 1] ?? null,
          tinyCount,
        };
        if (samplePathBboxStats.wP50 !== null) {
          medianBboxWidth = samplePathBboxStats.wP50;
        }
        if (samplePathBboxStats.hP50 !== null) {
          medianBboxHeight = samplePathBboxStats.hP50;
        }
        const tinyRatio = tinyCount / bboxSamples.length;
        if (
          tinyRatio > 0.7 ||
          (samplePathBboxStats.wP90 !== null && samplePathBboxStats.wP90 < 10) ||
          (samplePathBboxStats.hP90 !== null && samplePathBboxStats.hP90 < 10)
        ) {
          warnings.push(
            "World SVG appears to contain mostly microscopic shapes; replace world-countries-iso3.geojson and regenerate world.svg."
          );
        }
      }
      const sampleStyleTarget = samplePaths[0];
      if (sampleStyleTarget) {
        const computed = getComputedStyle(sampleStyleTarget);
        sampleComputedStyle = {
          computedFill: computed.fill,
          computedStroke: computed.stroke,
          computedOpacity: computed.opacity,
          computedDisplay: computed.display,
          computedVisibility: computed.visibility,
        };
      }
      SENTINEL_ISO3.forEach((iso3) => {
        const element = iso3Elements.find(
          (node) => (node.getAttribute("data-iso3") || "").toUpperCase() === iso3
        );
        if (!element) {
          return;
        }
        const path =
          element.tagName.toLowerCase() === "path"
            ? (element as SVGPathElement)
            : element.querySelector<SVGPathElement>("path");
        if (!path) {
          return;
        }
        try {
          const bbox = path.getBBox();
          if (
            Number.isFinite(bbox.width) &&
            Number.isFinite(bbox.height) &&
            Number.isFinite(bbox.x) &&
            Number.isFinite(bbox.y)
          ) {
            sentinelSvgCenters[iso3] = {
              found: true,
              cx: bbox.x + bbox.width / 2,
              cy: bbox.y + bbox.height / 2,
              w: bbox.width,
              h: bbox.height,
            };
          }
        } catch {
          // getBBox can throw if element isn't rendered.
        }
      });
    }
    setSvgWarnings(warnings);
    if (debugEnabled) {
      const sampleTargets = paths.slice(0, 10);
      debugSample = sampleTargets.map((path) => ({
        dLen: path.getAttribute("d")?.length ?? 0,
        fillAttr: path.getAttribute("fill"),
        styleAttr: path.getAttribute("style"),
        computedFill: getComputedStyle(path).fill,
        computedOpacity: getComputedStyle(path).opacity,
        computedDisplay: getComputedStyle(path).display,
      }));
      const meta = {
        svgLoaded: Boolean(svgEl),
        originalViewBox,
        finalViewBox: svgEl?.getAttribute("viewBox") ?? null,
        preserveAspectRatio: svgEl?.getAttribute("preserveAspectRatio") ?? null,
        widthAttr: svgEl?.getAttribute("width") ?? null,
        heightAttr: svgEl?.getAttribute("height") ?? null,
        taggedNodes: iso3Elements.length,
        targetPaths: paths.length,
        medianBboxWidth,
        medianBboxHeight,
        lastApplyStatus,
        contentBBox,
        coverageW,
        coverageH,
        autoFitApplied,
        autoFitViewBox,
        bboxStatsPresent: Boolean(samplePathBboxStats),
        samplePathBboxStats,
        sampleComputedStyle,
        sentinelSvgCenters,
      };
      console.groupCollapsed("[RiskIndexMap] debug");
      console.log(meta);
      console.table(debugSample);
      console.groupEnd();
    }
    const iso3Set = new Set(
      iso3Elements
        .map((element) => (element.getAttribute("data-iso3") || "").toUpperCase())
        .filter((iso3) => iso3.length > 0)
    );
    let matchedIso3 = 0;
    iso3Set.forEach((iso3) => {
      if (valueByIso3.has(iso3)) {
        matchedIso3 += 1;
      }
    });
    const unmatchedIso3 = Math.max(iso3Set.size - matchedIso3, 0);
    const containerRect = container.getBoundingClientRect();
    const svgRect = svgEl?.getBoundingClientRect();
    const svgComputedStyle = svgEl ? getComputedStyle(svgEl) : null;
    let ancestorOpacityProduct: number | null = null;
    if (svgEl) {
      let product = 1;
      let node: Element | null = svgEl;
      while (node) {
        const opacityValue = parseFloat(getComputedStyle(node).opacity);
        if (!Number.isNaN(opacityValue)) {
          product *= opacityValue;
        }
        if (node === container) {
          break;
        }
        node = node.parentElement;
      }
      ancestorOpacityProduct = product;
    }
    let observer: MutationObserver | null = null;
    if (svgHost && debugEnabled) {
      observer = new MutationObserver((mutations) => {
        const sawSvgMutation = mutations.some((mutation) => {
          if (mutation.type !== "childList") return false;
          const removedSvg = Array.from(mutation.removedNodes).some((node) =>
            node instanceof SVGSVGElement ||
            (node instanceof Element && node.querySelector("svg"))
          );
          const addedSvg = Array.from(mutation.addedNodes).some((node) =>
            node instanceof SVGSVGElement ||
            (node instanceof Element && node.querySelector("svg"))
          );
          return removedSvg || addedSvg;
        });
        if (sawSvgMutation) {
          domReplaceCountRef.current += 1;
          setDebugInfo((prev) =>
            prev
              ? {
                  ...prev,
                  domReplaceCount: domReplaceCountRef.current,
                  svgNodeVersion: svgNodeVersionRef.current,
                  svgIsConnected: Boolean(svgNodeRef.current?.isConnected),
                }
              : prev
          );
        }
      });
      observer.observe(svgHost, { childList: true, subtree: true });
    }
    const firstIso3 =
      iso3Elements[0]?.getAttribute("data-iso3")?.toUpperCase() ?? null;
    setDebugInfo({
      svgLoaded: Boolean(svgEl),
      originalViewBox,
      finalViewBox: svgEl?.getAttribute("viewBox") ?? null,
      preserveAspectRatio: svgEl?.getAttribute("preserveAspectRatio") ?? null,
      widthAttr: svgEl?.getAttribute("width") ?? null,
      heightAttr: svgEl?.getAttribute("height") ?? null,
      taggedNodes: iso3Elements.length,
      targetPaths: paths.length,
      svgHasPathsWithD,
      firstIso3,
      requestedHeightClassName: resolvedHeightClassName,
      medianBboxWidth,
      medianBboxHeight,
      firstPathSample: debugSample[0] ?? null,
      samplePathBboxStats,
      sampleComputedStyle,
      sentinelSvgCenters,
      lastApplyStatus,
      contentBBox,
      coverageW,
      coverageH,
      autoFitApplied,
      autoFitViewBox,
      palette,
      svgNodeVersion: svgNodeVersionRef.current,
      domReplaceCount: domReplaceCountRef.current,
      svgIsConnected: Boolean(svgEl?.isConnected),
      containerClientRect: {
        w: containerRect.width,
        h: containerRect.height,
      },
      svgClientRect: svgRect
        ? { w: svgRect.width, h: svgRect.height }
        : null,
      svgComputed: svgComputedStyle
        ? {
            display: svgComputedStyle.display,
            visibility: svgComputedStyle.visibility,
            opacity: svgComputedStyle.opacity,
          }
        : null,
      ancestorOpacityProduct,
      matchCounts: {
        riskRows: riskRows.length,
        valueByIso3: valueByIso3.size,
        iso3Elements: iso3Set.size,
        matchedIso3,
        unmatchedIso3,
      },
    });

    return () => {
      listeners.forEach((cleanup) => cleanup());
      observer?.disconnect();
    };
  }, [
    svgText,
    valueByIso3,
    breaks,
    inCountryListIso3,
    isPerCapita,
    perCapitaFormatter,
    isBinary,
    debugEnabled,
    riskRows,
    rcByIso3,
    resolvedHeightClassName,
    colorFor,
    valueLabelFor,
    onCountryClick,
    showRcOverlay,
    displacementNotForecast,
    measureLabel,
  ]);

  return (
    <div className="relative w-full rounded-lg border border-fred-secondary bg-fred-bg p-4">
      {svgWarnings.length ? (
        <div className="mt-3 rounded-md border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-xs text-amber-200">
          {svgWarnings.map((warning) => (
            <div key={warning}>{warning}</div>
          ))}
        </div>
      ) : null}
      <div
        ref={containerRef}
        data-testid="risk-index-map-container"
        className={`relative mt-3 w-full ${resolvedHeightClassName}`}
      >
        <div ref={svgHostRef} className="h-full w-full">
          <SvgMarkup svgText={svgText} />
        </div>
        {tooltip ? (
          <div
            className="pointer-events-none absolute z-30 max-w-[320px] rounded-lg border border-fred-border bg-fred-surface px-3 py-2 text-left text-sm leading-normal text-fred-text shadow-[0_4px_16px_rgba(0,0,0,0.12)] sm:text-[15px]"
            style={tooltip.style}
            data-testid="risk-map-tooltip"
          >
            <div>{tooltip.title}</div>
            {tooltip.value ? <div className="text-fred-muted">{tooltip.value}</div> : null}
          </div>
        ) : null}
      </div>
      {legendItems ? (
        <div className="absolute bottom-3 right-3 rounded-md border border-fred-secondary bg-fred-surface/90 px-3 py-2 text-[11px] text-fred-text shadow-fredCard sm:text-xs">
          <div className="grid grid-cols-2 gap-x-4 gap-y-1 sm:grid-cols-1">
            {withNotForecastEntry(legendItems).map((item) => (
              <div key={item.label} className="flex items-center gap-2">
                <span
                  className="h-3 w-3 rounded-sm border border-fred-border"
                  style={{ backgroundColor: item.color }}
                />
                <span>{item.label}</span>
              </div>
            ))}
          </div>
        </div>
      ) : (
      <div className="absolute bottom-3 right-3 rounded-md border border-fred-secondary bg-fred-surface/90 px-3 py-2 text-[11px] text-fred-text shadow-fredCard sm:text-xs">
        <div className="grid grid-cols-2 gap-x-4 gap-y-1 sm:grid-cols-1">
          {(isBinary
            ? [
                { label: "50-100%", color: "#ef4444" },
                { label: "30-50%", color: "#fb923c" },
                { label: "15-30%", color: "#facc15" },
                { label: "5-15%", color: "#4ade80" },
                { label: "0-5%", color: "#86efac" },
              ]
            : [
                { label: "Very high", color: "var(--risk-map-c5)" },
                { label: "High", color: "var(--risk-map-c4)" },
                { label: "Moderate", color: "var(--risk-map-c3)" },
                { label: "Low", color: "var(--risk-map-c2)" },
                { label: "Very low", color: "var(--risk-map-c1)" },
              ]
          ).concat([
            { label: "Scanned, no forecasts", color: "var(--risk-map-no-eiv)" },
            { label: "Not scanned", color: "var(--risk-map-no-questions)" },
          ]).map((item) => (
            <div key={item.label} className="flex items-center gap-2">
              <span
                className="h-3 w-3 rounded-sm border border-fred-border"
                style={{ backgroundColor: item.color }}
              />
              <span>{item.label}</span>
            </div>
          ))}
          <div className="my-1 border-t border-fred-border/40" />
          {[
            { label: "RC L3", color: "#ef4444" },
            { label: "RC L2", color: "#fb923c" },
            { label: "RC L1", color: "#facc15" },
          ].map((item) => (
            <div key={item.label} className="flex items-center gap-2">
              <span
                className="h-3 w-3 rounded-full border border-fred-border"
                style={{ backgroundColor: item.color }}
              />
              <span>{item.label}</span>
            </div>
          ))}
          <div className="mt-0.5 text-[10px] text-fred-muted">Circle size shows the expected figure</div>
        </div>
      </div>
      )}
      {debugEnabled && debugInfo ? (
        <>
          {debugInfo.autoFitApplied &&
          debugInfo.coverageW !== null &&
          debugInfo.coverageH !== null ? (
            <div className="mt-3 rounded-md border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-xs text-amber-200">
              Map geometry occupies only{" "}
              {(debugInfo.coverageW * 100).toFixed(1)}%×
              {(debugInfo.coverageH * 100).toFixed(1)}% of viewBox; auto-fit
              applied. This usually means the SVG asset is malformed and should
              be regenerated.
            </div>
          ) : null}
          <details className="mt-3 rounded-md border border-fred-border bg-fred-surface px-3 py-2 text-[11px] text-fred-text sm:text-xs">
            <summary className="cursor-pointer text-fred-text">
              Map debug — SVG loaded: {debugInfo.svgLoaded ? "yes" : "no"} |
              iso3 nodes: {debugInfo.taggedNodes} | matched iso3s:{" "}
              {debugInfo.matchCounts.matchedIso3} | container:{" "}
              {debugInfo.containerClientRect
                ? `${debugInfo.containerClientRect.w.toFixed(
                    0
                  )}×${debugInfo.containerClientRect.h.toFixed(0)}`
                : "n/a"}{" "}
              | fetch:{" "}
              {fetchDiagnostics.fetchOk === null
                ? "n/a"
                : fetchDiagnostics.fetchOk
                ? "ok"
                : "error"}
            </summary>
          </details>
        </>
      ) : null}
    </div>
  );
}
