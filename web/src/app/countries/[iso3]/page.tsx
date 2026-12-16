import { readFile } from "node:fs/promises";
import path from "node:path";

import { apiGet } from "../../../lib/api";
import type {
  CountryOutlookResponse,
  InterpreterLatestResponse,
  InterpreterReport,
  QuestionsResponse,
} from "../../../lib/types";
import { displacementNotForecastNote, displacementNotForecastWindows } from "../../../lib/conflict_displacement";
import CountryView from "./CountryView";
import { notFound } from "next/navigation";

import { countryName as lookupCountryName, isKnownCountry } from "../../../lib/country_names_server";
import { countryPageTitle } from "../../../lib/page_titles";

export const dynamic = "force-dynamic";
export const revalidate = 0;

export async function generateMetadata(props: { params: Promise<{ iso3: string }> }) {
  const params = await props.params;
  return { title: countryPageTitle(params.iso3, await lookupCountryName(params.iso3)) };
}

type CountryPageProps = {
  params: Promise<{ iso3: string }>;
  searchParams: Promise<{ [key: string]: string | string[] | undefined }>;
};

type CountryQuestionRow = QuestionsResponse["rows"][number] & {
  first_forecast_month?: string | null;
  last_forecast_month?: string | null;
};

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

async function loadCountryNameMap(): Promise<Map<string, string>> {
  const candidates = [
    path.join(process.cwd(), "..", "resolver", "data", "countries.csv"),
    path.join(process.cwd(), "resolver", "data", "countries.csv"),
  ];

  let csvText: string | null = null;
  for (const p of candidates) {
    try {
      csvText = await readFile(p, "utf-8");
      break;
    } catch {
      // keep trying
    }
  }

  const map = new Map<string, string>();
  if (!csvText) return map;

  const lines = csvText.split(/\r?\n/).filter((l) => l.trim().length > 0);
  if (lines.length < 2) return map;

  const header = parseCsvLine(lines[0]).map((h) => h.toLowerCase());
  const isoIdx = header.indexOf("iso3");
  const nameIdx = header.indexOf("country_name");
  if (isoIdx === -1 || nameIdx === -1) return map;

  for (let i = 1; i < lines.length; i++) {
    const cols = parseCsvLine(lines[i]);
    const iso3 = (cols[isoIdx] ?? "").trim().toUpperCase();
    const name = (cols[nameIdx] ?? "").trim();
    if (iso3) map.set(iso3, name);
  }
  return map;
}

function addMonthsYYYYMM(value: string, months: number): string | null {
  const parts = value.split("-");
  if (parts.length < 2) return null;
  const year = Number(parts[0]);
  const month = Number(parts[1]);
  if (!Number.isFinite(year) || !Number.isFinite(month)) return null;
  if (month < 1 || month > 12) return null;
  const total = year * 12 + (month - 1) + months;
  if (!Number.isFinite(total)) return null;
  const outYear = Math.floor(total / 12);
  const outMonth = (total % 12) + 1;
  return `${String(outYear).padStart(4, "0")}-${String(outMonth).padStart(2, "0")}`;
}

const CountryPage = async (props: CountryPageProps) => {
  const searchParams = await props.searchParams;
  const params = await props.params;
  const includeTest = searchParams?.include_test === "true";
  const test = includeTest || undefined;
  const iso3 = params.iso3.toUpperCase();
  // An unknown code (e.g. /countries/ZZZ) is a 404, not a page titled "ZZZ".
  if ((await isKnownCountry(iso3)) === false) notFound();
  const degraded: string[] = [];

  const [questionsResult, latestResult, outlookResult] = await Promise.allSettled([
    apiGet<QuestionsResponse>("/questions", { iso3, include_test: test }),
    apiGet<InterpreterLatestResponse>("/interpreter/latest", { kind: "combined", include_test: test }),
    apiGet<CountryOutlookResponse>("/interpreter/country_outlook", { iso3, include_test: test }),
  ]);

  let questions: CountryQuestionRow[] = [];
  if (questionsResult.status === "fulfilled") {
    questions = questionsResult.value.rows.map((row) => {
      const lastForecastMonth = row.target_month ?? null;
      const firstForecastMonth = row.window_start_date
        ? String(row.window_start_date).slice(0, 7)
        : lastForecastMonth
          ? addMonthsYYYYMM(lastForecastMonth, -5)
          : null;
      return {
        ...row,
        first_forecast_month: firstForecastMonth,
        last_forecast_month: lastForecastMonth,
      };
    });
  } else {
    degraded.push("the question list");
    console.warn("Failed to load questions:", questionsResult.reason);
  }
  let report: InterpreterReport | null = null;
  if (latestResult.status === "fulfilled") {
    report = latestResult.value.has_interpretation ? latestResult.value.interpretation ?? null : null;
  } else {
    degraded.push("the forecast report");
  }
  if (outlookResult.status === "rejected") degraded.push("the country outlook");

  const nameMap = await loadCountryNameMap();
  const countryName = nameMap.get(iso3) ?? iso3;
  const notForecast = displacementNotForecastWindows(questions);
  const displacementNote = displacementNotForecastNote(countryName, notForecast);

  return (
    <CountryView
      iso3={iso3}
      countryName={countryName}
      report={report}
      outlook={outlookResult.status === "fulfilled" ? outlookResult.value : null}
      questions={questions}
      degraded={degraded}
      displacementNote={displacementNote}
      includeTest={includeTest}
    />
  );
};

export default CountryPage;
