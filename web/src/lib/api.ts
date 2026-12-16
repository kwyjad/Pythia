type QueryParams = Record<string, string | number | boolean | null | undefined>;

const API_BASE =
  process.env.NEXT_PUBLIC_PYTHIA_API_BASE ?? "http://localhost:8000/v1";

const buildUrl = (path: string, params?: QueryParams) => {
  const endpoint = path.startsWith("http") ? path : `${API_BASE}${path}`;
  const url = new URL(endpoint);
  if (params) {
    Object.entries(params).forEach(([key, value]) => {
      if (value === null || value === undefined) {
        return;
      }
      url.searchParams.set(key, String(value));
    });
  }
  return url.toString();
};

export const fetchRunSummary = async (params?: QueryParams) =>
  apiGet<import("./types").RunSummaryResponse>("/diagnostics/run_summary", params);

// ---------------------------------------------------------------------------
// Caching. The data changes a few times a month, so the server keeps a
// public API response for API_CACHE_SECONDS, keyed by the full URL (each
// query string is its own entry). Pages stay dynamic: they still read their
// searchParams on every request; only the API answer behind them is reused.
// Never cached: test data (include_test), prompt and response text
// (/llm_call_text), the debug and admin routes, and every fetch made in the
// browser (which keeps no-store, as before).

export const API_CACHE_SECONDS = 300;

/** Every cached API answer carries this tag, so /api/revalidate can drop them all. */
export const API_CACHE_TAG = "pythia-api";

/** Path prefixes whose answers are never cached. */
export const NEVER_CACHE_PATHS = ["/llm_call_text", "/debug", "/admin", "/diagnostics/memory", "/ui_runs"];

const truthy = (v: unknown) => v === true || v === 1 || v === "1" || v === "true";

/** The fetch options for one API call (exported for tests). */
export function fetchCacheOptions(
  path: string,
  params?: QueryParams,
  isBrowser: boolean = typeof window !== "undefined",
): RequestInit & { next?: { revalidate: number; tags: string[] } } {
  if (isBrowser) return { cache: "no-store" };
  const bare = path.startsWith("http") ? new URL(path).pathname.replace(/^\/v1/, "") : path;
  if (NEVER_CACHE_PATHS.some((p) => bare === p || bare.startsWith(`${p}/`) || bare.startsWith(`${p}?`))) {
    return { cache: "no-store" };
  }
  if (truthy(params?.include_test) || /[?&]include_test=(1|true)/.test(path)) {
    return { cache: "no-store" };
  }
  return { next: { revalidate: API_CACHE_SECONDS, tags: [API_CACHE_TAG] } };
}

export const apiGet = async <T>(path: string, params?: QueryParams): Promise<T> => {
  const url = buildUrl(path, params);
  const response = await fetch(url, fetchCacheOptions(path, params));
  if (!response.ok) {
    const bodyText = await response.text().catch(() => "");
    throw new Error(
      `API request failed (${response.status}) for ${url}: ${bodyText.slice(0, 400)}`
    );
  }
  return (await response.json()) as T;
};
