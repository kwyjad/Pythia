// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// POST /api/revalidate drops every cached API answer (tag "pythia-api"), so
// a newly published run shows at once rather than within five minutes.
//
// Authenticated: the token travels in the X-Revalidate-Token header, never
// in the URL, and is compared in constant time against
// PYTHIA_REVALIDATE_TOKEN. With no token configured the route answers 404,
// so it does not exist. Example:
//   curl -X POST -H "X-Revalidate-Token: $TOKEN" https://<site>/api/revalidate

import { revalidateTag } from "next/cache";

import { API_CACHE_TAG } from "../../../lib/api";
import { tokenMatches } from "../../../lib/revalidate_token";

export const dynamic = "force-dynamic";

export async function POST(request: Request) {
  const expected = process.env.PYTHIA_REVALIDATE_TOKEN;
  if (!expected) return new Response("Not found", { status: 404 });
  if (new URL(request.url).searchParams.has("token")) {
    return Response.json({ error: "send the token in the X-Revalidate-Token header" }, { status: 400 });
  }
  if (!tokenMatches(request.headers.get("x-revalidate-token"), expected)) {
    return Response.json({ error: "unauthorised" }, { status: 401 });
  }
  // Next 16 takes a cache profile. `expire: 0` drops the entries outright,
  // which is what this route promises ("shows at once"); a named profile
  // such as "max" would serve stale answers while refetching.
  revalidateTag(API_CACHE_TAG, { expire: 0 });
  return Response.json({ revalidated: true, tag: API_CACHE_TAG });
}

export async function GET() {
  return new Response("Method not allowed", { status: 405, headers: { Allow: "POST" } });
}
