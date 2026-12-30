# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

from __future__ import annotations

"""Per-stage health snapshot + cost attribution for the staged pipeline.

Before this script, every interpreted diagnostic lived at the final stage:
grounding health and Brave breaker state were computed only inside the S4 debug
bundle, and that bundle is gated `if: success()`. So a Brave breaker trip at
hs_submit — which blocks ungrounded hazards from forecasting — stayed invisible
for hours, and a pipeline that stalled mid-way produced no health reporting at
all for work already paid for.

Emits ``diagnostics/stage_health__<stage>.json`` plus a Markdown summary,
covering four things a stage can answer about itself:

  1. grounding health — including the no-backend sentinels, so a breaker trip
     is countable rather than inferred from a costs page
  2. RC level distribution, once hs_triage has rows for the run
  3. is_test consistency across the stamped tables — the boolean-input coercion
     hazard means a production month can be silently stamped as test data
  4. cost attribution by phase / call_type / model, both run-scoped and
     windowed to this stage

This deliberately does NOT import scripts.dump_pythia_debug_bundle: that module
pulls pandas and the whole forecaster tree, which is far more import surface
than an early stage should take on. The grounding sentinels are imported from
horizon_scanner.llm_logging when available and fall back to literals otherwise.

DIAGNOSTIC ONLY: must never fail a pipeline stage. Stages 2..N of a live
pipeline run whatever is on main, so every query is guarded and main() always
returns 0.
"""

import argparse
import json
import os
from typing import Any, Dict, List, Optional

import duckdb

DEFAULT_DB_URL = "duckdb:///data/resolver.duckdb"

try:  # keep import surface minimal; literals are the contract either way
    from horizon_scanner.llm_logging import (
        GROUNDING_BREAKER_MODEL_ID,
        GROUNDING_FAILED_MODEL_ID,
        GROUNDING_UNAVAILABLE_MODEL_ID,
    )
except Exception:  # pragma: no cover - exercised only in sparse envs
    GROUNDING_FAILED_MODEL_ID = "grounding-failed"
    GROUNDING_BREAKER_MODEL_ID = "grounding-breaker-tripped"
    GROUNDING_UNAVAILABLE_MODEL_ID = "grounding-unavailable"

# These are naming sentinels, not models: a call logged under one of them got
# no grounding evidence back from any backend.
_NO_BACKEND_IDS = {
    GROUNDING_FAILED_MODEL_ID: "all backends returned nothing",
    GROUNDING_BREAKER_MODEL_ID: "Brave circuit breaker tripped",
    GROUNDING_UNAVAILABLE_MODEL_ID: "no backend available (missing key)",
}

# Tables whose is_test stamp must agree for a run. Each maps to the column
# carrying the run id.
_IS_TEST_TABLES = {
    "hs_runs": "hs_run_id",
    "hs_triage": "run_id",
    "llm_calls": "hs_run_id",
    "hs_hazard_tail_packs": "hs_run_id",
    "hs_adversarial_checks": "hs_run_id",
}


def _q(con, sql: str, params: Optional[list] = None) -> List[tuple]:
    try:
        return list(con.execute(sql, params or []).fetchall())
    except Exception as exc:  # pragma: no cover - diagnostics only
        print(f"[warn] stage_health query failed: {type(exc).__name__}: {exc}")
        return []


def _has_table(con, table: str) -> bool:
    try:
        con.execute(f"SELECT 1 FROM {table} LIMIT 1")
        return True
    except Exception:
        return False


def _has_column(con, table: str, column: str) -> bool:
    try:
        con.execute(f"SELECT {column} FROM {table} LIMIT 1")
        return True
    except Exception:
        return False


def _grounding(con, hs_run_id: str, since: Optional[str]) -> Dict[str, Any]:
    """RC + triage grounding health, keyed off the synthetic hazard_code encoding."""
    if not _has_table(con, "llm_calls"):
        return {"available": False}

    out: Dict[str, Any] = {"available": True}
    for label, pattern in (("rc", "GROUNDING\\_%"), ("triage", "TRIAGE\\_GROUNDING\\_%")):
        where = ["phase = 'hs_triage'", f"UPPER(hazard_code) LIKE '{pattern}' ESCAPE '\\'"]
        params: List[Any] = []
        # RC's pattern would also match TRIAGE_GROUNDING_*; exclude it explicitly.
        if label == "rc":
            where.append("UPPER(hazard_code) NOT LIKE 'TRIAGE\\_GROUNDING\\_%' ESCAPE '\\'")
        if hs_run_id:
            where.append("hs_run_id = ?")
            params.append(hs_run_id)
        if since:
            where.append("timestamp >= ?")
            params.append(since)

        rows = _q(
            con,
            f"""
            SELECT COALESCE(model_id, '(null)'), COUNT(*),
                   SUM(CASE WHEN error_text IS NOT NULL AND error_text <> '' THEN 1 ELSE 0 END)
            FROM llm_calls WHERE {' AND '.join(where)}
            GROUP BY 1 ORDER BY 2 DESC
            """,
            params,
        )
        by_model = {str(r[0]): {"n_calls": int(r[1]), "n_errors": int(r[2] or 0)} for r in rows}
        no_backend = {
            mid: {"n_calls": v["n_calls"], "reason": _NO_BACKEND_IDS[mid]}
            for mid, v in by_model.items()
            if mid in _NO_BACKEND_IDS
        }
        total = sum(v["n_calls"] for v in by_model.values())
        n_no_backend = sum(v["n_calls"] for v in no_backend.values())
        out[label] = {
            "n_calls": total,
            "by_model": by_model,
            "n_no_backend": n_no_backend,
            "no_backend_by_reason": no_backend,
            "no_backend_pct": round(100.0 * n_no_backend / total, 1) if total else 0.0,
        }
    return out


def _rc_levels(con, hs_run_id: str) -> Dict[str, Any]:
    if not _has_table(con, "hs_triage"):
        return {"available": False}
    where, params = [], []
    if hs_run_id:
        where.append("run_id = ?")
        params.append(hs_run_id)
    clause = f"WHERE {' AND '.join(where)}" if where else ""
    rows = _q(
        con,
        f"""
        SELECT COALESCE(CAST(regime_change_level AS VARCHAR), '(null)'), COUNT(*)
        FROM hs_triage {clause} GROUP BY 1 ORDER BY 1
        """,
        params,
    )
    tracks = _q(
        con,
        f"SELECT COALESCE(CAST(track AS VARCHAR),'(null)'), COUNT(*) FROM hs_triage {clause} GROUP BY 1 ORDER BY 1",
        params,
    )
    # hs_triage holds one row per country-hazard INCLUDING seasonal
    # screen-outs, which never reach the RC LLM and default to level 0. Rolling
    # them into by_level made stage_health report 435 level-0 rows for a run
    # whose debug bundle correctly said 310 assessed at level 0 (+125 not
    # assessed). Report the assessed distribution and the skipped count apart.
    n_not_assessed = 0
    if _has_column(con, "hs_triage", "data_quality_json"):
        skip_clause = "AND" if clause else "WHERE"
        skipped = _q(
            con,
            f"""
            SELECT COUNT(*) FROM hs_triage {clause}
            {skip_clause} COALESCE(
                json_extract_string(data_quality_json, '$.status'), ''
            ) = 'seasonal_skip'
            """,
            params,
        )
        n_not_assessed = int(skipped[0][0]) if skipped else 0
    by_level = {str(r[0]): int(r[1]) for r in rows}
    n_rows = sum(int(r[1]) for r in rows)
    by_level_assessed = dict(by_level)
    if n_not_assessed and "0" in by_level_assessed:
        by_level_assessed["0"] = max(0, by_level_assessed["0"] - n_not_assessed)
    return {
        "available": True,
        "n_rows": n_rows,
        "n_not_assessed": n_not_assessed,
        "n_assessed": n_rows - n_not_assessed,
        # Every row, seasonal screen-outs included (level 0 by default).
        "by_level": by_level,
        # Only the country-hazard pairs the RC LLM actually scored.
        "by_level_assessed": by_level_assessed,
        "by_track": {str(r[0]): int(r[1]) for r in tracks},
    }


def _rc_shadow(con, hs_run_id: str) -> Dict[str, Any]:
    """The RC shadow arm beside production (stored, never used); see
    scripts/debug_bundle/rc_shadow.py. Lists are cut to ten here."""

    try:
        from scripts.debug_bundle.rc_shadow import shadow_comparison

        rep = shadow_comparison(con, hs_run_id)
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "reason": f"{type(exc).__name__}: {exc}"[:200]}
    for key in ("would_have_forecast", "production_only"):
        if isinstance(rep.get(key), list):
            rep[f"n_{key}"] = len(rep[key])
            rep[key] = rep[key][:10]
    return rep


def _is_test_consistency(con, hs_run_id: str, expected: Optional[bool]) -> Dict[str, Any]:
    """Every table stamped for this run should agree on is_test.

    The poller dispatches stages over REST, where a workflow_dispatch boolean
    can arrive as the string "false" — so a production month being stamped as
    test data (or the reverse) is a live hazard worth asserting per stage.
    """
    per_table: Dict[str, Any] = {}
    seen: set = set()
    for table, run_col in _IS_TEST_TABLES.items():
        if not _has_table(con, table):
            continue
        where, params = [], []
        if hs_run_id:
            where.append(f"{run_col} = ?")
            params.append(hs_run_id)
        clause = f"WHERE {' AND '.join(where)}" if where else ""
        rows = _q(
            con,
            f"SELECT COALESCE(CAST(is_test AS VARCHAR),'(null)'), COUNT(*) FROM {table} {clause} GROUP BY 1",
            params,
        )
        if not rows:
            continue
        counts = {str(r[0]): int(r[1]) for r in rows}
        per_table[table] = counts
        for k, v in counts.items():
            if v:
                seen.add(k.lower())

    # With no run id the tables are read whole, and a database that has
    # carried test runs beside production ones holds both values by design.
    # The calibration workflow calls this with no run, and reported the
    # travelling DB's history as an INCONSISTENT stage every cycle.
    scoped = bool(hs_run_id)
    consistent = (len(seen) <= 1) if scoped else None
    matches_expected = None
    if scoped and expected is not None and seen:
        want = "true" if expected else "false"
        matches_expected = seen == {want}
    return {
        "scoped": scoped,
        "per_table": per_table,
        "distinct_values": sorted(seen),
        "consistent": consistent,
        "expected": expected,
        "matches_expected": matches_expected,
    }


def _cost(con, hs_run_id: str, fc_run_id: str, since: Optional[str]) -> Dict[str, Any]:
    """Spend by phase / call_type / model, run-scoped and windowed to this stage.

    llm_calls accumulates in the travelling DB, so an unscoped SUM would report
    every prior stage's spend as this stage's.
    """
    if not _has_table(con, "llm_calls"):
        return {"available": False}

    run_where, run_params = [], []
    ids = [i for i in (hs_run_id, fc_run_id) if i]
    if ids:
        placeholders = ",".join("?" for _ in ids)
        run_where.append(f"(hs_run_id IN ({placeholders}) OR run_id IN ({placeholders}))")
        run_params = ids + ids

    def rollup(extra_where: List[str], extra_params: List[Any], by: str) -> List[Dict[str, Any]]:
        where = run_where + extra_where
        clause = f"WHERE {' AND '.join(where)}" if where else ""
        rows = _q(
            con,
            f"""
            SELECT COALESCE({by}, '(none)'), COUNT(*), SUM(COALESCE(cost_usd,0)),
                   SUM(COALESCE(total_tokens,0))
            FROM llm_calls {clause} GROUP BY 1 ORDER BY 3 DESC
            """,
            run_params + extra_params,
        )
        return [
            {"key": str(r[0]), "n_calls": int(r[1]), "cost_usd": round(float(r[2] or 0), 4),
             "tokens": int(r[3] or 0)}
            for r in rows
        ]

    stage_where, stage_params = ([], [])
    if since:
        stage_where, stage_params = (["timestamp >= ?"], [since])

    def total(where: List[str], params: List[Any]) -> Dict[str, Any]:
        w = run_where + where
        clause = f"WHERE {' AND '.join(w)}" if w else ""
        rows = _q(
            con,
            f"SELECT COUNT(*), SUM(COALESCE(cost_usd,0)), SUM(COALESCE(total_tokens,0)) FROM llm_calls {clause}",
            run_params + params,
        )
        if not rows:
            return {"n_calls": 0, "cost_usd": 0.0, "tokens": 0}
        n, c, t = rows[0]
        return {"n_calls": int(n or 0), "cost_usd": round(float(c or 0), 4), "tokens": int(t or 0)}

    return {
        "available": True,
        "since": since,
        # False when no run id was given: run_total is then the database's
        # whole lifetime, and must never be printed as "this run".
        "run_scoped": bool(ids),
        "run_total": total([], []),
        "stage_total": total(stage_where, stage_params) if since else None,
        "run_by_phase": rollup([], [], "phase"),
        "stage_by_phase": rollup(stage_where, stage_params, "phase") if since else None,
        "stage_by_call_type": rollup(stage_where, stage_params, "call_type") if since else None,
        "stage_by_model": rollup(stage_where, stage_params, "model_id") if since else None,
    }


def _sibyl(con, hs_run_id: str, sibyl_run_id: str = "") -> Dict[str, Any]:
    """Coverage, budget and cost split for the Sibyl deep-research track.

    Sibyl runs 40+ minutes on Claude Opus under a $40 hard cap and was the only
    stage in the pipeline with no telemetry of any kind — plausibly the most
    expensive one, entirely unmeasured. Its llm_calls carry phase='sibyl' and
    the run's hs_run_id, so the generic cost rollup already itemises the spend;
    this adds what only sibyl_runs knows: whether the cap bit, and how much of
    the selected set was actually covered.
    """
    if not _has_table(con, "sibyl_runs"):
        return {"available": False}

    # Prefer the sibyl_run_id this run printed. Selecting the newest row for an
    # hs_run_id would silently report a PREVIOUS Sibyl run whenever this one was
    # gated out or died before persisting — exactly the stale-telemetry failure
    # these diagnostics exist to catch. Verified against the reference DB, where
    # the hs_run_id fallback resolved the previous day's run.
    if sibyl_run_id:
        where, params = "sibyl_run_id = ?", [sibyl_run_id]
    elif hs_run_id:
        where, params = "hs_run_id = ?", [hs_run_id]
    else:
        return {"available": False, "reason": "no sibyl_run_id or hs_run_id supplied"}

    rows = _q(
        con,
        f"""
        SELECT sibyl_run_id, model, k, aggregation,
               COALESCE(run_hard_cap_usd, 0), COALESCE(budget_capped, FALSE),
               COALESCE(run_cost_usd, 0), COALESCE(opus_cost_usd, 0),
               COALESCE(brave_cost_usd, 0), COALESCE(n_selected, 0),
               COALESCE(n_forecast, 0), COALESCE(n_skipped, 0),
               {"COALESCE(time_capped, FALSE)" if _has_column(con, "sibyl_runs", "time_capped") else "FALSE"}
        FROM sibyl_runs WHERE {where}
        ORDER BY created_at DESC LIMIT 1
        """,
        params,
    )
    if not rows:
        return {"available": False, "reason": f"no sibyl_runs row matching {where}"}

    r = rows[0]
    out = {
        "available": True,
        "sibyl_run_id": r[0],
        "model": r[1],
        "k": int(r[2] or 0),
        "aggregation": r[3],
        "run_hard_cap_usd": round(float(r[4] or 0), 2),
        "budget_capped": bool(r[5]),
        "run_cost_usd": round(float(r[6] or 0), 4),
        "opus_cost_usd": round(float(r[7] or 0), 4),
        "brave_cost_usd": round(float(r[8] or 0), 4),
        "n_selected": int(r[9] or 0),
        "n_forecast": int(r[10] or 0),
        "n_skipped": int(r[11] or 0),
        "time_capped": bool(r[12]),
    }

    if _has_table(con, "sibyl_forecasts"):
        status_rows = _q(
            con,
            "SELECT COALESCE(status,'(null)'), COUNT(*) FROM sibyl_forecasts "
            "WHERE sibyl_run_id = ? GROUP BY 1",
            [out["sibyl_run_id"]],
        )
        out["by_status"] = {str(s): int(n) for s, n in status_rows}

    # The evidence record (Oct 2026, Part 6): rows and stored characters for
    # this run, and the table's total, so its growth is visible run by run.
    if _has_table(con, "sibyl_evidence"):
        erow = _q(
            con,
            "SELECT COUNT(*), COALESCE(SUM(length(shown_text) + COALESCE(length(doc_text), 0)), 0) "
            "FROM sibyl_evidence WHERE sibyl_run_id = ?",
            [out["sibyl_run_id"]],
        )
        trow = _q(
            con,
            "SELECT COUNT(*), COALESCE(SUM(length(shown_text) + COALESCE(length(doc_text), 0)), 0) "
            "FROM sibyl_evidence",
        )
        out["evidence_table"] = {
            "run_rows": int(erow[0][0]) if erow else 0,
            "run_chars": int(erow[0][1]) if erow else 0,
            "table_rows": int(trow[0][0]) if trow else 0,
            "table_chars": int(trow[0][1]) if trow else 0,
        }

    # Tool health (Oct 2026). The July 2026 run lost all 216 searches to a
    # tripped breaker and still stored ten "ok" forecasts; a run whose share
    # of failed searches passes SIBYL_DEGRADED_SEARCH_FAIL_SHARE is degraded.
    counter_cols = ("n_search_calls", "n_search_failed", "n_breaker_trips", "n_docs_read")
    if all(_has_column(con, "sibyl_runs", c) for c in counter_cols):
        crow = _q(
            con,
            f"SELECT {', '.join(counter_cols)} FROM sibyl_runs WHERE sibyl_run_id = ? "
            "ORDER BY created_at DESC LIMIT 1",
            [out["sibyl_run_id"]],
        )
        if crow and crow[0][0] is not None:
            calls, failed, trips, docs = (int(x or 0) for x in crow[0])
            share = (failed / calls) if calls else None
            limit = _degraded_share()
            out["tools"] = {
                "n_search_calls": calls,
                "n_search_failed": failed,
                "n_breaker_trips": trips,
                "n_docs_read": docs,
                "search_fail_share": None if share is None else round(share, 4),
                "degraded_limit": limit,
            }
            out["degraded"] = bool(share is not None and share > limit)
            if out["degraded"]:
                out["degraded_reason"] = (
                    f"{failed} of {calls} searches failed ({100 * share:.0f}%, "
                    f"limit {100 * limit:.0f}%; {trips} breaker trip(s))"
                )

    # Research depth (Oct 2026, review Part 1): warned about, never failed.
    # A shallow run is a fact about the research, not a broken stage.
    depth_cols = ("median_docs_per_trial", "share_docs_wikipedia",
                  "share_trials_under_doc_gate", "steps_per_trial",
                  "tool_calls_per_trial", "n_submit_gate_unmet")
    present = [c for c in depth_cols if _has_column(con, "sibyl_runs", c)]
    if present:
        drow = _q(
            con,
            f"SELECT {', '.join(present)} FROM sibyl_runs WHERE sibyl_run_id = ? "
            "ORDER BY created_at DESC LIMIT 1",
            [out["sibyl_run_id"]],
        )
        if drow:
            depth = {c: drow[0][i] for i, c in enumerate(present)}
            median_floor, wiki_limit = _depth_limits()
            warnings: List[str] = []
            med = depth.get("median_docs_per_trial")
            if med is not None and float(med) < median_floor:
                warnings.append(
                    f"median documents per trial {float(med):.1f} is below {median_floor:g}"
                )
            wiki = depth.get("share_docs_wikipedia")
            if wiki is not None and float(wiki) > wiki_limit:
                warnings.append(
                    f"{100 * float(wiki):.0f}% of documents read were Wikipedia "
                    f"(limit {100 * wiki_limit:.0f}%)"
                )
            out["research_depth"] = depth
            out["depth_warnings"] = warnings
    return out


def _depth_limits() -> tuple:
    try:
        from sibyl.config import DEPTH_WARN_MEDIAN_DOCS, WIKIPEDIA_WARN_SHARE  # noqa: PLC0415

        return float(DEPTH_WARN_MEDIAN_DOCS), float(WIKIPEDIA_WARN_SHARE)
    except Exception:  # noqa: BLE001
        return 5.0, 0.5


def _degraded_share() -> float:
    try:
        from sibyl.config import DEGRADED_SEARCH_FAIL_SHARE  # noqa: PLC0415

        return float(DEGRADED_SEARCH_FAIL_SHARE)
    except Exception:  # noqa: BLE001
        return 0.20


def _markdown(rep: Dict[str, Any]) -> str:
    L: List[str] = [f"### Stage health — `{rep['stage']}`", ""]
    if rep.get("hs_run_id"):
        L.append(f"hs_run: `{rep['hs_run_id']}`")
        L.append("")

    g = rep.get("grounding") or {}
    if g.get("available"):
        L.append("**Grounding**")
        L.append("")
        rows = [(k, g.get(k) or {}) for k in ("rc", "triage")]
        rows = [(k, s) for k, s in rows if s.get("n_calls")]
        if rows:
            L.append("| pass | calls | no-backend | % |")
            L.append("|---|--:|--:|--:|")
            for k, s in rows:
                L.append(f"| {k} | {s['n_calls']} | {s['n_no_backend']} | {s['no_backend_pct']}% |")
        else:
            # An empty table is ambiguous between "grounding failed entirely"
            # and "grounding happened in an earlier stage". Say which.
            scope = "this stage's window" if rep.get("since") else "this run"
            L.append(f"_No grounding calls in {scope} — grounding runs in the hs_submit "
                     f"and hs_rc_collect stages._")
        L.append("")
        for k in ("rc", "triage"):
            for mid, v in ((g.get(k) or {}).get("no_backend_by_reason") or {}).items():
                L.append(f"- `{k}`: {v['n_calls']} call(s) — {v['reason']}")
        L.append("")

    rc = rep.get("rc_levels") or {}
    if rc.get("available") and rc.get("n_rows"):
        lv = ", ".join(f"L{k}={v}" for k, v in sorted(rc["by_level"].items()))
        tr = ", ".join(f"T{k}={v}" for k, v in sorted(rc["by_track"].items()))
        L.append(f"**RC levels** ({rc['n_rows']} triage rows): {lv} · tracks: {tr}")
        L.append("")

    sh = rep.get("rc_shadow") or {}
    if sh.get("available"):
        lv = ", ".join(f"L{k}={v}" for k, v in sorted((sh.get("shadow_levels") or {}).items()))
        L.append(
            f"**RC shadow** (`{sh.get('model_id')}`, stored, never used): {sh['n_ok']} ok of "
            f"{sh['n_rows']}, {lv}; exact agreement {sh.get('exact_agreement')}; "
            f"would have forecast {sh.get('n_would_have_forecast', 0)}, production only "
            f"{sh.get('n_production_only', 0)}; ${sh.get('cost_usd', 0):.2f}, "
            f"{sh.get('n_failures', 0)} failed, {sh.get('n_skipped_cap', 0)} skipped by the cap"
        )
        L.append("")

    it = rep.get("is_test") or {}
    if it.get("per_table"):
        if it.get("scoped", True):
            status = "consistent" if it["consistent"] else "**INCONSISTENT**"
            exp = it.get("matches_expected")
            extra = "" if exp is None else (" · matches expected" if exp else " · **does NOT match expected**")
            L.append(f"**is_test**: {status} — values {it['distinct_values']}{extra}")
        else:
            L.append(
                f"**is_test** (whole database — no run given, so not checked): "
                f"values {it['distinct_values']}"
            )
        # Always render the per-table counts, not just on failure. When this
        # first fired in production the summary said "INCONSISTENT" but the
        # breakdown was only in the JSON artifact — and artifacts are exactly
        # what a restricted-network reader cannot fetch, so the finding was
        # visible but undiagnosable.
        L.append("")
        L.append("| table | " + " | ".join(sorted({k for c in it["per_table"].values() for k in c})) + " |")
        keys = sorted({k for c in it["per_table"].values() for k in c})
        L.append("|---|" + "--:|" * len(keys))
        for table, counts in sorted(it["per_table"].items()):
            L.append(f"| {table} | " + " | ".join(str(counts.get(k, 0)) for k in keys) + " |")
        L.append("")

    sb = rep.get("sibyl") or {}
    if sb.get("available"):
        cap = "**CAPPED**" if sb["budget_capped"] else "ok"
        tcap = "**CAPPED**" if sb.get("time_capped") else "ok"
        L.append(
            f"**Sibyl** `{sb['sibyl_run_id']}` — {sb['model']}, K={sb['k']}, "
            f"{sb['aggregation']}"
        )
        L.append("")
        L.append(
            f"Coverage {sb['n_forecast']}/{sb['n_selected']} selected "
            f"({sb['n_skipped']} skipped) · budget {cap} "
            f"(${sb['run_cost_usd']} of ${sb['run_hard_cap_usd']} cap) · time {tcap} · "
            f"opus ${sb['opus_cost_usd']} + brave ${sb['brave_cost_usd']}"
        )
        L.append("")
        ev = sb.get("evidence_table") or {}
        if ev:
            L.append(
                f"Evidence record: {ev['run_rows']} row(s), {ev['run_chars']:,} chars this run · "
                f"table {ev['table_rows']} row(s), {ev['table_chars']:,} chars"
            )
            L.append("")
        tools = sb.get("tools") or {}
        if tools:
            L.append(
                f"Tools: {tools['n_search_calls']} searches, {tools['n_search_failed']} failed, "
                f"{tools['n_breaker_trips']} breaker trip(s), {tools['n_docs_read']} document(s) read"
            )
            L.append("")
        if sb.get("degraded"):
            L.append(f"**DEGRADED** — {sb.get('degraded_reason')}")
            L.append("")
        depth = sb.get("research_depth") or {}
        if depth:
            med = depth.get("median_docs_per_trial")
            wiki = depth.get("share_docs_wikipedia")
            L.append(
                "Research depth: median "
                + ("—" if med is None else f"{float(med):.1f}")
                + " document(s) per trial · Wikipedia share "
                + ("—" if wiki is None else f"{100 * float(wiki):.0f}%")
                + f" · {depth.get('n_submit_gate_unmet') or 0} trial(s) ended at the "
                "step limit with the submit gate unmet"
            )
            L.append("")
            for w in sb.get("depth_warnings") or []:
                L.append(f"**Shallow research** — {w}")
            if sb.get("depth_warnings"):
                L.append("")
        if sb.get("by_status"):
            L.append("| status | questions |")
            L.append("|---|--:|")
            for status, n in sorted(sb["by_status"].items()):
                L.append(f"| {status} | {n} |")
            L.append("")

    c = rep.get("cost") or {}
    if c.get("available"):
        rt = c["run_total"]
        label = "run to date" if c.get("run_scoped", True) else "database lifetime (no run given)"
        L.append(f"**Cost** — {label}: {rt['n_calls']} calls, ${rt['cost_usd']}, {rt['tokens']} tokens")
        st = c.get("stage_total")
        if st:
            L.append("")
            L.append(f"This stage (since {c['since']}): {st['n_calls']} calls, ${st['cost_usd']}, {st['tokens']} tokens")
            rows = [r for r in (c.get("stage_by_phase") or []) if r["n_calls"]]
            if rows:
                L.append("")
                L.append("| phase | calls | cost | tokens |")
                L.append("|---|--:|--:|--:|")
                for r in rows:
                    L.append(f"| {r['key']} | {r['n_calls']} | ${r['cost_usd']} | {r['tokens']} |")
        L.append("")
    return "\n".join(L)


def _cycle_cost(con) -> Dict[str, Any]:
    """The whole monthly cycle against its budget (pythia/cycle_budget.py)."""
    try:
        from pythia.cycle_budget import cycle_report

        return cycle_report(con)
    except Exception as exc:  # noqa: BLE001 - diagnostics only
        return {"cycle": "", "error": type(exc).__name__}


def _emit_summary(text: str) -> None:
    path = os.getenv("GITHUB_STEP_SUMMARY")
    if not path:
        return
    try:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(text + "\n")
    except Exception as exc:  # pragma: no cover - diagnostics only
        print(f"[warn] could not write step summary: {type(exc).__name__}: {exc}")


def _expected_is_test() -> Optional[bool]:
    raw = os.getenv("PYTHIA_TEST_MODE")
    if raw is None or raw == "":
        return None
    return raw.strip().lower() in ("1", "true", "yes")


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db", default=DEFAULT_DB_URL)
    p.add_argument("--stage", default=os.getenv("PIPELINE_STAGE", "unknown"))
    p.add_argument("--hs-run-id", default="")
    p.add_argument("--fc-run-id", default="")
    p.add_argument("--since", default="", help="ISO timestamp marking this stage's start")
    p.add_argument(
        "--sibyl-run-id",
        default="",
        help="Pin the Sibyl section to this run rather than the newest for the hs run.",
    )
    p.add_argument("--out", default="")
    args = p.parse_args(argv)

    db = args.db
    db_path = db[len("duckdb:///"):] if db.startswith("duckdb:///") else db
    if not os.path.exists(db_path):
        print(f"[warn] DuckDB database not found at {db_path}")
        return 0

    try:
        con = duckdb.connect(db_path, read_only=True)
    except Exception as exc:  # pragma: no cover - diagnostics only
        print(f"[warn] could not open DuckDB at {db_path}: {type(exc).__name__}: {exc}")
        return 0

    since = args.since.strip() or None
    hs_run_id = args.hs_run_id.strip()
    try:
        rep = {
            "stage": args.stage,
            "hs_run_id": hs_run_id,
            "fc_run_id": args.fc_run_id.strip(),
            "since": since,
            "grounding": _grounding(con, hs_run_id, since),
            "rc_levels": _rc_levels(con, hs_run_id),
            "is_test": _is_test_consistency(con, hs_run_id, _expected_is_test()),
            "cost": _cost(con, hs_run_id, args.fc_run_id.strip(), since),
            "sibyl": _sibyl(con, hs_run_id, args.sibyl_run_id.strip()),
            "rc_shadow": _rc_shadow(con, hs_run_id),
            "cycle_cost": _cycle_cost(con),
        }
    finally:
        try:
            con.close()
        except Exception:
            pass

    out = args.out or f"diagnostics/stage_health__{args.stage}.json"
    try:
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(rep, fh, indent=2, default=str)
        print(f"wrote {out}")
    except Exception as exc:  # pragma: no cover - diagnostics only
        print(f"[warn] could not write {out}: {type(exc).__name__}: {exc}")

    md = _markdown(rep)
    cycle = rep["cycle_cost"]
    if cycle.get("cycle"):
        from pythia.cycle_budget import render

        md += "\n" + render(cycle)
    if (cycle.get("total_usd") or 0) > (cycle.get("warn_usd") or float("inf")):
        print(
            f"::warning title=Cycle cost::USD {cycle['total_usd']:.2f} spent this cycle, past the "
            f"{cycle['warn_usd']:.0f} mark of a {cycle['budget_usd']:.0f} budget"
        )
    print(md)
    _emit_summary(md)

    # Warnings: each names a condition that silently degrades a run.
    g = rep["grounding"]
    if g.get("available"):
        for k in ("rc", "triage"):
            s = g.get(k) or {}
            breaker = (s.get("no_backend_by_reason") or {}).get(GROUNDING_BREAKER_MODEL_ID)
            if breaker:
                print(
                    f"::warning title=Brave breaker tripped::{breaker['n_calls']} {k} grounding "
                    f"call(s) at stage {args.stage} got no evidence because the Brave circuit "
                    f"breaker was tripped; ungrounded hazards are blocked from forecasting."
                )
            if s.get("n_calls") and s.get("no_backend_pct", 0) >= 50.0:
                print(
                    f"::warning title=Grounding largely failed::{s['no_backend_pct']}% of {k} "
                    f"grounding calls at stage {args.stage} returned no backend evidence."
                )

    it = rep["is_test"]
    if it["per_table"] and it.get("scoped", True) and not it["consistent"]:
        print(
            f"::warning title=is_test inconsistent::stage {args.stage} has mixed is_test values "
            f"{it['distinct_values']} across stamped tables for this run."
        )
    if it.get("matches_expected") is False:
        print(
            f"::warning title=is_test does not match PYTHIA_TEST_MODE::expected "
            f"{it['expected']} but stamped values are {it['distinct_values']} at stage {args.stage}."
        )

    sb = rep.get("sibyl") or {}
    if sb.get("degraded"):
        print(f"::warning title=Sibyl research degraded::{sb.get('degraded_reason')}")
    for w in sb.get("depth_warnings") or []:
        print(f"::warning title=Sibyl research shallow::{w}")

    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
