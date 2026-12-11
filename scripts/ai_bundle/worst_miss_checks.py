# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""``worst_miss_checks``: a suggested cause for each worst case candidate.

The monthly skill report lists the worst new (question, horizon) pairs per
score family (``case_candidates``). This module puts mechanical checks beside
each one, so the report can tell a pipeline fault from a bad judgement:

* ``pipeline``: ``member_missing``, ``forecast_missing``, ``format_or_bucket``,
  ``grounding_empty``;
* ``data_input``: ``inject_stale_or_missing``, ``base_rate_rewritten``,
  ``prompt_block_issue``;
* ``resolution``: ``scale_jump``, ``rewritten_after_first_record``,
  ``fallback_source``, ``zero_vs_no_data``;
* ``judgement``: ``overconfident``.

Each flag carries a ``code``, an ``evidence`` string quoting the stored
values and its ``class``. ``suggested_class`` is the first class that fired,
in the order above, else ``reasoning_unflagged``. It is a SUGGESTION for the
report writer to confirm against the case study, never a finding.

The round-level ``missed`` block lists questions a scored run asked where
the primary aggregate has no forecast on one or more horizons.

Read-only. A failed lookup costs only its own flag and is named in
``lookup_problems``; the section never raises into the report.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from scripts.ai_bundle.common import column_exists, table_exists

CLASS_ORDER = ("pipeline", "data_input", "resolution", "judgement")
UNFLAGGED = "reasoning_unflagged"
FLAG_CLASS = {
    "member_missing": "pipeline",
    "forecast_missing": "pipeline",
    "format_or_bucket": "pipeline",
    "grounding_empty": "pipeline",
    "inject_stale_or_missing": "data_input",
    "base_rate_rewritten": "data_input",
    "prompt_block_issue": "data_input",
    "scale_jump": "resolution",
    "rewritten_after_first_record": "resolution",
    "fallback_source": "resolution",
    "zero_vs_no_data": "resolution",
    "overconfident": "judgement",
}

#: An SPD vector whose sum is further than this from 1 before normalisation.
SUM_TOLERANCE = 0.02
#: A resolved value this many times the last value shown, or this fraction of it.
SCALE_FACTOR = 10.0
#: Mass on a single missed bucket, and a binary probability, that count as overconfident.
SPD_OVERCONFIDENT = 0.9
BINARY_OVERCONFIDENT = 0.95
#: Aggregate names a primary can be (the forecast-of-record chain and overrides).
AGGREGATE_PREFIXES = ("ensemble", "track2_")
GROUNDING_SENTINELS = ("grounding-failed", "grounding-breaker-tripped", "grounding-unavailable")

NOTE = ("suggested_class is a suggestion for the report writer to confirm against the case "
        "study, not a finding: a flag says a mechanical check fired, not that it caused the "
        "miss. Confirm reasoning_unflagged only after reading the trace.")


def _is_aggregate(name: str) -> bool:
    return any(str(name).startswith(p) for p in AGGREGATE_PREFIXES)


def _num(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def _fmt(v: Any) -> str:
    f = _num(v)
    if f is None:
        return "null"
    return f"{f:,.0f}" if abs(f) >= 100 else f"{f:g}"


# ---------------------------------------------------------------------------
# Facts gathered from each question record while the bundle streams them
# ---------------------------------------------------------------------------


def _raw_vectors(response_text: Any) -> dict[str, list[float]] | None:
    """{month_key: probs} from a member's raw answer, before any normalising;
    None when it will not parse."""
    if not response_text:
        return None
    text = str(response_text)
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except (ValueError, TypeError):
        return None
    spds = obj.get("spds") if isinstance(obj, dict) else None
    if not isinstance(spds, dict):
        return None
    out: dict[str, list[float]] = {}
    for k, v in spds.items():
        if isinstance(v, dict):
            v = v.get("probs") or v.get("probabilities")
        if isinstance(v, list):
            vals = [_num(x) for x in v]
            if all(x is not None for x in vals):
                out[str(k)] = vals  # type: ignore[assignment]
    return out or None


def record_facts(record: Mapping[str, Any]) -> dict[str, Any]:
    """The fields of one question record the checks read, small enough to
    hold for every question while the records themselves are released."""
    q = record.get("question") or {}
    members = []
    for m in record.get("members") or []:
        spd = m.get("spd") if isinstance(m.get("spd"), dict) else {}
        raw = _raw_vectors(m.get("response_text"))
        members.append({
            "model_name": m.get("model_name"),
            "status": m.get("status"),
            "ok": m.get("ok"),
            "parse_mode": spd.get("parse_mode"),
            "error_text": (str(m.get("error_text"))[:200] if m.get("error_text") else None),
            "raw_sums": ({k: round(sum(v), 4) for k, v in raw.items()} if raw else None),
            "raw_lengths": ({k: len(v) for k, v in raw.items()} if raw else None),
        })
    ensemble = {}
    for name, grid in (record.get("ensemble") or {}).items():
        if not _is_aggregate(name):
            continue
        months = {}
        for mi, buckets in ((grid or {}).get("months") or {}).items():
            try:
                ordered = sorted(buckets.items(), key=lambda kv: int(kv[0]))
            except (TypeError, ValueError):
                continue
            months[str(mi)] = [_num(p) for _b, p in ordered]
        ensemble[name] = {"months": months, "status": (grid or {}).get("status")}
    grounding = record.get("grounding")
    packs = None
    if isinstance(grounding, list):
        packs = [{"kind": g.get("kind"), "grounded": g.get("grounded"),
                  "n_sources": len(g.get("sources") or []) if isinstance(g.get("sources"), list) else 0}
                 for g in grounding]
    injects = []
    for name, st in (record.get("inject_status") or {}).items():
        if not isinstance(st, dict) or st.get("applicable") is False:
            continue
        if st.get("stale") or st.get("available") is False:
            injects.append({"inject": name, "available": st.get("available"),
                            "stale": bool(st.get("stale")), "reason": st.get("reason")})
    shown = record.get("base_rate_shown") or {}
    acled = shown.get("acled") if isinstance(shown.get("acled"), dict) else {}
    months = [mm for mm in (acled.get("months") or []) if isinstance(mm, dict)]
    rewritten = [mm.get("month") for mm in months if mm.get("updated_after_forecast") is True]
    last_shown = None
    if months:
        last = months[-1]
        last_shown = {"value": last.get("value"), "month": last.get("month"),
                      "source": f"{acled.get('source_table') or 'acled_monthly_fatalities'} "
                                "(the prompt's trajectory block)"}
    realized = {}
    for r in (record.get("outcome") or {}).get("resolutions") or []:
        if r.get("horizon_m") is not None:
            realized[int(r["horizon_m"])] = r.get("realized_bucket")
    return {
        "iso3": q.get("iso3"), "hs_run_id": q.get("hs_run_id"),
        # Voting members only: shadows, prompt lanes and recalibration copies
        # are not part of what the lineup asked to vote.
        "lineup_members": [m.get("model_name") for m in (record.get("lineup") or {}).get("members") or []
                           if not m.get("shadow") and "__" not in str(m.get("model_name") or "")],
        "members": members, "ensemble": ensemble, "grounding": packs,
        "has_triage": bool(record.get("triage") or record.get("regime_change")),
        "injects_flagged": injects, "base_rate_rewritten_months": rewritten,
        "last_shown": last_shown, "realized_bucket": realized,
    }


# ---------------------------------------------------------------------------
# The checks, one candidate at a time
# ---------------------------------------------------------------------------


def _flag(code: str, evidence: str) -> dict[str, str]:
    return {"code": code, "evidence": evidence, "class": FLAG_CLASS[code]}


def _n_buckets(metric: str) -> int | None:
    try:
        from pythia.buckets import n_buckets_for

        n = n_buckets_for(metric)
        return n or None
    except Exception:  # noqa: BLE001
        return None


def check_pipeline(cand: Mapping[str, Any], f: Mapping[str, Any]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    family = "binary" if str(cand.get("metric")).upper() == "EVENT_OCCURRENCE" else "spd"
    track = str(cand.get("track"))
    members = f.get("members") or []
    lineup = [m for m in f.get("lineup_members") or [] if m]
    members = [m for m in members if "__" not in str(m.get("model_name") or "")]
    ok_members = {m["model_name"] for m in members
                  if m.get("model_name") and str(m.get("status") or "ok").lower() == "ok"
                  and m.get("ok") is not False}
    bad = [m for m in members if m.get("model_name") not in ok_members]
    if track == "1" and lineup:
        absent = sorted(set(lineup) - ok_members)
        if absent:
            out.append(_flag("member_missing",
                             f"{len(ok_members)} of {len(lineup)} lineup members forecast; "
                             f"missing or failed: {', '.join(absent)}"))
    elif bad:
        out.append(_flag("member_missing", "member status not ok: " + ", ".join(
            f"{m.get('model_name')}={m.get('status')}" for m in bad)))
    repaired = [m for m in members if (m.get("parse_mode") or "ok") != "ok"]
    if repaired:
        out.append(_flag("member_missing", "member output repaired: " + ", ".join(
            f"{m.get('model_name')} parse_mode={m.get('parse_mode')}" for m in repaired)))

    prim = cand.get("primary_model")
    grid = (f.get("ensemble") or {}).get(prim) if prim else None
    months = (grid or {}).get("months") or {}
    missing_h = [h for h in range(1, 7)
                 if not any((p or 0) > 0 for p in months.get(str(h)) or [])]
    if not prim or grid is None:
        out.append(_flag("forecast_missing", f"no primary aggregate grid stored (primary={prim})"))
    elif missing_h:
        out.append(_flag("forecast_missing",
                         f"{prim} has no forecast on horizon(s) {missing_h}"))

    if family == "spd":
        k = _n_buckets(cand.get("metric"))
        problems = []
        for m in members:
            for mk, s in (m.get("raw_sums") or {}).items():
                if abs(s - 1.0) > SUM_TOLERANCE:
                    problems.append(f"{m.get('model_name')} {mk} summed to {s:g} before normalising")
            if k:
                for mk, n in (m.get("raw_lengths") or {}).items():
                    if n != k:
                        problems.append(f"{m.get('model_name')} {mk} gave {n} buckets, scored on {k}")
        if k and grid is not None:
            for mi, vec in months.items():
                if len(vec) != k:
                    problems.append(f"{prim} month {mi} stored {len(vec)} buckets, scored on {k}")
                    break
        if problems:
            out.append(_flag("format_or_bucket", "; ".join(problems[:4])
                             + (f" (+{len(problems) - 4} more)" if len(problems) > 4 else "")))

    packs = f.get("grounding")
    empty = []
    if packs:
        empty = [p for p in packs if p.get("grounded") is False or not p.get("n_sources")]
        if empty:
            out.append(_flag("grounding_empty", "grounding pack(s) with no sources: " + ", ".join(
                f"{p.get('kind')} grounded={p.get('grounded')} sources={p.get('n_sources')}" for p in empty)))
    elif f.get("has_triage"):
        out.append(_flag("grounding_empty", "no grounding pack stored for the question's country "
                                            "and hazard although the horizon scan ran"))
    sent = f.get("grounding_sentinels") or []
    if sent and not empty:
        out.append(_flag("grounding_empty", "llm_calls logged " + ", ".join(sent)
                         + " for this country and hazard (no backend answered, or the breaker was open)"))
    return out


def check_data_input(cand: Mapping[str, Any], f: Mapping[str, Any],
                     gdacs_block: Mapping[str, Any] | None,
                     gdacs_event_months_db: Any, min_history_months: int) -> list[dict[str, str]]:
    out = []
    inj = f.get("injects_flagged") or []
    if inj:
        out.append(_flag("inject_stale_or_missing", "; ".join(
            f"{i['inject']}: " + ("stale" if i.get("stale") else "unavailable")
            + (f" ({i['reason']})" if i.get("reason") else "") for i in inj)))
    rew = [m for m in f.get("base_rate_rewritten_months") or [] if m]
    if rew:
        out.append(_flag("base_rate_rewritten",
                         f"base-rate rows for {', '.join(map(str, rew))} were updated after the forecast"))
    b = gdacs_block
    if b:
        issues = []
        if b.get("error"):
            issues.append(f"block would not parse ({b['error']})")
        else:
            if b.get("repeated_months"):
                issues.append(f"repeated months {b['repeated_months']}")
            if not b.get("history_unavailable"):
                if b.get("event_months") == 0 and (gdacs_event_months_db or 0) > 0:
                    issues.append(f"0 event months shown where the DB holds {gdacs_event_months_db}")
                tm = b.get("total_months")
                if tm is not None and tm < min_history_months:
                    issues.append(f"a rate over {tm} months, under {min_history_months}")
        if issues:
            out.append(_flag("prompt_block_issue", "GDACS history block: " + "; ".join(issues)))
    return out


#: (hazard, metric) -> source_desc markers of the first-choice source. A
#: resolution whose source_desc carries none of them came from a lower rung.
#: FL/TC: EM-DAT is stood down, so ReliefWeb extraction is the top rung in
#: service; a zero from detection absence is not a fallback.
FIRST_CHOICE = {
    ("ACE", "FATALITIES"): ("acled_monthly_fatalities",),
    ("ACE", "PA"): ("idmc",),
    ("FL", "PA"): (":emdat:", ":reliefweb_extracted:", "detection_absence"),
    ("TC", "PA"): (":emdat:", ":reliefweb_extracted:", "detection_absence"),
    ("DR", "PHASE3PLUS_IN_NEED"): ("fews net",),
    ("FL", "EVENT_OCCURRENCE"): ("gdacs",),
    ("DR", "EVENT_OCCURRENCE"): ("gdacs",),
    ("TC", "EVENT_OCCURRENCE"): ("gdacs",),
}


def check_resolution(cand: Mapping[str, Any], f: Mapping[str, Any],
                     dates: Mapping[str, Any] | None,
                     last_observed: Mapping[str, Any] | None) -> list[dict[str, str]]:
    out = []
    family = "binary" if str(cand.get("metric")).upper() == "EVENT_OCCURRENCE" else "spd"
    value = _num(cand.get("resolved_value"))
    desc = str(cand.get("source_desc") or "")
    shown = f.get("last_shown") or last_observed
    if family == "spd" and shown and value is not None:
        prev = _num(shown.get("value"))
        if prev is not None and prev > 0 and value > 0:
            ratio = value / prev
            if ratio >= SCALE_FACTOR or ratio <= 1.0 / SCALE_FACTOR:
                out.append(_flag("scale_jump",
                                 f"resolved {_fmt(value)} ({desc or 'source unknown'}) against "
                                 f"{_fmt(prev)} for {shown.get('month')} from {shown.get('source')}; "
                                 f"ratio {ratio:.3g}: a possible unit, scale or source mismatch, "
                                 "not proof of one"))
    if dates:
        first, now = _num(dates.get("first_value")), _num(dates.get("value"))
        if first is not None and now is not None and abs(first - now) > 1e-9:
            out.append(_flag("rewritten_after_first_record",
                             f"first recorded {_fmt(first)} on {dates.get('first_recorded')}, "
                             f"now {_fmt(now)}"))
    key = (str(cand.get("hazard_code")).upper(), str(cand.get("metric")).upper())
    markers = FIRST_CHOICE.get(key)
    if markers and desc and desc != "zero_default":
        if not any(mk in desc.lower() for mk in markers):
            out.append(_flag("fallback_source",
                             f"resolved from {desc} ({cand.get('resolution_reading') or 'reading unknown'}); "
                             f"first choice for {key[0]}/{key[1]} is {' or '.join(markers)}"))
    if value == 0:
        if desc == "zero_default":
            out.append(_flag("zero_vs_no_data", "zero from an absence of source rows (zero_default), "
                                                "not a recorded zero"))
        elif not desc:
            out.append(_flag("zero_vs_no_data", "zero with no source_desc recorded"))
        elif any(w in desc.lower() for w in ("no_data", "not_reported", "unreported", "missing")):
            out.append(_flag("zero_vs_no_data", f"zero where the source carries a no-data marker ({desc})"))
    return out


def check_judgement(cand: Mapping[str, Any], f: Mapping[str, Any]) -> list[dict[str, str]]:
    family = "binary" if str(cand.get("metric")).upper() == "EVENT_OCCURRENCE" else "spd"
    prim = cand.get("primary_model")
    h = cand.get("horizon_m")
    vec = (((f.get("ensemble") or {}).get(prim) or {}).get("months") or {}).get(str(h))
    if not vec:
        return []
    if family == "binary":
        p = _num(vec[0])
        value = _num(cand.get("resolved_value"))
        if p is None or value is None:
            return []
        happened = value >= 1
        if (p >= BINARY_OVERCONFIDENT and not happened) or (p <= 1 - BINARY_OVERCONFIDENT and happened):
            return [_flag("overconfident", f"{prim} gave P(event)={p:.3g}; the event "
                                           f"{'occurred' if happened else 'did not occur'}")]
        return []
    realized = (f.get("realized_bucket") or {}).get(int(h)) if h is not None else None
    if realized is None:
        return []
    probs = [p or 0.0 for p in vec]
    top = max(range(len(probs)), key=lambda i: probs[i])
    if probs[top] >= SPD_OVERCONFIDENT and top + 1 != int(realized):
        return [_flag("overconfident", f"{prim} put {probs[top]:.3g} on bucket {top + 1}; "
                                       f"the outcome fell in bucket {realized}")]
    return []


def suggested_class(flags: Sequence[Mapping[str, Any]]) -> str:
    fired = {fl.get("class") for fl in flags}
    return next((c for c in CLASS_ORDER if c in fired), UNFLAGGED)


# ---------------------------------------------------------------------------
# DB lookups (read-only, each guarded)
# ---------------------------------------------------------------------------


def grounding_sentinels(con, hs_run_id: Any, iso3: Any, hazard: Any) -> list[str]:
    if con is None or not hs_run_id or not table_exists(con, "llm_calls"):
        return []
    for col in ("hs_run_id", "iso3", "hazard_code", "model_id"):
        if not column_exists(con, "llm_calls", col):
            return []
    hz = str(hazard or "").upper()
    rows = con.execute(
        "SELECT hazard_code, model_id, COUNT(*) FROM llm_calls WHERE hs_run_id = ? "
        "AND upper(iso3) = ? AND upper(hazard_code) IN (?, ?) "
        "AND model_id IN (SELECT UNNEST(?::VARCHAR[])) GROUP BY 1, 2 ORDER BY 1, 2",
        [str(hs_run_id), str(iso3 or "").upper(), f"GROUNDING_{hz}", f"TRIAGE_GROUNDING_{hz}",
         list(GROUNDING_SENTINELS)],
    ).fetchall()
    return [f"{m} x{n} ({hc})" for hc, m, n in rows]


def last_observed(con, meta: Mapping[str, Any]) -> dict[str, Any] | None:
    """The persistence reference's input: the last value of the resolving
    series before the window, for the classes the prompt shows one for."""
    if con is None:
        return None
    from pythia.tools.base_rate_spd import last_observed_value

    as_of = meta.get("window_start_date") or meta.get("window_start")
    if as_of is None:
        return None
    got = last_observed_value(con, str(meta.get("iso3") or ""), str(meta.get("hazard_code") or ""),
                              str(meta.get("metric") or ""), as_of)
    if not got:
        return None
    value, ym, source = got
    return {"value": value, "month": ym, "source": f"{source} (last observed before the window)"}


def _window_meta(con, qid: str) -> dict[str, Any]:
    if con is None or not table_exists(con, "questions"):
        return {}
    cols = [c for c in ("iso3", "hazard_code", "metric", "window_start_date")
            if column_exists(con, "questions", c)]
    if not cols:
        return {}
    row = con.execute(f"SELECT {', '.join(cols)} FROM questions WHERE question_id = ? LIMIT 1",
                      [qid]).fetchone()
    return dict(zip(cols, row)) if row else {}


# ---------------------------------------------------------------------------
# The section
# ---------------------------------------------------------------------------


def build_worst_miss_checks(con, candidates: Mapping[str, Any],
                            facts: Mapping[str, Mapping[str, Any]],
                            dates: Mapping[tuple[str, int], Mapping[str, Any]]) -> dict[str, Any]:
    """Flags for every worst candidate; ``candidates`` is ``case_candidates``."""
    if not isinstance(candidates, Mapping) or candidates.get("stub"):
        reason = (candidates or {}).get("reason") if isinstance(candidates, Mapping) else None
        return {"stub": True, "reason": f"case_candidates unavailable: {reason or 'no candidates'}"}
    try:
        from forecaster.gdacs_history import MIN_HISTORY_MONTHS
    except Exception:  # noqa: BLE001
        MIN_HISTORY_MONTHS = 24
    problems: list[str] = []
    out: dict[str, Any] = {}
    for family, block in sorted((candidates.get("by_family") or {}).items()):
        rows = []
        for cand in block.get("worst") or []:
            qid = cand["question_id"]
            qf = facts.get(qid) or {}
            f = dict(qf.get("miss_checks") or {})
            try:
                f["grounding_sentinels"] = grounding_sentinels(
                    con, f.get("hs_run_id"), f.get("iso3"), cand.get("hazard_code"))
            except Exception as exc:  # noqa: BLE001
                problems.append(f"{qid} grounding lookup: {type(exc).__name__}: {exc}")
            lo = None
            if not f.get("last_shown") and family == "spd":
                try:
                    lo = last_observed(con, {**_window_meta(con, qid), **cand})
                except Exception as exc:  # noqa: BLE001
                    problems.append(f"{qid} last observed value: {type(exc).__name__}: {exc}")
            flags = []
            checks = (
                ("pipeline", check_pipeline, (cand, f)),
                ("data_input", check_data_input, (cand, f, qf.get("gdacs_block"),
                                                   qf.get("gdacs_event_months_db"), MIN_HISTORY_MONTHS)),
                ("resolution", check_resolution, (cand, f, dates.get((qid, int(cand["horizon_m"]))), lo)),
                ("judgement", check_judgement, (cand, f)),
            )
            for name, fn, args in checks:
                try:
                    flags.extend(fn(*args))
                except Exception as exc:  # noqa: BLE001
                    problems.append(f"{qid} {name} checks: {type(exc).__name__}: {exc}")
            if not qf.get("miss_checks"):
                problems.append(f"{qid}: no record facts; only the resolution checks could run")
            rows.append({
                "question_id": qid, "horizon_m": cand.get("horizon_m"),
                "hazard_code": cand.get("hazard_code"), "metric": cand.get("metric"),
                "track": cand.get("track"), "primary_model": cand.get("primary_model"),
                "excess_over_climatology": cand.get("excess_over_climatology"),
                "flags": flags, "suggested_class": suggested_class(flags),
            })
        out[family] = {"worst": rows,
                       "suggested_class_counts": dict(sorted(Counter(r["suggested_class"] for r in rows).items()))}
    return {"note": NOTE, "class_order": list(CLASS_ORDER) + [UNFLAGGED],
            "flag_classes": FLAG_CLASS, "by_family": out, "lookup_problems": problems}


# ---------------------------------------------------------------------------
# missed: questions asked where the primary has no forecast on some horizon
# ---------------------------------------------------------------------------


def _asked(con, run_id: str) -> list[tuple[str, Any, Any, Any]]:
    """[(question_id, hazard, metric, track)] the run asked."""
    rows: list[tuple] = []
    if table_exists(con, "run_questions") and column_exists(con, "run_questions", "forecaster_run_id"):
        rows = con.execute(
            "SELECT DISTINCT rq.question_id, COALESCE(rq.hazard_code, q.hazard_code), "
            "COALESCE(rq.metric, q.metric), COALESCE(rq.track, q.track) FROM run_questions rq "
            "LEFT JOIN questions q ON q.question_id = rq.question_id "
            "WHERE rq.forecaster_run_id = ?", [run_id]).fetchall()
    if not rows:
        parts = []
        for t in ("forecasts_ensemble", "forecasts_raw"):
            if table_exists(con, t):
                parts.append(f"SELECT question_id FROM {t} WHERE run_id = ?")
        if not parts:
            return []
        rows = con.execute(
            f"SELECT DISTINCT a.question_id, q.hazard_code, q.metric, q.track FROM "
            f"({' UNION '.join(parts)}) a LEFT JOIN questions q ON q.question_id = a.question_id",
            [run_id] * len(parts)).fetchall()
    return [(str(r[0]), r[1], r[2], r[3]) for r in rows]


def build_missed(con, run_ids: Iterable[str]) -> dict[str, Any]:
    runs = sorted({str(r) for r in run_ids if r and str(r) != "None"})
    if con is None:
        return {"stub": True, "reason": "no database connection"}
    if not runs:
        return {"stub": True, "reason": "no scored forecast run"}
    if not table_exists(con, "forecasts_ensemble") or not table_exists(con, "questions"):
        return {"stub": True, "reason": "forecasts_ensemble or questions absent"}
    from pythia import primary_aggregate as pa

    stamps = pa.load_stamps(con)
    has_status = column_exists(con, "forecasts_ensemble", "status")
    status_sql = " AND COALESCE(status, 'ok') = 'ok'" if has_status else ""
    rows_out: list[dict[str, Any]] = []
    by_group: dict[tuple, dict[str, int]] = defaultdict(lambda: {"questions_asked": 0, "questions_missed": 0,
                                                                  "horizons_missed": 0})
    for run in runs:
        asked = _asked(con, run)
        have: dict[str, dict[str, set[int]]] = defaultdict(lambda: defaultdict(set))
        for qid, model, mi in con.execute(
            "SELECT question_id, model_name, month_index FROM forecasts_ensemble "
            f"WHERE run_id = ?{status_sql} AND probability IS NOT NULL "
            "GROUP BY 1, 2, 3 HAVING SUM(probability) > 0", [run]).fetchall():
            if mi is not None and _is_aggregate(str(model)):
                have[str(qid)][str(model)].add(int(mi))
        for qid, hz, metric, track in asked:
            g = by_group[(str(hz), str(metric), str(track))]
            g["questions_asked"] += 1
            models = have.get(qid) or {}
            prim = pa.primary_for(stamps, run, qid, hz, metric, track, models.keys())
            got = models.get(prim, set()) if prim else set()
            missing = [h for h in range(1, 7) if h not in got]
            if missing:
                g["questions_missed"] += 1
                g["horizons_missed"] += len(missing)
                rows_out.append({"run_id": run, "question_id": qid, "hazard_code": hz, "metric": metric,
                                 "track": track, "primary_model": prim, "missing_horizons": missing})
    groups = [{"hazard_code": k[0], "metric": k[1], "track": k[2], **v}
              for k, v in sorted(by_group.items())]
    by_hazard = Counter()
    by_track = Counter()
    for r in rows_out:
        by_hazard[str(r["hazard_code"])] += 1
        by_track[str(r["track"])] += 1
    return {"runs": runs,
            "rule": "questions a scored run asked (run_questions, else the forecast tables) where the "
                    "primary aggregate has no forecast on one or more of horizons 1 to 6",
            "n_questions_missed": len(rows_out),
            "by_hazard": dict(sorted(by_hazard.items())), "by_track": dict(sorted(by_track.items())),
            "groups": groups, "questions": rows_out}


__all__ = [
    "CLASS_ORDER",
    "FLAG_CLASS",
    "UNFLAGGED",
    "build_missed",
    "build_worst_miss_checks",
    "check_data_input",
    "check_judgement",
    "check_pipeline",
    "check_resolution",
    "record_facts",
    "suggested_class",
]
