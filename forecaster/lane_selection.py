# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Which prompt lanes run live this month (Dec 2026, conflict batch 3).

``PYTHIA_PROMPT_LANES=auto`` keeps ``ace_v2a`` and ``ace_v2b`` and adds batch 3
variants by one rule, recomputed every forecast run so nobody has to act:

1. Evidence for a variant is its paired RPS difference from ``ace_v2b`` on
   the same model, question and horizon: LIVE lane scores where a model has 30
   or more such pairs, else the newest HINDCAST (``hindcast_summary``, loaded
   from the hindcast workflow's artifact by the forecast stage).
2. If the hindcast has fewer than ``MIN_PAIRS`` (30) paired question-horizons
   against ``ace_v2b`` on every model, it cannot rank: every variant runs on
   the flash model and only the variants marked ``opus_fallback``
   (``ace_movecall``, ``ace_short`` and its lower-effort sub-arm) on Opus.
3. Otherwise a variant passes when its difference from ``ace_v2b`` is NOT
   entirely worse than zero at 90% (the interval's low end is at or below 0).
   Passing variants run on the flash model; on Opus only where its Opus
   evidence passes. They are admitted best first (lowest mean difference)
   until the projected spend reaches ``PYTHIA_PROMPT_LANES_MAX_USD``.

A variant that fails live evidence therefore drops out on the next run
without anyone acting. The decision and its reason per variant are stored in
``prompt_lane_selection`` (one row per forecaster run: a collect stage reads
the decision its submit stage made, so the two can never disagree) and
written to ``diagnostics/prompt_lane_selection__<run>.json``.
"""

from __future__ import annotations

import csv
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

LOG = logging.getLogger(__name__)

SELECTION_TABLE = "prompt_lane_selection"
HINDCAST_TABLE = "hindcast_summary"
MIN_PAIRS = 30
FIXED_LANES = ("ace_v2a", "ace_v2b")
FLASH = "google"
OPUS = "anthropic"
#: Per-call cost estimates when the database has no spd_v2 call to price from
#: (batch price, a ~40,000-character prompt and ~3,000 output tokens).
DEFAULT_CALL_USD = {FLASH: 0.012, OPUS: 0.06}


def _provider_of(name: str) -> str:
    n = (name or "").lower()
    if "claude" in n or "anthropic" in n:
        return OPUS
    if "gemini" in n or "flash" in n:
        return FLASH
    if "gpt" in n:
        return "openai"
    return ""


def _table_exists(con, name: str) -> bool:
    try:
        return bool(con.execute(
            "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?", [name]
        ).fetchone()[0])
    except Exception:  # noqa: BLE001
        return False


def _f(x: Any) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v == v else None


# ---------------------------------------------------------------------------
# Hindcast summary in the canonical DB
# ---------------------------------------------------------------------------

def ensure_tables(con) -> None:
    con.execute(
        f"""CREATE TABLE IF NOT EXISTS {HINDCAST_TABLE} (
            hindcast_run_id TEXT, gh_run_id TEXT, variant TEXT, model TEXT, track TEXT,
            comparison TEXT, n_pairs INTEGER, n_questions INTEGER,
            rps_diff DOUBLE, lo90 DOUBLE, hi90 DOUBLE, loaded_at TIMESTAMP)"""
    )
    con.execute(
        f"""CREATE TABLE IF NOT EXISTS {SELECTION_TABLE} (
            run_id TEXT, mode TEXT, lanes_json TEXT, opus_lanes_json TEXT, decisions_json TEXT,
            hindcast_run_id TEXT, cap_usd DOUBLE, projected_usd DOUBLE,
            created_at TIMESTAMP, is_test BOOLEAN DEFAULT FALSE)"""
    )


def load_hindcast_summary_file(con, path: str, gh_run_id: Optional[str] = None) -> int:
    """Copy a ``hindcast_summary.csv`` into ``hindcast_summary`` (both the
    vs-control and the vs-``ace_v2b`` columns). Idempotent per hindcast run.
    Returns the rows written."""
    p = Path(path)
    if not p.is_file():
        return 0
    rows = list(csv.DictReader(p.open(encoding="utf-8")))
    if not rows:
        return 0
    hc_id = None
    rep = p.with_name("hindcast_report.json")
    if rep.is_file():
        try:
            hc_id = (json.loads(rep.read_text(encoding="utf-8")) or {}).get("hindcast_run_id")
        except ValueError:
            hc_id = None
    src = p.with_name("source.json")
    if gh_run_id is None and src.is_file():
        try:
            gh_run_id = str((json.loads(src.read_text(encoding="utf-8")) or {}).get("gh_run_id") or "") or None
        except ValueError:
            gh_run_id = None
    hc_id = hc_id or f"gh{gh_run_id or 'unknown'}"
    ensure_tables(con)
    con.execute(f"DELETE FROM {HINDCAST_TABLE} WHERE hindcast_run_id = ?", [hc_id])
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    n = 0
    for r in rows:
        for comp, d, lo, hi, np_ in (
            ("control", "rps_diff_vs_control", "lo90", "hi90", "n_eligible_pairs"),
            ("ace_v2b", "rps_diff_vs_v2b", "v2b_lo90", "v2b_hi90", "n_pairs_vs_v2b"),
        ):
            if _f(r.get(d)) is None:
                continue
            con.execute(
                f"INSERT INTO {HINDCAST_TABLE} VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [hc_id, gh_run_id, r.get("variant"), r.get("model"), str(r.get("track") or ""), comp,
                 int(_f(r.get(np_)) or 0), int(_f(r.get("n_questions")) or 0),
                 _f(r.get(d)), _f(r.get(lo)), _f(r.get(hi)), now],
            )
            n += 1
    return n


def latest_hindcast(con) -> Tuple[Optional[str], List[Dict[str, Any]]]:
    if not _table_exists(con, HINDCAST_TABLE):
        return None, []
    row = con.execute(
        f"SELECT hindcast_run_id FROM {HINDCAST_TABLE} ORDER BY loaded_at DESC, hindcast_run_id DESC LIMIT 1"
    ).fetchone()
    if not row:
        return None, []
    cols = ["variant", "model", "track", "comparison", "n_pairs", "rps_diff", "lo90", "hi90"]
    rows = con.execute(
        f"SELECT {', '.join(cols)} FROM {HINDCAST_TABLE} WHERE hindcast_run_id = ?", [row[0]]
    ).fetchall()
    return str(row[0]), [dict(zip(cols, r)) for r in rows]


# ---------------------------------------------------------------------------
# Live evidence: lane against ace_v2b, paired
# ---------------------------------------------------------------------------

def live_evidence(con, variants: Iterable[str]) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """``{(variant, provider): {mean, lo90, hi90, n_pairs, n_questions}}``:
    the variant lane minus the ``ace_v2b`` lane of the same model, on the
    same run, question and horizon (RPS, scored questions only)."""
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if not _table_exists(con, "scores"):
        return out
    try:
        from scripts.ai_bundle.error_attribution import _cluster_mean_ci
    except Exception:  # noqa: BLE001
        return out
    for v in variants:
        marker = "__lane_" + v
        like = "%" + marker.replace("_", "\\_")
        try:
            rows = con.execute(
                """
                SELECT sa.question_id, sa.model_name, sa.value - sb.value
                FROM scores sa
                JOIN scores sb ON sb.question_id = sa.question_id AND sb.horizon_m = sa.horizon_m
                     AND sb.score_type = sa.score_type
                     AND COALESCE(sa.run_id, '') = COALESCE(sb.run_id, '')
                     AND sb.model_name = replace(sa.model_name, ?, '__lane_ace_v2b')
                JOIN questions q ON q.question_id = sa.question_id
                WHERE sa.score_type = 'crps' AND sa.model_name LIKE ? ESCAPE '\\'
                  AND NOT COALESCE(q.is_test, FALSE)
                """,
                [marker, like],
            ).fetchall()
        except Exception:  # noqa: BLE001
            continue
        by: Dict[str, Dict[str, List[float]]] = {}
        for qid, name, d in rows:
            prov = _provider_of(str(name).replace(marker, ""))
            by.setdefault(prov, {}).setdefault(str(qid), []).append(float(d))
        for prov, by_q in by.items():
            mean, lo, hi = _cluster_mean_ci(by_q, n_boot=2000)
            out[(v, prov)] = {"mean": mean, "lo90": lo, "hi90": hi,
                              "n_pairs": sum(len(x) for x in by_q.values()), "n_questions": len(by_q)}
    return out


# ---------------------------------------------------------------------------
# The rule (pure)
# ---------------------------------------------------------------------------

def _hindcast_by(rows: Sequence[Mapping[str, Any]]) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """``{(variant, provider): row}`` of the pooled-track rows against ace_v2b."""
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for r in rows:
        if r.get("comparison") != "ace_v2b" or str(r.get("track")) != "all":
            continue
        key = (str(r.get("variant")), _provider_of(str(r.get("model"))))
        if key not in out or int(r.get("n_pairs") or 0) > int(out[key].get("n_pairs") or 0):
            out[key] = dict(r)
    return out


def decide(*, candidates: Sequence[str], hindcast_rows: Sequence[Mapping[str, Any]],
           live: Mapping[Tuple[str, str], Mapping[str, Any]], call_usd: Mapping[str, float],
           n_questions: Mapping[str, int], cap_usd: float,
           opus_fallback: Iterable[str], live_only: Iterable[str] = ()) -> Dict[str, Any]:
    """The lanes to run and why, per variant (pure)."""
    live_only_set = set(live_only)
    hc = _hindcast_by(hindcast_rows)
    can_rank = any(int(r.get("n_pairs") or 0) >= MIN_PAIRS for r in hc.values())
    opus_fb = set(opus_fallback)
    decisions: Dict[str, Dict[str, Any]] = {}
    ranked: List[Tuple[float, str, List[str]]] = []
    for i, v in enumerate(candidates):
        d: Dict[str, Any] = {"variant": v}
        models: List[str] = []
        if not can_rank:
            models = [FLASH] + ([OPUS] if v in opus_fb else [])
            d.update({"evidence": "none", "verdict": "fallback",
                      "reason": f"hindcast cannot rank (under {MIN_PAIRS} paired question-horizons "
                                "against ace_v2b): runs on the flash model"
                                + (" and Opus" if v in opus_fb else "")})
            ranked.append((float(i), v, models))
            decisions[v] = d
            continue
        best_mean = None
        per_model = {}
        for prov in (FLASH, OPUS):
            ev = live.get((v, prov))
            src = "live"
            if not ev or int(ev.get("n_pairs") or 0) < MIN_PAIRS:
                ev = hc.get((v, prov))
                src = "hindcast"
            if not ev or int(ev.get("n_pairs") or 0) < MIN_PAIRS:
                continue
            lo = ev.get("lo90") if ev.get("lo90") is not None else ev.get("lo")
            mean = ev.get("mean") if ev.get("mean") is not None else ev.get("rps_diff")
            ok = lo is None or float(lo) <= 0.0
            per_model[prov] = {"source": src, "mean": mean, "lo90": lo,
                               "hi90": ev.get("hi90"), "n_pairs": int(ev.get("n_pairs") or 0),
                               "passes": ok}
            if ok and mean is not None:
                best_mean = float(mean) if best_mean is None else min(best_mean, float(mean))
        d["evidence"] = per_model
        passing = [p for p, e in per_model.items() if e["passes"]]
        if not per_model and v in live_only_set:
            # A live-only variant (no hindcast is possible) runs on the flash
            # model, ranked last, until it has its own live pairs.
            models = [FLASH]
            d.update({"verdict": "gathering", "reason": "live only: no hindcast is possible; runs on the "
                      f"flash model until it has {MIN_PAIRS} live paired question-horizons"})
            ranked.append((float("inf"), v, models))
            decisions[v] = d
            continue
        if not per_model:
            d.update({"verdict": "excluded",
                      "reason": f"no model has {MIN_PAIRS} paired question-horizons against ace_v2b"})
        elif not passing:
            d.update({"verdict": "excluded",
                      "reason": "entirely worse than ace_v2b at 90% on every model with evidence"})
        else:
            # Passing variants run on the flash model; on Opus only where its
            # own Opus evidence passes.
            models = [FLASH] + ([OPUS] if per_model.get(OPUS, {}).get("passes") else [])
            d.update({"verdict": "passes", "reason": "not entirely worse than ace_v2b at 90%"})
            ranked.append((best_mean if best_mean is not None else 0.0, v, models))
        decisions[v] = d
    ranked.sort(key=lambda t: (t[0], candidates.index(t[1])))
    # Admission, best first, against the cap. The fixed lanes are paid first.
    spend = (n_questions.get(FLASH, 0) * call_usd.get(FLASH, 0.0) * len(FIXED_LANES)
             + n_questions.get(OPUS, 0) * call_usd.get(OPUS, 0.0))
    lanes: List[str] = list(FIXED_LANES)
    opus_lanes: List[str] = ["ace_v2b"]
    rank = 0
    for _score, v, models in ranked:
        rank += 1
        decisions[v]["rank"] = rank
        admitted = []
        for prov in (FLASH, OPUS):
            if prov not in models:
                continue
            c = n_questions.get(prov, 0) * call_usd.get(prov, 0.0)
            if spend + c > cap_usd:
                decisions[v].setdefault("dropped_by_cap", []).append(prov)
                continue
            spend += c
            admitted.append(prov)
        if FLASH in admitted or OPUS in admitted:
            lanes.append(v)
        if OPUS in admitted:
            opus_lanes.append(v)
        decisions[v]["live_on"] = admitted
        if not admitted:
            decisions[v]["verdict"] = "dropped_by_cap"
            decisions[v]["reason"] = (decisions[v].get("reason", "") +
                                      f"; projected spend would pass the ${cap_usd:.2f} cap")
    for v, d in decisions.items():
        d.setdefault("live_on", [])
    return {"mode": "ranked" if can_rank else "fallback", "lanes": lanes, "opus_lanes": opus_lanes,
            "decisions": decisions, "projected_usd": round(spend, 2), "cap_usd": cap_usd}


# ---------------------------------------------------------------------------
# Running it once per forecaster run
# ---------------------------------------------------------------------------

def call_cost_estimates(con) -> Dict[str, float]:
    """Mean cost of an spd_v2 member call per provider in the newest
    production run that has them; the defaults where there is none."""
    out = dict(DEFAULT_CALL_USD)
    try:
        rows = con.execute(
            """
            SELECT model_id, AVG(cost_usd) FROM llm_calls
            WHERE call_type = 'spd_v2' AND cost_usd > 0 AND NOT COALESCE(is_test, FALSE)
              AND run_id = (SELECT MAX(run_id) FROM llm_calls WHERE call_type = 'spd_v2'
                            AND NOT COALESCE(is_test, FALSE))
            GROUP BY model_id
            """
        ).fetchall()
    except Exception:  # noqa: BLE001
        return out
    for mid, c in rows:
        prov = _provider_of(str(mid))
        if prov == OPUS and "opus" in str(mid).lower() and c:
            out[OPUS] = float(c)
        elif prov == FLASH and "flash" in str(mid).lower() and c:
            out[FLASH] = float(c)
    return out


def load_selection(con, run_id: str) -> Optional[Dict[str, Any]]:
    if not _table_exists(con, SELECTION_TABLE):
        return None
    row = con.execute(
        f"SELECT mode, lanes_json, opus_lanes_json, decisions_json, hindcast_run_id, cap_usd, projected_usd "
        f"FROM {SELECTION_TABLE} WHERE run_id = ? ORDER BY created_at DESC LIMIT 1",
        [run_id],
    ).fetchone()
    if not row:
        return None
    return {"mode": row[0], "lanes": json.loads(row[1] or "[]"), "opus_lanes": json.loads(row[2] or "[]"),
            "decisions": json.loads(row[3] or "{}"), "hindcast_run_id": row[4], "cap_usd": row[5],
            "projected_usd": row[6], "run_id": run_id}


def latest_selection(con) -> Optional[Dict[str, Any]]:
    if not _table_exists(con, SELECTION_TABLE):
        return None
    row = con.execute(
        f"SELECT run_id FROM {SELECTION_TABLE} WHERE NOT COALESCE(is_test, FALSE) "
        "ORDER BY created_at DESC LIMIT 1"
    ).fetchone()
    return load_selection(con, row[0]) if row else None


def _hindcast_source(hindcast_path: Optional[str]) -> Dict[str, Any]:
    """Which summary the selection read: the newest hindcast artifact, the
    pinned copy (scripts/ci/fetch_hindcast_summary.py), or none (only what the
    DB already held)."""
    if not hindcast_path:
        return {"source": "db_only"}
    p = Path(hindcast_path)
    if not p.is_file():
        return {"source": "db_only", "reason": f"no file at {hindcast_path}"}
    try:
        src = json.loads(p.with_name("source.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        src = {}
    return {"source": src.get("source") or "artifact", "gh_run_id": src.get("gh_run_id")}


def select_for_run(con, *, run_id: str, n_questions: Mapping[str, int], cap_usd: float,
                   candidates: Sequence[str], opus_fallback: Iterable[str],
                   hindcast_path: Optional[str] = None, is_test: bool = False) -> Dict[str, Any]:
    """The run's selection: the stored one when this run already chose (a
    collect stage), else decided now and stored."""
    ensure_tables(con)
    have = load_selection(con, run_id)
    if have:
        have["reused"] = True
        return have
    if hindcast_path:
        try:
            n = load_hindcast_summary_file(con, hindcast_path, os.getenv("PYTHIA_HINDCAST_GH_RUN_ID"))
            LOG.info("[prompt-lanes] loaded %d hindcast summary rows from %s", n, hindcast_path)
        except Exception as exc:  # noqa: BLE001
            LOG.warning("[prompt-lanes] hindcast summary not loaded: %s", exc)
    hc_id, hc_rows = latest_hindcast(con)
    live = live_evidence(con, candidates)
    from forecaster.prompt_variants_p10 import hindcast_allowed

    sel = decide(candidates=candidates, hindcast_rows=hc_rows, live=live,
                 call_usd=call_cost_estimates(con), n_questions=n_questions, cap_usd=cap_usd,
                 opus_fallback=opus_fallback,
                 live_only=[v for v in candidates if not hindcast_allowed(v)])
    sel["hindcast_run_id"] = hc_id
    sel["hindcast_source"] = _hindcast_source(hindcast_path)
    sel["run_id"] = run_id
    con.execute(
        f"INSERT INTO {SELECTION_TABLE} VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [run_id, sel["mode"], json.dumps(sel["lanes"]), json.dumps(sel["opus_lanes"]),
         json.dumps(sel["decisions"], default=str), hc_id, cap_usd, sel["projected_usd"],
         datetime.now(timezone.utc).replace(tzinfo=None), bool(is_test)],
    )
    return sel
