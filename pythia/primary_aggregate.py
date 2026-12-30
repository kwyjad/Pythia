# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Which stored aggregate is THE forecast, per (hazard, metric, track)
(Dec 2026, pre-13 December follow-up, Part F).

Until Dec 2026 "the primary" was a tuple copied into a dozen readers.
This module is the one map:

* ``pythia/config.yaml`` ``forecaster.primary_aggregate``: a ``default``
  chain and ``overrides`` keyed ``"HAZARD/METRIC/TRACK"`` naming one aggregate.
* ``PYTHIA_PRIMARY_AGGREGATE_ACE_FATALITIES_T1`` / ``_T2`` override
  ACE/FATALITIES Track 1 / Track 2 (unset in both production workflows).

An override names one aggregate; where a question has no row under it (a
horizon with no reference pool, a run before the aggregate existed) the
default chain answers, so a switch never leaves a question without a forecast.
An override that is not a known live aggregate is ignored with a warning.

Every forecast run STAMPS, per question, the aggregate that was primary when it
published (``primary_aggregate_stamp``); readers that look at past forecasts
read the stamp first, so history stays as it was published after a switch.
Runs forecast before the map existed are stamped with the default chain.

The default chain is the simple average first (``ensemble_mean_v2``, then
``ensemble_bayesmc_v2``, then ``track2_flash``) since 15 December 2026 (owner
decision: the mean scores better overall). Before that it led with BayesMC
(``LEGACY_DEFAULT_CHAIN``); a forecast created before ``MEAN_FIRST_FROM`` keeps
the stamp it was published under, and one left unstamped is stamped with the
chain in force on the day it was created, never today's.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

LOG = logging.getLogger(__name__)

DEFAULT_CHAIN: Tuple[str, ...] = ("ensemble_mean_v2", "ensemble_bayesmc_v2", "track2_flash")
#: The default chain before ``MEAN_FIRST_FROM`` (what every forecast made
#: before the switch was published under). Never edit: it is history.
LEGACY_DEFAULT_CHAIN: Tuple[str, ...] = ("ensemble_bayesmc_v2", "ensemble_mean_v2", "track2_flash")
#: The day the simple average became the head of the default chain.
MEAN_FIRST_FROM = "2026-12-15"
ENV_OVERRIDES = {
    ("ACE", "FATALITIES", 1): "PYTHIA_PRIMARY_AGGREGATE_ACE_FATALITIES_T1",
    ("ACE", "FATALITIES", 2): "PYTHIA_PRIMARY_AGGREGATE_ACE_FATALITIES_T2",
}
TABLE = "primary_aggregate_stamp"
#: Forecasts created before this were published under the default chain.
MAP_INTRODUCED = "2026-12-01"


def _allowed() -> frozenset:
    from pythia.forecast_names import ANCHORED_AGGREGATES, EVENT_ANCHORED_AGGREGATES

    return frozenset(DEFAULT_CHAIN) | ANCHORED_AGGREGATES | EVENT_ANCHORED_AGGREGATES


def _key(hazard: Any, metric: Any, track: Any) -> Tuple[str, str, Optional[int]]:
    try:
        t = int(track) if track not in (None, "") else None
    except (TypeError, ValueError):
        t = None
    return str(hazard or "").upper(), str(metric or "").upper(), t


def _config_block() -> Mapping[str, Any]:
    try:
        from pythia.config import load

        cfg = load() or {}
        return ((cfg.get("forecaster") or {}).get("primary_aggregate") or {})
    except Exception:  # noqa: BLE001
        return {}


def default_chain() -> Tuple[str, ...]:
    raw = _config_block().get("default")
    if isinstance(raw, (list, tuple)) and raw and all(isinstance(x, str) for x in raw):
        return tuple(raw)
    return DEFAULT_CHAIN


def default_chain_on(created: Any) -> Tuple[str, ...]:
    """The default chain in force on the day a forecast was created
    (YYYY-MM-DD prefix of ``created``; unknown = today's)."""
    day = str(created or "")[:10]
    if day and day < MEAN_FIRST_FROM:
        return LEGACY_DEFAULT_CHAIN
    return default_chain()


def _today_window() -> str:
    """The window a run starting today opens: next calendar month."""
    d = datetime.now(timezone.utc)
    y, m = (d.year + 1, 1) if d.month == 12 else (d.year, d.month + 1)
    return f"{y:04d}-{m:02d}"


def gated_overrides() -> Dict[Tuple[str, str, Optional[int]], Tuple[str, Optional[str]]]:
    """``{(hazard, metric, track): (aggregate, from)}`` from config then env
    (env wins, never gated). A config value is an aggregate name, or a
    mapping ``{model: <name>, from: "YYYY-MM"}``: the override applies only to
    questions whose window opens in ``from`` or later (prompt 11 Part F, so a
    switch decided now takes effect on the run it was decided for with nobody
    remembering). Unknown names are dropped with a warning."""
    out: Dict[Tuple[str, str, Optional[int]], Tuple[str, Optional[str]]] = {}
    allowed = _allowed()
    for raw_key, val in (_config_block().get("overrides") or {}).items():
        parts = str(raw_key).split("/")
        if len(parts) != 3:
            LOG.warning("[primary] override key %r is not HAZARD/METRIC/TRACK; ignored", raw_key)
            continue
        if isinstance(val, Mapping):
            name, frm = str(val.get("model") or ""), (str(val.get("from"))[:7] if val.get("from") else None)
        else:
            name, frm = str(val), None
        out[_key(*parts)] = (name, frm)
    for key, env in ENV_OVERRIDES.items():
        v = os.getenv(env, "").strip()
        if v:
            out[key] = (v, None)
    for key, (name, _frm) in list(out.items()):
        if name not in allowed:
            LOG.warning("[primary] override %s -> %r is not a known live aggregate; ignored", key, name)
            out.pop(key)
    return out


def overrides(window: Optional[str] = None) -> Dict[Tuple[str, str, Optional[int]], str]:
    """The overrides in force for a question whose window opens in ``window``
    (YYYY-MM); with no window, for a run starting today."""
    w = str(window)[:7] if window else _today_window()
    return {k: name for k, (name, frm) in gated_overrides().items() if frm is None or w >= frm}


def chain(hazard: Any, metric: Any, track: Any, base: Optional[Sequence[str]] = None,
          window: Optional[str] = None) -> Tuple[str, ...]:
    """The preference order for one (hazard, metric, track). ``base`` replaces
    the default chain for a reader with its own owner-decided order (the
    Interpreter leads with the mean); an override still comes first."""
    base = tuple(base) if base else default_chain()
    name = overrides(window).get(_key(hazard, metric, track))
    if name:
        return (name,) + tuple(x for x in base if x != name)
    return base


def choose(hazard: Any, metric: Any, track: Any, available: Iterable[str],
           base: Optional[Sequence[str]] = None, window: Optional[str] = None) -> Optional[str]:
    have = set(available)
    return next((m for m in chain(hazard, metric, track, base, window) if m in have), None)


def all_candidates() -> Tuple[str, ...]:
    """Every aggregate any map entry can choose (for readers that must load them)."""
    out = list(default_chain())
    for name in overrides().values():
        if name not in out:
            out.append(name)
    return tuple(out)


def is_overridden(hazard: Any, metric: Any, track: Any, window: Optional[str] = None) -> bool:
    return _key(hazard, metric, track) in overrides(window)


def describe() -> Dict[str, Any]:
    """The map in force, for reports and the API, with any override waiting
    for its date under ``scheduled``."""
    active = overrides()
    return {"default": list(default_chain()),
            "overrides": {f"{h}/{m}/{t}": n for (h, m, t), n in sorted(active.items(),
                                                                        key=lambda kv: str(kv[0]))},
            "scheduled": {f"{h}/{m}/{t}": {"model": n, "from": f}
                          for (h, m, t), (n, f) in sorted(gated_overrides().items(), key=lambda kv: str(kv[0]))
                          if (h, m, t) not in active}}


# ---------------------------------------------------------------------------
# SQL: the chosen aggregate per question inside a GROUP BY question_id
# ---------------------------------------------------------------------------

def _q(s: str) -> str:
    return "'" + str(s).replace("'", "''") + "'"


def sql_choice(model_expr: str, hazard_expr: str, metric_expr: str, track_expr: str,
               stamp_expr: Optional[str] = None, base: Optional[Sequence[str]] = None) -> str:
    """A CASE choosing one aggregate per group, for a GROUP BY question_id.

    ``*_expr`` are row expressions; the CASE aggregates them. ``stamp_expr``
    (the stamped primary, joined per row) wins where the question has a row
    under it. With no match the last resort is the alphabetically first name
    that is not a shadow or a second reader (never ``sibyl`` or an anchored row
    picked by accident of spelling)."""
    from pythia.forecast_names import (
        ANCHORED_AGGREGATES,
        ANCHORED_BACKFILL,
        EARNED_AGGREGATES,
        EVENT_ANCHORED_AGGREGATES,
        EVENT_ANCHORED_BACKFILL,
    )

    parts = ["CASE"]
    if stamp_expr:
        parts.append(f"WHEN SUM(CASE WHEN {model_expr} = {stamp_expr} THEN 1 ELSE 0 END) > 0 "
                     f"THEN ANY_VALUE({stamp_expr})")
    for (h, m, t), name in sorted(overrides().items(), key=lambda kv: str(kv[0])):
        track_cond = f" AND ANY_VALUE({track_expr}) = {int(t)}" if t is not None else ""
        parts.append(
            f"WHEN ANY_VALUE(upper({hazard_expr})) = {_q(h)} AND ANY_VALUE(upper({metric_expr})) = {_q(m)}"
            f"{track_cond} AND SUM(CASE WHEN {model_expr} = {_q(name)} THEN 1 ELSE 0 END) > 0 "
            f"THEN {_q(name)}")
    for name in (tuple(base) if base else default_chain()):
        parts.append(f"WHEN SUM(CASE WHEN {model_expr} = {_q(name)} THEN 1 ELSE 0 END) > 0 THEN {_q(name)}")
    never = sorted({"sibyl"} | set(ANCHORED_AGGREGATES) | set(ANCHORED_BACKFILL)
                   | set(EVENT_ANCHORED_AGGREGATES) | set(EVENT_ANCHORED_BACKFILL)
                   | set(EARNED_AGGREGATES))
    parts.append(f"ELSE MIN(CASE WHEN {model_expr} NOT IN ({', '.join(_q(n) for n in never)}) "
                 f"AND {model_expr} NOT LIKE '%\\_\\_%' ESCAPE '\\' THEN {model_expr} END)")
    parts.append("END")
    return " ".join(parts)


def sql_chosen_model_cte(name: str, source: str, *, run_col: Optional[str] = None,
                         stamped: bool = False, metric_literal: Optional[str] = None,
                         track_expr: str = "_pq.track") -> str:
    """A CTE ``name(question_id, chosen_model)`` over ``source`` (which has
    ``question_id`` and ``model_name``): one aggregate per question by the
    map, the stamp first where ``stamped`` and ``run_col`` are given.
    ``metric_literal`` stands in for a source without a usable metric column;
    ``track_expr`` is ``"NULL"`` for a ``questions`` table without ``track``
    (a track-scoped override then never matches and the chain decides)."""
    metric_expr = metric_literal if metric_literal else "_pq.metric"
    stamp_join = ""
    stamp_expr = None
    if stamped and run_col:
        stamp_join = (f" LEFT JOIN {TABLE} _ps ON _ps.run_id = {source}.{run_col} "
                      f"AND _ps.question_id = {source}.question_id")
        stamp_expr = "_ps.model_name"
    case = sql_choice(f"{source}.model_name", "_pq.hazard_code", metric_expr, track_expr, stamp_expr)
    return (f"{name} AS (SELECT {source}.question_id, {case} AS chosen_model "
            f"FROM {source} LEFT JOIN questions _pq ON _pq.question_id = {source}.question_id{stamp_join} "
            f"GROUP BY {source}.question_id)")


def stamp_table_ready(con) -> bool:
    return _table_exists(con, TABLE)


# ---------------------------------------------------------------------------
# The stamp
# ---------------------------------------------------------------------------

def _table_exists(con, name: str) -> bool:
    try:
        return bool(con.execute(
            "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?", [name]).fetchone()[0])
    except Exception:  # noqa: BLE001
        return False


def _has_col(con, table: str, col: str) -> bool:
    try:
        return any(str(r[1]).lower() == col for r in con.execute(f"PRAGMA table_info('{table}')").fetchall())
    except Exception:  # noqa: BLE001
        return False


def ensure_table(con) -> None:
    con.execute(
        f"""CREATE TABLE IF NOT EXISTS {TABLE} (
            run_id TEXT, question_id TEXT, model_name TEXT,
            hazard_code TEXT, metric TEXT, track INTEGER,
            source TEXT, map_json TEXT, stamped_at TIMESTAMP,
            is_test BOOLEAN DEFAULT FALSE
        )"""
    )


def _run_rows(con, run_id: Optional[str]) -> Dict[Tuple[str, str], Dict[str, Any]]:
    track = "q.track" if _has_col(con, "questions", "track") else "NULL"
    test = "COALESCE(fe.is_test, FALSE)" if _has_col(con, "forecasts_ensemble", "is_test") else "FALSE"
    ts = "MIN(fe.created_at)" if _has_col(con, "forecasts_ensemble", "created_at") else "NULL"
    where, params = ("WHERE fe.run_id = ?", [run_id]) if run_id else ("", [])
    rows = con.execute(
        f"""SELECT fe.run_id, fe.question_id, upper(q.hazard_code), upper(q.metric), {track},
                   LIST(DISTINCT fe.model_name), BOOL_OR({test}), {ts},
                   ANY_VALUE(substr(CAST(q.window_start_date AS VARCHAR), 1, 7))
            FROM forecasts_ensemble fe JOIN questions q ON q.question_id = fe.question_id
            {where} GROUP BY 1, 2, 3, 4, 5""",
        params,
    ).fetchall()
    out = {}
    for run, qid, hz, met, tr, names, is_test, created, window in rows:
        out[(str(run), str(qid))] = {"hazard": hz, "metric": met, "track": tr,
                                     "names": [n for n in (names or []) if n], "is_test": bool(is_test),
                                     "created": created, "window": window}
    return out


def _stamped(con) -> set:
    if not _table_exists(con, TABLE):
        return set()
    return {(str(r), str(q)) for r, q in con.execute(f"SELECT run_id, question_id FROM {TABLE}").fetchall()}


def _insert(con, rows: Sequence[Sequence[Any]]) -> int:
    if not rows:
        return 0
    con.executemany(
        f"INSERT INTO {TABLE} (run_id, question_id, model_name, hazard_code, metric, track, source, "
        f"map_json, stamped_at, is_test) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
    return len(rows)


def stamp_run(con, run_id: str) -> int:
    """Stamp every question of ``run_id`` that has no stamp, with the map in
    force now (the run is publishing). Never rewrites a stamp. Returns rows."""
    import json

    ensure_table(con)
    done = _stamped(con)
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    m = json.dumps(describe())
    rows = []
    for (run, qid), r in _run_rows(con, run_id).items():
        if (run, qid) in done:
            continue
        name = choose(r["hazard"], r["metric"], r["track"], r["names"], window=r.get("window"))
        if name:
            rows.append([run, qid, name, r["hazard"], r["metric"], r["track"], "forecast_run", m, now,
                         r["is_test"]])
    return _insert(con, rows)


def stamp_history(con) -> int:
    """Stamp every unstamped (run, question). A forecast created before
    ``MAP_INTRODUCED`` was published under the legacy BayesMC-first chain
    whatever the map says now; a later one with no stamp is stamped with the
    overrides in force and the default chain of the day it was created
    (``default_chain_on``), marked ``late_stamp``. Idempotent."""
    import json

    if not _table_exists(con, "forecasts_ensemble") or not _table_exists(con, "questions"):
        return 0
    ensure_table(con)
    done = _stamped(con)
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    default = LEGACY_DEFAULT_CHAIN
    m_default = json.dumps({"default": list(default), "overrides": {}})
    rows = []
    for (run, qid), r in _run_rows(con, None).items():
        if (run, qid) in done:
            continue
        created = str(r["created"] or "")[:10]
        if created and created < MAP_INTRODUCED:
            name = next((n for n in default if n in set(r["names"])), None)
            src, mj = "history_default", m_default
        else:
            base = default_chain_on(created)
            name = choose(r["hazard"], r["metric"], r["track"], r["names"], base=base, window=r.get("window"))
            d = describe()
            d["default"] = list(base)
            src, mj = "late_stamp", json.dumps(d)
        if name:
            rows.append([run, qid, name, r["hazard"], r["metric"], r["track"], src, mj, now, r["is_test"]])
    return _insert(con, rows)


def load_stamps(con) -> Dict[Tuple[str, str], str]:
    """``{(run_id, question_id): stamped primary}``; empty without the table."""
    if con is None or not _table_exists(con, TABLE):
        return {}
    try:
        return {(str(r), str(q)): str(n) for r, q, n in
                con.execute(f"SELECT run_id, question_id, model_name FROM {TABLE}").fetchall()}
    except Exception:  # noqa: BLE001
        return {}


def primary_for(stamps: Mapping[Tuple[str, str], str], run_id: Any, question_id: Any,
                hazard: Any, metric: Any, track: Any, available: Iterable[str],
                base: Optional[Sequence[str]] = None, window: Optional[str] = None) -> Optional[str]:
    """The stamp where the question has a row under it, else the map. A reader
    with its own base chain (the Interpreter) takes the stamp only where the
    stamp is an override, since the stamp records the default chain's head."""
    have = set(available)
    s = stamps.get((str(run_id), str(question_id))) if run_id is not None else None
    if s and s in have and (base is None or s not in default_chain()):
        return s
    return choose(hazard, metric, track, have, base, window)


def sql_order_whens(model_expr: str = "model_name", hazard_expr: str = "hazard_code",
                    metric_expr: str = "metric",
                    track_expr: str = "(SELECT _pq.track FROM questions _pq WHERE _pq.question_id = question_id)",
                    base: Optional[Sequence[str]] = None) -> str:
    """The WHEN clauses of a row-level ``ORDER BY CASE ... ELSE 99 END``: an
    override for the row's (hazard, metric, track) ranks -1, then the chain.
    With no override in force the clauses are exactly the chain's, so an
    ordering is unchanged until someone switches."""
    parts = []
    for (h, m, t), name in sorted(overrides().items(), key=lambda kv: str(kv[0])):
        track_cond = f" AND {track_expr} = {int(t)}" if t is not None else ""
        parts.append(f"WHEN {model_expr} = {_q(name)} AND upper({hazard_expr}) = {_q(h)} "
                     f"AND upper({metric_expr}) = {_q(m)}{track_cond} THEN -1")
    for i, name in enumerate(tuple(base) if base else default_chain()):
        parts.append(f"WHEN {model_expr} = {_q(name)} THEN {i}")
    return " ".join(parts)


def sql_rank(model_expr: str, hazard: Any, metric: Any, track: Any,
             base: Optional[Sequence[str]] = None) -> str:
    """``CASE model WHEN ... THEN 0 ...`` ranking the chain for one known
    (hazard, metric, track); unknown names rank last."""
    names = chain(hazard, metric, track, base)
    return ("CASE " + " ".join(f"WHEN {model_expr} = {_q(n)} THEN {i}" for i, n in enumerate(names))
            + f" ELSE {len(names)} END")


# ---------------------------------------------------------------------------
# Fallbacks: questions an override covers that were published under another
# aggregate (Dec 2026, the anchored pool published for ACE/FATALITIES)
# ---------------------------------------------------------------------------

#: More fallbacks than this in one run raise a warning issue.
FALLBACK_WARN_ABOVE = 5


def fallback_report(con, run_id: str) -> Dict[str, Any]:
    """Every question of ``run_id`` whose (hazard, metric, track) has an
    override but whose published aggregate is not the override.

    ``reason``: ``no_row`` (the override aggregate wrote nothing for the
    question, e.g. no reference pool or no member forecast, so the default
    chain answered) or ``stamped_other`` (a row exists but the stamp names
    another aggregate). The published aggregate is the stamp where there is
    one, else the map. Never raises."""
    report: Dict[str, Any] = {"run_id": run_id, "map": describe(), "n_overridden": 0,
                              "n_fallback": 0, "fallbacks": [], "warn_above": FALLBACK_WARN_ABOVE,
                              "warn": False}
    if not gated_overrides() or con is None:
        return report
    try:
        rows = _run_rows(con, run_id)
    except Exception as exc:  # noqa: BLE001
        report["error"] = str(exc)
        return report
    stamps = load_stamps(con)
    for (run, qid), r in sorted(rows.items()):
        name = overrides(r.get("window")).get(_key(r["hazard"], r["metric"], r["track"]))
        if not name:
            continue
        report["n_overridden"] += 1
        used = stamps.get((run, qid)) or choose(r["hazard"], r["metric"], r["track"], r["names"],
                                                window=r.get("window"))
        if used == name:
            continue
        report["fallbacks"].append({
            "question_id": qid, "override": name, "published": used,
            "reason": "no_row" if name not in set(r["names"]) else "stamped_other",
        })
    report["n_fallback"] = len(report["fallbacks"])
    report["warn"] = report["n_fallback"] > FALLBACK_WARN_ABOVE
    return report
