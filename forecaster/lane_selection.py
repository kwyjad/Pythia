# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Which prompt lanes run live this month (Dec 2026, conflict batch 3; gate
added by prompt 10b, widened to all months by prompt 13).

``PYTHIA_PROMPT_LANES=auto`` chooses, every forecast run, which lanes run on
which model and track, so nobody has to act:

1. The GATE. Every lane, ``ace_v2a`` and ``ace_v2b`` included, may run on a
   track only if its hindcast on that track is not worse than ``ref_pool_v2``,
   the pool Fred publishes, on ALL months (prompt 13: ``minus_ref_pool_v2``)
   AND on break months (prompt 10b: ``vs_ref_pool_v2_breaks``): for each, the
   point estimate at or below zero or the 90% interval reaching zero. A lane
   worse on either with the interval clear of zero is excluded on that track,
   whatever its rank. Break pairs alone (17 to 30) gave intervals so wide that
   the gate bound on four cells and admitted lanes clearly worse on all months.
2. TRACK 1 PRODUCTION. From the 13 January 2027 run Track 1 members are sent
   the ``ace_v2b`` prompt (``pythia/conflict_prompt.py``). Its lane is then not
   run on Track 1, since production already asks it, and ``ace_legacy``, the
   prompt it replaced, runs on the Claude member, paid for first out of the
   main budget. The rule that let only two lanes run on Track 1 while its
   member weights were under 0.15 (prompt 13) was removed with that change:
   the published figure now carries a minimum model share.
3. A lane that passes runs on the model the hindcast was made on (Opus; the
   Claude member carries lanes on Track 1 only), admitted best first by its
   paired RPS difference from ``ace_v2b`` (live lane scores where a model has
   30 pairs, else the hindcast) until the projected spend reaches
   ``PYTHIA_PROMPT_LANES_MAX_USD`` (USD 8).
4. A lane with no evidence of its own on a (model, track) — every flash lane,
   since the flash model has no documented knowledge cutoff and is never
   hindcast, and every live-only lane — may run only on the flash model on
   Track 2 (:data:`EXPLORE_ON`), inside ``PYTHIA_PROMPT_LANES_EXPLORE_USD``
   (USD 1.5), lanes that passed the gate on another model first.

The decision and its reason per lane, model and track are stored in
``prompt_lane_selection`` (``decisions_json``, ``gate_json``; one row per
forecaster run: a collect stage reads the decision its submit stage made) and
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
#: The gate (prompt 10b): the hindcast's lane minus ref_pool_v2 on break months.
GATE_COMPARISON = "ref_pool_v2_breaks"
#: Prompt 13: the hindcast's lane minus ref_pool_v2 on all months.
GATE_ALL_COMPARISON = "ref_pool_v2_all"
#: Below this many break pairs a hindcast is not evidence for the gate
#: (``conflict_breaks.MIN_PAIRS``).
GATE_MIN_PAIRS = 10
#: The prompt Track 1 production sent before ``ace_v2b``, and its lane.
V2B = "ace_v2b"
LEGACY_LANE = "ace_legacy"
TRACKS = ("1", "2")
#: Which models carry lanes on which track (``prompt_lanes.lane_specs``): the
#: flash model on both (Track 1 member, Track 2 model), the Claude member on
#: Track 1 only.
PROVIDERS_ON_TRACK = {"1": ("google", "anthropic"), "2": ("google",)}
#: ``PYTHIA_PROMPT_LANES_EXPLORE_USD``: what lanes with no hindcast evidence of
#: their own may spend per run (prompt 14: 0.5 -> 1.5).
DEFAULT_EXPLORE_USD = 1.5
FLASH = "google"
OPUS = "anthropic"
#: Prompt 13: the only (model, track) a lane with no evidence of its own may
#: run on.
EXPLORE_ON = ((FLASH, "2"),)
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
    # prompt 10b: the gate per lane and track, and the explore budget.
    for col, typ in (("gate_json", "TEXT"), ("explore_cap_usd", "DOUBLE"), ("live_on_track_json", "TEXT"),
                     ("track1_json", "TEXT")):
        try:
            con.execute(f"ALTER TABLE {SELECTION_TABLE} ADD COLUMN IF NOT EXISTS {col} {typ}")
        except Exception:  # noqa: BLE001
            pass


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
    out = summary_rows(rows)
    for r in out:
        con.execute(
            f"INSERT INTO {HINDCAST_TABLE} VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [hc_id, gh_run_id, r["variant"], r["model"], r["track"], r["comparison"], r["n_pairs"],
             r["n_questions"], r["rps_diff"], r["lo90"], r["hi90"], now],
        )
    return len(out)


#: (comparison, mean column, lo, hi, pairs) read from a hindcast_summary.csv row.
SUMMARY_COMPARISONS = (
    ("control", "rps_diff_vs_control", "lo90", "hi90", "n_eligible_pairs"),
    ("ace_v2b", "rps_diff_vs_v2b", "v2b_lo90", "v2b_hi90", "n_pairs_vs_v2b"),
    (GATE_COMPARISON, "vs_ref_pool_v2_breaks", "vs_ref_pool_v2_breaks_lo90",
     "vs_ref_pool_v2_breaks_hi90", "vs_ref_pool_v2_breaks_n"),
    ("ref_pool_v2_stays", "vs_ref_pool_v2_stays", "vs_ref_pool_v2_stays_lo90",
     "vs_ref_pool_v2_stays_hi90", "vs_ref_pool_v2_stays_n"),
    (GATE_ALL_COMPARISON, "minus_ref_pool_v2", "minus_ref_pool_v2_lo90",
     "minus_ref_pool_v2_hi90", "n_ref_pairs"),
)


def summary_rows(csv_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """The ``hindcast_summary`` rows (one per comparison present) a summary
    CSV's rows give (pure)."""
    out: List[Dict[str, Any]] = []
    for r in csv_rows:
        for comp, d, lo, hi, np_ in SUMMARY_COMPARISONS:
            if _f(r.get(d)) is None:
                continue
            out.append({"variant": r.get("variant"), "model": r.get("model"),
                        "track": str(r.get("track") or ""), "comparison": comp,
                        "n_pairs": int(_f(r.get(np_)) or 0), "n_questions": int(_f(r.get("n_questions")) or 0),
                        "rps_diff": _f(r.get(d)), "lo90": _f(r.get(lo)), "hi90": _f(r.get(hi))})
    return out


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
    the variant lane minus the same model's ``ace_v2b`` answer (its lane, or
    its production forecast where production sent that prompt), on the same
    run, question and horizon (RPS, scored questions only)."""
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if not _table_exists(con, "scores"):
        return out
    try:
        from scripts.ai_bundle.error_attribution import _cluster_mean_ci
    except Exception:  # noqa: BLE001
        return out
    from pythia.conflict_prompt import v2b_reference_sql

    ref = v2b_reference_sql(con)
    for v in variants:
        marker = "__lane_" + v
        like = "%" + marker.replace("_", "\\_")
        try:
            rows = con.execute(
                f"""
                SELECT sa.question_id, sa.model_name, sa.value - sb.value
                FROM scores sa
                JOIN {ref} sb ON sb.question_id = sa.question_id AND sb.horizon_m = sa.horizon_m
                     AND sb.score_type = sa.score_type
                     AND COALESCE(sa.run_id, '') = COALESCE(sb.run_id, '')
                     AND sb.base_model = replace(sa.model_name, ?, '')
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


def _gate_by(rows: Sequence[Mapping[str, Any]],
             comparison: str = GATE_COMPARISON) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """``{(variant, track): row}``: the hindcast's lane minus ``ref_pool_v2`` on
    break months (or, with ``comparison=GATE_ALL_COMPARISON``, on all months),
    per track (1 or 2), the row with the most pairs where several models or
    runs carry one."""
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for r in rows:
        if r.get("comparison") != comparison or str(r.get("track")) not in TRACKS:
            continue
        key = (str(r.get("variant")), str(r.get("track")))
        if key not in out or int(r.get("n_pairs") or 0) > int(out[key].get("n_pairs") or 0):
            out[key] = dict(r)
    return out


#: What a slot's reason says when the monthly cycle's budget dropped it.
BUDGET_MARK = "not run, budget"


def gate_verdict(row: Optional[Mapping[str, Any]], *, months: str = "break months") -> Dict[str, Any]:
    """One half of the gate for one (variant, track): ``passes`` when the
    hindcast's lane-minus-``ref_pool_v2`` point estimate is at or below zero or
    its 90% interval reaches zero, ``fails`` when the interval lies entirely
    above zero, ``no_evidence`` when there is no such interval or it rests on
    fewer than :data:`GATE_MIN_PAIRS` pairs. ``months`` names the months the
    row covers ("break months" or "all months")."""
    unit = "break pairs" if months == "break months" else "pairs"
    if not row:
        return {"status": "no_evidence", "reason": f"no hindcast against ref_pool_v2 on {months}"}
    n = int(row.get("n_pairs") or 0)
    lo, mean, hi = _f(row.get("lo90")), _f(row.get("rps_diff")), _f(row.get("hi90"))
    base = {"model": row.get("model"), "provider": _provider_of(str(row.get("model"))), "n_breaks": n,
            "n_pairs": n, "mean": mean, "lo90": lo, "hi90": hi}
    if n < GATE_MIN_PAIRS or lo is None:
        return {**base, "status": "no_evidence",
                "reason": f"hindcast against ref_pool_v2 rests on {n} {unit} (under {GATE_MIN_PAIRS})"}
    ci = f"{mean:+.4f} [{lo:+.4f}, {hi:+.4f}], n={n}" if mean is not None and hi is not None else f"n={n}"
    if lo > 0 and not (mean is not None and mean <= 0):
        return {**base, "status": "fails",
                "reason": f"worse than ref_pool_v2 on {months} at 90% ({ci})"}
    return {**base, "status": "passes",
            "reason": f"not worse than ref_pool_v2 on {months} at 90% ({ci})"}


def combined_gate(all_row: Optional[Mapping[str, Any]],
                  breaks_row: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """The gate for one (variant, track) (prompt 13): both halves against
    ``ref_pool_v2``, all months and break months. ``fails`` when either half
    fails (a lane worse on all months with the interval clear of zero is
    excluded whatever its break result); ``passes`` when both pass;
    ``no_evidence`` otherwise. The halves are kept under ``all_months`` and
    ``breaks``; the top level carries the breaks half's model and counts, as
    before."""
    a = gate_verdict(all_row, months="all months")
    b = gate_verdict(breaks_row, months="break months")
    if a["status"] == "fails" or b["status"] == "fails":
        status = "fails"
        reason = "; ".join(x["reason"] for x in (a, b) if x["status"] == "fails")
    elif a["status"] == "passes" and b["status"] == "passes":
        status, reason = "passes", f"{a['reason']}; {b['reason']}"
    else:
        status = "no_evidence"
        reason = "; ".join(x["reason"] for x in (a, b) if x["status"] == "no_evidence")
    top = {k: v for k, v in b.items() if k not in ("status", "reason")}
    if not top.get("model"):
        top.update({k: v for k, v in a.items() if k in ("model", "provider")})
    return {**top, "status": status, "reason": reason, "all_months": a, "breaks": b}


def _n_by_track(n_questions: Mapping[str, int],
                n_by_track: Optional[Mapping[str, Mapping[str, int]]]) -> Dict[str, Dict[str, int]]:
    if n_by_track:
        return {p: {str(t): int(v) for t, v in d.items()} for p, d in n_by_track.items()}
    # The forecaster's old shape: flash = every ACE/FATALITIES question, Opus =
    # the Track 1 ones.
    t1 = int(n_questions.get(OPUS, 0))
    return {FLASH: {"1": t1, "2": max(0, int(n_questions.get(FLASH, 0)) - t1)}, OPUS: {"1": t1}}


def decide(*, candidates: Sequence[str], hindcast_rows: Sequence[Mapping[str, Any]],
           live: Mapping[Tuple[str, str], Mapping[str, Any]], call_usd: Mapping[str, float],
           n_questions: Mapping[str, int], cap_usd: float,
           opus_fallback: Iterable[str] = (), live_only: Iterable[str] = (),
           explore_cap_usd: Optional[float] = None,
           n_by_track: Optional[Mapping[str, Mapping[str, int]]] = None,
           track1_production: Optional[str] = None,
           cycle_allowance_usd: Optional[float] = None) -> Dict[str, Any]:
    """The lanes to run, per track and model, and why (pure).

    Every lane, ``ace_v2a`` and ``ace_v2b`` included, passes a GATE per track:
    its hindcast on that track must not be worse than ``ref_pool_v2`` (what Fred
    publishes) on all months nor on break months (:func:`combined_gate`). A
    lane that fails is excluded on that track on every model. With
    ``track1_production = "ace_v2b"`` that lane does not run on Track 1 (the
    members were sent it) and ``ace_legacy`` does, on Opus, first. A lane
    that passes runs on the model the hindcast was made on (Opus; Track 1 only,
    since only the Claude member carries lanes there), admitted best first by
    its paired difference from ``ace_v2b`` against ``cap_usd``. A lane with no
    evidence of its own on a (model, track), which includes every flash lane
    (the flash model has no documented knowledge cutoff, so it is never
    hindcast) and every live-only lane, may run only on a (model, track) in
    :data:`EXPLORE_ON` (the flash model on Track 2), inside ``explore_cap_usd``
    (:data:`DEFAULT_EXPLORE_USD`), cheapest first; lanes that passed the gate
    on another model are explored before lanes with no evidence at all.

    ``cycle_allowance_usd`` is what the monthly cycle leaves for lanes
    (``pythia/cycle_budget.py``; None for no limit). ``ace_legacy`` is never
    dropped for it; gated lanes are admitted against it before explored ones,
    and a slot it drops says :data:`BUDGET_MARK`.
    """
    explore_cap = DEFAULT_EXPLORE_USD if explore_cap_usd is None else float(explore_cap_usd)
    live_only_set = set(live_only)
    hc = _hindcast_by(hindcast_rows)
    gate = _gate_by(hindcast_rows)
    gate_all = _gate_by(hindcast_rows, GATE_ALL_COMPARISON)
    nbt = _n_by_track(n_questions, n_by_track)
    all_variants = list(FIXED_LANES) + [v for v in candidates if v not in FIXED_LANES]
    order = {v: i for i, v in enumerate(all_variants)}
    decisions: Dict[str, Dict[str, Any]] = {}
    new_prompt = track1_production == V2B
    if new_prompt:
        n1 = int(nbt.get(OPUS, {}).get("1", 0))
        why1 = "the prompt Track 1 production sent before ace_v2b, so the change can be judged"
        decisions[LEGACY_LANE] = {
            "variant": LEGACY_LANE, "gate": {}, "evidence": {}, "rank_key": None,
            "slots": [{"provider": OPUS, "track": "1", "n_questions": n1, "pool": "comparison",
                       "cost_usd": round(n1 * float(call_usd.get(OPUS, DEFAULT_CALL_USD[OPUS])), 3),
                       "reason": why1}] if n1 > 0 else []}
    main_slots: List[Tuple[float, int, str, str, str]] = []
    explore_slots: List[Tuple[float, int, float, int, str, str, str]] = []
    for v in all_variants:
        d: Dict[str, Any] = {"variant": v, "gate": {}, "slots": []}
        # Ranking among lanes that pass: the paired difference from ace_v2b
        # (live where a model has MIN_PAIRS pairs, else the hindcast).
        per_model: Dict[str, Dict[str, Any]] = {}
        best_mean: Optional[float] = 0.0 if v == "ace_v2b" else None
        for prov in (FLASH, OPUS):
            ev, src = live.get((v, prov)), "live"
            if not ev or int(ev.get("n_pairs") or 0) < MIN_PAIRS:
                ev, src = hc.get((v, prov)), "hindcast"
            if not ev or int(ev.get("n_pairs") or 0) < MIN_PAIRS:
                continue
            lo = ev.get("lo90") if ev.get("lo90") is not None else ev.get("lo")
            mean = ev.get("mean") if ev.get("mean") is not None else ev.get("rps_diff")
            per_model[prov] = {"source": src, "mean": mean, "lo90": lo, "hi90": ev.get("hi90"),
                               "n_pairs": int(ev.get("n_pairs") or 0)}
            if mean is not None:
                best_mean = float(mean) if best_mean is None else min(best_mean, float(mean))
        d["evidence"] = per_model
        d["rank_key"] = best_mean
        rank_key = best_mean if best_mean is not None else float("inf")
        for t in TRACKS:
            g = combined_gate(gate_all.get((v, t)), gate.get((v, t)))
            d["gate"][t] = g
            for prov in PROVIDERS_ON_TRACK[t]:
                n = int(nbt.get(prov, {}).get(t, 0))
                if n <= 0:
                    continue
                cost = n * float(call_usd.get(prov, DEFAULT_CALL_USD.get(prov, 0.0)))
                slot = {"provider": prov, "track": t, "n_questions": n, "cost_usd": round(cost, 3)}
                if t == "1" and new_prompt and v == V2B:
                    slot.update({"pool": "production", "admitted": False, "cost_usd": 0.0,
                                 "reason": "Track 1 production sends this prompt, so its lane would pay twice"})
                elif g["status"] == "fails":
                    slot.update({"pool": "excluded", "admitted": False, "reason": g["reason"]})
                elif g["status"] == "passes" and g.get("provider") == prov:
                    slot.update({"pool": "main", "reason": g["reason"]})
                    main_slots.append((rank_key, order[v], v, prov, t))
                elif (prov, t) not in EXPLORE_ON:
                    slot.update({"pool": "no_evidence", "admitted": False,
                                 "reason": g["reason"] + "; lanes with no evidence of their own run only on "
                                 "the flash model on Track 2"})
                else:
                    if g["status"] == "passes":
                        why = (f"no hindcast of its own on this model ({g['reason']} on {g.get('model')}): "
                               "explore budget only")
                        prio = 0
                    elif v in live_only_set:
                        why = "live only: no hindcast is possible; explore budget only"
                        prio = 1
                    else:
                        why = g["reason"] + "; explore budget only"
                        prio = 1
                    slot.update({"pool": "explore", "reason": why})
                    explore_slots.append((cost / max(n, 1), prio, rank_key, order[v], v, prov, t))
                d["slots"].append(slot)
        decisions[v] = d

    def _slot(v: str, prov: str, t: str) -> Dict[str, Any]:
        return next(s for s in decisions[v]["slots"] if s["provider"] == prov and s["track"] == t)

    # Main budget: gated lanes on their own model, best first.
    main_slots.sort()
    spend = 0.0
    for s in (decisions.get(LEGACY_LANE) or {}).get("slots") or []:
        s["admitted"] = s["cost_usd"] <= cap_usd
        spend += s["cost_usd"] if s["admitted"] else 0.0
    room = float("inf") if cycle_allowance_usd is None else float(cycle_allowance_usd)
    room -= spend  # ace_legacy runs whatever is left
    rank = 0
    ranked_seen: List[str] = []
    for _k, _o, v, prov, t in main_slots:
        if v not in ranked_seen:
            rank += 1
            ranked_seen.append(v)
            decisions[v]["rank"] = rank
        s = _slot(v, prov, t)
        if spend + s["cost_usd"] > cap_usd:
            s.update({"admitted": False, "reason": s["reason"] + f"; projected spend would pass the "
                      f"${cap_usd:.2f} cap"})
            continue
        if s["cost_usd"] > room:
            s.update({"admitted": False, "reason": f"{s['reason']}; {BUDGET_MARK}"})
            continue
        room -= s["cost_usd"]
        spend += s["cost_usd"]
        s["admitted"] = True
    # Explore budget: cheapest model first, lanes that passed elsewhere first.
    explore_slots.sort()
    xspend = 0.0
    for _c, _p, _k, _o, v, prov, t in explore_slots:
        s = _slot(v, prov, t)
        if xspend + s["cost_usd"] > explore_cap:
            s.update({"admitted": False, "reason": s["reason"] + f"; the ${explore_cap:.2f} explore budget "
                      "is spent"})
            continue
        if s["cost_usd"] > room:
            s.update({"admitted": False, "reason": f"{s['reason']}; {BUDGET_MARK}"})
            continue
        room -= s["cost_usd"]
        xspend += s["cost_usd"]
        s["admitted"] = True

    live_on_track: Dict[str, Dict[str, List[str]]] = {}
    lanes: List[str] = []
    opus_lanes: List[str] = []
    for v in list(decisions):
        d = decisions[v]
        on: Dict[str, List[str]] = {t: [] for t in TRACKS}
        for s in d["slots"]:
            if s.get("admitted"):
                on[s["track"]].append(s["provider"])
        live_on_track[v] = on
        d["live_on_track"] = on
        d["live_on"] = sorted({p for ps in on.values() for p in ps})
        if d["live_on"]:
            lanes.append(v)
        if OPUS in on.get("1", []):
            opus_lanes.append(v)
        pools = {s["pool"] for s in d["slots"] if s.get("admitted")}
        if "comparison" in pools:
            d["verdict"] = "comparison"
        elif "main" in pools:
            d["verdict"] = "passes"
        elif "explore" in pools:
            d["verdict"] = "explore"
        elif d["slots"] and all(s["pool"] == "excluded" for s in d["slots"]):
            d["verdict"] = "excluded"
        elif d["slots"] and all(s["pool"] in ("excluded", "production", "no_evidence") for s in d["slots"]):
            d["verdict"] = "not_run"
        else:
            d["verdict"] = "dropped_by_cap"
        d["reason"] = "; ".join(
            f"track {s['track']} {('flash' if s['provider'] == FLASH else 'Opus')}: "
            f"{'runs' if s.get('admitted') else 'does not run'} ({s['pool']}): {s['reason']}"
            for s in d["slots"]) or "no question this lane could run on"
    return {"mode": "gated" if (gate or gate_all) else "no_gate_evidence", "lanes": lanes,
            "opus_lanes": opus_lanes, "track1_production": track1_production,
            "live_on_track": live_on_track, "decisions": decisions,
            "projected_usd": round(spend + xspend, 2), "main_usd": round(spend, 2),
            "explore_usd": round(xspend, 2), "cap_usd": cap_usd, "explore_cap_usd": explore_cap,
            "cycle_allowance_usd": cycle_allowance_usd}


def lost_to_budget(sel: Mapping[str, Any]) -> Dict[str, List[str]]:
    """{cycle part: the lanes the monthly budget dropped}, one name for each
    variant and model as the experiments register writes them."""
    out: Dict[str, List[str]] = {"lanes": [], "lanes_no_evidence": []}
    for v, d in (sel.get("decisions") or {}).items():
        for s in d.get("slots") or []:
            if not s.get("admitted") and BUDGET_MARK in str(s.get("reason") or ""):
                name = f"{v}_{'flash' if s['provider'] == FLASH else 'opus'}"
                part = "lanes_no_evidence" if s.get("pool") == "explore" else "lanes"
                if name not in out[part]:
                    out[part].append(name)
    return out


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
    cols = {r[0] for r in con.execute(
        "SELECT column_name FROM information_schema.columns WHERE table_name = ?", [SELECTION_TABLE]
    ).fetchall()}
    extra = [c for c in ("gate_json", "explore_cap_usd", "live_on_track_json", "track1_json") if c in cols]
    row = con.execute(
        f"SELECT mode, lanes_json, opus_lanes_json, decisions_json, hindcast_run_id, cap_usd, projected_usd"
        f"{''.join(', ' + c for c in extra)} "
        f"FROM {SELECTION_TABLE} WHERE run_id = ? ORDER BY created_at DESC LIMIT 1",
        [run_id],
    ).fetchone()
    if not row:
        return None
    out = {"mode": row[0], "lanes": json.loads(row[1] or "[]"), "opus_lanes": json.loads(row[2] or "[]"),
           "decisions": json.loads(row[3] or "{}"), "hindcast_run_id": row[4], "cap_usd": row[5],
           "projected_usd": row[6], "run_id": run_id}
    got = dict(zip(extra, row[7:]))
    if got.get("gate_json"):
        out["gate"] = json.loads(got["gate_json"])
    if got.get("explore_cap_usd") is not None:
        out["explore_cap_usd"] = got["explore_cap_usd"]
    if got.get("live_on_track_json"):
        out["live_on_track"] = json.loads(got["live_on_track_json"])
    if got.get("track1_json"):
        out["track1"] = json.loads(got["track1_json"])
        out["track1_production"] = out["track1"].get("production_prompt")
    return out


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
                   candidates: Sequence[str], opus_fallback: Iterable[str] = (),
                   hindcast_path: Optional[str] = None, is_test: bool = False,
                   explore_cap_usd: Optional[float] = None,
                   n_by_track: Optional[Mapping[str, Mapping[str, int]]] = None,
                   track1_production: Optional[str] = None,
                   cycle_allowance_usd: Optional[float] = None) -> Dict[str, Any]:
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
    t1 = {"production_prompt": track1_production or "legacy"}
    from forecaster.prompt_variants_p10 import hindcast_allowed

    sel = decide(candidates=candidates, hindcast_rows=hc_rows, live=live,
                 call_usd=call_cost_estimates(con), n_questions=n_questions, cap_usd=cap_usd,
                 opus_fallback=opus_fallback,
                 live_only=[v for v in candidates if not hindcast_allowed(v)],
                 explore_cap_usd=explore_cap_usd, n_by_track=n_by_track,
                 track1_production=track1_production,
                 cycle_allowance_usd=(None if cycle_allowance_usd is None or cycle_allowance_usd == float("inf")
                                      else cycle_allowance_usd))
    sel["track1"] = t1
    sel["hindcast_run_id"] = hc_id
    sel["hindcast_source"] = _hindcast_source(hindcast_path)
    sel["run_id"] = run_id
    gate = {v: d.get("gate") for v, d in sel["decisions"].items()}
    con.execute(
        f"INSERT INTO {SELECTION_TABLE} (run_id, mode, lanes_json, opus_lanes_json, decisions_json, "
        "hindcast_run_id, cap_usd, projected_usd, created_at, is_test, gate_json, explore_cap_usd, "
        "live_on_track_json, track1_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [run_id, sel["mode"], json.dumps(sel["lanes"]), json.dumps(sel["opus_lanes"]),
         json.dumps(sel["decisions"], default=str), hc_id, cap_usd, sel["projected_usd"],
         datetime.now(timezone.utc).replace(tzinfo=None), bool(is_test), json.dumps(gate, default=str),
         sel.get("explore_cap_usd"), json.dumps(sel.get("live_on_track") or {}),
         json.dumps(t1, default=str)],
    )
    sel["gate"] = gate
    return sel


# ---------------------------------------------------------------------------
# Simulation (prompt 13): what a run would choose, read-only
# ---------------------------------------------------------------------------

def simulate(*, db: Optional[str], hindcast_path: str, n_t1: int, n_t2: int,
             cap_usd: float, explore_cap_usd: float,
             track1_production: Optional[str] = V2B) -> Dict[str, Any]:
    """The selection a forecaster run would make with ``n_t1``/``n_t2``
    ACE/FATALITIES questions, read-only: hindcast rows from the summary CSV,
    call prices and live evidence from ``db`` where given."""
    from forecaster import prompt_lanes as _pl
    from forecaster.prompt_variants import VARIANTS
    from forecaster.prompt_variants_p10 import hindcast_allowed

    rows = summary_rows(list(csv.DictReader(Path(hindcast_path).open(encoding="utf-8"))))
    call_usd, live = dict(DEFAULT_CALL_USD), {}
    if db:
        import duckdb

        con = duckdb.connect(db, read_only=True)
        try:
            call_usd = call_cost_estimates(con)
            live = live_evidence(con, list(_pl.BATCH3_LANES))
        finally:
            con.close()
    cands = list(_pl.BATCH3_LANES)
    sel = decide(candidates=cands, hindcast_rows=rows, live=live, call_usd=call_usd,
                 n_questions={FLASH: n_t1 + n_t2, OPUS: n_t1}, cap_usd=cap_usd,
                 opus_fallback=[v for v, d in VARIANTS.items() if d.get("opus_fallback")],
                 live_only=[v for v in cands if not hindcast_allowed(v)], explore_cap_usd=explore_cap_usd,
                 n_by_track={FLASH: {"1": n_t1, "2": n_t2}, OPUS: {"1": n_t1}},
                 track1_production=track1_production)
    sel["call_usd"] = call_usd
    return sel


def render_simulation(sel: Mapping[str, Any]) -> str:
    lines = ["| lane | track | model | pool | runs | cost USD | reason |", "|---|---|---|---|---|---:|---|"]
    for v, d in sel["decisions"].items():
        for s in d.get("slots") or []:
            lines.append(f"| {v} | {s['track']} | {'Opus' if s['provider'] == OPUS else 'flash'} | {s['pool']} | "
                         f"{'yes' if s.get('admitted') else 'no'} | {s['cost_usd']:.2f} | {s['reason']} |")
    head = [f"Track 1 production prompt: {sel.get('track1_production')}",
            f"Call prices: {sel.get('call_usd')}",
            f"Projected: USD {sel['projected_usd']:.2f} (main {sel['main_usd']:.2f} of cap {sel['cap_usd']:.2f}; "
            f"explore {sel['explore_usd']:.2f} of {sel['explore_cap_usd']:.2f})",
            "Live: " + "; ".join(f"{v}: " + ", ".join(f"T{t} {'+'.join('Opus' if p == OPUS else 'flash' for p in ps)}"
                                                     for t, ps in on.items() if ps)
                                 for v, on in sel["live_on_track"].items() if any(on.values())),
            ""]
    return "\n".join(head + lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Simulate the prompt-lane selection (read-only).")
    ap.add_argument("--db", default=None)
    ap.add_argument("--hindcast", default="pythia/data/hindcast_pinned/hindcast_summary.csv")
    ap.add_argument("--n-t1", type=int, required=True)
    ap.add_argument("--n-t2", type=int, required=True)
    ap.add_argument("--cap-usd", type=float, default=None)
    ap.add_argument("--explore-usd", type=float, default=None)
    ap.add_argument("--track1-prompt", choices=["v2b", "legacy"], default="v2b",
                    help="what Track 1 production sends (PYTHIA_ACE_T1_PROMPT)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    from forecaster import prompt_lanes as _pl

    sel = simulate(db=a.db, hindcast_path=a.hindcast, n_t1=a.n_t1, n_t2=a.n_t2,
                   cap_usd=_pl.lanes_max_usd() if a.cap_usd is None else a.cap_usd,
                   explore_cap_usd=_pl.lanes_explore_usd() if a.explore_usd is None else a.explore_usd,
                   track1_production=V2B if a.track1_prompt == "v2b" else "legacy")
    text = render_simulation(sel)
    print(text)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
