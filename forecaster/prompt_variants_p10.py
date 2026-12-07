# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Prompt lanes that change what the models see and what they are asked
(Dec 2026, prompt 10 Parts D to F). Each is built on ``ace_v2b`` (``ace_v3`` on
``ace_movecall``), runs through the lane registry as a paired shadow, and
never changes a production prompt.

* ``ace_count_history`` (Part D): the country's own ACLED history in plain
  words: how often the count stayed in its bucket, rose and fell at 1, 3 and 6
  months; its typical monthly swing; the five past months most like the level
  month (matched on the prompt 8 event features, CrisisWatch's arrow where
  held, and the early signals where held) and what the count did in the three
  months after each; and one line saying the question resolves on ACLED's
  tally, which follows reporting and coding, not the true toll. Only months
  whose outcome had settled by the forecast date are read.
* ``ace_track_record`` (Part E): each member's own last six resolved forecasts
  for the country (date, distribution in one line, realised bucket, its RPS
  and the reference pool's on the same question); under three, its record
  across all conflict questions (how often it put more or less mass than the
  pool on the realised bucket). Only forecasts resolved before the forecast
  date. LIVE ONLY: the record a model would have had then cannot be rebuilt
  for a hindcast model, which was not live then.
* ``ace_v3`` (Part F): the move call of ``ace_movecall`` from evidence dated
  AFTER the last counted ACLED month or forward-looking only (the dating pass
  of ``ace_dated``, group A dropped, not labelled), plus the early-signal block
  (Part B) and the nowcast in one line (Part C).
* ``ace_v3_plus``: ``ace_v3`` with the count history and the track record.
  LIVE ONLY, for the track record.
"""

from __future__ import annotations

import json
import logging
import math
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

LOG = logging.getLogger(__name__)

P10_VARIANTS: Dict[str, Dict[str, Any]] = {
    "ace_count_history": {"response": "spd", "opus_fallback": True, "thinking": "usual",
                          "count_history": True,
                          "title": "The country's own count history and the past months most like this one"},
    "ace_track_record": {"response": "spd", "opus_fallback": False, "thinking": "usual",
                         "track_record": True, "hindcast": False,
                         "title": "Each model's own record on this country"},
    "ace_v3": {"response": "move_call", "opus_fallback": True, "thinking": "usual", "dating": True,
               "new_evidence_only": True, "early_signals": True,
               "title": "A move call from evidence after the count, with early signals and the nowcast"},
    "ace_v3_plus": {"response": "move_call", "opus_fallback": False, "thinking": "usual", "dating": True,
                    "new_evidence_only": True, "early_signals": True, "count_history": True,
                    "track_record": True, "hindcast": False,
                    "title": "ace_v3 with the count history and the track record"},
}
P10_LANES: Tuple[str, ...] = tuple(P10_VARIANTS)
ANALOGUES = 5
SETTLE_DAYS = 11
TRACK_RECORD_N = 6
TRACK_RECORD_MIN = 3
FIRST_MONTH = "1997-01"

TALLY_LINE = ("This question resolves on ACLED's tally of deaths, which follows what is reported and "
              "how ACLED codes it, not the true death toll.\n")


def needs(variant: str, key: str) -> bool:
    return bool((P10_VARIANTS.get(variant) or {}).get(key))


def _ym_add(ym: str, k: int) -> str:
    y, m = int(ym[:4]), int(ym[5:7])
    t = y * 12 + m - 1 + k
    return f"{t // 12:04d}-{t % 12 + 1:02d}"


def _as_date(x: Any) -> date:
    if isinstance(x, datetime):
        return x.date()
    if isinstance(x, date):
        return x
    return date.fromisoformat(str(x)[:10])


def _bucket(v: float) -> Optional[int]:
    from pythia.tools.base_rate_spd import _bucket_index_for_value

    return _bucket_index_for_value(float(max(v, 0.0)), "FATALITIES")


def _labels() -> List[str]:
    from pythia.buckets import labels_for

    return list(labels_for("FATALITIES"))


def _times(n: int) -> str:
    return {0: "no time", 1: "once", 2: "twice"}.get(n, f"{n} times")


# ---------------------------------------------------------------------------
# Part D: the count history
# ---------------------------------------------------------------------------
def country_series(con, iso3: str, level_ym: str) -> Dict[str, float]:
    """Complete months up to the level month, quiet live months as zero."""
    from pythia.tools.base_rate_spd import _acled_series_all, _filled

    by_iso, live = _acled_series_all(con, FIRST_MONTH, level_ym)
    obs = by_iso.get(iso3.upper(), {})
    if not obs:
        return {}
    months, ym = [], min(obs)
    while ym <= level_ym:
        months.append(ym)
        ym = _ym_add(ym, 1)
    return _filled(obs, months, live)


def move_shares(series: Mapping[str, float], gap: int) -> Optional[Tuple[int, int, int, int]]:
    """(stayed, rose, fell, n) over months with a value ``gap`` months later."""
    s = r = f = 0
    for ym, v in series.items():
        w = series.get(_ym_add(ym, gap))
        if w is None:
            continue
        a, b = _bucket(v), _bucket(w)
        if a is None or b is None:
            continue
        if b == a:
            s += 1
        elif b > a:
            r += 1
        else:
            f += 1
    n = s + r + f
    return (s, r, f, n) if n else None


def _feature_rows(con, iso3: str, known_at: date) -> Dict[str, List[float]]:
    """Per month a vector of the event features, CrisisWatch's arrow and the
    early signals, read only where known by ``known_at``."""
    out: Dict[str, List[float]] = {}
    try:
        cols = {r[1] for r in con.execute("PRAGMA table_info('acled_country_month_features')").fetchall()}
    except Exception:  # noqa: BLE001
        cols = set()
    want = [c for c in ("deaths_violent", "events_violent", "events_battles", "admin1_violent",
                        "actors_violent", "civ_target_share", "events_vac") if c in cols]
    if want and "known_at" in cols:
        for row in con.execute(
                f"SELECT ym, {', '.join(want)} FROM acled_country_month_features WHERE upper(iso3) = ? "
                "AND known_at <= ?", [iso3.upper(), known_at]).fetchall():
            ym, vals = str(row[0]), row[1:]
            vec = []
            for c, v in zip(want, vals):
                x = float(v or 0.0)
                vec.append(math.log1p(x) if c not in ("civ_target_share",) else x)
            out[ym] = vec
    try:
        arrows = {}
        for y, m, arrow in con.execute(
                "SELECT year, month, arrow FROM crisiswatch_entries WHERE upper(iso3) = ?", [iso3.upper()]).fetchall():
            a = str(arrow or "").lower()
            arrows[f"{int(y):04d}-{int(m):02d}"] = 1.0 if a.startswith("deter") else -1.0 if a.startswith("impro") else 0.0
        if arrows:
            for ym in out:
                out[ym].append(arrows.get(ym, 0.0))
    except Exception:  # noqa: BLE001
        pass
    return out


def analogues(series: Mapping[str, float], feats: Mapping[str, List[float]], level_ym: str,
              k: int = ANALOGUES) -> List[Tuple[str, float, List[float]]]:
    """The ``k`` months most like the level month, each with its count and the
    three months after; candidates end three months before the level month so
    every outcome was known."""
    def vec(ym: str) -> Optional[List[float]]:
        f = feats.get(ym)
        v = series.get(ym)
        prev = series.get(_ym_add(ym, -1))
        if v is None or prev is None:
            return None
        base = [math.log1p(v), math.log1p(v) - math.log1p(prev)]
        return base + list(f) if f is not None and len(feats.get(level_ym) or []) == len(f) else base

    target = vec(level_ym)
    if target is None:
        return []
    cands = []
    for ym in series:
        if ym > _ym_add(level_ym, -4):
            continue
        after = [series.get(_ym_add(ym, h)) for h in (1, 2, 3)]
        if any(a is None for a in after):
            continue
        v = vec(ym)
        if v is None or len(v) != len(target):
            continue
        cands.append((ym, v, after))
    if not cands:
        return []
    dims = len(target)
    sd = []
    for j in range(dims):
        xs = [c[1][j] for c in cands] + [target[j]]
        m = sum(xs) / len(xs)
        sd.append(math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs)) or 1.0)
    scored = sorted(cands, key=lambda c: (sum(((c[1][j] - target[j]) / sd[j]) ** 2 for j in range(dims)), c[0]))
    return [(ym, float(series[ym]), [float(a) for a in after]) for ym, _v, after in scored[:k]]


def count_history_block(con, iso3: str, window_ym: str, known_at: Any) -> Optional[str]:
    """The Part D block, or None when the country has no level month."""
    from pythia.tools.base_rate_spd import _acled_level

    when = _as_date(known_at)
    state, _why = _acled_level(con, iso3, window_ym, when)
    if state is None:
        return None
    level = state["level_ym"]
    series = country_series(con, iso3, level)
    if not series:
        return None
    labels = _labels()
    lines = [f"THE COUNT'S OWN HISTORY ({iso3.upper()}, ACLED months {min(series)} to {level}):\n"]
    for gap in (1, 3, 6):
        sh = move_shares(series, gap)
        if sh:
            s, r, f, n = sh
            lines.append(f"- {gap} month{'s' if gap > 1 else ''} later the count stayed in its bucket "
                         f"{100 * s / n:.0f}% of the time, rose {100 * r / n:.0f}%, fell {100 * f / n:.0f}% "
                         f"({n} months).\n")
    recent = [series[m] for m in sorted(series)[-37:]]
    diffs = sorted(abs(b - a) for a, b in zip(recent, recent[1:]))
    if diffs:
        lines.append(f"- Typical monthly swing over the last three years: {diffs[len(diffs) // 2]:,.0f} deaths "
                     "(half of month-to-month changes are smaller).\n")
    an = analogues(series, _feature_rows(con, iso3, when), level)
    if an:
        lb = [_bucket(v) for _ym, v, _a in an]
        rose = sum(1 for (_ym, v, after), b in zip(an, lb) if any(_bucket(x) > b for x in after))
        fell = sum(1 for (_ym, v, after), b in zip(an, lb)
                   if not any(_bucket(x) > b for x in after) and any(_bucket(x) < b for x in after))
        stayed = len(an) - rose - fell
        lines.append(f"- In the {len(an)} past months most like {level} (matched on the count, its "
                     "change, and the shape of violence where held), the count rose a bucket within three "
                     f"months {_times(rose)}, fell {_times(fell)} and stayed {_times(stayed)}:\n")
        for (ym, v, after), b in zip(an, lb):
            lines.append(f"  {ym}: {v:,.0f} deaths ({labels[b] if b is not None else '?'}); next three months "
                         + ", ".join(f"{x:,.0f}" for x in after) + "\n")
    lines.append(TALLY_LINE)
    return "".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Part E: the track record
# ---------------------------------------------------------------------------
def _run_dates(con) -> Dict[str, date]:
    out: Dict[str, date] = {}
    try:
        for run, t in con.execute("SELECT run_id, MIN(created_at) FROM forecasts_ensemble GROUP BY 1").fetchall():
            if t is not None:
                out[str(run)] = _as_date(t)
    except Exception:  # noqa: BLE001
        pass
    return out


def _vectors(con, model: str, keys: Sequence[Tuple[str, str, int]]) -> Dict[Tuple[str, str, int], List[float]]:
    out: Dict[Tuple[str, str, int], Dict[int, float]] = {}
    if not keys:
        return {}
    qids = sorted({k[1] for k in keys})
    ph = ",".join("?" * len(qids))
    want = set(keys)
    for table in ("forecasts_raw", "forecasts_ensemble"):
        try:
            for run, q, mi, bi, p in con.execute(
                    f"SELECT run_id, question_id, month_index, bucket_index, probability FROM {table} "
                    f"WHERE model_name = ? AND question_id IN ({ph}) AND probability IS NOT NULL",
                    [model, *qids]).fetchall():
                k = (str(run), str(q), int(mi))
                if k in want:
                    out.setdefault(k, {})[int(bi)] = float(p)
        except Exception:  # noqa: BLE001
            continue
    res = {}
    for k, d in out.items():
        s = sum(d.values())
        if s > 0:
            res[k] = [d[b] / s for b in sorted(d)]
    return res


def _pool_vectors(con) -> Dict[Tuple[str, int], List[float]]:
    out: Dict[Tuple[str, int], List[float]] = {}
    try:
        rows = con.execute(
            "SELECT question_id, horizon_m, model_name, spd_json FROM baseline_scored_forecasts "
            "WHERE model_name IN ('__ext_ref_pool_v2', '__ext_ref_pool') ORDER BY model_name DESC").fetchall()
    except Exception:  # noqa: BLE001
        return out
    for q, h, _m, js in rows:
        try:
            v = json.loads(js)
            if isinstance(v, dict):
                v = v.get("probs") or v.get("spd")
            if isinstance(v, list) and v:
                out.setdefault((str(q), int(h)), [float(x) for x in v])
        except (TypeError, ValueError):
            continue
    return out


def track_record_rows(con, model: str, known_at: Any) -> List[Dict[str, Any]]:
    """Every resolved ACE/FATALITIES forecast of ``model`` whose target month
    had settled before ``known_at`` and whose run came before it."""
    from pythia.tools.conflict_scorecard import rps

    when = _as_date(known_at)
    try:
        rows = con.execute(
            """SELECT s.run_id, s.question_id, s.horizon_m, s.value, upper(q.iso3),
                      substr(CAST(q.window_start_date AS VARCHAR), 1, 7), r.value,
                      p.value
               FROM scores s JOIN questions q ON q.question_id = s.question_id
               JOIN resolutions r ON r.question_id = s.question_id AND r.horizon_m = s.horizon_m
               LEFT JOIN scores p ON p.question_id = s.question_id AND p.horizon_m = s.horizon_m
                    AND p.score_type = 'crps' AND p.model_name = '__ext_ref_pool_v2' AND p.run_id IS NULL
               WHERE s.model_name = ? AND s.score_type = 'crps' AND upper(q.hazard_code) = 'ACE'
                 AND upper(q.metric) = 'FATALITIES' AND NOT COALESCE(q.is_test, FALSE)""",
            [model]).fetchall()
    except Exception:  # noqa: BLE001
        return []
    dates = _run_dates(con)
    out = []
    for run, q, h, val, iso, wym, outcome, pool in rows:
        target = _ym_add(str(wym), int(h) - 1)
        settled = date(int(target[:4]), int(target[5:7]), 1) + timedelta(days=32)
        settled = date(settled.year, settled.month, 1) + timedelta(days=SETTLE_DAYS)
        rd = dates.get(str(run))
        if settled > when or rd is None or rd >= when:
            continue
        out.append({"run": str(run), "qid": str(q), "h": int(h), "rps": float(val), "iso3": str(iso),
                    "target": target, "run_date": rd, "outcome": float(outcome),
                    "outcome_bucket": _bucket(float(outcome)), "pool_rps": None if pool is None else float(pool)})
    vec = _vectors(con, model, [(r["run"], r["qid"], r["h"]) for r in out])
    pools = _pool_vectors(con)
    for r in out:
        r["probs"] = vec.get((r["run"], r["qid"], r["h"]))
        r["pool_probs"] = pools.get((r["qid"], r["h"]))
        if r["pool_rps"] is None and r["pool_probs"] and r["outcome_bucket"] is not None:
            r["pool_rps"] = rps(r["pool_probs"], r["outcome_bucket"])
    return out


def track_record_block(con, model: str, iso3: str, known_at: Any) -> Optional[str]:
    rows = track_record_rows(con, model, known_at)
    if not rows:
        return None
    labels = _labels()
    mine = sorted((r for r in rows if r["iso3"] == iso3.upper()), key=lambda r: (r["target"], -r["h"]), reverse=True)
    if len(mine) >= TRACK_RECORD_MIN:
        lines = [f"YOUR TRACK RECORD ON {iso3.upper()} (your last {min(len(mine), TRACK_RECORD_N)} resolved "
                 "forecasts; RPS: lower is better):\n"]
        for r in mine[:TRACK_RECORD_N]:
            p = r.get("probs")
            if p:
                m = max(range(len(p)), key=lambda i: p[i])
                dist = f"most likely {labels[m]} ({100 * p[m]:.0f}%)"
                if r["outcome_bucket"] is not None and r["outcome_bucket"] < len(p):
                    dist += f", {100 * p[r['outcome_bucket']]:.0f}% on what happened"
            else:
                dist = "distribution not stored"
            pool = f"; the reference pool scored {r['pool_rps']:.3f}" if r["pool_rps"] is not None else ""
            lines.append(f"- Forecast of {r['run_date'].isoformat()} for {r['target']}: {dist}. Outcome "
                         f"{r['outcome']:,.0f} deaths ({labels[r['outcome_bucket']]}). Your RPS {r['rps']:.3f}{pool}.\n")
        return "".join(lines) + "\n"
    paired = [r for r in rows if r.get("probs") and r.get("pool_probs") and r["outcome_bucket"] is not None
              and r["outcome_bucket"] < len(r["probs"]) and r["outcome_bucket"] < len(r["pool_probs"])]
    if not paired:
        return None
    more = sum(1 for r in paired if r["probs"][r["outcome_bucket"]] > r["pool_probs"][r["outcome_bucket"]])
    return (f"YOUR TRACK RECORD (fewer than {TRACK_RECORD_MIN} resolved forecasts on {iso3.upper()}; across "
            f"{len(paired)} resolved conflict-death months): you put more probability than the reference pool "
            f"on what happened in {more} of {len(paired)} months, and less in {len(paired) - more}.\n\n")


# ---------------------------------------------------------------------------
# Part F: early signals, the nowcast, evidence after the count
# ---------------------------------------------------------------------------
_EARLY_WORDS = {
    "early:rw_ocha_conflict_14d": "OCHA situation reports mentioning fighting, last 14 days",
    "early:rw_ocha_flash_14d": "OCHA flash updates mentioning fighting, last 14 days",
    "early:rw_iom_ett_14d": "IOM emergency displacement tracking reports, last 14 days",
    "early:rw_ocha_conflict_level": "OCHA situation reports mentioning fighting, last complete month",
    "early:firms_anomaly": "satellite fire detections where fighting has been, last complete month",
}


def early_block(con, iso3: str, known_at: Any) -> str:
    """The early signals for the forecast month, against the country's own rate."""
    when = _as_date(known_at)
    month = f"{when.year:04d}-{when.month:02d}"
    frame = [{"iso3": iso3.upper(), "month": month}]
    try:
        from pythia.tools.early_signals import early_group

        early_group(con, frame)
    except Exception as exc:  # noqa: BLE001
        LOG.debug("early block: %s", exc)
    lines = ["EARLY SIGNALS (known by the forecast date; 1x is the country's usual rate):\n"]
    n = 0
    for key, words in _EARLY_WORDS.items():
        v = frame[0].get(key)
        if v is None:
            continue
        n += 1
        lines.append(f"- {words}: {math.exp(v):.1f}x usual.\n")
    if not n:
        return "EARLY SIGNALS: none is held for this country on this date.\n\n"
    return "".join(lines) + "\n"


def nowcast_line(con, iso3: str, known_at: Any) -> str:
    when = _as_date(known_at)
    month = f"{when.year:04d}-{when.month:02d}"
    try:
        row = con.execute(
            "SELECT partial_count, share_covered, q10, q50, q90 FROM acled_nowcast WHERE iso3 = ? "
            "AND strftime(month, '%Y-%m') = ? AND snapshot_date <= ? ORDER BY snapshot_date DESC LIMIT 1",
            [iso3.upper(), month, when]).fetchone()
    except Exception:  # noqa: BLE001
        row = None
    if not row:
        return "NOWCAST: ACLED holds no count of the month in progress for this country yet.\n\n"
    part, share, q10, q50, q90 = row
    return (f"NOWCAST: ACLED has counted {int(part or 0):,} deaths over {100 * float(share or 0):.0f}% of "
            f"{month} so far; the whole month is estimated at {float(q50 or 0):,.0f} deaths "
            f"(80% range {float(q10 or 0):,.0f} to {float(q90 or 0):,.0f}).\n\n")


def render_new_evidence(items: Sequence[Mapping[str, Any]], level_ym: str) -> Tuple[str, Dict[str, str]]:
    """Evidence dated after the level month, or forward-looking; group A gone."""
    from forecaster.prompt_variants import SECTION_LABEL, group_of, level_month_end

    level_end = level_month_end(level_ym)
    keep = [it for it in items if group_of(dict(it), level_end) in ("B", "C")]
    lines = [f"NEW EVIDENCE (dated after the last counted month, {level_ym}, or forward-looking; items about "
             "the counted months are left out because the count already holds them):\n"]
    lane_ids: Dict[str, str] = {}
    counters = {"B": 0, "C": 0}
    if not keep:
        lines.append("  (none)\n")
    for it in keep:
        g = group_of(dict(it), level_end)
        counters[g] += 1
        lid = f"{g}{counters[g]}"
        lane_ids[str(it["id"])] = lid
        when = f"; {it['start']}" if it.get("start") else ""
        lines.append(f"  [{lid}] ({SECTION_LABEL.get(it['section'], it['section'])}{when}) {it['text']}\n")
    return "".join(lines) + "\n", lane_ids


V3_STEP_NOTE = ("Every signal you name must cite one NEW EVIDENCE item by its id, e.g. \"[B2] ...\". The "
                "count, its history and the anchor describe the level; they justify no move on their own.\n\n")


def _insert_after_anchor(text: str, block: str, applied: List[str], name: str) -> str:
    from forecaster.prompt_variants import _after_anchor_block

    return _after_anchor_block(text, block, applied, name)


def apply_count_history(text: str, data: Dict[str, Any], applied: List[str]) -> str:
    block = data.get("count_history_block")
    return _insert_after_anchor(text, block, applied, "count_history") if block else text


def apply_track_record(text: str, data: Dict[str, Any], applied: List[str]) -> str:
    block = (data.get("track_records") or {}).get(data.get("model_name") or "")
    return _insert_after_anchor(text, block, applied, "track_record") if block else text


def apply_v3(text: str, data: Dict[str, Any], applied: List[str]) -> str:
    from forecaster.prompt_variants import DATED_SECTIONS, apply_movecall, evidence_bounds, find_sections

    text = apply_movecall(text, data, applied)
    items = data.get("dated_items")
    if items is not None and data.get("level_ym"):
        block, _ids = render_new_evidence(items, data["level_ym"])
        eb = evidence_bounds(text)
        if eb:
            secs = [s for s in find_sections(text, *eb) if s[0] in DATED_SECTIONS]
            if secs:
                for _n, a, b in reversed(secs):
                    text = text[:a] + text[b:]
                k = secs[0][1]
                text = text[:k] + block + text[k:]
                applied.append("v3_new_evidence")
    extra = (data.get("early_block") or "") + (data.get("nowcast_line") or "")
    if extra:
        text = _insert_after_anchor(text, extra, applied, "v3_early_nowcast")
    head = "FORECASTING METHOD: ONE JUDGEMENT RELATIVE TO THE ANCHOR\n\n"   # MOVECALL_METHOD's title
    i = text.find(head)
    if i >= 0:
        k = i + len(head)
        text = text[:k] + V3_STEP_NOTE + text[k:]
        applied.append("v3_step_note")
    return text


def apply_v3_plus(text: str, data: Dict[str, Any], applied: List[str]) -> str:
    text = apply_v3(text, data, applied)
    text = apply_track_record(text, data, applied)
    return apply_count_history(text, data, applied)


APPLIERS = {
    "ace_count_history": apply_count_history,
    "ace_track_record": apply_track_record,
    "ace_v3": apply_v3,
    "ace_v3_plus": apply_v3_plus,
}
#: Fixed replacements; the conditional ones are added by :func:`expected_for`.
EXPECTED = {
    "ace_count_history": [],
    "ace_track_record": [],
    "ace_v3": ["movecall_task", "movecall_method", "v3_step_note"],
    "ace_v3_plus": ["movecall_task", "movecall_method", "v3_step_note"],
}


def expected_for(variant: str, data: Mapping[str, Any]) -> List[str]:
    """Replacements a variant must make GIVEN what its data carries: a block
    the data holds must land; a block it does not hold cannot be missing."""
    out: List[str] = []
    if needs(variant, "count_history") and data.get("count_history_block"):
        out.append("count_history")
    if needs(variant, "track_record") and (data.get("track_records") or {}).get(data.get("model_name") or ""):
        out.append("track_record")
    if needs(variant, "early_signals") and (data.get("early_block") or data.get("nowcast_line")):
        out.append("v3_early_nowcast")
    if needs(variant, "new_evidence_only") and data.get("dated_items") is not None:
        out.append("v3_new_evidence")
    return out


def variant_extras(con, *, iso3: str, window_ym: str, known_at: Any, variant: str) -> Dict[str, Any]:
    """What a prompt 10 variant needs beyond ``prompt_lanes.variant_data``."""
    out: Dict[str, Any] = {}
    if needs(variant, "count_history"):
        try:
            b = count_history_block(con, iso3, window_ym, known_at)
            if b:
                out["count_history_block"] = b
        except Exception as exc:  # noqa: BLE001
            out["count_history_reason"] = f"count history failed: {exc}"
    if needs(variant, "early_signals"):
        out["early_block"] = early_block(con, iso3, known_at)
        out["nowcast_line"] = nowcast_line(con, iso3, known_at)
    return out


def track_records_for(con, models: Sequence[str], iso3: str, known_at: Any) -> Dict[str, str]:
    """{stored model name: block} for the members a lane runs on."""
    out: Dict[str, str] = {}
    for m in models:
        try:
            b = track_record_block(con, m, iso3, known_at)
        except Exception as exc:  # noqa: BLE001
            LOG.warning("track record for %s failed: %s", m, exc)
            b = None
        if b:
            out[m] = b
    return out


def hindcast_allowed(variant: str) -> bool:
    return (P10_VARIANTS.get(variant) or {}).get("hindcast", True) is not False
