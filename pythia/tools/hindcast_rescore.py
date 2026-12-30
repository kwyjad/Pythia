# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Score stored hindcast rows against the references, and tell a leak from a
better model (Dec 2026, pre-13 December follow-up, Parts B, C and D).

No model is called. The rows come from ``hindcast_forecasts`` or, with
``--rows-csv``, from a hindcast run's ``hindcast_forecasts.csv`` artifact,
imported into that table first.

Part B: per (variant, model, track), on the pairs where the variant, the
control and both reference pools exist,

* absolute mean RPS of the variant, the control and the live forecast;
* ``__ext_ref_pool`` and ``ref_pool_v2`` computed as of the source forecast's
  date (``base_rate_spd.reference_pool_spds`` / ``reference_pool_v2_spds``,
  the functions the scored references use);
* the variant minus each reference pool, paired, 90% question-resampling
  intervals;
* an ANCHORED variant: ``w x variant + (1 - w) x pool``, ``w`` fitted
  leave-one-month-out within each horizon group (1, 2, 3-6) on a 0.05 grid
  by mean RPS, never on the month it is applied to; and its difference from
  the pool alone.

Part C: the control against the live forecast, split by how far the outcome
moved from the modal bucket of the anchor SHOWN in the source prompt (the
level-and-volatility distribution where the prompt carried one, i.e. the
member rows carry ``base_rate_block_version``; else the climatology anchor):
stayed, moved one bucket, moved two or more; and by months between the
model's documented cutoff and the target month. A leak shows as a gain
concentrated in the moved classes, with the control putting mass on the
realised bucket that neither the anchor nor the live forecast supported, and
fading with distance; a better model reading the same prompt gains most where
the anchor was right. The old one-line flag is replaced by a verdict:
``pattern consistent with leakage``, ``pattern consistent with a model gain``,
or ``cannot tell (...)``, the reason in brackets (``n too small`` below
:data:`MIN_N` pairs in a class). Under ten pairs a cell is never called.

Part D: the variant minus the control and the variant minus each reference
pool (``ref_pool`` and, since prompt 10b, ``ref_pool_v2``, the pool Fred
publishes), and the anchored v2 lane minus ``ref_pool_v2``, all months /
breaks only / stays only (``conflict_breaks``).
"""

from __future__ import annotations

import csv
import json
import logging
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

LOG = logging.getLogger(__name__)

MIN_N = 10
METRIC = "FATALITIES"
CONTROL = "control"
REPORT_MD = "hindcast_vs_reference.md"
LEAK_CSV = "hindcast_leak.csv"
VERDICT_LEAK = "pattern consistent with leakage"
VERDICT_GAIN = "pattern consistent with a model gain"
VERDICT_SMALL = "cannot tell (n too small)"
VERDICT_UNCLEAR = "cannot tell (no clear pattern)"
#: Distance bands, in months from the model's cutoff to the target month.
DISTANCE_BANDS = (("near (2-3)", 2, 3), ("mid (4-5)", 4, 5), ("far (6+)", 6, 999))

RESCORE_COLUMNS = [
    "n_ref_pairs", "rps_variant", "rps_control", "rps_live", "n_live_ref_pairs",
    "rps_ref_pool", "rps_ref_pool_v2",
    "minus_ref_pool", "minus_ref_pool_lo90", "minus_ref_pool_hi90",
    "minus_ref_pool_v2", "minus_ref_pool_v2_lo90", "minus_ref_pool_v2_hi90",
    "rps_anchored_v1", "anchored_v1_minus_ref_pool", "anchored_v1_lo90", "anchored_v1_hi90",
    "rps_anchored_v2", "anchored_v2_minus_ref_pool_v2", "anchored_v2_lo90", "anchored_v2_hi90",
    "anchored_w_by_group",
    "vs_control_breaks", "vs_control_breaks_lo90", "vs_control_breaks_hi90", "vs_control_breaks_n",
    "vs_control_stays", "vs_control_stays_lo90", "vs_control_stays_hi90", "vs_control_stays_n",
    "vs_ref_pool_breaks", "vs_ref_pool_breaks_lo90", "vs_ref_pool_breaks_hi90", "vs_ref_pool_breaks_n",
    "vs_ref_pool_stays", "vs_ref_pool_stays_lo90", "vs_ref_pool_stays_hi90", "vs_ref_pool_stays_n",
    # prompt 10b Part B: the lane, and the anchored v2 lane, against the pool
    # Fred publishes (ref_pool_v2) on breaks and stays. The live lane gate
    # (forecaster/lane_selection.py) reads vs_ref_pool_v2_breaks.
    "vs_ref_pool_v2_breaks", "vs_ref_pool_v2_breaks_lo90", "vs_ref_pool_v2_breaks_hi90",
    "vs_ref_pool_v2_breaks_n",
    "vs_ref_pool_v2_stays", "vs_ref_pool_v2_stays_lo90", "vs_ref_pool_v2_stays_hi90", "vs_ref_pool_v2_stays_n",
    "anchored_v2_vs_ref_pool_v2_breaks", "anchored_v2_vs_ref_pool_v2_breaks_lo90",
    "anchored_v2_vs_ref_pool_v2_breaks_hi90", "anchored_v2_vs_ref_pool_v2_breaks_n",
    "anchored_v2_vs_ref_pool_v2_stays", "anchored_v2_vs_ref_pool_v2_stays_lo90",
    "anchored_v2_vs_ref_pool_v2_stays_hi90", "anchored_v2_vs_ref_pool_v2_stays_n",
    "leak_verdict",
]


def _ym_add(ym: str, n: int) -> str:
    y, m = int(ym[:4]), int(ym[5:7]) + n
    y += (m - 1) // 12
    m = (m - 1) % 12 + 1
    return f"{y:04d}-{m:02d}"


def _months(a: str, b: str) -> int:
    return (int(b[:4]) - int(a[:4])) * 12 + int(b[5:7]) - int(a[5:7])


def _table_exists(con, name: str) -> bool:
    try:
        return bool(con.execute(
            "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?", [name]).fetchone()[0])
    except Exception:  # noqa: BLE001
        return False


def _as_date(v: Any) -> Optional[date]:
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    try:
        return date.fromisoformat(str(v)[:10])
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def import_rows(con, csv_path: Path | str) -> int:
    """Import a run's ``hindcast_forecasts.csv`` into ``hindcast_forecasts``,
    replacing any rows of the same hindcast run(s). Returns rows imported."""
    from pythia.tools.hindcast import TABLE, ensure_table

    ensure_table(con)
    with open(csv_path, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    runs = sorted({r.get("hindcast_run_id") for r in rows if r.get("hindcast_run_id")})
    for run in runs:
        con.execute(f"DELETE FROM {TABLE} WHERE hindcast_run_id = ?", [run])
    tb = lambda v: str(v).strip().lower() in ("true", "1", "yes")  # noqa: E731
    intn = lambda v: int(v) if str(v).strip() not in ("", "None") else None  # noqa: E731
    fl = lambda v: float(v) if str(v).strip() not in ("", "None") else None  # noqa: E731
    data = []
    for r in rows:
        data.append([
            r.get("hindcast_run_id"), r.get("question_id"), intn(r.get("horizon_m")), r.get("model_id"),
            r.get("variant"), r.get("probs_json") or None, r.get("source_call_id"), r.get("source_run_id"),
            r.get("source_model_id"), (r.get("forecast_date") or None), r.get("cutoff_used"),
            tb(r.get("eligible")), fl(r.get("cost_usd")),
            None if str(r.get("no_update")).strip() in ("", "None") else tb(r.get("no_update")),
            intn(r.get("anchor_modal")), r.get("applied_json"), tb(r.get("is_test")),
        ])
    if data:
        con.executemany(
            f"""INSERT INTO {TABLE} (hindcast_run_id, question_id, horizon_m, model_id, variant, probs_json,
                source_call_id, source_run_id, source_model_id, forecast_date, cutoff_used, eligible,
                cost_usd, no_update, anchor_modal, applied_json, is_test)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            data,
        )
    return len(data)


def load_cells(con, metric: str = METRIC) -> Dict[Tuple, Dict[str, Any]]:
    """``{(qid, h, model, source_run, track, source_model): {...}}`` with the
    outcome bucket, the source's identity and every variant's vector."""
    from pythia.tools.base_rate_spd import _bucket_index_for_value
    from pythia.tools.hindcast import TABLE, source_prompt_version

    if not _table_exists(con, TABLE):
        return {}
    rows = con.execute(
        f"""SELECT h.question_id, h.horizon_m, h.model_id, h.variant, h.probs_json, h.source_run_id,
                   q.track, r.value, h.source_model_id, h.forecast_date, h.cutoff_used,
                   upper(q.iso3), CAST(q.window_start_date AS VARCHAR), h.applied_json
            FROM {TABLE} h JOIN questions q ON q.question_id = h.question_id
            JOIN resolutions r ON r.question_id = h.question_id AND r.horizon_m = h.horizon_m
            WHERE h.eligible AND h.probs_json IS NOT NULL AND r.value IS NOT NULL"""
    ).fetchall()
    cells: Dict[Tuple, Dict[str, Any]] = {}
    for qid, h, model, variant, pj, run, track, v, smodel, fdate, cutoff, iso3, window, aj in rows:
        j = _bucket_index_for_value(float(v), metric)
        if j is None:
            continue
        key = (str(qid), int(h), str(model), str(run), track, str(smodel))
        c = cells.setdefault(key, {
            "qid": str(qid), "h": int(h), "model": str(model), "run": str(run), "track": track,
            "src_model": str(smodel), "j": j, "fdate": _as_date(fdate), "cutoff": str(cutoff or ""),
            "iso3": str(iso3), "window": str(window)[:7], "p": {},
            "sent": source_prompt_version(aj),
        })
        try:
            c["p"][str(variant)] = [float(x) for x in json.loads(pj)]
        except (TypeError, ValueError):
            continue
    return cells


class _Refs:
    """Reference vectors per source, computed once."""

    def __init__(self, con):
        self.con = con
        self._pool: Dict[Tuple, Dict[str, Dict[int, List[float]]]] = {}
        self._anchor: Dict[Tuple, Tuple[Dict[int, List[float]], str]] = {}
        self._level: Dict[Tuple, Optional[int]] = {}
        self._block: Optional[Dict[Tuple[str, str], str]] = None
        self._live: Optional[Dict[Tuple[str, str, int, str], List[float]]] = None

    def pools(self, iso3: str, window: str, fdate: date) -> Dict[str, Dict[int, List[float]]]:
        key = (iso3, window, fdate)
        if key not in self._pool:
            from pythia.tools.anchored_pool import reference_pool_by_horizon

            self._pool[key] = {
                "ref_pool": reference_pool_by_horizon(self.con, iso3, window, fdate, pool="v1"),
                "ref_pool_v2": reference_pool_by_horizon(self.con, iso3, window, fdate, pool="v2"),
            }
        return self._pool[key]

    def level_bucket(self, iso3: str, window: str, fdate: date) -> Optional[int]:
        from pythia.tools.conflict_breaks import level_bucket

        return level_bucket(self.con, iso3, window, fdate, self._level)

    def _blocks(self) -> Dict[Tuple[str, str], str]:
        if self._block is None:
            self._block = {}
            try:
                for run, qid, v in self.con.execute(
                    "SELECT run_id, question_id, MAX(base_rate_block_version) FROM forecasts_raw "
                    "WHERE base_rate_block_version IS NOT NULL "
                    "AND NOT contains(model_name, '__lane_') GROUP BY 1, 2"
                ).fetchall():
                    self._block[(str(run), str(qid))] = str(v)
            except Exception:  # noqa: BLE001
                pass
        return self._block

    def shown_anchor(self, qid: str, run: str, iso3: str, window: str, fdate: date
                     ) -> Tuple[Dict[int, List[float]], str]:
        """The distribution the source prompt showed: the reference pool or
        level-and-volatility, by the block version its members carry, else the
        climatology anchor."""
        key = (qid, run)
        if key in self._anchor:
            return self._anchor[key]
        from pythia.conflict_prompt import REFPOOL_BLOCK_VERSION
        from pythia.tools.base_rate_spd import base_rate_spd, level_volatility_spds, reference_pool_spds

        out: Dict[int, List[float]] = {}
        label = "none"
        try:
            if key in self._blocks():
                pool = self._blocks()[key] == REFPOOL_BLOCK_VERSION
                fn = reference_pool_spds if pool else level_volatility_spds
                spds, _s, _d = fn(self.con, iso3, window, known_at=fdate)
                out = {int(h): list(v) for h, v in (spds or {}).items()}
                label = "reference_pool" if pool else "level_volatility"
            if not out:
                probs, src, detail = base_rate_spd(self.con, iso3, "ACE", METRIC, window)
                if probs:
                    out = {h: list(probs) for h in range(1, 7)}
                    label = "climatology"
        except Exception as exc:  # noqa: BLE001
            LOG.warning("[hindcast-rescore] no anchor for %s %s: %s", qid, run, exc)
        self._anchor[key] = (out, label)
        return self._anchor[key]

    def live(self, run: str, qid: str, h: int, src_model: str, track: Any) -> Optional[List[float]]:
        if self._live is None:
            self._live = {}
            from pythia.buckets import n_buckets_for

            k = n_buckets_for(METRIC)
            acc: Dict[Tuple[str, str, int, str], List[float]] = defaultdict(lambda: [0.0] * k)
            try:
                for r, q, m, b, p, name in self.con.execute(
                    "SELECT fr.run_id, fr.question_id, fr.month_index, fr.bucket_index, fr.probability, "
                    "fr.model_name FROM forecasts_raw fr JOIN questions qq ON qq.question_id = fr.question_id "
                    "WHERE upper(qq.hazard_code) = 'ACE' AND upper(qq.metric) = ? "
                    "AND fr.probability IS NOT NULL AND fr.month_index BETWEEN 1 AND 6", [METRIC]
                ).fetchall():
                    if 1 <= int(b) <= k:
                        acc[(str(r), str(q), int(m), str(name))][int(b) - 1] = float(p)
            except Exception as exc:  # noqa: BLE001
                LOG.warning("[hindcast-rescore] live vectors unreadable: %s", exc)
            self._live = {kk: v for kk, v in acc.items() if sum(v) > 0}
        from pythia.tools.hindcast import TRACK2_LIVE_NAME

        names = [f"{src_model}__raw", str(src_model)]
        if str(track) == "2":
            names.append(TRACK2_LIVE_NAME)
        for name in names:
            v = self._live.get((run, qid, int(h), name))
            if v:
                return v
        return None


# ---------------------------------------------------------------------------
# Part B and D
# ---------------------------------------------------------------------------

def _ci(by_q: Mapping[str, Sequence[float]]):
    from scripts.ai_bundle.error_attribution import _cluster_mean_ci

    return _cluster_mean_ci(by_q, n_boot=2000)


def _group(h: int) -> str:
    from pythia.tools.anchored_pool import group_for_horizon

    return group_for_horizon(h)


def _live_for(refs: "_Refs", c: Mapping[str, Any]) -> Optional[List[float]]:
    """The live forecast the control can be read against: the control is the
    old prompt, so a question whose members were sent ``ace_v2b`` has none."""
    from pythia.conflict_prompt import V2B

    if c.get("sent") == V2B:
        return None
    return refs.live(c["run"], c["qid"], c["h"], c["src_model"], c["track"])


def anchored_loo(pairs: Sequence[Dict[str, Any]], pool: str) -> Tuple[Dict[int, float], Dict[str, List[float]]]:
    """``{pair index: anchored RPS}`` and ``{group: [w used per month]}``.

    For each horizon group and each target month, ``w`` is the grid value with
    the lowest mean RPS of ``w x variant + (1 - w) x pool`` on the group's OTHER
    months; a group with one month only takes 0.25."""
    from pythia.tools.anchored_pool import DEFAULT_WEIGHT, grid, mix, rps

    out: Dict[int, float] = {}
    ws: Dict[str, List[float]] = defaultdict(list)
    by_group: Dict[str, List[int]] = defaultdict(list)
    for i, p in enumerate(pairs):
        by_group[_group(p["h"])].append(i)
    for g, idx in by_group.items():
        months = sorted({pairs[i]["target_ym"] for i in idx})
        for m in months:
            train = [i for i in idx if pairs[i]["target_ym"] != m]
            test = [i for i in idx if pairs[i]["target_ym"] == m]
            if train:
                best, best_v = DEFAULT_WEIGHT, None
                for w in grid():
                    v = sum(rps(mix(pairs[i]["p"], pairs[i][pool], w), pairs[i]["j"]) for i in train) / len(train)
                    if best_v is None or v < best_v - 1e-12:
                        best, best_v = w, v
            else:
                best = DEFAULT_WEIGHT
            ws[g].append(best)
            for i in test:
                out[i] = rps(mix(pairs[i]["p"], pairs[i][pool], best), pairs[i]["j"])
    return out, dict(ws)


def rescore_groups(con, cells: Mapping[Tuple, Dict[str, Any]], refs: Optional[_Refs] = None
                   ) -> Dict[Tuple[str, str, Any], Dict[str, Any]]:
    """Per (variant, model, track) and (variant, model, 'all'): the Part B and
    Part D columns. The control gets a row of its own (its references only)."""
    from pythia.tools import conflict_breaks as cb
    from pythia.tools.anchored_pool import rps

    refs = refs or _Refs(con)
    pairs_by: Dict[Tuple[str, str, Any], List[Dict[str, Any]]] = defaultdict(list)
    for c in cells.values():
        ctrl = c["p"].get(CONTROL)
        if not ctrl or c["fdate"] is None:
            continue
        pools = refs.pools(c["iso3"], c["window"], c["fdate"])
        r1 = pools["ref_pool"].get(c["h"])
        r2 = pools["ref_pool_v2"].get(c["h"])
        if not r1 or not r2 or len(r1) != len(ctrl) or len(r2) != len(ctrl):
            continue
        cls = cb.classify(refs.level_bucket(c["iso3"], c["window"], c["fdate"]), c["j"])
        live = _live_for(refs, c)
        for variant, p in c["p"].items():
            if len(p) != len(ctrl):
                continue
            pair = {"qid": c["qid"], "h": c["h"], "j": c["j"], "p": p, "ctrl": ctrl,
                    "ref_pool": r1, "ref_pool_v2": r2, "live": live, "cls": cls,
                    "target_ym": _ym_add(c["window"], c["h"] - 1)}
            for tk in (c["track"], "all"):
                pairs_by[(variant, c["model"], tk)].append(pair)
    out: Dict[Tuple[str, str, Any], Dict[str, Any]] = {}
    mean = lambda xs: (sum(xs) / len(xs)) if xs else None  # noqa: E731
    for key, pairs in pairs_by.items():
        rv = [rps(p["p"], p["j"]) for p in pairs]
        rc = [rps(p["ctrl"], p["j"]) for p in pairs]
        r1 = [rps(p["ref_pool"], p["j"]) for p in pairs]
        r2 = [rps(p["ref_pool_v2"], p["j"]) for p in pairs]
        live = [rps(p["live"], p["j"]) for p in pairs if p["live"]]
        d1: Dict[str, list] = defaultdict(list)
        d2: Dict[str, list] = defaultdict(list)
        vc: Dict[str, list] = defaultdict(list)
        vr: Dict[str, list] = defaultdict(list)
        vr2: Dict[str, list] = defaultdict(list)
        for p, a, c0, b1, b2 in zip(pairs, rv, rc, r1, r2):
            d1[p["qid"]].append(a - b1)
            d2[p["qid"]].append(a - b2)
            vc[p["qid"]].append((a - c0, p["cls"]))
            vr[p["qid"]].append((a - b1, p["cls"]))
            vr2[p["qid"]].append((a - b2, p["cls"]))
        a1, w1 = anchored_loo(pairs, "ref_pool")
        a2, w2 = anchored_loo(pairs, "ref_pool_v2")
        ad1: Dict[str, list] = defaultdict(list)
        ad2: Dict[str, list] = defaultdict(list)
        av2: Dict[str, list] = defaultdict(list)
        for i, p in enumerate(pairs):
            ad1[p["qid"]].append(a1[i] - r1[i])
            ad2[p["qid"]].append(a2[i] - r2[i])
            av2[p["qid"]].append((a2[i] - r2[i], p["cls"]))
        m1, l1, h1 = _ci(d1)
        m2, l2, h2 = _ci(d2)
        am1, al1, ah1 = _ci(ad1)
        am2, al2, ah2 = _ci(ad2)
        row: Dict[str, Any] = {
            "n_ref_pairs": len(pairs), "n_ref_questions": len({p["qid"] for p in pairs}),
            "rps_variant": mean(rv), "rps_control": mean(rc), "rps_live": mean(live),
            "n_live_ref_pairs": len(live), "rps_ref_pool": mean(r1), "rps_ref_pool_v2": mean(r2),
            "minus_ref_pool": m1, "minus_ref_pool_lo90": l1, "minus_ref_pool_hi90": h1,
            "minus_ref_pool_v2": m2, "minus_ref_pool_v2_lo90": l2, "minus_ref_pool_v2_hi90": h2,
            "rps_anchored_v1": mean(list(a1.values())), "anchored_v1_minus_ref_pool": am1,
            "anchored_v1_lo90": al1, "anchored_v1_hi90": ah1,
            "rps_anchored_v2": mean(list(a2.values())), "anchored_v2_minus_ref_pool_v2": am2,
            "anchored_v2_lo90": al2, "anchored_v2_hi90": ah2,
            "anchored_w_by_group": json.dumps({"v1": {g: round(mean(v), 3) for g, v in w1.items()},
                                               "v2": {g: round(mean(v), 3) for g, v in w2.items()}}),
        }
        row.update(cb.flatten("vs_control", cb.split_paired(vc, ci=_ci)))
        row.update(cb.flatten("vs_ref_pool", cb.split_paired(vr, ci=_ci)))
        row.update(cb.flatten("vs_ref_pool_v2", cb.split_paired(vr2, ci=_ci)))
        row.update(cb.flatten("anchored_v2_vs_ref_pool_v2", cb.split_paired(av2, ci=_ci)))
        out[key] = row
    return out


# ---------------------------------------------------------------------------
# Part C
# ---------------------------------------------------------------------------

def _move_class(anchor_modal: Optional[int], j: int) -> Optional[str]:
    if anchor_modal is None:
        return None
    d = abs(int(j) - int(anchor_modal))
    return "stayed" if d == 0 else ("moved_one" if d == 1 else "moved_two_plus")


def _distance_band(cutoff: str, target_ym: str) -> Optional[str]:
    if len(cutoff) < 7:
        return None
    n = _months(cutoff[:7], target_ym)
    for name, lo, hi in DISTANCE_BANDS:
        if lo <= n <= hi:
            return name
    return None


def leak_diagnostic(con, cells: Mapping[Tuple, Dict[str, Any]], refs: Optional[_Refs] = None
                    ) -> Dict[Tuple[str, Any], Dict[str, Any]]:
    """Per (model, track) and (model, 'all'): control minus live by move class
    and by distance, the probability on the realised bucket in the moved
    classes, and the verdict."""
    from pythia.tools.anchored_pool import rps

    refs = refs or _Refs(con)
    rows_by: Dict[Tuple[str, Any], List[Dict[str, Any]]] = defaultdict(list)
    for c in cells.values():
        ctrl = c["p"].get(CONTROL)
        if not ctrl or c["fdate"] is None:
            continue
        live = _live_for(refs, c)
        if not live or len(live) != len(ctrl):
            continue
        anchor, label = refs.shown_anchor(c["qid"], c["run"], c["iso3"], c["window"], c["fdate"])
        av = anchor.get(c["h"])
        modal = max(range(len(av)), key=lambda i: av[i]) if av else None
        cls = _move_class(modal, c["j"])
        if cls is None:
            continue
        target = _ym_add(c["window"], c["h"] - 1)
        rec = {"qid": c["qid"], "cls": cls, "band": _distance_band(c["cutoff"], target),
               "diff": rps(ctrl, c["j"]) - rps(live, c["j"]),
               "p_ctrl": ctrl[c["j"]], "p_live": live[c["j"]], "p_anchor": av[c["j"]] if av else None,
               "anchor": label}
        for tk in (c["track"], "all"):
            rows_by[(c["model"], tk)].append(rec)
    out: Dict[Tuple[str, Any], Dict[str, Any]] = {}
    for key, recs in rows_by.items():
        def split(pred) -> Dict[str, Any]:
            sel = [r for r in recs if pred(r)]
            by_q: Dict[str, list] = defaultdict(list)
            for r in sel:
                by_q[r["qid"]].append(r["diff"])
            m, lo, hi = _ci(by_q) if by_q else (None, None, None)
            return {"n": len(sel), "n_questions": len(by_q), "mean": m, "lo90": lo, "hi90": hi}

        classes = {c: split(lambda r, c=c: r["cls"] == c) for c in ("stayed", "moved_one", "moved_two_plus")}
        classes["moved_any"] = split(lambda r: r["cls"] != "stayed")
        bands = {b: split(lambda r, b=b: r["band"] == b) for b, _lo, _hi in DISTANCE_BANDS}
        moved = [r for r in recs if r["cls"] != "stayed"]
        mean = lambda xs: (sum(xs) / len(xs)) if xs else None  # noqa: E731
        p_moved = {
            "control": mean([r["p_ctrl"] for r in moved]),
            "live": mean([r["p_live"] for r in moved]),
            "anchor": mean([r["p_anchor"] for r in moved if r["p_anchor"] is not None]),
        }
        p_moved_by = {
            c: {"control": mean([r["p_ctrl"] for r in recs if r["cls"] == c]),
                "live": mean([r["p_live"] for r in recs if r["cls"] == c]),
                "anchor": mean([r["p_anchor"] for r in recs if r["cls"] == c and r["p_anchor"] is not None])}
            for c in ("moved_one", "moved_two_plus")
        }
        overall = split(lambda r: True)
        populated = [b for b, _lo, _hi in DISTANCE_BANDS
                     if sum(1 for r in recs if r["band"] == b) >= MIN_N]
        contrasts = {
            "moved_minus_stayed": diff_of_cells(recs, lambda r: r["cls"] != "stayed",
                                                lambda r: r["cls"] == "stayed"),
        }
        if len(populated) >= 2:
            near_b, far_b = populated[0], populated[-1]
            contrasts["near_minus_far"] = dict(
                diff_of_cells(recs, lambda r, b=near_b: r["band"] == b, lambda r, b=far_b: r["band"] == b),
                near=near_b, far=far_b)
        verdict, why = leak_verdict(classes, bands, p_moved, contrasts)
        out[key] = {
            "overall": overall, "classes": classes, "distance": bands,
            "p_realised_moved": p_moved, "p_realised_by_class": p_moved_by,
            "anchors": sorted({r["anchor"] for r in recs}),
            "contrasts": contrasts,
            "verdict": verdict, "why": why,
        }
    return out


def diff_of_cells(recs: Sequence[Mapping[str, Any]], in_a, in_b, n_boot: int = 2000,
                  seed: int = 20261130) -> Dict[str, Any]:
    """Mean ``diff`` in cell A minus mean in cell B, with a 90% interval that
    resamples QUESTIONS (a question's pairs move together, whichever cell
    they fall in)."""
    import random

    by_q: Dict[str, List[Tuple[bool, bool, float]]] = defaultdict(list)
    for r in recs:
        a, b = bool(in_a(r)), bool(in_b(r))
        if a or b:
            by_q[r["qid"]].append((a, b, float(r["diff"])))
    qs = list(by_q)

    def stat(sample: Sequence[str]) -> Optional[float]:
        sa = na = sb = nb = 0.0
        for q in sample:
            for a, b, d in by_q[q]:
                if a:
                    sa += d
                    na += 1
                if b:
                    sb += d
                    nb += 1
        if not na or not nb:
            return None
        return sa / na - sb / nb

    est = stat(qs)
    n_a = sum(1 for v in by_q.values() for a, _b, _d in v if a)
    n_b = sum(1 for v in by_q.values() for _a, b, _d in v if b)
    if est is None or len(qs) < 2:
        return {"mean": est, "lo90": None, "hi90": None, "n_a": n_a, "n_b": n_b}
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        v = stat([qs[rng.randrange(len(qs))] for _ in qs])
        if v is not None:
            boots.append(v)
    boots.sort()
    if len(boots) < 20:
        return {"mean": est, "lo90": None, "hi90": None, "n_a": n_a, "n_b": n_b}
    return {"mean": est, "lo90": boots[int(0.05 * len(boots))], "hi90": boots[int(0.95 * len(boots)) - 1],
            "n_a": n_a, "n_b": n_b}


def leak_verdict(classes: Mapping[str, Mapping[str, Any]], bands: Mapping[str, Mapping[str, Any]],
                 p_moved: Mapping[str, Optional[float]],
                 contrasts: Optional[Mapping[str, Mapping[str, Any]]] = None) -> Tuple[str, str]:
    """The verdict and the numbers behind it.

    * ``n too small``: fewer than :data:`MIN_N` pairs in the stayed class or in
      the moved classes together.
    * leakage: the control's gain over the live forecast is clear in the moved
      classes (interval below zero) AND clearly larger there than where the
      anchor was right (the moved-minus-stayed interval below zero), the
      control's mass on the realised bucket in moved months exceeds both the
      anchor's and the live forecast's, and, where two distance bands hold ten
      pairs each, the gain does not shrink near the cutoff (near-minus-far not
      above zero).
    * model gain: the gain is clear where the anchor was right (stayed), and the
      moved classes do not gain clearly more (the moved-minus-stayed interval
      is not below zero).
    * otherwise: cannot tell (no clear pattern).
    """
    contrasts = contrasts or {}
    st, mv = classes.get("stayed") or {}, classes.get("moved_any") or {}
    ms = contrasts.get("moved_minus_stayed") or {}
    nums = (f"stayed {_fmt(st)}; moved {_fmt(mv)}; moved minus stayed {_fmt_d(ms)}; "
            f"p(realised | moved) control {_f(p_moved.get('control'))}, live {_f(p_moved.get('live'))}, "
            f"anchor {_f(p_moved.get('anchor'))}")
    if int(st.get("n") or 0) < MIN_N or int(mv.get("n") or 0) < MIN_N:
        return VERDICT_SMALL, nums
    fades = True
    nf = contrasts.get("near_minus_far")
    if nf and nf.get("mean") is not None:
        nums += f"; {nf.get('near')} minus {nf.get('far')} {_fmt_d(nf)}"
        fades = not (nf.get("lo90") is not None and nf["lo90"] > 0)
    pc, pl, pa = p_moved.get("control"), p_moved.get("live"), p_moved.get("anchor")
    unsupported = (pc is not None and pl is not None and pc > pl
                   and (pa is None or pc > pa))
    moved_clear = mv.get("hi90") is not None and mv["hi90"] < 0
    stay_clear = st.get("hi90") is not None and st["hi90"] < 0
    moved_more = ms.get("hi90") is not None and ms["hi90"] < 0
    if moved_clear and moved_more and unsupported and fades:
        return VERDICT_LEAK, nums
    if stay_clear and not moved_more:
        return VERDICT_GAIN, nums
    return VERDICT_UNCLEAR, nums


def _fmt_d(s: Mapping[str, Any], nd: int = 4) -> str:
    if not s or s.get("mean") is None:
        return "n/a"
    if s.get("lo90") is None:
        return f"{s['mean']:+.{nd}f}"
    return f"{s['mean']:+.{nd}f} [{s['lo90']:+.{nd}f}, {s['hi90']:+.{nd}f}]"


def _f(x: Optional[float], nd: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def _fmt(s: Mapping[str, Any], nd: int = 4) -> str:
    n = int(s.get("n") or 0)
    if s.get("mean") is None:
        return f"n={n}"
    if s.get("lo90") is None:
        return f"{s['mean']:+.{nd}f} (n={n})"
    return f"{s['mean']:+.{nd}f} [{s['lo90']:+.{nd}f}, {s['hi90']:+.{nd}f}] (n={n})"


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def merge_into_summary(summary_rows: List[Dict[str, Any]], groups: Mapping[Tuple, Dict[str, Any]],
                       leaks: Mapping[Tuple, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Add the rescore columns to ``hindcast.summarize`` rows, add a control row
    per (model, track), and replace ``leak_flag`` with the verdict."""
    out = [dict(r) for r in summary_rows]
    have = {(r["variant"], r["model"], str(r["track"])) for r in out}
    for (variant, model, track), g in groups.items():
        if variant == CONTROL and (variant, model, str(track)) not in have:
            out.append({"variant": CONTROL, "model": model, "track": track})
            have.add((variant, model, str(track)))
    for r in out:
        g = groups.get((r["variant"], r["model"], r["track"])) or groups.get(
            (r["variant"], r["model"], _maybe_int(r["track"]))) or {}
        r.update({k: v for k, v in g.items() if k in RESCORE_COLUMNS or k == "n_ref_questions"})
        lk = leaks.get((r["model"], r["track"])) or leaks.get((r["model"], _maybe_int(r["track"])))
        if lk:
            r["leak_verdict"] = lk["verdict"]
            r["leak_flag"] = f"{lk['verdict']}: {lk['why']}"
        elif "leak_flag" in r:
            r["leak_flag"] = VERDICT_SMALL if r.get("leak_flag") else r.get("leak_flag")
    return out


def _maybe_int(x: Any) -> Any:
    try:
        return int(x)
    except (TypeError, ValueError):
        return x


def leak_rows(leaks: Mapping[Tuple, Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for (model, track), lk in sorted(leaks.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        for kind, parts in (("class", lk["classes"]), ("distance", lk["distance"])):
            for name, s in parts.items():
                rows.append({"model": model, "track": track, "split": kind, "cell": name,
                             "n": s["n"], "n_questions": s["n_questions"],
                             "control_minus_live": s["mean"], "lo90": s["lo90"], "hi90": s["hi90"],
                             "called": "no (under 10)" if s["n"] < MIN_N else "yes"})
        for c, p in lk["p_realised_by_class"].items():
            rows.append({"model": model, "track": track, "split": "p_realised", "cell": c,
                         "p_control": p["control"], "p_live": p["live"], "p_anchor": p["anchor"]})
        rows.append({"model": model, "track": track, "split": "verdict", "cell": lk["verdict"],
                     "note": lk["why"]})
    return rows


def render_md(rows: Sequence[Mapping[str, Any]], leaks: Mapping[Tuple, Dict[str, Any]]) -> str:
    def f(x, nd=4):
        return "n/a" if x is None or x == "" else f"{float(x):+.{nd}f}"

    def ci(m, lo, hi, n=None):
        if m is None:
            return "n/a"
        s = f(m) if lo is None else f"{f(m)} [{f(lo)}, {f(hi)}]"
        return s + (f" (n={n})" if n is not None else "")

    lines = ["# Hindcast lanes against the reference pools", "",
             "Mean RPS on the pairs where the variant, the control and both reference pools exist "
             "(the pools computed as of the source forecast's date). Differences are first minus "
             "second, paired, 90% intervals resampling questions; negative means the lane is better. "
             "The anchored lane is `w x lane + (1 - w) x pool`, `w` fitted leave-one-month-out within "
             "each horizon group.", ""]
    for track in ("1", "2", "all"):
        sel = [r for r in rows if str(r.get("track")) == track and r.get("rps_variant") is not None]
        if not sel:
            continue
        lines += [f"## Track {track}", "",
                  "| lane | model | pairs | lane | control | live | ref pool | ref pool v2 | lane - ref pool | "
                  "lane - ref pool v2 | anchored lane - ref pool | anchored v2 lane - ref pool v2 |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in sorted(sel, key=lambda r: (r["model"], r["variant"])):
            lines.append(
                f"| {r['variant']} | {r['model']} | {r.get('n_ref_pairs')} | {f(r.get('rps_variant'))[1:]} | "
                f"{f(r.get('rps_control'))[1:]} | {f(r.get('rps_live'))[1:]} | {f(r.get('rps_ref_pool'))[1:]} | "
                f"{f(r.get('rps_ref_pool_v2'))[1:]} | "
                f"{ci(r.get('minus_ref_pool'), r.get('minus_ref_pool_lo90'), r.get('minus_ref_pool_hi90'))} | "
                f"{ci(r.get('minus_ref_pool_v2'), r.get('minus_ref_pool_v2_lo90'), r.get('minus_ref_pool_v2_hi90'))} | "
                f"{ci(r.get('anchored_v1_minus_ref_pool'), r.get('anchored_v1_lo90'), r.get('anchored_v1_hi90'))} | "
                f"{ci(r.get('anchored_v2_minus_ref_pool_v2'), r.get('anchored_v2_lo90'), r.get('anchored_v2_hi90'))} |")
        def sp(r, pre, k):
            return ci(r.get(f"{pre}_{k}"), r.get(f"{pre}_{k}_lo90"), r.get(f"{pre}_{k}_hi90"), r.get(f"{pre}_{k}_n"))

        lines += ["", "Breaks only (the month left the level month's bucket) and stays only:", "",
                  "| lane | model | lane - control, breaks | stays | lane - ref pool, breaks | stays |",
                  "|---|---|---|---|---|---|"]
        for r in sorted(sel, key=lambda r: (r["model"], r["variant"])):
            lines.append(
                f"| {r['variant']} | {r['model']} | {sp(r, 'vs_control', 'breaks')} | "
                f"{sp(r, 'vs_control', 'stays')} | {sp(r, 'vs_ref_pool', 'breaks')} | "
                f"{sp(r, 'vs_ref_pool', 'stays')} |")
        lines += ["", "Against the pool Fred publishes (`ref_pool_v2`), breaks and stays. The live lane gate "
                  "reads the lane's breaks column: a lane whose interval lies entirely above zero does not "
                  "run live on this track.", "",
                  "| lane | model | lane - ref pool v2, breaks | stays | anchored v2 lane - ref pool v2, breaks "
                  "| stays |", "|---|---|---|---|---|---|"]
        for r in sorted(sel, key=lambda r: (r["model"], r["variant"])):
            lines.append(
                f"| {r['variant']} | {r['model']} | {sp(r, 'vs_ref_pool_v2', 'breaks')} | "
                f"{sp(r, 'vs_ref_pool_v2', 'stays')} | {sp(r, 'anchored_v2_vs_ref_pool_v2', 'breaks')} | "
                f"{sp(r, 'anchored_v2_vs_ref_pool_v2', 'stays')} |")
        lines.append("")
    lines += ["## Leak diagnostic (control minus live)", ""]
    for (model, track), lk in sorted(leaks.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        lines += [f"### {model}, track {track}: {lk['verdict']}", "",
                  f"Anchor shown in the source prompt: {', '.join(lk['anchors'])}.", "",
                  "| cell | control minus live | questions |", "|---|---|---|"]
        for name, s in list(lk["classes"].items()) + list(lk["distance"].items()):
            lines.append(f"| {name} | {_fmt(s)}{' (not called)' if s['n'] < MIN_N else ''} | {s['n_questions']} |")
        lines += ["", "| moved class | p(realised) control | live | anchor |", "|---|---|---|---|"]
        for c, p in lk["p_realised_by_class"].items():
            lines.append(f"| {c} | {_f(p['control'])} | {_f(p['live'])} | {_f(p['anchor'])} |")
        lines += ["", f"Numbers behind the verdict: {lk['why']}.", "",
                  "Distance from the cutoff moves with the horizon when every source shares one "
                  "cutoff and one or two window months, so a distance contrast is also a horizon "
                  "contrast; it supports a verdict, it does not make one.", ""]
    return "\n".join(lines) + "\n"


def rescore(con, out_dir: Path | str, *, rows_csv: Optional[str] = None,
            summary_rows: Optional[List[Dict[str, Any]]] = None, metric: str = METRIC) -> Dict[str, Any]:
    """Import rows if given, compute Parts B to D, and write
    ``hindcast_summary.csv`` (with the new columns), ``hindcast_vs_reference.md``
    and ``hindcast_leak.csv``. Returns the merged rows and the leak dict."""
    from pythia.tools import hindcast as hc

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    imported = import_rows(con, rows_csv) if rows_csv else 0
    if summary_rows is None:
        summary_rows = hc.summarize(con, metric=metric)
    cells = load_cells(con, metric)
    refs = _Refs(con)
    groups = rescore_groups(con, cells, refs)
    leaks = leak_diagnostic(con, cells, refs)
    rows = merge_into_summary(summary_rows, groups, leaks)
    hc.write_summary(rows, out / hc.SUMMARY_FILE)
    (out / REPORT_MD).write_text(render_md(rows, leaks), encoding="utf-8")
    lrows = leak_rows(leaks)
    cols: List[str] = []
    for r in lrows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with (out / LEAK_CSV).open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols or ["model"])
        w.writeheader()
        for r in lrows:
            w.writerow(r)
    return {"imported": imported, "rows": rows, "leaks": leaks}
