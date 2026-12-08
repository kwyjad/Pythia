# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""The escalation screen (Dec 2026, prompt 9 Part A): a calibrated
probability, for every country ACLED covers, of conflict onset or major
escalation within M+1 .. M+3, from what was known on the 13th of month M.

Events are ``pythia.tools.escalation_events`` (onset for a country quiet for
twelve months; major escalation for one whose six-month median sits at 5-24
deaths or above). The two never apply to the same country-month, so each
row carries ONE probability, for the event it is at risk of.

**Model.** One per event. Inputs: the reference pool's own probability of the
event (its logit, always in), the uncertainty-routing measures (``mass``,
``edge``, ``vol``) and every prompt-8 feature present in the database
(``acled:``, ``nbr:``, ``stress:``, ``cfh:``, ``trig:``; ``cw:`` once the
precursor coder has run). Features are standardised on the training rows, a
missing value is the training mean. The features beyond the pool are chosen
by forward selection on the VALIDATION period: a feature enters only when it
lowers validation log loss by ``MIN_GAIN`` (relative), at most ``MAX_FEATURES``.
The ridge strength is chosen on validation from ``LAMBDAS``. Regularised
logistic regression first; gradient-boosted depth-2 trees are tried and used
only if they beat it on validation (log loss), a tie going to the logistic.

**Periods.** Train on forecast months whose targets end by 2021-12, choose on
2022-2023, test from 2024 (``escalation_signals``' split). Calibration is
Platt (a logistic on the model's logit) fitted on the validation period:
isotonic needs more events than the validation period holds (see
``calibration_choice``). The baseline is the pool alone through the SAME
pipeline (its logit as the only feature, Platt on validation), so the
comparison is "what the features add", not "a calibrated model against a raw
probability".

**Verdict.** The screen "beats the pool" on an event when the 90% interval
(resampling countries) of the test-period Brier difference, screen minus
pool, lies entirely below zero. ``passes`` is that, for either event; Parts D2
and D3 of the escalation layer are not built while it is false.

**Production.** ``monthly`` refits on every month with resolved targets
except the last ``PROD_CALIB_MONTHS`` (24), Platt-calibrates on those 24,
keeps the features and ridge chosen above, and scores the current forecast
month. Run in Resolver Update after the ACLED and feature steps; the model
and its version live in ``escalation_screen_models``, the scores in
``escalation_screen``. No person is needed each month.

CLI::

    python -m pythia.tools.escalation_screen backtest --db <duckdb> --out-dir <dir>
    python -m pythia.tools.escalation_screen monthly --db <duckdb> [--month YYYY-MM] [--out-dir <dir>]
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from pythia.tools import escalation_events as ee
from pythia.tools import escalation_signals as es

LOG = logging.getLogger(__name__)

MODEL_FAMILY = "screen_v1"
KINDS = (ee.ONSET, ee.ESCALATION)
BASE_FEATURES = ("mass", "edge", "vol")
FEATURE_PREFIXES = ("acled:", "nbr:", "stress:", "cfh:", "trig:", "cw:")
#: A candidate must have a value on at least this share of training rows.
MIN_TRAIN_COVERAGE = 0.5
MAX_FEATURES = 8
MIN_GAIN = 0.005          # relative drop in validation log loss to admit a feature
LAMBDAS = (0.3, 1.0, 3.0, 10.0, 30.0)
GBT_ROUNDS = 150
GBT_LR = 0.05
GBT_MIN_LEAF = 30
ALERT_COUNTS = es.ALERT_COUNTS
HEADLINE_K = es.HEADLINE_K
PROD_CALIB_MONTHS = 24
#: Isotonic calibration is considered only with at least this many
#: validation event rows; below it Platt (two parameters) is used.
ISOTONIC_MIN_EVENTS = 30
SEED = 20261205
DRAWS = 2000


# ---------------------------------------------------------------------------
# Rows and frames
# ---------------------------------------------------------------------------

def current_rows(series: ee.Series, month: str) -> List[ee.Row]:
    """At-risk rows for forecast month ``month`` whose targets are not yet
    known: ``escalation_events.classify`` without the outcome."""
    level = ee.ym_add(month, -1)
    out: List[ee.Row] = []
    for iso in sorted(series.by_iso):
        r = ee.Row(iso3=iso, month=month, region=ee.region_of(iso))
        quiet = series.values(iso, [ee.ym_add(level, -k) for k in range(ee.ONSET_QUIET_MONTHS - 1, -1, -1)])
        if quiet is not None and all(v < ee.ONSET_QUIET_BELOW for v in quiet):
            r.onset_at_risk = True
        base = series.values(iso, [ee.ym_add(level, -k) for k in range(ee.ESCALATION_BASE_MONTHS - 1, -1, -1)])
        if base is not None:
            med = float(np.median(base))
            b, thr = ee.escalation_threshold(med)
            r.base_bucket, r.base_median = b, med
            if b >= ee.ESCALATION_MIN_BASE_BUCKET:
                r.esc_at_risk, r.esc_threshold = True, thr
        if r.onset_at_risk or r.esc_at_risk:
            out.append(r)
    return out


V1_PREFIXES = tuple(p for p in FEATURE_PREFIXES if p != "cw:")


def candidate_features(frame: Sequence[Mapping[str, Any]], prefixes: Sequence[str] = V1_PREFIXES) -> List[str]:
    """The routing measures and every prefixed feature present. Version 1
    leaves out the model-coded precursors (``cw:``); version 2 adds them."""
    present = set()
    for d in frame:
        for k in d:
            if any(k.startswith(p) for p in prefixes):
                present.add(k)
    return list(BASE_FEATURES) + sorted(present)


def v2_report(frame, v1: Mapping[str, Any]) -> Dict[str, Any]:
    """Part B step 6: the screen with the coded precursors added, judged on
    test months after the coding model's training cutoff (a model reading
    older text may know what came next), and the contamination test."""
    from pythia.tools import escalation_precursors as ep

    if not any(d.get("cw:count") is not None for d in frame):
        return {"status": "not_run", "reason": "no coded precursors in the database yet"}
    cutoff = ep.training_cutoff(ep._model_of(ep.ROLE)[1])
    out: Dict[str, Any] = {"status": "ok", "coder_training_cutoff": cutoff,
                           "contamination": ep.contamination(frame, cutoff), "events": {}}
    cands = candidate_features(frame, FEATURE_PREFIXES)
    rep2 = backtest(frame, cands, label="screen_v2")
    for kind in KINDS:
        r1, r2 = (v1.get("events") or {}).get(kind) or {}, rep2["events"].get(kind) or {}
        e = {"v2_features": (r2.get("selection") or {}).get("features"), "v2_test": r2.get("test")}
        if r1.get("status") == "ok" and r2.get("status") == "ok" and cutoff:
            fit1 = fit_kind(frame, kind, period_rows(frame, kind, None, es.TRAIN_LAST_MONTH),
                            period_rows(frame, kind, es.VALID_FIRST_MONTH, es.VALID_LAST_MONTH),
                            r1["selection"]["features"], r1["selection"]["lambda"], r1["learner"]["chosen"])
            fit2 = fit_kind(frame, kind, period_rows(frame, kind, None, es.TRAIN_LAST_MONTH),
                            period_rows(frame, kind, es.VALID_FIRST_MONTH, es.VALID_LAST_MONTH),
                            r2["selection"]["features"], r2["selection"]["lambda"], r2["learner"]["chosen"])
            post = [i for i in period_rows(frame, kind, es.TEST_FIRST_MONTH, None)
                    if ee.ym_add(frame[i]["month"], -1) > cutoff]
            if post:
                y = _labels(frame, post, kind)
                b1 = (predict(fit1, frame, post) - y) ** 2
                b2 = (predict(fit2, frame, post) - y) ** 2
                lo, hi = _boot_diff(b2 - b1, [frame[i]["iso3"] for i in post])
                e["post_cutoff"] = {"n": len(post), "events": int(y.sum()), "brier_v1": float(b1.mean()),
                                    "brier_v2": float(b2.mean()), "v2_minus_v1": float((b2 - b1).mean()),
                                    "lo90": lo, "hi90": hi}
            else:
                e["post_cutoff"] = {"n": 0, "reason": "no test month after the cutoff"}
        out["events"][kind] = e
    return out


def _num(v: Any) -> Optional[float]:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) or math.isinf(f) else f


def pool_logit(d: Mapping[str, Any], kind: str) -> Optional[float]:
    p = es.pool_prob(d, kind)
    if p is None:
        return None
    p = min(max(float(p), 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def period_rows(frame: Sequence[Mapping[str, Any]], kind: str, lo: Optional[str], hi: Optional[str]) -> List[int]:
    return [i for i, d in enumerate(frame)
            if es.at_risk(d, kind) and pool_logit(d, kind) is not None
            and (lo is None or d["month"] >= lo) and (hi is None or d["month"] <= hi)]


def standardise(frame, idx: Sequence[int], feats: Sequence[str]) -> Dict[str, Tuple[float, float]]:
    out = {}
    for f in feats:
        vals = [v for v in (_num(frame[i].get(f)) for i in idx) if v is not None]
        mu = float(np.mean(vals)) if vals else 0.0
        sd = float(np.std(vals)) if vals else 1.0
        out[f] = (mu, sd if sd > 1e-9 else 1.0)
    return out


def design(frame, idx: Sequence[int], feats: Sequence[str], stats: Mapping[str, Tuple[float, float]],
           kind: str) -> np.ndarray:
    """Column 0 the pool logit; then each feature standardised, missing = 0."""
    cols = [np.array([pool_logit(frame[i], kind) for i in idx], dtype=float)]
    for f in feats:
        mu, sd = stats[f]
        col = np.array([(_num(frame[i].get(f)) - mu) / sd if _num(frame[i].get(f)) is not None else 0.0
                        for i in idx], dtype=float)
        cols.append(np.clip(col, -8, 8))
    return np.column_stack(cols) if cols else np.zeros((len(idx), 0))


def _logloss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(np.mean(-(y * np.log(p) + (1 - y) * np.log(1 - p))))


def _labels(frame, idx, kind) -> np.ndarray:
    return np.array([es.is_event(frame[i], kind) for i in idx], dtype=float)


# ---------------------------------------------------------------------------
# Learners
# ---------------------------------------------------------------------------

def fit_logistic(X: np.ndarray, y: np.ndarray, lam: float) -> Dict[str, Any]:
    """Ridge on every slope except the pool logit's, which is the anchor."""
    Xa = np.column_stack([np.ones(len(X)), X])
    w = np.zeros(Xa.shape[1])
    reg = np.full(Xa.shape[1], float(lam))
    reg[0] = 0.0
    if X.shape[1]:
        reg[1] = 1e-3
    for _ in range(80):
        p = 1.0 / (1.0 + np.exp(-np.clip(Xa @ w, -30, 30)))
        g = Xa.T @ (p - y) + reg * w
        H = (Xa * (p * (1 - p))[:, None]).T @ Xa + np.diag(reg + 1e-9)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        w = w - step
        if np.max(np.abs(step)) < 1e-9:
            break
    return {"kind": "logistic", "lambda": float(lam), "w": [float(x) for x in w]}


def _stump_tree(X: np.ndarray, g: np.ndarray, h: np.ndarray, depth: int, min_leaf: int,
                lam: float = 1.0) -> Dict[str, Any]:
    """A depth-limited regression tree on Newton gradients (XGBoost-style
    gain), splitting at feature quantiles."""
    def leaf(idx):
        return {"leaf": float(-g[idx].sum() / (h[idx].sum() + lam))}

    def grow(idx, d):
        if d == 0 or len(idx) < 2 * min_leaf:
            return leaf(idx)
        G, H = g[idx].sum(), h[idx].sum()
        base = G * G / (H + lam)
        best = None
        for j in range(X.shape[1]):
            col = X[idx, j]
            for q in np.unique(np.quantile(col, np.linspace(0.05, 0.95, 15))):
                left = col <= q
                nl = int(left.sum())
                if nl < min_leaf or len(idx) - nl < min_leaf:
                    continue
                gl, hl = g[idx][left].sum(), h[idx][left].sum()
                gain = gl * gl / (hl + lam) + (G - gl) ** 2 / (H - hl + lam) - base
                if best is None or gain > best[0]:
                    best = (gain, j, float(q), left)
        if best is None or best[0] <= 1e-9:
            return leaf(idx)
        _gain, j, q, left = best
        return {"f": j, "t": q, "l": grow(idx[left], d - 1), "r": grow(idx[~left], d - 1)}

    return grow(np.arange(len(X)), depth)


def _tree_predict(tree: Mapping[str, Any], X: np.ndarray) -> np.ndarray:
    if "leaf" in tree:
        return np.full(len(X), tree["leaf"])
    out = np.empty(len(X))
    left = X[:, tree["f"]] <= tree["t"]
    out[left] = _tree_predict(tree["l"], X[left])
    out[~left] = _tree_predict(tree["r"], X[~left])
    return out


def fit_gbt(X: np.ndarray, y: np.ndarray, rounds: int = GBT_ROUNDS, lr: float = GBT_LR) -> Dict[str, Any]:
    p0 = min(max(float(y.mean()), 1e-4), 1 - 1e-4)
    f0 = math.log(p0 / (1 - p0))
    f = np.full(len(y), f0)
    trees = []
    for _ in range(rounds):
        p = 1 / (1 + np.exp(-f))
        g, h = p - y, np.maximum(p * (1 - p), 1e-6)
        t = _stump_tree(X, g, h, depth=2, min_leaf=GBT_MIN_LEAF)
        trees.append(t)
        f = f + lr * _tree_predict(t, X)
    return {"kind": "gbt", "f0": f0, "lr": lr, "trees": trees}


def raw_logit(model: Mapping[str, Any], X: np.ndarray) -> np.ndarray:
    if model["kind"] == "logistic":
        w = np.asarray(model["w"])
        return np.column_stack([np.ones(len(X)), X]) @ w
    f = np.full(len(X), model["f0"])
    for t in model["trees"]:
        f = f + model["lr"] * _tree_predict(t, X)
    return f


def platt(z: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    a, b = es._fit_logistic(z, y, lam=1e-3)
    return a, b


def apply_platt(ab: Sequence[float], z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(ab[0] + ab[1] * z, -30, 30)))


def isotonic(z: np.ndarray, y: np.ndarray) -> Tuple[List[float], List[float]]:
    """Pool-adjacent-violators on y sorted by z; returns breakpoints."""
    order = np.argsort(z, kind="mergesort")
    zs, ys = z[order], y[order]
    blocks = [[float(ys[i]), 1.0, float(zs[i])] for i in range(len(ys))]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] / blocks[i][1] > blocks[i + 1][0] / blocks[i + 1][1]:
            blocks[i] = [blocks[i][0] + blocks[i + 1][0], blocks[i][1] + blocks[i + 1][1], blocks[i + 1][2]]
            del blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    return [b[2] for b in blocks], [b[0] / b[1] for b in blocks]


def apply_isotonic(bp: Tuple[Sequence[float], Sequence[float]], z: np.ndarray) -> np.ndarray:
    xs, ys = np.asarray(bp[0]), np.asarray(bp[1])
    idx = np.searchsorted(xs, z, side="left").clip(0, len(xs) - 1)
    return np.clip(ys[idx], 1e-5, 1 - 1e-5)


# ---------------------------------------------------------------------------
# Selection and fitting
# ---------------------------------------------------------------------------

def coverage(frame, idx, f) -> float:
    if not idx:
        return 0.0
    return sum(1 for i in idx if _num(frame[i].get(f)) is not None) / len(idx)


def _fit_eval(frame, tr, va, feats, kind, lam) -> Tuple[float, Dict[str, Any], Dict[str, Tuple[float, float]]]:
    stats = standardise(frame, tr, feats)
    Xtr, ytr = design(frame, tr, feats, stats, kind), _labels(frame, tr, kind)
    m = fit_logistic(Xtr, ytr, lam)
    pv = 1 / (1 + np.exp(-np.clip(raw_logit(m, design(frame, va, feats, stats, kind)), -30, 30)))
    return _logloss(pv, _labels(frame, va, kind)), m, stats


def select_features(frame, kind: str, tr: Sequence[int], va: Sequence[int],
                    candidates: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Forward selection on validation log loss, lambda chosen per step."""
    cands = [f for f in (candidates or candidate_features(frame)) if coverage(frame, tr, f) >= MIN_TRAIN_COVERAGE]
    chosen: List[str] = []
    best_loss, best_lam = min((_fit_eval(frame, tr, va, [], kind, lam)[0], lam) for lam in LAMBDAS)
    pool_only_loss = best_loss
    trail = [{"added": None, "valid_logloss": best_loss}]
    while len(chosen) < MAX_FEATURES:
        step = None
        for f in cands:
            if f in chosen:
                continue
            for lam in LAMBDAS:
                loss = _fit_eval(frame, tr, va, chosen + [f], kind, lam)[0]
                if step is None or loss < step[0]:
                    step = (loss, f, lam)
        if step is None or step[0] > best_loss * (1 - MIN_GAIN):
            break
        best_loss, f, best_lam = step
        chosen.append(f)
        trail.append({"added": f, "valid_logloss": best_loss})
    return {"features": chosen, "lambda": best_lam, "valid_logloss": best_loss,
            "pool_only_valid_logloss": pool_only_loss, "trail": trail,
            "candidates": len(cands)}


def calibration_choice(n_valid_events: int) -> str:
    return "isotonic" if n_valid_events >= ISOTONIC_MIN_EVENTS else "platt"


def fit_kind(frame, kind: str, tr: Sequence[int], cal: Sequence[int], feats: Sequence[str], lam: float,
             learner: str = "logistic") -> Dict[str, Any]:
    stats = standardise(frame, tr, feats)
    Xtr, ytr = design(frame, tr, feats, stats, kind), _labels(frame, tr, kind)
    m = fit_logistic(Xtr, ytr, lam) if learner == "logistic" else fit_gbt(Xtr, ytr)
    zc, yc = raw_logit(m, design(frame, cal, feats, stats, kind)), _labels(frame, cal, kind)
    method = calibration_choice(int(yc.sum()))
    calib = {"method": method}
    if method == "isotonic":
        calib["breaks"] = [list(x) for x in isotonic(zc, yc)]
    else:
        calib["ab"] = list(platt(zc, yc))
    return {"event": kind, "features": list(feats), "stats": {k: list(v) for k, v in stats.items()},
            "model": m, "calibration": calib, "n_train": len(tr), "train_events": int(ytr.sum()),
            "n_calib": len(cal), "calib_events": int(yc.sum())}


def predict(fitted: Mapping[str, Any], frame, idx: Sequence[int]) -> np.ndarray:
    kind = fitted["event"]
    stats = {k: tuple(v) for k, v in fitted["stats"].items()}
    z = raw_logit(fitted["model"], design(frame, idx, fitted["features"], stats, kind))
    c = fitted["calibration"]
    if c["method"] == "isotonic":
        return apply_isotonic((c["breaks"][0], c["breaks"][1]), z)
    return apply_platt(c["ab"], z)


def contributions(fitted: Mapping[str, Any], d: Mapping[str, Any], top: int = 3) -> List[Dict[str, Any]]:
    """Per feature, how much the probability falls when that feature is set
    to its training mean (the pool logit to the training mean logit), largest
    first. The 'main reasons' the watch list and the judge are shown."""
    frame = [dict(d)]
    p = float(predict(fitted, frame, [0])[0])
    out = []
    names = ["pool"] + list(fitted["features"])
    for j, name in enumerate(names):
        alt = dict(d)
        if name == "pool":
            mu = fitted["stats"].get("__pool__", [None])[0]
            if mu is None:
                continue
            q = 1 / (1 + math.exp(-mu))
            if fitted["event"] == ee.ONSET:
                alt["p_onset"] = q
            else:
                alt["p_esc"] = q
        else:
            alt[name] = fitted["stats"][name][0]
        p_alt = float(predict(fitted, [alt], [0])[0])
        out.append({"feature": name, "value": (es.pool_prob(d, fitted["event"]) if name == "pool"
                                               else _num(d.get(name))),
                    "effect": p - p_alt})
    out.sort(key=lambda r: -r["effect"])
    return [r for r in out if r["effect"] > 0][:top]


def _pool_mean_logit(frame, idx, kind) -> float:
    v = [pool_logit(frame[i], kind) for i in idx]
    return float(np.mean(v)) if v else 0.0


# ---------------------------------------------------------------------------
# The backtest (Part A steps 2-4)
# ---------------------------------------------------------------------------

def _boot_diff(diff: np.ndarray, groups: Sequence[str]) -> Tuple[Optional[float], Optional[float]]:
    return es._cluster_mean_ci(list(diff), list(groups), SEED)


def _recall_block(frame, rows_idx: Sequence[int], key_screen: str, kind: str) -> Dict[str, Any]:
    """Recall/precision at 10, 15, 20 alerts and lead time for the screen and
    the pool's raw probability on the same months, from ``escalation_signals``'
    own machinery (episodes; ties share slots)."""
    sub = [frame[i] for i in rows_idx]
    out: Dict[str, Any] = {}
    for sig, tag in ((key_screen, "screen"), ("pool", "pool")):
        months = es._months_for(sub, sig, kind, "all")
        ev_rows = [i for idx in months.values() for i in idx if es.is_event(sub[i], kind)]
        eps = sorted({sub[i]["episode"][kind] for i in ev_rows if sub[i]["episode"][kind]})
        out["episodes"] = len(eps)
        out["event_rows"] = len(ev_rows)
        for k in ALERT_COUNTS:
            cr = es._credits(sub, months, sig, kind, k)
            alerts = sum(cr.values())
            hits = sum(cr[i] for i in ev_rows)
            caught = es._episode_caught(sub, months, cr, kind)
            out[f"{tag}_recall@{k}"] = (sum(caught.values()) / len(eps)) if eps else None
            out[f"{tag}_precision@{k}"] = hits / alerts if alerts else None
            if k == HEADLINE_K:
                out[f"_{tag}_caught"] = caught
                leads = []
                for e in eps:
                    if caught.get(e, 0.0) < 0.5:
                        continue
                    al = [sub[i]["month"] for i in ev_rows if sub[i]["episode"][kind] == e and cr.get(i, 0) >= 0.5]
                    if al:
                        leads.append(ee._gap(min(al), e[2]))
                out[f"{tag}_lead_months"] = float(np.mean(leads)) if leads else None
    sc, pc = out.pop("_screen_caught", {}), out.pop("_pool_caught", {})
    eps = sorted(set(sc) | set(pc))
    if eps:
        diffs = [sc.get(e, 0.0) - pc.get(e, 0.0) for e in eps]
        lo, hi = es._cluster_mean_ci(diffs, [e[0] for e in eps], SEED + 1)
        out.update({f"recall@{HEADLINE_K}_minus_pool": float(np.mean(diffs)), "recall_lo90": lo, "recall_hi90": hi})
    return out


def quiet_cut(d: Mapping[str, Any], kind: str) -> bool:
    """Onset rows are quiet by definition (below 5 deaths for 12 months). For
    major escalation the quiet cut is the lowest base the event admits: a
    six-month median in the 5-24 bucket."""
    if kind == ee.ONSET:
        return True
    return d.get("base_bucket") == ee.ESCALATION_MIN_BASE_BUCKET


def backtest_kind(frame, kind: str, candidates: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    tr = period_rows(frame, kind, None, es.TRAIN_LAST_MONTH)
    va = period_rows(frame, kind, es.VALID_FIRST_MONTH, es.VALID_LAST_MONTH)
    te = period_rows(frame, kind, es.TEST_FIRST_MONTH, None)
    out: Dict[str, Any] = {"event": kind, "n_train": len(tr), "n_valid": len(va), "n_test": len(te),
                           "train_events": int(_labels(frame, tr, kind).sum()),
                           "valid_events": int(_labels(frame, va, kind).sum()),
                           "test_events": int(_labels(frame, te, kind).sum())}
    if out["train_events"] < 3 or out["valid_events"] < 1 or not te:
        out["status"] = "not_fitted"
        out["reason"] = f"{out['train_events']} training and {out['valid_events']} validation event rows"
        return out
    sel = select_features(frame, kind, tr, va, candidates)
    out["selection"] = sel
    feats, lam = sel["features"], sel["lambda"]
    # Learner: logistic first; GBT only if it beats logistic on validation.
    stats = standardise(frame, tr, feats)
    Xtr, ytr = design(frame, tr, feats, stats, kind), _labels(frame, tr, kind)
    Xva, yva = design(frame, va, feats, stats, kind), _labels(frame, va, kind)
    lg = fit_logistic(Xtr, ytr, lam)
    lg_loss = _logloss(1 / (1 + np.exp(-np.clip(raw_logit(lg, Xva), -30, 30))), yva)
    try:
        gb = fit_gbt(Xtr, ytr)
        gb_loss = _logloss(1 / (1 + np.exp(-np.clip(raw_logit(gb, Xva), -30, 30))), yva)
    except Exception as exc:  # noqa: BLE001
        LOG.warning("[escalation-screen] gbt failed: %r", exc)
        gb_loss = float("inf")
    learner = "gbt" if gb_loss < lg_loss * (1 - MIN_GAIN) else "logistic"
    out["learner"] = {"chosen": learner, "logistic_valid_logloss": lg_loss, "gbt_valid_logloss": gb_loss}
    fitted = fit_kind(frame, kind, tr, va, feats, lam, learner)
    fitted["stats"]["__pool__"] = [_pool_mean_logit(frame, tr, kind), 1.0]
    base = fit_kind(frame, kind, tr, va, [], lam, "logistic")
    out["calibration"] = fitted["calibration"]["method"]
    if learner == "logistic":
        out["coefficients"] = dict(zip(["intercept", "pool_logit"] + feats, fitted["model"]["w"]))
    ps, pb = predict(fitted, frame, te), predict(base, frame, te)
    yt = _labels(frame, te, kind)
    pool_raw = np.array([es.pool_prob(frame[i], kind) for i in te], dtype=float)
    groups = [frame[i]["iso3"] for i in te]
    bs, bb = (ps - yt) ** 2, (pb - yt) ** 2
    lo, hi = _boot_diff(bs - bb, groups)
    out["test"] = {
        "brier": float(bs.mean()), "pool_brier": float(bb.mean()),
        "pool_raw_brier": float(((pool_raw - yt) ** 2).mean()),
        "skill_vs_pool": float(1 - bs.mean() / bb.mean()) if bb.mean() > 0 else None,
        "brier_minus_pool": float((bs - bb).mean()), "lo90": lo, "hi90": hi,
        "beats_pool": bool(hi is not None and hi < 0),
        "reliability": reliability(ps, yt),
    }
    q = [j for j, i in enumerate(te) if quiet_cut(frame[i], kind)]
    if q:
        qb = bs[q] - bb[q]
        qlo, qhi = _boot_diff(qb, [groups[j] for j in q])
        out["test_quiet"] = {"n": len(q), "events": int(yt[q].sum()), "brier": float(bs[q].mean()),
                             "pool_brier": float(bb[q].mean()),
                             "skill_vs_pool": float(1 - bs[q].mean() / bb[q].mean()) if bb[q].mean() > 0 else None,
                             "lo90": qlo, "hi90": qhi}
    key = f"__screen_{kind}"
    for j, i in enumerate(te):
        frame[i][key] = float(ps[j])
    out["test_recall"] = _recall_block(frame, te, key, kind)
    if q:
        out["test_recall_quiet"] = _recall_block(frame, [te[j] for j in q], key, kind)
    for i in te:
        frame[i].pop(key, None)
    out["status"] = "ok"
    return out


def reliability(p: np.ndarray, y: np.ndarray, bins: Sequence[float] = (0, 0.01, 0.03, 0.1, 0.3, 1.0001)) -> List[Dict[str, Any]]:
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p >= lo) & (p < hi)
        if m.sum():
            out.append({"bin": f"{lo:g}-{min(hi, 1):g}", "n": int(m.sum()), "mean_p": float(p[m].mean()),
                        "observed": float(y[m].mean())})
    return out


def backtest(frame, candidates: Optional[Sequence[str]] = None, label: str = MODEL_FAMILY) -> Dict[str, Any]:
    rep = {"model_family": label, "n_rows": len(frame), "events": {}}
    for kind in KINDS:
        rep["events"][kind] = backtest_kind(frame, kind, candidates)
    rep["passes"] = any((r.get("test") or {}).get("beats_pool") for r in rep["events"].values())
    rep["passes_by_event"] = {k: bool((r.get("test") or {}).get("beats_pool")) for k, r in rep["events"].items()}
    return rep


def render(rep: Mapping[str, Any]) -> str:
    def pc(x):
        return "" if x is None else f"{x:.0%}"

    lines = [f"## Escalation screen ({rep['model_family']}), test period from {es.TEST_FIRST_MONTH}", ""]
    lines += ["| Event | train / valid / test event rows | features chosen | learner | calibration | "
              "Brier screen | Brier pool (same pipeline) | skill vs pool | screen minus pool [90%] | beats pool |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for kind, r in rep["events"].items():
        if r.get("status") != "ok":
            lines.append(f"| {kind} | {r.get('train_events')} / {r.get('valid_events')} / {r.get('test_events')} | "
                         f"not fitted: {r.get('reason')} | | | | | | | no |")
            continue
        t = r["test"]
        lines.append(
            f"| {kind} | {r['train_events']} / {r['valid_events']} / {r['test_events']} | "
            f"{', '.join(r['selection']['features']) or '(none: the pool alone)'} | {r['learner']['chosen']} | "
            f"{r['calibration']} | {t['brier']:.5f} | {t['pool_brier']:.5f} | "
            f"{'' if t['skill_vs_pool'] is None else format(t['skill_vs_pool'], '+.3f')} | "
            f"{t['brier_minus_pool']:+.5f} [{_f(t['lo90'])}, {_f(t['hi90'])}] | {'yes' if t['beats_pool'] else 'no'} |")
    lines += ["", "| Event | cut | episodes | recall@10 screen / pool | recall@15 screen / pool | recall@20 screen / pool | "
              "precision@15 screen / pool | recall@15 minus pool [90%] | lead screen / pool |",
              "|---|---|---|---|---|---|---|---|---|"]
    for kind, r in rep["events"].items():
        for cut, key in (("all", "test_recall"), ("quiet", "test_recall_quiet")):
            b = r.get(key)
            if not b:
                continue
            d = b.get(f"recall@{HEADLINE_K}_minus_pool")
            lines.append(
                f"| {kind} | {cut} | {b.get('episodes')} | "
                + " | ".join(f"{pc(b.get(f'screen_recall@{k}'))} / {pc(b.get(f'pool_recall@{k}'))}" for k in ALERT_COUNTS)
                + f" | {_p1(b.get('screen_precision@15'))} / {_p1(b.get('pool_precision@15'))} | "
                + (f"{d:+.0%} [{b['recall_lo90']:+.0%}, {b['recall_hi90']:+.0%}]" if d is not None and b.get('recall_lo90') is not None else "")
                + f" | {_f1(b.get('screen_lead_months'))} / {_f1(b.get('pool_lead_months'))} |")
    lines += ["", f"**Passes (beats the pool on either event, interval clear of zero): "
              f"{'yes' if rep['passes'] else 'no'}.**"]
    v2 = rep.get("v2") or {}
    if v2:
        lines += ["", "### Version 2: with the precursors coded from CrisisWatch", ""]
        if v2.get("status") != "ok":
            lines.append(f"Not run: {v2.get('reason') or v2.get('error')}.")
        else:
            lines.append(f"Coding model's training cutoff: {v2.get('coder_training_cutoff')}.")
            for kind, e in (v2.get("events") or {}).items():
                pc_ = e.get("post_cutoff") or {}
                if pc_.get("n"):
                    lines.append(f"- {kind}: features {', '.join(e.get('v2_features') or []) or 'none'}; "
                                 f"after the cutoff ({pc_['n']} rows, {pc_['events']} event rows) v2 minus v1 "
                                 f"Brier {pc_['v2_minus_v1']:+.5f} [{_f(pc_['lo90'])}, {_f(pc_['hi90'])}]")
                else:
                    lines.append(f"- {kind}: {pc_.get('reason') or 'not compared'}")
            for kind, c in ((v2.get("contamination") or {}).get("events") or {}).items():
                lines.append(f"- contamination, {kind}: {c.get('verdict')}")
    return "\n".join(lines) + "\n"


def _f(x) -> str:
    return "" if x is None else f"{x:+.5f}"


def _f1(x) -> str:
    return "" if x is None else f"{x:.1f}"


def _p1(x) -> str:
    return "" if x is None else f"{x:.1%}"


# ---------------------------------------------------------------------------
# Production (Part A step 5)
# ---------------------------------------------------------------------------

DDL_SCREEN = """
CREATE TABLE IF NOT EXISTS escalation_screen (
    iso3 TEXT NOT NULL,
    month TEXT NOT NULL,
    event TEXT NOT NULL,
    probability DOUBLE,
    rank INTEGER,
    rank_any INTEGER,
    pool_probability DOUBLE,
    pool_calibrated DOUBLE,
    top_features_json TEXT,
    model_version TEXT,
    known_at DATE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (iso3, month, event, model_version)
)"""

DDL_MODELS = """
CREATE TABLE IF NOT EXISTS escalation_screen_models (
    model_version TEXT PRIMARY KEY,
    model_family TEXT,
    fitted_through TEXT,
    passes BOOLEAN,
    model_json TEXT,
    backtest_json TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)"""


def ensure_tables(con) -> None:
    con.execute(DDL_SCREEN)
    con.execute(DDL_MODELS)
    try:
        con.execute("ALTER TABLE escalation_screen ADD COLUMN IF NOT EXISTS pool_calibrated DOUBLE")
    except Exception:  # noqa: BLE001
        pass


def fit_production(frame, choices: Mapping[str, Any], family: str = MODEL_FAMILY) -> Dict[str, Any]:
    """Refit each event on every month with resolved targets except the last
    ``PROD_CALIB_MONTHS``, Platt (or isotonic) on those months, keeping the
    features, ridge and learner the backtest chose."""
    last = max(d["month"] for d in frame)
    cut = ee.ym_add(last, -PROD_CALIB_MONTHS)
    out: Dict[str, Any] = {"model_family": family, "fitted_through": last, "events": {}}
    for kind in KINDS:
        c = (choices.get("events") or {}).get(kind) or {}
        if c.get("status") != "ok":
            continue
        tr = period_rows(frame, kind, None, cut)
        ca = period_rows(frame, kind, ee.ym_add(cut, 1), None)
        if _labels(frame, tr, kind).sum() < 3 or _labels(frame, ca, kind).sum() < 1:
            continue
        fitted = fit_kind(frame, kind, tr, ca, c["selection"]["features"], c["selection"]["lambda"],
                          c["learner"]["chosen"])
        fitted["stats"]["__pool__"] = [_pool_mean_logit(frame, tr, kind), 1.0]
        out["events"][kind] = fitted
        # The pool alone through the same pipeline: the live comparison.
        out.setdefault("baseline", {})[kind] = fit_kind(frame, kind, tr, ca, [], c["selection"]["lambda"], "logistic")
    out["model_version"] = f"{family}_{last}"
    return out


def score_frame(model: Mapping[str, Any], frame: Sequence[Mapping[str, Any]], month: str,
                known_at: date) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for kind, fitted in (model.get("events") or {}).items():
        idx = [i for i, d in enumerate(frame) if es.at_risk(d, kind) and pool_logit(d, kind) is not None]
        if not idx:
            continue
        ps = predict(fitted, frame, idx)
        base = (model.get("baseline") or {}).get(kind)
        pb = predict(base, frame, idx) if base else [None] * len(idx)
        for j, i in enumerate(idx):
            d = frame[i]
            rows.append({"iso3": d["iso3"], "month": month, "event": kind, "probability": float(ps[j]),
                         "pool_probability": es.pool_prob(d, kind),
                         "pool_calibrated": None if pb[j] is None else float(pb[j]),
                         "top_features": contributions(fitted, d),
                         "model_version": model["model_version"], "known_at": known_at})
    for kind in KINDS:
        sub = sorted([r for r in rows if r["event"] == kind], key=lambda r: -r["probability"])
        for k, r in enumerate(sub, 1):
            r["rank"] = k
    for k, r in enumerate(sorted(rows, key=lambda r: -r["probability"]), 1):
        r["rank_any"] = k
    return rows


def store(con, rows: Sequence[Mapping[str, Any]], model: Mapping[str, Any], backtest_rep: Mapping[str, Any]) -> int:
    ensure_tables(con)
    con.execute("DELETE FROM escalation_screen_models WHERE model_version = ?", [model["model_version"]])
    con.execute("INSERT INTO escalation_screen_models (model_version, model_family, fitted_through, passes, "
                "model_json, backtest_json) VALUES (?, ?, ?, ?, ?, ?)",
                [model["model_version"], model["model_family"], model["fitted_through"],
                 bool(backtest_rep.get("passes")), json.dumps(model, default=str),
                 json.dumps(backtest_rep, default=str)])
    months = sorted({r["month"] for r in rows})
    for m in months:
        con.execute("DELETE FROM escalation_screen WHERE month = ? AND model_version = ?", [m, model["model_version"]])
    for r in rows:
        con.execute("INSERT INTO escalation_screen (iso3, month, event, probability, rank, rank_any, "
                    "pool_probability, pool_calibrated, top_features_json, model_version, known_at) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    [r["iso3"], r["month"], r["event"], r["probability"], r.get("rank"), r.get("rank_any"),
                     r.get("pool_probability"), r.get("pool_calibrated"), json.dumps(r.get("top_features") or []), r["model_version"],
                     r["known_at"]])
    return len(rows)


# ---------------------------------------------------------------------------
# Readers (used by question creation, routing, the judge and the Interpreter)
# ---------------------------------------------------------------------------

def latest(con, month: Optional[str] = None, model_version: Optional[str] = None) -> List[Dict[str, Any]]:
    """The newest model version's scores for ``month`` (default: the newest
    month scored). Empty when the table does not exist. Never raises."""
    try:
        if month is None:
            r = con.execute("SELECT MAX(month) FROM escalation_screen").fetchone()
            month = r[0] if r else None
        if not month:
            return []
        if model_version is None:
            r = con.execute("SELECT model_version FROM escalation_screen WHERE month = ? "
                            "ORDER BY created_at DESC LIMIT 1", [month]).fetchone()
            model_version = r[0] if r else None
        rows = con.execute(
            "SELECT iso3, month, event, probability, rank, rank_any, pool_probability, pool_calibrated, "
            "top_features_json, "
            "model_version, known_at FROM escalation_screen WHERE month = ? AND model_version = ? "
            "ORDER BY probability DESC", [month, model_version]).fetchall()
    except Exception:  # noqa: BLE001
        return []
    cols = ("iso3", "month", "event", "probability", "rank", "rank_any", "pool_probability", "pool_calibrated",
            "top_features", "model_version", "known_at")
    out = []
    for r in rows:
        d = dict(zip(cols, r))
        try:
            d["top_features"] = json.loads(d["top_features"] or "[]")
        except Exception:  # noqa: BLE001
            d["top_features"] = []
        out.append(d)
    return out


def top_countries(rows: Sequence[Mapping[str, Any]], n: int, per_event: bool = True) -> List[str]:
    """ISO3s in the top ``n`` of either event (``per_event``) or of the
    probability across both, in order of probability."""
    if per_event:
        keep = {r["iso3"] for r in rows if (r.get("rank") or 10 ** 6) <= n}
    else:
        keep = {r["iso3"] for r in sorted(rows, key=lambda r: -float(r["probability"]))[:n]}
    seen, out = set(), []
    for r in sorted(rows, key=lambda r: -float(r["probability"])):
        if r["iso3"] in keep and r["iso3"] not in seen:
            seen.add(r["iso3"])
            out.append(r["iso3"])
    return out


def model_passes(con) -> bool:
    """Whether the newest stored model passed its backtest. False on any error."""
    try:
        r = con.execute("SELECT passes FROM escalation_screen_models ORDER BY created_at DESC LIMIT 1").fetchone()
        return bool(r and r[0])
    except Exception:  # noqa: BLE001
        return False


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _forecast_month(today: Optional[date] = None) -> str:
    t = today or date.today()
    return f"{t.year:04d}-{t.month:02d}"


def build_history_frame(con) -> List[Dict[str, Any]]:
    rows = ee.build_rows(con)
    return es.build_frame(con, rows, progress=True)


def build_month_frame(con, month: str) -> List[Dict[str, Any]]:
    """The frame for one forecast month whose targets are not yet known."""
    series = ee.load_series(con)
    hist = ee.build_rows(con, series=series, first=ee.ym_add(month, -12))
    cur = current_rows(series, month)
    frame = es.build_frame(con, cur, with_features=False)
    from pythia.tools import escalation_features

    es.EXTRA_LABELS.update(escalation_features.add_all(con, frame, list(hist) + list(cur)))
    return frame


def _write(out_dir: Optional[str], name: str, obj: Any) -> None:
    if not out_dir:
        return
    p = Path(out_dir)
    p.mkdir(parents=True, exist_ok=True)
    (p / name).write_text(obj if isinstance(obj, str) else json.dumps(obj, indent=1, default=str), encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=("backtest", "monthly"))
    ap.add_argument("--db", required=True)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--month", default=None)
    ap.add_argument("--history", choices=("present", "extended"), default="present",
                    help="backtest only: read ACLED months before 2018 from the event features")
    ap.add_argument("--split", choices=sorted(es.SPLITS), default="present",
                    help="backtest only: the train/validate/test periods")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    import duckdb

    if args.command == "backtest":
        ee.set_history(args.history == "extended")
        from pythia.tools import base_rate_spd as _brs

        _brs.set_extended_history(args.history == "extended")
        es.set_split(args.split)
        con = duckdb.connect(args.db, read_only=True)
        frame = build_history_frame(con)
        rep = backtest(frame)
        rep["v2"] = v2_report(frame, rep)
        _write(args.out_dir, "escalation_screen_backtest.json", rep)
        md = render(rep)
        _write(args.out_dir, "escalation_screen_backtest.md", md)
        print(md)
        return 0
    try:
        con = duckdb.connect(args.db)
        month = args.month or _forecast_month()
        frame = build_history_frame(con)
        rep = backtest(frame)
        try:
            rep["v2"] = v2_report(frame, rep)
        except Exception as exc:  # noqa: BLE001
            rep["v2"] = {"status": "error", "error": repr(exc)}
        model = fit_production(frame, rep)
        cur = build_month_frame(con, month)
        known = date(int(month[:4]), int(month[5:7]), ee.FORECAST_DAY)
        rows = score_frame(model, cur, month, known)
        n = store(con, rows, model, rep)
        summary = {"month": month, "model_version": model["model_version"], "rows": n,
                   "passes": rep["passes"], "passes_by_event": rep["passes_by_event"],
                   "top": [{k: r[k] for k in ("iso3", "event", "probability", "rank")}
                           for r in sorted(rows, key=lambda r: -r["probability"])[:15]]}
        _write(args.out_dir, "escalation_screen_backtest.json", rep)
        _write(args.out_dir, "escalation_screen_backtest.md", render(rep))
        _write(args.out_dir, "escalation_screen_month.json", summary)
        print(render(rep))
        print(json.dumps(summary, indent=1, default=str))
        return 0
    except Exception as exc:  # noqa: BLE001
        LOG.warning("[escalation-screen] monthly run failed: %r", exc)
        print(f"::warning title=Escalation screen::{exc!r}")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
