# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Months that moved: a paired score on the months a conflict-death count left
its bucket (Dec 2026, pre-13 December follow-up, Part D).

Most months the count stays in its bucket, so every comparison so far has been
carried by stay months. A BREAK is a resolved month whose bucket differs from
the bucket of the level month: the last complete ACLED month before the
forecast, by the rule :func:`pythia.tools.base_rate_spd._acled_level` uses
(the month that had settled ``ACLED_SETTLE_DAYS`` before the forecast date; a
live month with no row is zero). A STAY is a resolved month in the level's
bucket.

:func:`split_paired` turns per-question paired differences, each tagged
``break`` or ``stay``, into three rows (all months, breaks only, stays only)
with question-resampling intervals. Below :data:`MIN_PAIRS` pairs a split is
reported with its count and NEVER called: ``verdict`` reads ``too few``.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

#: Fewer pairs than this and a split carries a number, its count, and no verdict.
MIN_PAIRS = 10
BREAK = "break"
STAY = "stay"
SPLITS = ("all", BREAK, STAY)


def level_bucket(con, iso3: str, window_ym: str, known_at: Any,
                 cache: Optional[Dict[Tuple[str, str, str], Optional[int]]] = None) -> Optional[int]:
    """The bucket of the level month the forecaster could read, or None."""
    key = (str(iso3 or "").upper(), str(window_ym)[:7], str(known_at)[:10])
    if cache is not None and key in cache:
        return cache[key]
    out: Optional[int] = None
    try:
        from pythia.tools.base_rate_spd import _acled_level, _bucket_index_for_value

        state, _why = _acled_level(con, key[0], key[1], known_at)
        if state is not None:
            value = state["by_iso"].get(state["iso"], {}).get(state["level_ym"], 0.0)
            out = _bucket_index_for_value(float(value or 0.0), "FATALITIES")
    except Exception:  # noqa: BLE001
        out = None
    if cache is not None:
        cache[key] = out
    return out


def classify(level_b: Optional[int], outcome_b: Optional[int]) -> Optional[str]:
    """``break`` / ``stay``, or None when either bucket is unknown."""
    if level_b is None or outcome_b is None:
        return None
    return STAY if int(level_b) == int(outcome_b) else BREAK


def verdict(mean: Optional[float], lo: Optional[float], hi: Optional[float], n_pairs: int,
            *, lower_is_better: bool = True) -> str:
    """``first better`` / ``first worse`` / ``no clear difference`` / ``too few``.

    The difference is first minus second; with ``lower_is_better`` (RPS) a
    negative interval means the first is better."""
    if n_pairs < MIN_PAIRS or mean is None:
        return "too few"
    if lo is None or hi is None:
        return "no interval"
    if hi < 0:
        return "first better" if lower_is_better else "first worse"
    if lo > 0:
        return "first worse" if lower_is_better else "first better"
    return "no clear difference"


def split_paired(tagged: Mapping[str, Sequence[Tuple[float, Optional[str]]]],
                 ci=None) -> Dict[str, Dict[str, Any]]:
    """``{qid: [(diff, 'break'|'stay'|None), ...]}`` -> per split
    ``{mean, lo90, hi90, n_pairs, n_questions, verdict}``.

    ``all`` keeps every pair, including those whose class is unknown; the two
    class splits keep only pairs of that class. ``ci`` is a function of
    ``{qid: [diff]}`` returning ``(mean, lo, hi)``; by default the scored
    bundle's question-resampling interval.
    """
    if ci is None:
        from scripts.ai_bundle.error_attribution import _cluster_mean_ci as ci  # noqa: N813
    out: Dict[str, Dict[str, Any]] = {}
    for split in SPLITS:
        by_q: Dict[str, list] = {}
        for qid, pairs in tagged.items():
            for d, cls in pairs:
                if d is None:
                    continue
                if split != "all" and cls != split:
                    continue
                by_q.setdefault(str(qid), []).append(float(d))
        n_pairs = sum(len(v) for v in by_q.values())
        if by_q:
            mean, lo, hi = ci(by_q)
        else:
            mean = lo = hi = None
        out[split] = {
            "mean": mean, "lo90": lo, "hi90": hi,
            "n_pairs": n_pairs, "n_questions": len(by_q),
            "verdict": verdict(mean, lo, hi, n_pairs),
        }
    return out


def flatten(prefix: str, split: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """Columns ``<prefix>_breaks``, ``<prefix>_breaks_lo90``, ... for a CSV row."""
    row: Dict[str, Any] = {}
    for name, key in ((BREAK, "breaks"), (STAY, "stays")):
        s = split.get(name) or {}
        row[f"{prefix}_{key}"] = s.get("mean")
        row[f"{prefix}_{key}_lo90"] = s.get("lo90")
        row[f"{prefix}_{key}_hi90"] = s.get("hi90")
        row[f"{prefix}_{key}_n"] = s.get("n_pairs", 0)
    return row


def opposite_directions(split: Mapping[str, Mapping[str, Any]]) -> bool:
    """True when the all-months and breaks-only verdicts point opposite ways
    (one better, the other worse). ``too few`` never counts."""
    a = (split.get("all") or {}).get("verdict")
    b = (split.get(BREAK) or {}).get("verdict")
    return {a, b} == {"first better", "first worse"}


def format_split(split: Mapping[str, Any], nd: int = 4) -> str:
    """``-0.0123 [-0.02, -0.004] (n=34)``, or ``n=7, too few``."""
    n = int(split.get("n_pairs") or 0)
    m = split.get("mean")
    if m is None:
        return f"n={n}"
    if n < MIN_PAIRS:
        return f"{m:+.{nd}f} (n={n}, too few to call)"
    lo, hi = split.get("lo90"), split.get("hi90")
    if lo is None or hi is None:
        return f"{m:+.{nd}f} (n={n})"
    return f"{m:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}] (n={n})"
