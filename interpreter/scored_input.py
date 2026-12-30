# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""What the scored report's model is sent in place of the whole tables.

The scored bundle grows with every experiment: ``rollups.csv`` has one row per
line-up, arm and shadow variant, so it went from 1,197 rows in November 2026
to 3,954 in December and the report's input doubled to 743,732 tokens. The
report cannot discuss an arm (the "Experiments follow-up" section of the
digest does that), so the model gets a summary: one row per hazard, metric,
track, horizon and forecaster. The full tables stay in the bundle, and every
figure a reader sees is still computed from them (``packs.performance_figures``).

Pure functions over rows already read; nothing here opens a file or a DB.
"""

from __future__ import annotations

import csv
import io
from typing import Any, Mapping, Sequence

#: References the digest compares against. Any other ``__ext_`` series is a
#: candidate or an experiment.
REFERENCES = (
    "__ext_climatology", "__ext_persistence", "__ext_level_volatility",
    "__ext_conflictology12", "__ext_views", "__ext_ref_pool", "__ext_ref_pool_v2",
    "__ext_uniform",
)

#: Marks of a series that exists only to test something.
_EXPERIMENT_MARKS = ("__recal", "__raw", "__lane", "__shadow", "_backfill")

_SCORES = (("brier", "brier"), ("crps", "rps"), ("log", "log"))

ROLLUP_COLUMNS = [
    "hazard", "metric", "track", "horizon", "forecaster", "n",
    "brier", "brier_skill", "rps", "rps_skill", "log", "log_skill",
]

INDEX_COLUMNS = [
    "question_id", "track", "tier", "rc_level", "rc_score",
    "n_horizons_resolved", "ranking_model", "mean_brier", "mean_crps", "has_sibyl",
    # What was wrong with the inputs. The first short version left these out,
    # and the December report then said the drought misses had no known cause,
    # where the longer one had seen that the alert history shown was empty.
    "gdacs_history_months", "crisiswatch_edition_age_months", "input_partial_month",
]


def discussable(model_name: str) -> bool:
    """Can the report discuss this forecaster, or is it an experiment's row?"""
    name = str(model_name or "")
    if not name:
        return False
    if name.startswith("__ext_"):
        return name in REFERENCES
    return not any(mark in name for mark in _EXPERIMENT_MARKS)


def _num(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out else None


def _int_text(value: Any) -> str:
    f = _num(value)
    return str(int(f)) if f is not None else ""


def summarise_rollups(rows: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    """(summary rows, forecasters left out).

    A mean is the sample-weighted mean of the split rows' means. Skill is one
    minus the ratio of the pooled means over the pairs both sides scored; it
    is never a mean of the split rows' skills, which one near-zero climatology
    cell can send to minus several thousand per cent.
    """
    groups: dict[tuple, dict[str, Any]] = {}
    left_out: set[str] = set()
    wanted = {src for src, _ in _SCORES}
    for row in rows:
        model = str(row.get("model_name") or "")
        if not discussable(model):
            if model:
                left_out.add(model)
            continue
        score = str(row.get("score_type") or "")
        n, mean = _num(row.get("n_samples")), _num(row.get("mean_value"))
        if score not in wanted or not n or mean is None:
            continue
        key = (
            str(row.get("hazard_code") or ""), str(row.get("metric") or ""),
            _int_text(row.get("track")), _int_text(row.get("horizon_m")), model,
        )
        acc = groups.setdefault(key, {}).setdefault(score, [0.0, 0.0, 0.0, 0.0])
        acc[0] += n
        acc[1] += n * mean
        n_pair = _num(row.get("n_paired"))
        own, ref = _num(row.get("paired_model_mean")), _num(row.get("climatology_mean"))
        if n_pair and own is not None and ref is not None:
            acc[2] += n_pair * own
            acc[3] += n_pair * ref
    out: list[dict[str, Any]] = []
    for key in sorted(groups):
        scores = groups[key]
        line: dict[str, Any] = dict(zip(ROLLUP_COLUMNS[:5], key))
        line["n"] = int(max(acc[0] for acc in scores.values()))
        for src, name in _SCORES:
            acc = scores.get(src)
            line[name] = f"{acc[1] / acc[0]:.4g}" if acc else ""
            line[f"{name}_skill"] = f"{1 - acc[2] / acc[3]:.3f}" if acc and acc[3] > 0 else ""
        out.append(line)
    return out, sorted(left_out)


def to_csv(rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(columns), extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def rollup_section(rows: Sequence[Mapping[str, Any]]) -> str:
    """The summary as CSV under a line that says what it leaves out, by name."""
    summary, left_out = summarise_rollups(rows)
    note = (
        "One row per hazard, metric, track, horizon and forecaster, pooled over "
        "line-ups and experiment arms. n is the number of questions scored; each "
        "skill is against climatology on the same questions, above zero is better."
    )
    if left_out:
        note += (
            " Left out, because they are experiments or shadow variants covered by "
            f"the digest's experiments follow-up: {', '.join(left_out)}."
        )
    return f"{note}\n\n{to_csv(summary, ROLLUP_COLUMNS)}"


def index_section(text: str) -> str:
    """``questions_index.csv`` with only the columns the report reads."""
    reader = csv.DictReader(io.StringIO(text))
    present = [c for c in INDEX_COLUMNS if c in (reader.fieldnames or [])]
    if "question_id" not in present:
        return text
    rows = []
    for row in reader:
        for col in ("mean_brier", "mean_crps", "rc_score"):
            f = _num(row.get(col))
            if f is not None:
                row[col] = f"{f:.4g}"
        rows.append(row)
    return to_csv(rows, present)
