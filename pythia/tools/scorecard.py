# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""The scorecard for every hazard and metric (Dec 2026, prompt 11 Part H).

The conflict scorecard (``pythia/tools/conflict_scorecard.py``) put every
conflict-death candidate on one yardstick. This is the same table for every
(hazard, metric): every member, the published primary, every anchored
aggregate and every reference, scored on the same resolved horizons.

* Score: Brier for yes/no questions, RPS (``crps``) for distributions, from
  ``scores``; a model's scores are those of each question's forecast of
  record, a reference's are run-less. Censored (lower-bound) score types are
  left out; they are their own scale.
* Classes: events, ``all`` / ``alert`` (an Orange or Red alert came) /
  ``quiet``; distributions, ``all`` / ``stay`` / ``break`` (the outcome's
  bucket against the last value the forecaster could read,
  ``base_rate_spd.last_observed_value``), where a last value exists
  (ACE/FATALITIES, ACE/PA, DR/PHASE3PLUS_IN_NEED); ``all`` alone elsewhere.
* Each candidate is compared, on the pairs both scored, with the group's
  reference (``__ext_ref_pool_v2`` for ACE/FATALITIES, ``__ext_climatology``
  elsewhere) and with the published primary (``primary_aggregate.primary_for``
  per question): the mean difference with a 90% interval resampling
  QUESTIONS, the smallest difference the sample can detect and the further
  pairs needed to detect the effect that matters (0.002 on all months, 0.01
  on a class; for events 0.005 and 0.02), and a verdict (``better`` /
  ``worse`` / ``cannot yet judge`` / ``no difference detectable`` / ``too
  few``) from the conflict scorecard's own rule.

Read-only. ``build`` never raises; a group that cannot be read is a row with
its reason.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from pythia.tools import conflict_scorecard as csc

LOG = logging.getLogger(__name__)

FIELDS = ("hazard_code", "metric", "score", "candidate", "kind", "class", "n_pairs", "n_questions",
          "mean_score", "diff_vs_reference", "ref_lo90", "ref_hi90", "ref_verdict",
          "diff_vs_primary", "prim_lo90", "prim_hi90", "prim_verdict", "mdd_vs_primary",
          "pairs_needed_vs_primary", "reference")
LEVEL_METRICS = {("ACE", "FATALITIES"), ("ACE", "PA"), ("DR", "PHASE3PLUS_IN_NEED")}
TARGETS = {"spd": {"all": 0.002, "class": 0.01}, "binary": {"all": 0.005, "class": 0.02}}
PRIMARY = "published_primary"


def _ref_for(hz: str, met: str) -> str:
    return "__ext_ref_pool_v2" if (hz, met) == ("ACE", "FATALITIES") else "__ext_climatology"


def _kind(name: str) -> str:
    from pythia.forecast_names import AGGREGATE_NAMES

    if name == PRIMARY:
        return "primary"
    if name.startswith("__ext_"):
        return "reference"
    if "anchored" in name:
        return "anchored"
    if name in AGGREGATE_NAMES:
        return "aggregate"
    return "member"


def _groups(con) -> List[Tuple[str, str]]:
    rows = con.execute(
        "SELECT DISTINCT upper(q.hazard_code), upper(q.metric) FROM resolutions r "
        "JOIN questions q ON q.question_id = r.question_id WHERE NOT COALESCE(q.is_test, FALSE) "
        "ORDER BY 1, 2").fetchall()
    return [(str(h), str(m)) for h, m in rows if h and m]


def _load(con, hz: str, met: str) -> Dict[str, Any]:
    from pythia.forecast_names import DERIVED_SUFFIXES, LANE_MARKER
    from pythia.tools.forecast_of_record import record_runs

    binary = met == "EVENT_OCCURRENCE"
    st = "brier" if binary else "crps"
    rec = record_runs(con)
    rows = con.execute(
        """SELECT s.question_id, s.horizon_m, s.model_name, s.run_id, s.value, r.value, upper(q.iso3),
                  CAST(q.window_start_date AS VARCHAR), q.track
           FROM scores s JOIN questions q ON q.question_id = s.question_id
           JOIN resolutions r ON r.question_id = s.question_id AND r.horizon_m = s.horizon_m
           WHERE upper(q.hazard_code) = ? AND upper(q.metric) = ? AND s.score_type = ?
             AND NOT COALESCE(q.is_test, FALSE) AND NOT COALESCE(s.is_test, FALSE) AND s.value IS NOT NULL""",
        [hz, met, st],
    ).fetchall()
    by: Dict[Tuple[str, int], Dict[str, float]] = {}
    meta: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for qid, h, model, run, val, outcome, iso3, window, track in rows:
        model = str(model)
        if any(model.endswith(sfx) for sfx in DERIVED_SUFFIXES) or LANE_MARKER in model:
            continue
        run = str(run) if run else None
        rr = rec.get(str(qid))
        if run is not None and model.endswith("_backfill"):
            if rr and run != rr:
                continue
        elif run is not None and rr and run != rr:
            continue
        key = (str(qid), int(h))
        by.setdefault(key, {})[model] = float(val)
        meta[key] = {"iso3": iso3, "window": str(window)[:7], "track": track, "outcome": outcome,
                     "run": rr}
    return {"by": by, "meta": meta, "score": st, "binary": binary}


def _attach_classes(con, hz: str, met: str, data: Dict[str, Any]) -> None:
    meta = data["meta"]
    if data["binary"]:
        for m in meta.values():
            m["class"] = "alert" if (m["outcome"] is not None and float(m["outcome"]) >= 1) else "quiet"
        return
    if (hz, met) not in LEVEL_METRICS:
        return
    from pythia.tools.base_rate_spd import _bucket_index_for_value, last_observed_value

    cache: Dict[Tuple[str, str], Optional[int]] = {}
    for m in meta.values():
        k = (m["iso3"], m["window"])
        if k not in cache:
            try:
                lv = last_observed_value(con, m["iso3"], hz, met, m["window"])
                cache[k] = _bucket_index_for_value(float(lv[0]), met) if lv else None
            except Exception:  # noqa: BLE001
                cache[k] = None
        lb = cache[k]
        try:
            jo = _bucket_index_for_value(float(m["outcome"]), met) if m["outcome"] is not None else None
        except Exception:  # noqa: BLE001
            jo = None
        if lb is not None and jo is not None:
            m["class"] = "stay" if lb == jo else "break"


def _add_primary(con, hz: str, met: str, data: Dict[str, Any]) -> None:
    from pythia import primary_aggregate as pa

    stamps = pa.load_stamps(con)
    for key, models in data["by"].items():
        m = data["meta"][key]
        avail = [n for n in models if not n.startswith("__ext_") and not n.endswith("_backfill")]
        pick = pa.primary_for(stamps, m["run"], key[0], hz, met, m["track"], avail, window=m["window"])
        if pick and pick in models:
            models[PRIMARY] = models[pick]


def _compare(data: Mapping[str, Any], cand: str, comp: str, cls: str, kind: str
             ) -> Tuple[Optional[float], Optional[float], Optional[float], int, Optional[float], Optional[int], str]:
    if cand == comp:
        return None, None, None, 0, None, None, "-"
    byq: Dict[str, List[float]] = {}
    for key, models in data["by"].items():
        if cls != "all" and data["meta"][key].get("class") != cls:
            continue
        if cand in models and comp in models:
            byq.setdefault(key[0], []).append(models[cand] - models[comp])
    n = sum(len(v) for v in byq.values())
    mean, lo, hi = csc.cluster_ci(byq) if n else (None, None, None)
    tgt = TARGETS[kind]["all" if cls == "all" else "class"]
    mdd, need = csc.power(lo, hi, n, tgt)
    return mean, lo, hi, n, mdd, need, csc.verdict(mean, lo, hi, n, mdd)


def build(con) -> Dict[str, Any]:
    """Every (hazard, metric) group's scorecard rows. Never raises."""
    out: Dict[str, Any] = {"rows": [], "groups": {}, "errors": {}}
    try:
        groups = _groups(con)
    except Exception as exc:  # noqa: BLE001
        out["errors"]["*"] = f"{type(exc).__name__}: {exc}"
        return out
    for hz, met in groups:
        key = f"{hz}/{met}"
        try:
            data = _load(con, hz, met)
            _attach_classes(con, hz, met, data)
            _add_primary(con, hz, met, data)
            kind = "binary" if data["binary"] else "spd"
            ref = _ref_for(hz, met)
            classes = ["all"] + (["alert", "quiet"] if data["binary"] else
                                 (["stay", "break"] if (hz, met) in LEVEL_METRICS else []))
            names = sorted({n for models in data["by"].values() for n in models})
            counts = {c: sum(1 for k in data["by"] if c == "all" or data["meta"][k].get("class") == c)
                      for c in classes}
            out["groups"][key] = {"pairs": len(data["by"]), "class_counts": counts, "reference": ref,
                                  "score": data["score"]}
            for name in names:
                for cls in classes:
                    vals = [m[name] for k, m in data["by"].items()
                            if name in m and (cls == "all" or data["meta"][k].get("class") == cls)]
                    if not vals:
                        continue
                    r_mean, r_lo, r_hi, _rn, _rm, _rneed, r_v = _compare(data, name, ref, cls, kind)
                    p_mean, p_lo, p_hi, pn, p_mdd, p_need, p_v = _compare(data, name, PRIMARY, cls, kind)
                    out["rows"].append({
                        "hazard_code": hz, "metric": met, "score": data["score"], "candidate": name,
                        "kind": _kind(name), "class": cls, "n_pairs": len(vals),
                        "n_questions": len({k[0] for k, m in data["by"].items() if name in m
                                            and (cls == "all" or data["meta"][k].get("class") == cls)}),
                        "mean_score": sum(vals) / len(vals),
                        "diff_vs_reference": r_mean, "ref_lo90": r_lo, "ref_hi90": r_hi, "ref_verdict": r_v,
                        "diff_vs_primary": p_mean, "prim_lo90": p_lo, "prim_hi90": p_hi, "prim_verdict": p_v,
                        "mdd_vs_primary": p_mdd, "pairs_needed_vs_primary": p_need, "reference": ref,
                    })
        except Exception as exc:  # noqa: BLE001
            LOG.warning("scorecard: %s skipped: %s", key, exc)
            out["errors"][key] = f"{type(exc).__name__}: {exc}"
    return out


def render_markdown(result: Mapping[str, Any], max_rows_per_group: int = 40) -> str:
    f4 = lambda x: f"{x:+.4f}" if isinstance(x, (int, float)) else "n/a"  # noqa: E731
    lines = ["# Scorecard, every hazard and metric", "",
             "Brier for yes/no questions, RPS for distributions; candidate minus comparator, negative is "
             "better, 90% interval resampling questions. \"Cannot yet judge\" means the interval spans zero "
             "and the sample is too small to see a difference that matters; it never means no difference.", ""]
    by_group: Dict[str, List[Mapping[str, Any]]] = {}
    for r in result.get("rows") or []:
        by_group.setdefault(f"{r['hazard_code']}/{r['metric']}", []).append(r)
    for g, rows in sorted(by_group.items()):
        info = (result.get("groups") or {}).get(g, {})
        lines += [f"## {g} (reference `{info.get('reference')}`, classes {info.get('class_counts')})", "",
                  "| candidate | kind | class | pairs | score | vs reference | vs published | verdict vs published | "
                  "detectable / pairs needed |", "|---|---|---|---|---|---|---|---|---|"]
        rows = sorted(rows, key=lambda r: (r["class"] != "all", r["class"], r["mean_score"]))
        for r in rows[:max_rows_per_group]:
            ref_iv = (f"{f4(r['diff_vs_reference'])} [{f4(r['ref_lo90'])}, {f4(r['ref_hi90'])}]"
                      if r["diff_vs_reference"] is not None else "n/a")
            prim_iv = (f"{f4(r['diff_vs_primary'])} [{f4(r['prim_lo90'])}, {f4(r['prim_hi90'])}]"
                       if r["diff_vs_primary"] is not None else "n/a")
            mdd = r.get("mdd_vs_primary")
            lines.append(f"| {r['candidate']} | {r['kind']} | {r['class']} | {r['n_pairs']} | "
                         f"{r['mean_score']:.4f} | {ref_iv} | {prim_iv} | {r['prim_verdict']} | "
                         f"{(f'{mdd:.4f}' if isinstance(mdd, float) else 'n/a')} / {r.get('pairs_needed_vs_primary')} |")
        lines.append("")
    for g, err in (result.get("errors") or {}).items():
        lines.append(f"- {g}: not read ({err})")
    return "\n".join(lines) + "\n"


def write_outputs(result: Mapping[str, Any], out_dir: Path) -> Dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "scorecard_all.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(FIELDS))
        w.writeheader()
        for r in result.get("rows") or []:
            w.writerow({k: r.get(k) for k in FIELDS})
    md_path = out_dir / "scorecard_all.md"
    md_path.write_text(render_markdown(result), encoding="utf-8")
    return {"csv": csv_path, "md": md_path}


def summary_json(result: Mapping[str, Any]) -> Dict[str, Any]:
    """For ``monthly_report_inputs.json``: the field names, the rows, the
    groups' class counts and any group not read."""
    return {"fields": list(FIELDS), "rows": result.get("rows") or [], "groups": result.get("groups") or {},
            "errors": result.get("errors") or {}}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Scorecard for every hazard and metric (prompt 11 Part H).")
    ap.add_argument("--db", required=True)
    ap.add_argument("--out-dir", default="diagnostics/scorecard")
    args = ap.parse_args(argv)
    import duckdb

    path = args.db[len("duckdb:///"):] if args.db.startswith("duckdb:///") else args.db
    con = duckdb.connect(path, read_only=True)
    try:
        res = build(con)
    finally:
        con.close()
    paths = write_outputs(res, Path(args.out_dir))
    print(paths["md"].read_text()[:6000])
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
