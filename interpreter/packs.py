# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Load and validate the input bundles (the Phase 2 zips) for the interpreter.

Two pack shapes:
- current-run bundle (``current_run_analysis__*.zip`` from
  scripts/ai_bundle/build_current_run_bundle.py): manifest, guide,
  attention_index.csv, deltas.json, blind_spots.json, questions/*.json.
- scored bundle (``scored_forecast_analysis__*.zip``): manifest, digest,
  rollups.csv (with the skill columns), questions_index.csv, briefing/.

Both load from a zip or an unzipped directory. The figure maps built here are
what the renderer resolves ``{{fig:...}}`` placeholders against — the model's
own numbers are never printed.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from interpreter import gating, names, panels, render, rescoring, selection

LOGGER = logging.getLogger(__name__)


@dataclass
class Pack:
    kind: str  # "current" | "scored"
    path: Path
    manifest: dict[str, Any]
    files: dict[str, str]  # name -> text (selected files only)
    attention_rows: list[dict[str, Any]] = field(default_factory=list)
    records: dict[str, dict[str, Any]] = field(default_factory=dict)
    rollups: list[dict[str, Any]] = field(default_factory=list)
    pack_hash: str = ""
    # Hash of the scored-outcome table alone (``scores_flat.csv``). The pack
    # hash covers every file, the manifest's build timestamp included, so it
    # differs on every build and cannot say whether the SCORES changed. Write
    # times are left out of it (interpreter/rescoring.py).
    outcome_hash: str = ""
    # {question: {month ahead: outcome}} behind those scores.
    outcomes: dict[str, dict[str, str]] = field(default_factory=dict)


def _read_all(path: Path) -> dict[str, bytes]:
    """{relative name: bytes} from a zip or a directory."""
    out: dict[str, bytes] = {}
    if path.is_dir():
        for f in sorted(path.rglob("*")):
            if f.is_file():
                out[f.relative_to(path).as_posix()] = f.read_bytes()
    else:
        with zipfile.ZipFile(path) as zf:
            for name in sorted(zf.namelist()):
                if not name.endswith("/"):
                    out[name] = zf.read(name)
    return out


def _csv_rows(text: str) -> list[dict[str, Any]]:
    return list(csv.DictReader(io.StringIO(text)))


def load_pack(path: str | Path) -> Pack:
    """Load a bundle and classify it by its manifest's bundle_kind."""
    p = Path(path)
    raw = _read_all(p)
    if "manifest.json" not in raw:
        raise ValueError(f"{p} is not a bundle: no manifest.json")
    manifest = json.loads(raw["manifest.json"].decode("utf-8"))
    bundle_kind = str(manifest.get("bundle_kind") or "")
    if bundle_kind == "current_run_analysis":
        kind = "current"
    elif bundle_kind == "scored_forecast_analysis":
        kind = "scored"
    else:
        raise ValueError(f"unrecognized bundle_kind {bundle_kind!r} in {p}")

    digest = hashlib.sha256()
    for name in sorted(raw):
        digest.update(name.encode("utf-8"))
        digest.update(raw[name])

    outcome_bytes = next(
        (raw[n] for n in sorted(raw) if n.rsplit("/", 1)[-1] == "scores_flat.csv"),
        None,
    )
    score_rows = _csv_rows(outcome_bytes.decode("utf-8", errors="replace")) if outcome_bytes else []

    pack = Pack(
        kind=kind,
        path=p,
        manifest=manifest,
        files={},
        pack_hash=digest.hexdigest()[:16],
        outcome_hash=rescoring.scores_hash(score_rows),
        outcomes=rescoring.question_outcomes(score_rows),
    )

    def _text(name: str) -> str | None:
        if name in raw:
            return raw[name].decode("utf-8", errors="replace")
        return None

    for name in (
        "ANALYST_GUIDE.md", "deltas.json", "blind_spots.json", "digest.md",
        "attention_index.csv", "rollups.csv", "questions_index.csv",
        "calibration_advice.md", "briefing/02_case_studies.md",
        # v3: the second reader, the sector comparison, the dated calendar and
        # Part B's outlook. All four are rendered from the pack, not written
        # by the model.
        "sibyl.json", "sector_comparison.json", "performance_outlook.json",
        "decision_calendar.json",
    ):
        text = _text(name)
        if text is not None:
            pack.files[name] = text

    if kind == "current":
        if "attention_index.csv" in pack.files:
            pack.attention_rows = _csv_rows(pack.files["attention_index.csv"])
        for name, data in raw.items():
            if name.startswith("questions/") and name.endswith(".json"):
                qid = name[len("questions/"):-len(".json")]
                try:
                    pack.records[qid] = json.loads(data.decode("utf-8"))
                except Exception as exc:  # noqa: BLE001
                    LOGGER.warning("Unreadable record %s: %s", name, exc)
    else:
        if "rollups.csv" in pack.files:
            pack.rollups = _csv_rows(pack.files["rollups.csv"])

    return pack


def pack_question_ids(pack: Pack) -> set[str]:
    """Every question_id the pack knows about (the referential check's
    universe): attention rows + records for the current pack, the
    questions_index for the scored pack."""
    out: set[str] = set()
    for row in pack.attention_rows:
        qid = str(row.get("question_id") or "")
        if qid:
            out.add(qid)
    out.update(pack.records.keys())
    if "questions_index.csv" in pack.files:
        for row in _csv_rows(pack.files["questions_index.csv"]):
            qid = str(row.get("question_id") or "")
            if qid:
                out.add(qid)
    return out


def _json_file(pack: Pack, name: str) -> dict[str, Any]:
    text = pack.files.get(name)
    if not text:
        return {}
    try:
        obj = json.loads(text)
    except (TypeError, ValueError) as exc:
        LOGGER.warning("Unreadable %s in pack: %s", name, exc)
        return {}
    return obj if isinstance(obj, dict) else {}


_ISSUE_RUN = None  # set lazily below to avoid a module-level regex import cost


def _issue_line(pack: Pack) -> dict[str, Any]:
    """When these forecasts were issued and which months they cover.

    The August report gave a reader no way to tell what period it described
    without reading an entry and working it out. One line under the title
    fixes that, and it is derived rather than written: the issue date comes
    from the run id, the window from the questions themselves.
    """
    import re

    from interpreter import decisions

    manifest = pack.manifest or {}
    issued = None
    match = re.match(r"^hs_(\d{4})(\d{2})(\d{2})T", str(manifest.get("hs_run_id") or ""))
    if match:
        year, month, day = (int(g) for g in match.groups())
        issued = f"{day} {decisions.MONTH_NAMES[month - 1]} {year}"
    elif manifest.get("generated_at"):
        label = decisions.month_label(str(manifest["generated_at"])[:7])
        issued = label

    window = manifest.get("window") or {}
    start = str(window.get("start") or "")[:7]
    first = decisions.month_label(start)
    last = decisions.month_label(decisions.add_months(start, 5) or "")
    covering = f"{first} to {last}" if first and last else None
    return {"issued": issued, "covering": covering}


#: What an indicative conflict displacement entry says under its heading.
INDICATIVE_NOTE = (
    "The forecast stands, but it cannot be marked: no source (IDMC, OCHA or UN "
    "reports, IOM DTM) reports this country's displacement most months, so a "
    "month is resolved only when a figure happens to be reported."
)

#: What a conflict displacement entry on the ladder class says (Oct 2026).
LADDER_NOTE = (
    "This country is reported most months only once figures OCHA or a UN "
    "agency stated are counted beside IDMC's. Its forecast is resolved and "
    "stored, but it does not count toward skill until six such months have "
    "resolved."
)


#: Below this member weight the published conflict-death figure is said to
#: follow the historical pattern, and no movement in it is attributed to the
#: models (Dec 2026, the anchored pool published for ACE/FATALITIES).
BLEND_LOW_WEIGHT = 0.15

#: What every report with a blended conflict-death figure says once, in its
#: appendix.
BLEND_METHOD_NOTE = (
    "Each published forecast of conflict deaths starts from the historical pattern "
    "of the country's own monthly deaths: how often each size of month occurred over "
    "the last year, and how counts of that size have moved since. A forecast of people "
    "in crisis-level hunger made by the full panel starts from the latest food security "
    "projection. The forecasting models' own distribution is then blended in. Every blended forecast gives the models "
    "at least a quarter of the figure, and more where past questions support it, "
    "judged separately for the first month, the second month and months three to six. "
    "The quarter is a minimum set by design. Each entry says how much of the figure "
    "the models carried, and says so where the minimum was what set their share."
)

#: The note of reports made before the minimum share (29 Dec 2026). A pack with
#: no ``blend_method_note`` predates it and renders as it did.
BLEND_METHOD_NOTE_FITTED = (
    "Since December 2026 each published forecast of conflict deaths starts from "
    "the historical pattern of the country's own monthly deaths: how often each "
    "size of month occurred over the last year, and how counts of that size have "
    "moved since. The forecasting models' own distribution is blended in with a "
    "weight fitted each month on past questions, separately for the first month, "
    "the second month and months three to six. While the models' reading has not "
    "beaten the historical pattern, that weight stays small, and the published "
    "figure is mostly the pattern. Each entry says how much weight the models "
    "carried. Where it is small, what the models argued is reported as their "
    "argument, not as the reason the figure moved."
)


def share_words(w: float) -> str:
    """A weight in plain words ("about half")."""
    for cut, words in ((0.225, "about a fifth"), (0.29, "about a quarter"), (0.375, "about a third"),
                       (0.45, "about two fifths"), (0.55, "about half"), (0.63, "about three fifths"),
                       (0.7, "about two thirds"), (0.8, "about three quarters")):
        if w < cut:
            return words
    return "most"


def blend_weight(row: dict[str, Any]) -> float | None:
    raw = row.get("anchored_member_weight")
    try:
        return float(raw) if raw not in (None, "") else None
    except (TypeError, ValueError):
        return None


def blend_minimum_binding(row: dict[str, Any]) -> bool:
    """Whether the minimum share, not the fitted weight, set the models' share.
    False for a row stored before the minimum existed."""
    raw = row.get("anchored_min_binding")
    return raw is True or str(raw).strip().lower() in ("true", "1")


def _earned_nothing(row: dict[str, Any]) -> bool:
    """The fitted weight was zero: past questions gave the models no share."""
    try:
        return float(row.get("anchored_fitted_weight")) <= 0.0
    except (TypeError, ValueError):
        return False


#: What the reference is, in words, per (hazard, metric) of an anchored
#: published figure (Dec 2026; prompt 11 Part F added Phase 3+).
_BLEND_PATTERN = {
    ("ACE", "FATALITIES"): "the historical pattern of this country's monthly conflict deaths",
    ("DR", "PHASE3PLUS_IN_NEED"): ("the latest food security projection and the historical pattern "
                                   "of this country's Phase 3+ caseload"),
    ("DR", "EVENT_OCCURRENCE"): "the historical and seasonal pattern of this country's drought alerts",
    ("TC", "EVENT_OCCURRENCE"): "the historical and seasonal pattern of this country's cyclone alerts",
}


def blend_note(row: dict[str, Any]) -> str | None:
    """The sentence an entry carries about how its figure was made, or None
    where the published figure is not a blend. Generated, never written by
    the model."""
    w = blend_weight(row)
    if w is None:
        return None
    key = (str(row.get("hazard_code") or "ACE").upper(), str(row.get("metric") or "FATALITIES").upper())
    pattern = _BLEND_PATTERN.get(key, _BLEND_PATTERN[("ACE", "FATALITIES")])
    if blend_minimum_binding(row):
        # The owner's minimum set the share, not the record: say so, and never
        # that the models earned it (29 Dec 2026).
        alone = "the historical pattern alone" if key == ("ACE", "FATALITIES") else "that pattern alone"
        better = alone if _earned_nothing(row) else "a smaller share for the models"
        return (
            f"The published figure blends {pattern} with the forecasting models' view. The "
            f"models carry {share_words(w).removeprefix('about ')} of it. That is a minimum share "
            f"set by design; on past questions of this kind, {better} has scored better."
        )
    if w <= 0.0:
        # Track 1 conflict deaths from the 13 December 2026 run, and any
        # anchored figure whose fit is shrunk toward 0 (prompt 11 Part B, F).
        return (
            f"The published figure follows {pattern}. The forecasting models' own reading "
            "was given no weight, because it has not beaten that pattern on past questions, so "
            "no movement in the figure comes from what the models argued."
        )
    if w < BLEND_LOW_WEIGHT:
        return (
            f"The published figure follows {pattern}. The forecasting models' own reading "
            f"was given little weight ({round(w * 100):d} per cent), because it has not beaten "
            "that pattern on past questions, so no movement in the figure comes from "
            "what the models argued."
        )
    return (
        f"The published figure blends {pattern} with the forecasting models' view; the models "
        f"carry {share_words(w)} of it ({round(w * 100):d} per cent)."
    )


def _escalation_watch_lines(watch: dict[str, Any]) -> list[dict[str, Any]]:
    """One plain entry per country on the escalation watch list: name, event,
    probability, how often alerts at that level were followed by the event on
    test data, the screen's reasons, and any model reading, labelled."""
    out: list[dict[str, Any]] = []
    if not watch.get("active"):
        return out
    for e in watch.get("entries") or []:
        hr = e.get("hit_rate_at_level") or {}
        try:
            country = names.country_name(str(e.get("iso3")))
        except Exception:  # noqa: BLE001
            country = str(e.get("iso3"))
        reading = e.get("model_reading") or {}
        probs = reading.get("probabilities") or {}
        out.append({
            "country": country,
            "event": "conflict onset" if e.get("event") == "onset" else "major escalation",
            "window": f"{(e.get('targets') or ['?'])[0]} to {(e.get('targets') or ['?'])[-1]}",
            "probability": e.get("probability"),
            "hit_rate": hr.get("observed"), "hit_rate_n": hr.get("n"),
            "reasons": list(e.get("reasons") or [])[:3],
            "model_reading": ({"label": reading.get("label"),
                               "probabilities": probs} if probs else None),
        })
    return out


def report_extras(pack: Pack) -> dict[str, Any]:
    """The pieces the report states about ITSELF, generated not written.

    The selection panel, the appendix question table, the decision calendar,
    the second reader's section and the sector comparison are all derived from
    the pack and from configuration. The model never sees them as something to
    compose, so it cannot get them wrong, and every count the report prints
    about itself comes from one object.
    """
    from interpreter import config

    rows = [dict(r) for r in pack.attention_rows]
    for row in rows:
        row["exceedances"] = _as_floats(row.get("exceedances"))
        for key in ("excess_nominal", "excess_per_100k", "js_vs_baserate",
                    "baserate_n_obs",
                    # v4: the movement key, so the appendix table and the
                    # generated planning sentence read numbers rather than
                    # the CSV's strings.
                    "delta_p50", "delta_p90", "movement_threshold",
                    "material_movement", "p50_peak", "p90_peak",
                    "p_zero_peak", "baserate_p50_peak", "baserate_p90_peak",
                    # Dec 2026: the unit-free ordering figures.
                    "eiv_nominal", "eiv_baserate", "ev_multiple", "log_ev_ratio",
                    "level_threshold", "movement_multiple", "burden_multiple"):
            row[key] = _as_float(row.get(key))
        row["baserate_thin"] = str(row.get("baserate_thin") or "").lower() in (
            "true", "1", "yes"
        )
        # A pack built before the multiples were stamped: derive them from
        # the same figures, by the same functions.
        if row.get("movement_multiple") is None:
            row["movement_multiple"] = gating.movement_multiple(row)
        if row.get("burden_multiple") is None:
            row["burden_multiple"] = gating.burden_multiple(row)
    rank_mode = config.rank_mode()
    counts = {
        "considered": len(rows),
        "mode": config.gate_mode(),
        "rank_mode": rank_mode,
        "both": sum(1 for r in rows if r.get("gate") == gating.GATE_WORSENING),
        "major": sum(1 for r in rows if r.get("gate") == gating.GATE_MAJOR),
        "watchlist": sum(1 for r in rows if r.get("gate") == gating.GATE_WATCHLIST),
        "thin": sum(1 for r in rows if r.get("baserate_thin")),
    }
    blind = _json_file(pack, "blind_spots.json")
    deltas = _json_file(pack, "deltas.json")
    watch = _json_file(pack, "escalation_watch.json")
    return {
        # The escalation watch list (prompt 9 Part D4). Present only when the
        # bundle wrote it (flag on and the screen passed). Generated.
        "escalation_watch": _escalation_watch_lines(watch),
        "issue_line": _issue_line(pack),
        "selection_panel": panels.selection_panel(counts),
        "question_table": panels.question_table(rows),
        # {question_id: gate} so the renderer can tag each entry with the gate
        # it actually passed. The tag has to come from the gate's own stamp,
        # not from the model, or the panel's counts and the tags disagree.
        "gates": {
            str(r.get("question_id")): str(r.get("gate"))
            for r in rows if r.get("gate")
        },
        # {question_id: plain-words note} for conflict displacement questions
        # IDMC cannot score fairly (Oct 2026). Generated, never written.
        "scoring_notes": {
            str(r.get("question_id")): (
                INDICATIVE_NOTE if str(r.get("scoring_class") or "") == "indicative" else LADDER_NOTE
            )
            for r in rows if str(r.get("scoring_class") or "") in ("indicative", "ace_pa_ladder")
        },
        # {question_id: how the published conflict-death figure was made}
        # (Dec 2026). Generated from the member weight the pack carries.
        "blend_notes": {
            str(r.get("question_id")): note
            for r in rows for note in [blend_note(r)] if note
        },
        # The note the appendix prints under the entries above. Absent from a
        # pack made before the minimum share, which keeps its own wording.
        "blend_method_note": BLEND_METHOD_NOTE if any(
            r.get("anchored_min_weight") not in (None, "") for r in rows) else None,
        # The entries whose figure the models barely moved: the report labels
        # what the models argued as their argument, never as the reason.
        "blend_low": sorted(
            str(r.get("question_id")) for r in rows
            if (blend_weight(r) is not None and blend_weight(r) < BLEND_LOW_WEIGHT)
        ),
        # {question_id: what the second reader made of it}, same contract.
        "sibyl_tags": {
            str(r.get("question_id")): str(r.get("sibyl_tag"))
            for r in rows if r.get("sibyl_tag")
        },
        # {question_id: the finished planning sentence}. Generated, because it
        # is a frame with two numbers in it and no judgement, and leaving it
        # to the model produced "+5 people more deaths" and a contingency
        # figure identical to the planning figure.
        "planning_sentences": {
            qid: sentence
            for qid, sentence in (
                (str(r.get("question_id")), panels.planning_sentence(r))
                for r in rows
            )
            if sentence
        },
        # {question_id: which of the two figures actually moved}. The report
        # may not claim a rise the planning figure does not support.
        "movement_notes": {
            str(r.get("question_id")): str(r.get("movement_shape"))
            for r in rows
            if r.get("movement_shape") and r.get("gate") == gating.GATE_WORSENING
        },
        "decision_calendar": (_json_file(pack, "decision_calendar.json") or {}),
        "sibyl": _json_file(pack, "sibyl.json"),
        "sector": _json_file(pack, "sector_comparison.json"),
        "performance_outlook": _json_file(pack, "performance_outlook.json"),
        "persistence": {
            "entries": deltas.get("entry_persistence") or [],
            "dropped": deltas.get("dropped_flags") or [],
        },
        # Three lines on page one; the full list stays in the appendix. What
        # the system cannot see changes how every entry should be read, and it
        # used to sit on page fourteen.
        "blind_spots_short": list(blind.get("standing_caveats") or [])[:3],
        # Capped, with the overflow left to the appendix question table which
        # already holds every row. Thirty lines reading "a major disaster
        # alert" with no figure attached is a list nobody finishes.
        "watchlist": _watchlist(rows, config.max_watchlist()),
        # How the lists were ordered, so the stored report's headings can
        # say so whatever the env says when it is rendered later.
        "rank_mode": rank_mode,
        # The sizes the lists are ranked against, for the dashboard tooltip.
        "action_sizes": action_sizes(),
        # Fred's top forecast for each kind of hazard (Dec 2026). Generated.
        "hazard_highlights": hazard_highlights(rows),
        "watchlist_total": sum(
            1 for r in rows if r.get("gate") == gating.GATE_WATCHLIST
        ),
    }


def action_sizes() -> list[dict[str, Any]]:
    """The size that would call for action, per kind of measure, as data.

    One source for the report panel and the dashboard tooltip, so the two
    cannot state different sizes.
    """
    from interpreter import config

    out = []
    for metric in ("PA", "PHASE3PLUS_IN_NEED", "FATALITIES"):
        absolute = config.threshold_for_metric(metric)
        if absolute is None:
            continue
        share = config.population_share_for_metric(metric)
        out.append({
            "metric": metric,
            "label": names.metric_name(metric, short=True),
            "absolute": absolute,
            "unit": "deaths" if metric == "FATALITIES" else "people",
            "population_share": share,
        })
    return out


def hazard_highlights(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """`selection.select_hazard_highlights`, with the words the page prints.

    The pure selection decides; this adds the country name, the planning
    sentence the report already generates for the row, and the multiple of
    the usual level, read off the same row.
    """
    by_qid = {str(r.get("question_id")): r for r in rows}
    out = []
    for entry in selection.select_hazard_highlights(rows):
        row = by_qid.get(str(entry.get("question_id"))) or {}
        item = dict(entry)
        if row:
            item["country_name"] = row.get("country_name") or names.country_name(row.get("iso3"))
            item["planning_sentence"] = panels.planning_sentence(row) or None
            # As the dashboard's country outlook: range forecasts only, and
            # only over a usual level of at least one, or the ratio is a
            # division by almost nothing.
            base = row.get("eiv_baserate")
            item["usual_level_ratio"] = (
                row.get("ev_multiple")
                if str(row.get("score_family") or "") != "binary"
                and base is not None and base >= 1 else None
            )
            item["peak_month"] = row.get("peak_month") or None
        out.append(item)
    return out


def _watchlist(rows: list[dict[str, Any]], cap: int) -> list[dict[str, Any]]:
    """The watchlist, by hazard, largest movement first within each, capped
    PER HAZARD.

    Each line carries a figure: a list of names with no number attached tells
    a reader nothing about which of them to look at. The cap is per hazard
    (Dec 2026) because a single cap over the run let one hazard's lines push
    another's off the list, and movements in deaths and in people are not on
    one scale to rank against each other anyway.
    """
    picked = [r for r in rows if r.get("gate") == gating.GATE_WATCHLIST]
    by_hazard: dict[str, list[dict[str, Any]]] = {}
    for r in picked:
        by_hazard.setdefault(str(r.get("hazard_code") or "").upper(), []).append(r)
    kept: list[dict[str, Any]] = []
    for hz in sorted(by_hazard):
        group = sorted(by_hazard[hz], key=gating.movement_rank_key)
        kept.extend(group[:max(0, int(cap))])
    out: list[dict[str, Any]] = []
    for row in kept:
        movement = row.get("material_movement")
        out.append({
            "country": row.get("country_name") or row.get("iso3"),
            "hazard": row.get("hazard_name") or row.get("hazard_code"),
            "metric": row.get("metric_name") or row.get("metric"),
            "movement": (
                panels.humanise_count(movement, str(row.get("metric") or ""))
                if isinstance(movement, (int, float)) else None
            ),
        })
    return out


def evidence_text(pack: Pack) -> str:
    """Everything the pack actually carried, as one lowercase haystack.

    The proper-noun guard tests the report's names against this. It has to be
    the whole pack rather than a curated slice: a name the model read in a
    grounding snippet is supported, and a guard that only looked at the
    attention index would fail every legitimate mention.
    """
    parts: list[str] = []
    for name, text in pack.files.items():
        if name.endswith((".csv", ".json", ".md")):
            parts.append(text)
    for record in pack.records.values():
        try:
            parts.append(json.dumps(record, default=str))
        except (TypeError, ValueError):  # pragma: no cover - defensive
            continue
    return "\n".join(parts).lower()


def _as_float(value: Any) -> float | None:
    try:
        return float(value) if value not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _as_floats(value: Any) -> list[float]:
    if isinstance(value, list):
        return [float(v) for v in value if v is not None]
    if not value:
        return []
    try:
        return [float(v) for v in json.loads(value) if v is not None]
    except (TypeError, ValueError):
        return []


def pack_identity(pack: Pack) -> dict[str, dict[str, str]]:
    """{question_id: {iso3, hazard_code, metric}} straight from the pack.

    These are facts about a question, not judgements, so the model's copy of
    them is repaired rather than trusted: a mis-copied hazard_code printed
    "Mali, fatalities: deaths" in a published report.
    """
    out: dict[str, dict[str, str]] = {}
    for row in pack.attention_rows:
        qid = str(row.get("question_id") or "")
        if not qid:
            continue
        fields = {
            name: str(row.get(name) or "")
            for name in ("iso3", "hazard_code", "metric")
        }
        if all(fields.values()):
            out[qid] = fields
    return out


def decision_blocks(pack: Pack) -> dict[str, dict[str, Any]]:
    """{question_id: the derived decision block} from decision_calendar.json.

    The dates are arithmetic over the peak horizon; the model supplies only
    the action. Returned so the runner can overwrite whatever month the model
    wrote, the same repair contract as the identity fields.
    """
    calendar = _json_file(pack, "decision_calendar.json")
    out: dict[str, dict[str, Any]] = {}
    for row in calendar.get("rows") or []:
        qid = str(row.get("question_id") or "")
        deadline = row.get("deadline_month")
        if qid and deadline:
            out[qid] = {"deadline_month": deadline, "basis": "peak_horizon"}
    return out


def pack_categories(pack: Pack) -> dict[str, tuple[str | None, str | None]]:
    """{question_id: (category, hazard_family)} for the rows the pack put in a
    section. The validator holds the report to exactly this list."""
    out: dict[str, tuple[str | None, str | None]] = {}
    for row in pack.attention_rows:
        qid = str(row.get("question_id") or "")
        category = str(row.get("category") or "") or None
        if not qid or not category:
            continue
        out[qid] = (category, str(row.get("hazard_family") or "") or None)
    return out


# ---------------------------------------------------------------------------
# Figures — the values {{fig:...}} placeholders resolve against
# ---------------------------------------------------------------------------

# Every key here must be a column the attention index actually carries, and
# every {{fig:...}} key the templates instruct the model to use must be here.
# test_template_figure_keys_are_all_produced pins the second half: a template
# naming a key nothing produces renders [figure unavailable] in the report and
# fails the referential check, which is how ev_multiple shipped broken.
_ATTENTION_FIG_KEYS = (
    "js_vs_baserate", "log_ev_ratio", "ev_multiple",
    "eiv_nominal", "eiv_per_100k",
    # v3: the ordering, and the two figures a planner acts on.
    "excess_nominal", "excess_per_100k", "baserate_n_obs",
    "p50_peak", "p90_peak", "p_zero_peak", "peak_month",
    "rc_level", "rc_score", "triage_score", "attention_rank",
    "baserate_source",
    # v4: the movement the gate tested. The entry is asked to lead with what
    # MOVED, so it needs a placeholder for it — describing it only in words
    # would leave the one sentence that audits the gate unable to carry its
    # own number.
    "material_movement", "delta_p50", "delta_p90",
)


def _preferred_grid(record: dict[str, Any], row: dict[str, Any] | None = None) -> dict[str, Any] | None:
    grids = record.get("ensemble") or {}
    meta = row or record.get("question") or record
    try:
        # names.AGGREGATE_PREFERENCE with a primary-map override first
        # (pythia/primary_aggregate.py).
        from pythia import primary_aggregate as _pa

        name = _pa.choose(meta.get("hazard_code"), meta.get("metric"), meta.get("track"), grids,
                          base=names.AGGREGATE_PREFERENCE)
        if name:
            return grids[name]
    except Exception:  # noqa: BLE001
        pass
    for pref in names.AGGREGATE_PREFERENCE:
        if pref in grids:
            return grids[pref]
    return next(iter(grids.values()), None)


def _mean_vector(grid: dict[str, Any]) -> list[float] | None:
    months = (grid or {}).get("months") or {}
    if not months:
        return None
    k = 0
    for buckets in months.values():
        k = max(k, max((int(b) for b in buckets), default=0))
    if k < 2:
        return None
    acc = [0.0] * k
    n = 0
    for buckets in months.values():
        vec = [float(buckets.get(str(i + 1), 0.0) or 0.0) for i in range(k)]
        total = sum(vec)
        if total <= 0:
            continue
        for i, v in enumerate(vec):
            acc[i] += v / total
        n += 1
    if n == 0:
        return None
    return [v / n for v in acc]


def question_figures(pack: Pack) -> dict[str, dict[str, Any]]:
    """{question_id: {figure key: raw value}} for the current-run pack."""
    figures: dict[str, dict[str, Any]] = {}
    for row in pack.attention_rows:
        qid = str(row.get("question_id") or "")
        if not qid:
            continue
        figs: dict[str, Any] = {}
        # The metric decides the UNIT on every count. Carried here rather than
        # guessed at in the formatter, which printed "people" on a fatalities
        # question and gave a published report "+5 people more deaths".
        metric = str(row.get("metric") or "")
        if metric:
            figs[render.METRIC_KEY] = metric
        for key in _ATTENTION_FIG_KEYS:
            value = row.get(key)
            if value not in (None, ""):
                figs[key] = value
        record = pack.records.get(qid) or {}
        grid = _preferred_grid(record, row)
        vec = _mean_vector(grid) if grid else None
        if vec:
            if str(row.get("score_family") or "") == "binary":
                figs["p_event_mean"] = vec[0]
            else:
                labels = record.get("bucket_labels") or {}
                modal = max(range(len(vec)), key=lambda i: vec[i])
                figs["modal_bucket_label"] = labels.get(str(modal + 1), str(modal + 1))
                figs["p_modal_bucket"] = vec[modal]
                figs["p_top_two_buckets"] = sum(sorted(vec, reverse=True)[:2])
        figures[qid] = figs
    return figures


def _weighted_skill(rows: list[dict[str, Any]], family: str) -> dict[str, float]:
    """Sample-weighted mean brier + skill for the preferred aggregate."""
    out: dict[str, float] = {}
    # A primary-map override (pythia/primary_aggregate.py) replaces the model
    # for its own (hazard, metric, track) rows; with none in force this is
    # the order it always was.
    try:
        from pythia import primary_aggregate as _pa

        _ov = _pa.overrides()
        _chain = _pa.default_chain()
    except Exception:  # noqa: BLE001
        _ov, _chain = {}, ("ensemble_mean_v2", "ensemble_bayesmc_v2", "track2_flash")

    def _override_for(r: dict[str, Any]) -> str | None:
        if not _ov:
            return None
        try:
            t = int(float(r.get("track"))) if r.get("track") not in (None, "") else None
        except (TypeError, ValueError):
            t = None
        return _ov.get((str(r.get("hazard_code") or "").upper(), str(r.get("metric") or "").upper(), t))

    for model in _chain:
        pool = [
            r for r in rows
            if (r.get("model_name") == (_override_for(r) or model)) and r.get("score_type") == "brier"
            and r.get("score_family") == family and r.get("mean_value") not in (None, "")
        ]
        if not pool:
            continue
        n = sum(int(float(r.get("n_samples") or 0)) for r in pool)
        if n <= 0:
            continue
        out[f"mean_brier_{family}"] = sum(
            float(r["mean_value"]) * int(float(r.get("n_samples") or 0)) for r in pool
        ) / n
        skill_pool = [r for r in pool if r.get("skill_vs_climatology") not in (None, "")]
        sn = sum(int(float(r.get("n_samples") or 0)) for r in skill_pool)
        if sn > 0:
            out[f"skill_brier_{family}"] = sum(
                float(r["skill_vs_climatology"]) * int(float(r.get("n_samples") or 0))
                for r in skill_pool
            ) / sn
        clim = [
            r for r in rows
            if r.get("model_name") == "__ext_climatology"
            and r.get("score_type") == "brier" and r.get("score_family") == family
            and r.get("mean_value") not in (None, "")
        ]
        cn = sum(int(float(r.get("n_samples") or 0)) for r in clim)
        if cn > 0:
            out[f"climatology_brier_{family}"] = sum(
                float(r["mean_value"]) * int(float(r.get("n_samples") or 0)) for r in clim
            ) / cn
        break  # first preferred model with data wins
    return out


# Run-level figure keys (they belong to the run, not to a question). Same
# contract as _ATTENTION_FIG_KEYS: a template may only name keys listed here.
_RUN_SUMMARY_KEYS = (
    "countries_scanned",
    "countries_with_questions",
    "countries_track1",
    "countries_track2",
    "countries_track2_only",
    "n_questions",
    "n_above_base_rate",
    "n_below_base_rate",
)


def run_summary_figures(pack: Pack) -> dict[str, Any]:
    """Scan-scope counts for the report's opening paragraph.

    These are GLOBAL figures (they belong to the run, not to a question), so
    the model cites them the same way it cites anything else: by placeholder.
    It never counts rows itself.
    """
    manifest = pack.manifest or {}
    summary = manifest.get("run_summary") or {}
    out: dict[str, Any] = {}
    for key in _RUN_SUMMARY_KEYS:
        value = summary.get(key)
        if value is not None:
            out[key] = value
    return out


def question_distributions(pack: Pack) -> dict[str, dict[str, Any]]:
    """{question_id: {"spd": [...], "bucket_labels": {...}, "binary": bool}}.

    Reuses _preferred_grid/_mean_vector, the same pair question_figures uses,
    so the chart and the modal-bucket figure printed beside it are computed
    from one aggregation rather than two that can drift.

    Charts are drawn from THIS, never from model output: the schema forbids
    extra properties on an entry, and a picture built from prose could
    disagree with the numbers next to it.
    """
    out: dict[str, dict[str, Any]] = {}
    for row in pack.attention_rows:
        qid = str(row.get("question_id") or "")
        if not qid:
            continue
        record = pack.records.get(qid) or {}
        grid = _preferred_grid(record, row)
        vec = _mean_vector(grid) if grid else None
        if not vec:
            continue
        out[qid] = {
            "spd": vec,
            "bucket_labels": record.get("bucket_labels"),
            "binary": str(row.get("score_family") or "") == "binary",
        }
    return out


# Performance figure keys (scored pack only). Derived from the family loop in
# _weighted_skill so the declaration cannot drift from what it emits.
_PERFORMANCE_FAMILIES = ("spd", "binary")
_PERFORMANCE_KEYS = tuple(
    f"{stem}_{family}"
    for family in _PERFORMANCE_FAMILIES
    for stem in ("mean_brier", "skill_brier", "climatology_brier")
) + ("n_scored_questions",)


def performance_figures(pack: Pack) -> dict[str, Any]:
    """Pack-level figures for the performance prose (scored pack only)."""
    figs: dict[str, Any] = {}
    for family in _PERFORMANCE_FAMILIES:
        figs.update(_weighted_skill(pack.rollups, family))
    n = pack.manifest.get("n_scored_questions")
    if n is not None:
        figs["n_scored_questions"] = n
    return figs


# ---------------------------------------------------------------------------
# Model-input assembly under the token budget
# ---------------------------------------------------------------------------


def _section(title: str, text: str) -> str:
    return f"\n\n===== {title} =====\n\n{text.strip()}\n"


def _cut_to_fit(text: str, max_tokens: int, estimate_tokens) -> str:
    """The leading lines of ``text`` that fit ``max_tokens`` ("" for none).

    Whole lines only: half a CSV row or half a sentence reads as a fact.
    """
    if max_tokens <= 0:
        return ""
    lines = text.strip().split("\n")
    lo, hi = 0, len(lines)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if estimate_tokens("\n".join(lines[:mid])) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1
    return "\n".join(lines[:lo])


#: Kept free, once anything is cut, for the notice that says what was.
_NOTICE_TOKENS = 300


def _fit_sections(
    sections: list[tuple[str, str, int]], budget_tokens: int, estimate_tokens
) -> tuple[list[str], list[dict[str, Any]]]:
    """Render the fixed sections under the budget; returns (texts, what was cut).

    Each section is (title, text, rank); the highest rank is cut first, from
    its tail. Rank 0 is never cut: without the manifest and the figures there
    is no report to write.
    """
    rendered = {i: _section(t, x) for i, (t, x, _) in enumerate(sections)}
    used = sum(estimate_tokens(x) for x in rendered.values())
    cut: list[dict[str, Any]] = []
    if used > budget_tokens:
        budget_tokens -= _NOTICE_TOKENS
    for i in sorted(rendered, key=lambda j: -sections[j][2]):
        if used <= budget_tokens or sections[i][2] <= 0:
            break
        title, text, _ = sections[i]
        had = estimate_tokens(rendered[i])
        room = had - (used - budget_tokens) - estimate_tokens(_section(title, ""))
        kept = _cut_to_fit(text, room, estimate_tokens)
        n_all, n_kept = len(text.strip().split("\n")), len(kept.split("\n")) if kept else 0
        rendered[i] = _section(title, kept) if kept else ""
        used += (estimate_tokens(rendered[i]) if kept else 0) - had
        cut.append({"section": title, "lines_kept": n_kept, "lines_total": n_all})
    return [rendered[i] for i in range(len(sections)) if rendered[i]], cut


#: Per-member fields the report's model is not sent. Each member's row carries
#: a full copy of the prompt it was sent, about 28,000 characters, so one
#: conflict record of 13 December 2026 held the same prompt six times and
#: pushed other entries' records out of a limit that worked.
_MEMBER_FIELDS_LEFT_OUT = ("sent_prompt_override",)


def _record_for_input(record: Any) -> tuple[Any, bool]:
    """(the record without the member prompt copies, whether any was removed)."""
    members = record.get("members") if isinstance(record, dict) else None
    if not isinstance(members, list):
        return record, False
    if not any(isinstance(m, dict) and m.get(f) for m in members for f in _MEMBER_FIELDS_LEFT_OUT):
        return record, False
    slim = [
        {k: v for k, v in m.items() if k not in _MEMBER_FIELDS_LEFT_OUT}
        if isinstance(m, dict) else m
        for m in members
    ]
    return {**record, "members": slim}, True


def assemble_input_text(
    pack: Pack,
    *,
    budget_tokens: int,
    estimate_tokens,
) -> tuple[str, dict[str, Any]]:
    """The pack rendered as one model-input string, under the budget.

    The budget covers every section. For a scored pack the least important
    section is cut from its tail until the rest fits. For a current-run pack
    question records are appended in report order until the budget is spent,
    after fixed sections that may take at most half of it. Whatever is left
    out is named in the prompt and in the returned stats, never silent.
    """
    # (title, text, rank): the highest rank is given up first.
    sections: list[tuple[str, str, int]] = [
        ("MANIFEST", json.dumps(pack.manifest, indent=1, default=str), 0),
    ]
    if "ANALYST_GUIDE.md" in pack.files:
        sections.append(("ANALYST GUIDE", pack.files["ANALYST_GUIDE.md"], 2))

    if pack.kind == "current":
        for name, title, rank in (
            ("attention_index.csv", "ATTENTION INDEX (csv)", 1),
            ("deltas.json", "DELTAS VS PREVIOUS RUN (incl. persistence)", 3),
            ("blind_spots.json", "BLIND SPOTS", 3),
            ("decision_calendar.json", "DECISION CALENDAR (deadlines are derived)", 1),
            ("sibyl.json", "SECOND READER (Sibyl)", 4),
            ("sector_comparison.json", "SECTOR COMPARISON (ACAPS)", 6),
            ("performance_outlook.json", "WHAT RESOLVES, AND WHEN", 5),
        ):
            if name in pack.files:
                sections.append((title, pack.files[name], rank))
    else:
        from interpreter import scored_input

        if "digest.md" in pack.files:
            sections.append(("DIGEST", pack.files["digest.md"], 1))
        if pack.rollups:
            sections.append(("ROLLUPS SUMMARY incl. skill (csv)",
                             scored_input.rollup_section(pack.rollups), 4))
        if "questions_index.csv" in pack.files:
            sections.append(("QUESTIONS INDEX (csv)",
                             scored_input.index_section(pack.files["questions_index.csv"]), 5))
        for name, title, rank in (
            ("calibration_advice.md", "CALIBRATION ADVICE", 6),
            ("briefing/02_case_studies.md", "CASE STUDIES", 3),
        ):
            if name in pack.files:
                sections.append((title, pack.files[name], rank))
        perf = performance_figures(pack)
        if perf:
            sections.append((
                "PERFORMANCE FIGURES (placeholder keys for prose)",
                json.dumps(perf, indent=1, default=str), 0,
            ))

    has_records = pack.kind == "current" and bool(pack.records)
    parts, sections_cut = _fit_sections(
        sections, budget_tokens // 2 if has_records else budget_tokens, estimate_tokens,
    )
    if sections_cut:
        parts.append(_section("SECTION TRUNCATION NOTICE", (
            "These sections were cut from their end to fit the token budget: "
            + "; ".join(
                f"{c['section']} ({c['lines_kept']} of {c['lines_total']} lines kept)"
                for c in sections_cut
            )
            + ". Do not describe what you cannot see as absent."
        )))
    used = sum(estimate_tokens(p) for p in parts)
    kept: list[str] = []
    truncated: list[str] = []

    if pack.kind == "current":
        # Report order, not attention order. The rows the pack put in a
        # section are the ones the report is required to cover, so they are
        # the last thing a tight budget gives up. Ordering by attention rank
        # here would drop a categorised record in favour of a question the
        # report never mentions.
        categorised = [
            str(r.get("question_id") or "")
            for r in selection.selected_rows(pack.attention_rows)
            if str(r.get("question_id") or "") in pack.records
        ]
        seen = set(categorised)
        ordered = categorised + [
            str(r.get("question_id") or "")
            for r in pack.attention_rows
            if str(r.get("question_id") or "") in pack.records
            and str(r.get("question_id") or "") not in seen
        ]
        prompts_left_out = False
        for qid in ordered:
            if truncated:
                truncated.append(qid)
                continue
            record, slimmed = _record_for_input(pack.records[qid])
            prompts_left_out = prompts_left_out or slimmed
            text = _section(
                f"QUESTION RECORD {qid}",
                # Compact: the indentation alone was an eighth of the records.
                json.dumps(record, separators=(",", ":"),
                           ensure_ascii=False, default=str),
            )
            tokens = estimate_tokens(text)
            if kept and used + tokens > budget_tokens:
                truncated.append(qid)
                continue
            parts.append(text)
            used += tokens
            kept.append(qid)
        if prompts_left_out:
            parts.append(_section("LEFT OUT OF THE RECORDS", (
                "Each member's own copy of the prompt it was sent "
                "(sent_prompt_override). The record's spd_prompt shows that prompt."
            )))
        if truncated:
            dropped_covered = [q for q in truncated if q in seen]
            notice = (
                "The following question records were omitted for the token "
                "budget (their attention_index rows above still describe "
                f"them): {', '.join(truncated)}"
            )
            if dropped_covered:
                # The model must not invent detail for a section entry whose
                # record it cannot see. Say so, by name, in the prompt.
                notice += (
                    "\n\nSome of these carry a category, so the report is "
                    "expected to cover them: "
                    f"{', '.join(dropped_covered)}. Write those entries from "
                    "their attention_index row alone. Do not invent evidence "
                    "or detail you cannot see."
                )
            parts.append(_section("TRUNCATION NOTICE", notice))

    stats = {
        "input_tokens_estimate": used,
        "budget_tokens": budget_tokens,
        "records_kept": kept,
        "records_truncated": truncated,
        "sections_cut": sections_cut,
        "section_tokens": {
            title: estimate_tokens(_section(title, text)) for title, text, _ in sections
        },
    }
    return "".join(parts), stats
