# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""The second flood and cyclone triage wording: beside the first, then live.

The first wording gives 0.50 or more only where a flood or storm is under way
on the day of the scan. The second scores the forecast window
(``hs_triage_prompts.SEASONAL_ANCHORS_VERSION``). ``mode`` says which side a
run is on, from two date gates (``pythia/triage_settings.py``):

* ``off``     the first wording alone.
* ``shadow``  the first wording decides; the second is asked on the same
  inputs, same model, and stored in ``hs_triage_shadow``. Nothing reads it.
* ``live``    the second wording decides. Reached only past the live gate AND
  when a production shadow answered well enough (``ready``); otherwise the run
  stays in shadow and says why. Nobody has to throw the switch, and a wording
  that breaks, or that would flood the question list, never goes live.

Shadow calls are their own non-blocking batch family, so no stage waits on
them; whatever has not finished by the last stage is cancelled and recorded.
They never fall back to a synchronous call. A run outside the staged pipeline
makes none. Every public function catches its own errors.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import date, datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

from pythia import triage_settings

logger = logging.getLogger(__name__)

FAMILY = "hs_triage_shadow"
TABLE = "hs_triage_shadow"
CALL_TYPE = "triage_shadow"
HAZARDS = ("FL", "TC")
PASS_IDX = 1

#: What a shadow run must show before the wording goes live.
MIN_ANSWERS = 40
MIN_ANSWERED_SHARE = 0.9
#: More than this share at 0.50 or above would swamp the question list: 128
#: flood and cyclone pairs were triaged in December 2026 and 12% were asked.
MAX_PRIORITY_SHARE = 0.5
PRIORITY = 0.5

_MODE: Dict[str, str] = {}


def ready(con: Any) -> Tuple[bool, str]:
    """Whether the newest production shadow is good enough to go live, and why."""
    try:
        run = con.execute(
            f"SELECT MAX(hs_run_id) FROM {TABLE} WHERE NOT COALESCE(is_test, FALSE)").fetchone()[0]
        if not run:
            return False, "no production shadow has been stored"
        total, ok, high = con.execute(
            f"SELECT COUNT(*), COUNT(*) FILTER (status = 'ok'), "
            f"COUNT(*) FILTER (status = 'ok' AND triage_score >= ?) FROM {TABLE} WHERE hs_run_id = ?",
            [PRIORITY, run]).fetchone()
    except Exception as exc:  # noqa: BLE001
        return False, f"the shadow could not be read ({type(exc).__name__})"
    if ok < MIN_ANSWERS:
        return False, f"{ok} answers in {run}, fewer than {MIN_ANSWERS}"
    if ok < MIN_ANSWERED_SHARE * total:
        return False, f"{ok} of {total} shadow calls answered in {run}"
    if high > MAX_PRIORITY_SHARE * ok:
        return False, f"{high} of {ok} scored {PRIORITY:.2f} or more in {run}: too many to ask"
    return True, f"{ok} of {total} answered in {run}, {high} at {PRIORITY:.2f} or more"


def mode(hazard_code: str, today: Optional[date] = None) -> str:
    """``off`` | ``shadow`` | ``live`` for this run. Decided once per process."""
    if (hazard_code or "").upper() not in HAZARDS:
        return "off"
    window = triage_settings.current_window(today)
    if not (triage_settings.reached("seasonal_anchors_shadow_from", window)
            or triage_settings.reached("seasonal_anchors_live_from", window)):
        return "off"
    if window not in _MODE:
        out = "shadow"
        if triage_settings.reached("seasonal_anchors_live_from", window):
            try:
                from pythia.db.schema import connect

                con = connect(read_only=True)
                try:
                    good, why = ready(con)
                finally:
                    con.close()
            except Exception as exc:  # noqa: BLE001
                good, why = False, f"{type(exc).__name__}"
            out = "live" if good else "shadow"
            print(f"Flood and cyclone triage wording: {out} ({why})", flush=True)
            if not good:
                print(f"::warning title=New flood and cyclone wording held back::{why}", flush=True)
        _MODE[window] = out
    return _MODE[window]


def reset() -> None:
    _MODE.clear()


def window_context(iso3: str, hazard_code: str, today: Optional[date] = None) -> str:
    """The FORECAST WINDOW block the second wording scores against."""
    from pythia.tools import standing_crisis as sc

    window = triage_settings.current_window(today)
    months = [date(int(m[:4]), int(m[5:7]), 1).strftime("%B %Y") for m in (window, sc._add(window, 5))]
    line = "could not be read. This is not a zero."
    try:
        from pythia.db.schema import connect

        con = connect(read_only=True)
        try:
            past = sc.season_alert_years(con, window, hazard_code.upper())
        finally:
            con.close()
        if not past["reason"]:
            n = past["years"].get(iso3.upper(), 0)
            line = f"an Orange or Red alert in these same six months in {n} of the last {past['covered']} years."
        else:
            line = f"unavailable ({past['reason']}). This is not a zero."
    except Exception as exc:  # noqa: BLE001
        logger.warning("past alerts unread for %s %s: %s", iso3, hazard_code, exc)
    return f"FORECAST WINDOW: {months[0]} to {months[1]}.\nPAST ALERTS (GDACS): {line}"


# --- Storage ------------------------------------------------------------------


def ensure_table(con: Any) -> None:
    con.execute(f"""
        CREATE TABLE IF NOT EXISTS {TABLE} (
            hs_run_id TEXT,
            iso3 TEXT,
            hazard_code TEXT,
            prompt_version TEXT,
            model_id TEXT,
            status TEXT,
            triage_score DOUBLE,
            drivers_json TEXT,
            confidence_note TEXT,
            error_text TEXT,
            cost_usd DOUBLE,
            is_test BOOLEAN DEFAULT FALSE,
            created_at TIMESTAMP,
            PRIMARY KEY (hs_run_id, iso3, hazard_code)
        )""")


def _write(con: Any, *, run_id: str, iso3: str, hazard_code: str, model_id: str, status: str,
           parsed: Optional[Dict[str, Any]] = None, error: str = "", cost: float = 0.0) -> None:
    from horizon_scanner.hs_triage_prompts import SEASONAL_ANCHORS_VERSION
    from pythia.secret_scrub import scrub_text
    from pythia.test_mode import is_test_mode

    p = parsed or {}
    con.execute(f"DELETE FROM {TABLE} WHERE hs_run_id = ? AND iso3 = ? AND hazard_code = ?",
                [run_id, iso3, hazard_code])
    con.execute(
        f"INSERT INTO {TABLE} (hs_run_id, iso3, hazard_code, prompt_version, model_id, status, "
        "triage_score, drivers_json, confidence_note, error_text, cost_usd, is_test, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [run_id, iso3, hazard_code, SEASONAL_ANCHORS_VERSION, model_id, status, p.get("score"),
         json.dumps(p.get("drivers") or [], ensure_ascii=False, default=str),
         p.get("confidence_note") or None, (scrub_text(error)[:300] if error else None), cost,
         is_test_mode(), datetime.now(timezone.utc).replace(tzinfo=None)])


# --- Submit and collect ---------------------------------------------------------


def enqueue(build_prompt: Callable[[], str], *, run_id: str, iso3: str, hazard_code: str, spec: Any) -> None:
    """Queue one shadow call for the family's own batch. Never raises."""
    try:
        from horizon_scanner import hs_batch

        hs_batch.enqueue_hazard_call(FAMILY, build_prompt(), spec=spec, iso3=iso3,
                                     hazard_code=hazard_code, pass_idx=PASS_IDX, temperature=0.0)
    except Exception as exc:  # noqa: BLE001
        logger.warning("triage shadow not queued for %s %s: %s", iso3, hazard_code, exc)


def submit(run_id: str, stage_name: str) -> None:
    """Submit whatever was queued. Never raises."""
    try:
        if mode("FL") != "shadow":
            return
        from horizon_scanner import hs_batch

        created = hs_batch.submit_family(FAMILY, run_id=run_id, stage_name=stage_name)
        print(f"[triage_shadow] submitted {len(created)} batch(es) (non-blocking)", flush=True)
    except Exception as exc:  # noqa: BLE001
        logger.warning("triage shadow submit failed: %s", exc)


def _record(con: Any, run_id: str, iso3: str, hazard_code: str, provider: str, model_id: str,
            hit: Dict[str, Any]) -> str:
    from forecaster.providers import ModelSpec, estimate_cost_usd
    from horizon_scanner._utils import parse_json_response
    from horizon_scanner.llm_logging import log_hs_llm_call
    from horizon_scanner.triage import _build_single_triage_pass

    usage = {**(hit.get("usage") or {}), "service_tier": "batch"}
    if not usage.get("cost_usd"):
        usage["cost_usd"] = estimate_cost_usd(model_id, usage)
    text, error = hit.get("text") or "", ""
    parsed: Dict[str, Any] = {}
    if hit.get("status") != "succeeded":
        status, error = "error", str(hit.get("error") or "batch item errored")
    else:
        try:
            parsed = _build_single_triage_pass(parse_json_response(text))
            status = "ok" if parsed.get("score_valid") else "parse_error"
        except Exception as exc:  # noqa: BLE001
            status, error = "parse_error", f"{type(exc).__name__}: {exc}"
    log_hs_llm_call(
        hs_run_id=run_id, iso3=iso3, hazard_code=f"triage_{hazard_code}_window_shadow",
        model_spec=ModelSpec(name=model_id, provider=provider, model_id=model_id, active=True,
                             purpose="hs_triage"),
        prompt_text=hit.get("sent_prompt") or "", response_text=text, usage=usage,
        error_text=error or (None if status == "ok" else "no triage_score in the answer"),
        call_type=CALL_TYPE, is_shadow=True)
    _write(con, run_id=run_id, iso3=iso3, hazard_code=hazard_code, model_id=model_id, status=status,
           parsed=parsed, error=error, cost=float(usage.get("cost_usd") or 0.0))
    return status


def collect(con: Any, pipeline_id: str, run_id: str, *, final: bool = False) -> Dict[str, Any]:
    """Store what has finished; at the last stage cancel the rest. Never raises."""
    from pythia import llm_batch

    report: Dict[str, Any] = {"ok": 0, "failed": 0, "unfinished": 0}
    try:
        rows = con.execute(
            "SELECT iso3, hazard_code, provider, model_id FROM llm_batch_requests "
            "WHERE family = ? AND pipeline_id = ?", [FAMILY, pipeline_id]).fetchall()
        if not rows:
            return report
        ensure_table(con)
        for b in llm_batch.pending_batches(con, pipeline_id):
            if b.get("family") != FAMILY:
                continue
            try:
                state = llm_batch.poll_batch(con, b["batch_id"])
                if state is not None and (state.state == "ended" or state.terminal):
                    llm_batch.collect_batch(con, b["batch_id"])
                    continue
            except Exception as exc:  # noqa: BLE001
                logger.warning("triage shadow poll failed for %s: %s", b["batch_id"], exc)
            if final:
                try:
                    llm_batch._adapter(b["provider"]).cancel(b["provider_batch_id"])
                except Exception:  # noqa: BLE001
                    pass
                con.execute("UPDATE llm_batches SET status = 'canceled' WHERE batch_id = ?", [b["batch_id"]])
        done = {(r[0], r[1]) for r in con.execute(
            f"SELECT iso3, hazard_code FROM {TABLE} WHERE hs_run_id = ?", [run_id]).fetchall()}
        for iso3, hz, provider, model_id in rows:
            iso3, hz = (iso3 or "").upper(), (hz or "").upper()
            if (iso3, hz) in done:
                continue
            hit = llm_batch.get_result(con, FAMILY, iso3=iso3, hazard_code=hz, pass_idx=PASS_IDX,
                                       pipeline_id=pipeline_id)
            if hit is not None:
                status = _record(con, run_id, iso3, hz, provider, model_id, hit)
                report["ok" if status == "ok" else "failed"] += 1
            elif final:
                _write(con, run_id=run_id, iso3=iso3, hazard_code=hz, model_id=model_id,
                       status="unfinished", error="not finished by the last stage")
                report["unfinished"] += 1
    except Exception as exc:  # noqa: BLE001
        logger.warning("triage shadow collect failed: %s", exc)
        report["error"] = f"{type(exc).__name__}: {exc}"[:300]
    print(f"[triage_shadow] collect (final={final}): {report}", flush=True)
    return report


def main(argv: Optional[List[str]] = None) -> int:
    """CLI for the workflow's last stage. Always exits 0."""
    import argparse

    ap = argparse.ArgumentParser(description="Collect the flood and cyclone triage shadow")
    ap.add_argument("--pipeline-id", required=True)
    ap.add_argument("--hs-run-id", default="")
    ap.add_argument("--final", action="store_true")
    args = ap.parse_args(argv)
    try:
        from horizon_scanner import hs_batch
        from pythia.db.schema import connect, ensure_schema

        con = connect(read_only=False)
        ensure_schema(con)
        run_id = args.hs_run_id or os.getenv("PYTHIA_HS_RUN_ID", "") or (
            hs_batch.resolve_run_id_for_pipeline(args.pipeline_id) or "")
        if run_id:
            collect(con, args.pipeline_id, run_id, final=args.final)
        con.close()
    except Exception as exc:  # noqa: BLE001
        print(f"::warning title=Triage shadow collect failed::{type(exc).__name__}: {exc}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
