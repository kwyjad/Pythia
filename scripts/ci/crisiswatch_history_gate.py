# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Whether the weekly CrisisWatch history backfill should run (Dec 2026).

The five-year backfill (``crisiswatch_history_backfill.yml``) walks the
Wayback Machine politely and stops when archive.org refuses, so it needs
several runs. This gate decides each week:

* never inside a chain window: not if the run could start or end between the
  10th and the 14th of a month (UTC), when the monthly ingest, its
  resolutions chain and the forecast own the canonical database;
* not once the newest state the backfill left says nothing in the window is
  still askable (``complete``): a scheduled run then disables the workflow,
  so it stops itself, and a person re-enables it if ever needed;
* otherwise, yes.

The state is the newest ``crisiswatch-history-state`` artifact a run of this
repository's ``main`` uploaded. With no state yet (the first run) it proceeds.
Stdlib and ``gh`` only. Always exits 0; the decision is the ``proceed`` and
``disable`` step outputs and a step-summary line.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import zipfile
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

WORKFLOW_FILE = "crisiswatch_history_backfill.yml"
STATE_ARTIFACT = "crisiswatch-history-state"
STATE_FILE = "crisiswatch_history_state.json"
CHAIN_WINDOW_DAYS = range(10, 15)  # the 10th to the 14th inclusive
#: How long a run may take, start to end: the backfill's own job timeout.
RUN_LENGTH = timedelta(minutes=120)


def in_chain_window(when: datetime) -> bool:
    return when.astimezone(timezone.utc).day in CHAIN_WINDOW_DAYS


def decide(*, now: datetime, state: Optional[Dict[str, Any]], event: str,
           force: bool = False) -> Dict[str, Any]:
    """Pure decision. Returns ``{"proceed", "disable", "reason"}``."""
    if in_chain_window(now) or in_chain_window(now + RUN_LENGTH):
        return {"proceed": False, "disable": False,
                "reason": "inside a chain window (the 10th to the 14th, UTC)"}
    if state and state.get("complete") is True and not force:
        return {"proceed": False, "disable": event == "schedule",
                "reason": (f"nothing left to ask for: {state.get('editions_held_in_window')} "
                           f"editions held in the {state.get('window_months')}-month window "
                           f"and none still askable")}
    if state is None:
        return {"proceed": True, "disable": False, "reason": "no state yet: first run"}
    missing = state.get("missing")
    n = len(missing) if isinstance(missing, list) else "unknown"
    return {"proceed": True, "disable": False,
            "reason": f"{n} edition(s) still missing in the window"}


def _gh(args: list[str]) -> Optional[bytes]:
    try:
        return subprocess.run(["gh", *args], capture_output=True, check=True).stdout
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] gh {' '.join(args[:3])} failed: {exc}", file=sys.stderr)
        return None


def read_state(repo: str) -> Optional[Dict[str, Any]]:
    """The newest state artifact of this repository's main, or None."""
    out = _gh(["api", f"repos/{repo}/actions/artifacts?name={STATE_ARTIFACT}&per_page=30"])
    if not out:
        return None
    try:
        arts = json.loads(out).get("artifacts") or []
        repo_id = json.loads(_gh(["api", f"repos/{repo}"]) or b"{}").get("id")
    except ValueError:
        return None
    arts = [a for a in arts if not a.get("expired")
            and (a.get("workflow_run") or {}).get("head_branch") == "main"
            and (a.get("workflow_run") or {}).get("head_repository_id") == repo_id]
    if not arts:
        return None
    arts.sort(key=lambda a: a.get("created_at") or "", reverse=True)
    blob = _gh(["api", f"repos/{repo}/actions/artifacts/{arts[0]['id']}/zip"])
    if not blob:
        return None
    try:
        with zipfile.ZipFile(io.BytesIO(blob)) as zf:
            return json.loads(zf.read(STATE_FILE).decode("utf-8"))
    except (KeyError, ValueError, zipfile.BadZipFile):
        return None


def _write_outputs(decision: Dict[str, Any]) -> None:
    out = os.getenv("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as fh:
            fh.write(f"proceed={'true' if decision['proceed'] else 'false'}\n")
            fh.write(f"disable={'true' if decision['disable'] else 'false'}\n")
    summary = os.getenv("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            verb = "runs" if decision["proceed"] else "skipped"
            fh.write(f"\nCrisisWatch history backfill {verb}: {decision['reason']}.\n")


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", default=os.getenv("GITHUB_REPOSITORY", ""))
    ap.add_argument("--event", default=os.getenv("GITHUB_EVENT_NAME", "workflow_dispatch"))
    ap.add_argument("--force", default=os.getenv("FORCE", "false"))
    args = ap.parse_args(argv)
    force = str(args.force).strip().lower() == "true"
    try:
        state = read_state(args.repo) if args.repo else None
        decision = decide(now=datetime.now(timezone.utc), state=state,
                          event=args.event, force=force)
    except Exception as exc:  # noqa: BLE001 - never fail the gate
        decision = {"proceed": False, "disable": False, "reason": f"gate error: {exc}"}
    print(f"[crisiswatch-history] proceed={decision['proceed']} disable={decision['disable']}: "
          f"{decision['reason']}")
    if decision["disable"]:
        print("::notice title=CrisisWatch history backfill::Nothing left to ask for; "
              "the workflow disables itself.")
    _write_outputs(decision)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
