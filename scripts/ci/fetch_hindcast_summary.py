# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Fetch the newest hindcast summary for the forecaster's lane selection (Dec 2026).

The hindcast workflow writes to a COPY of the canonical DB, so its evidence
reaches the forecast only as the ``hindcast-<run>`` artifact. This script finds
the newest successful Hindcast run that this repository's own triggers
started on ``main`` (never a pull request: a fork can name its branch
``main``), downloads its artifact and leaves ``hindcast_summary.csv`` and
``hindcast_report.json`` in ``--out-dir``. The forecaster loads them into the
canonical table ``hindcast_summary`` (``forecaster/lane_selection.py``), where
they stay after the artifact expires.

A dry-run hindcast (no model called) is skipped: its summary has no rows.
When no artifact can be fetched (expired, or the API refused), the PINNED
copy in ``pythia/data/hindcast_pinned/`` is used instead (run 46430691859,
whose artifact expires on 14 December 2026, the day after the first live
selection), and ``source.json`` says ``"source": "pinned"``; the selection's
diagnostics record which source it read. Always exits 0; with neither, nothing
is written and the selection falls back to the rule for an unrankable hindcast.

    python -m scripts.ci.fetch_hindcast_summary --repo owner/name --out-dir diagnostics/hindcast_latest
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

#: Runs our own triggers start (see scripts/ci/poll_llm_batches.py).
TRUSTED_EVENTS = frozenset({"schedule", "workflow_dispatch", "workflow_run", "push"})
WORKFLOW_FILE = "hindcast.yml"
MAX_RUNS = 30
PINNED_DIR = Path(__file__).resolve().parents[2] / "pythia" / "data" / "hindcast_pinned"


def _gh_json(*args: str) -> Any:
    out = subprocess.run(["gh", *args], check=True, capture_output=True, text=True, timeout=120)
    return json.loads(out.stdout or "null")


def trusted_runs(runs: List[Dict[str, Any]], repo: str) -> List[Dict[str, Any]]:
    """Successful runs on ``main`` started by our own triggers in ``repo``,
    newest first (pure)."""
    keep = [
        r for r in runs or []
        if r.get("event") in TRUSTED_EVENTS
        and r.get("head_branch") == "main"
        and r.get("conclusion") == "success"
        and ((r.get("head_repository") or {}).get("full_name") or repo) == repo
    ]
    return sorted(keep, key=lambda r: str(r.get("created_at") or ""), reverse=True)


def summary_has_rows(path: Path) -> bool:
    try:
        with path.open(encoding="utf-8") as fh:
            return any(True for _ in csv.DictReader(fh))
    except OSError:
        return False


def fetch(repo: str, out_dir: Path) -> Dict[str, Any]:
    runs = (_gh_json("api", f"repos/{repo}/actions/workflows/{WORKFLOW_FILE}/runs?per_page={MAX_RUNS}"
                     "&status=success&branch=main") or {}).get("workflow_runs") or []
    for r in trusted_runs(runs, repo):
        rid = str(r.get("id"))
        name = f"hindcast-{rid}"
        tmp = Path(tempfile.mkdtemp(prefix="hc_"))
        try:
            proc = subprocess.run(["gh", "run", "download", rid, "-R", repo, "-n", name, "-D", str(tmp)],
                                  capture_output=True, text=True, timeout=300)
            if proc.returncode != 0:
                continue
            summ = tmp / "hindcast_summary.csv"
            if not summary_has_rows(summ):
                continue
            out_dir.mkdir(parents=True, exist_ok=True)
            for f in ("hindcast_summary.csv", "hindcast_report.json", "dating_check.csv"):
                if (tmp / f).is_file():
                    shutil.copy(tmp / f, out_dir / f)
            (out_dir / "source.json").write_text(json.dumps({"gh_run_id": rid, "created_at": r.get("created_at"),
                                                             "source": "artifact"}),
                                                 encoding="utf-8")
            return {"found": True, "gh_run_id": rid, "created_at": r.get("created_at")}
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return {"found": False, "reason": "no successful hindcast on main with a non-empty summary"}


def use_pinned(out_dir: Path, pinned: Path = PINNED_DIR) -> Dict[str, Any]:
    """Copy the committed summary into ``out_dir`` (the fallback)."""
    summ = pinned / "hindcast_summary.csv"
    if not summary_has_rows(summ):
        return {"found": False, "reason": f"no pinned summary at {summ}"}
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in ("hindcast_summary.csv", "hindcast_report.json", "source.json"):
        if (pinned / f).is_file():
            shutil.copy(pinned / f, out_dir / f)
    try:
        src = json.loads((pinned / "source.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        src = {}
    return {"found": True, "gh_run_id": src.get("gh_run_id"), "created_at": src.get("created_at"),
            "source": "pinned"}


#: The column the live lane gate reads (lane minus ref_pool_v2 on break
#: months, ``pythia/tools/hindcast_rescore.py``) and its pair count.
GATE_COLUMN = "vs_ref_pool_v2_breaks"
GATE_N_COLUMN = "vs_ref_pool_v2_breaks_n"


def _gate_n(row: Dict[str, Any]) -> int:
    if str(row.get(GATE_COLUMN) or "").strip() in ("", "None"):
        return -1
    try:
        return int(float(row.get(GATE_N_COLUMN) or 0))
    except ValueError:
        return 0


def merge_rows(new_rows: List[Dict[str, Any]], old_rows: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
    """Newest rows, plus the older rows for every (variant, model, track) the
    newest lacks; and where both carry a key, the older row replaces the newest
    when it carries the gate's evidence against ``ref_pool_v2`` on more break
    pairs (a newest run that tested a lane on fewer questions, or was never
    rescored, does not erase the better evidence). Returns the rows and how
    many came from the older summary."""
    old_by = {(r.get("variant"), r.get("model"), str(r.get("track"))): r for r in old_rows}
    out: List[Dict[str, Any]] = []
    taken = 0
    have = set()
    for r in new_rows:
        key = (r.get("variant"), r.get("model"), str(r.get("track")))
        have.add(key)
        o = old_by.get(key)
        if o is not None and _gate_n(o) > _gate_n(r):
            out.append(o)
            taken += 1
        else:
            out.append(r)
    for key, o in old_by.items():
        if key not in have:
            out.append(o)
            taken += 1
    return out, taken


def merge_older(out_dir: Path, older: Path = PINNED_DIR) -> int:
    """Merge the older summary into the newest (``merge_rows``); returns how
    many rows came from the older one. Selection reads one hindcast run, so a
    newest run that tested a few lanes would otherwise leave every other lane
    with no evidence (7 Dec 2026: three lanes tested, nine batch 3 lanes would
    have been excluded)."""
    new_p, old_p = out_dir / "hindcast_summary.csv", older / "hindcast_summary.csv"
    if not (summary_has_rows(new_p) and summary_has_rows(old_p)) or new_p.resolve() == old_p.resolve():
        return 0
    with new_p.open(encoding="utf-8") as fh:
        new_rows = list(csv.DictReader(fh))
    with old_p.open(encoding="utf-8") as fh:
        old_rows = list(csv.DictReader(fh))
    rows, taken = merge_rows(new_rows, old_rows)
    if not taken:
        return 0
    fields = list(new_rows[0].keys()) + [k for k in old_rows[0].keys() if k not in new_rows[0]]
    with new_p.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return taken


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", default=os.getenv("GITHUB_REPOSITORY", ""))
    ap.add_argument("--out-dir", default="diagnostics/hindcast_latest")
    args = ap.parse_args(argv)
    try:
        res = fetch(args.repo, Path(args.out_dir))
    except Exception as exc:  # noqa: BLE001
        res = {"found": False, "reason": f"{type(exc).__name__}: {exc}"}
    if res.get("found") and res.get("source", "artifact") == "artifact":
        try:
            res["rows_added_from_pinned"] = merge_older(Path(args.out_dir))
        except Exception as exc:  # noqa: BLE001
            res["merge_error"] = f"{type(exc).__name__}: {exc}"
    if not res.get("found"):
        why = res.get("reason")
        res = use_pinned(Path(args.out_dir))
        res["artifact_reason"] = why
        if res.get("found"):
            print(f"::notice title=Hindcast summary::no artifact ({why}); using the pinned summary of run "
                  f"{res.get('gh_run_id')}")
    print(json.dumps(res))
    gh_out = os.getenv("GITHUB_OUTPUT")
    if gh_out and res.get("gh_run_id"):
        with open(gh_out, "a", encoding="utf-8") as fh:
            fh.write(f"gh_run_id={res['gh_run_id']}\n")
    if not res.get("found"):
        print(f"::notice title=Hindcast summary::{res.get('reason')}; lane selection falls back")
    return 0


if __name__ == "__main__":
    sys.exit(main())
