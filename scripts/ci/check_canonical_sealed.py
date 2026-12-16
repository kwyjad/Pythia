# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Is the newest canonical DB artifact sealed? Run by the Cron Watchdog.

Artifacts of a public repository can be downloaded by any signed-in GitHub
user, and the canonical DB holds licensed rows the public release leaves
out, so it is uploaded sealed (``.github/actions/upload-canonical-db``).
A sealed upload leaves a small ``pythia-resolver-db-sealed`` marker artifact
in the same run; a plain one (no ``CANONICAL_DB_KEY``) does not. This reads
the newest unexpired ``pythia-resolver-db`` artifact made by this
repository's ``main`` and looks for the marker beside it.

"plain" is a ``::warning`` and never fails the watchdog: the transition
uploads plain until the secret exists. Stdlib and ``gh`` only. An Actions
API that cannot be read is a warning too; the freshness job beside this one
already fails loud on an unreadable API.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Any, Callable, Mapping, Optional

ARTIFACT = "pythia-resolver-db"
MARKER = ARTIFACT + "-sealed"


def _gh_api(path: str) -> Any:
    out = subprocess.run(["gh", "api", path], capture_output=True, text=True, check=True)
    return json.loads(out.stdout or "{}")


def newest_canonical(api: Callable[[str], Any], repo: str) -> Optional[Mapping[str, Any]]:
    listing = api(f"repos/{repo}/actions/artifacts?name={ARTIFACT}&per_page=50") or {}
    repo_id = None
    try:
        repo_id = (api(f"repos/{repo}") or {}).get("id")
    except Exception:  # noqa: BLE001 - the branch check below still applies
        repo_id = None
    best = None
    for art in listing.get("artifacts") or []:
        if art.get("name") != ARTIFACT or art.get("expired"):
            continue
        run = art.get("workflow_run") or {}
        if run.get("head_branch") not in (None, "main"):
            continue
        if repo_id is not None and run.get("head_repository_id") not in (None, repo_id):
            continue
        if best is None or str(art.get("created_at")) > str(best.get("created_at")):
            best = art
    return best


def verdict(api: Callable[[str], Any], repo: str) -> tuple[str, str]:
    """Return (state, message); state is sealed, plain, none or unknown."""

    try:
        art = newest_canonical(api, repo)
    except Exception as exc:  # noqa: BLE001
        return "unknown", f"could not list the canonical artifacts: {exc}"
    if art is None:
        return "none", "no unexpired canonical DB artifact on main"
    run_id = (art.get("workflow_run") or {}).get("id")
    try:
        names = {a.get("name") for a in (api(
            f"repos/{repo}/actions/runs/{run_id}/artifacts?per_page=100") or {}
        ).get("artifacts") or []}
    except Exception as exc:  # noqa: BLE001
        return "unknown", f"could not list the artifacts of run {run_id}: {exc}"
    where = f"run {run_id} ({art.get('created_at')})"
    if MARKER in names:
        return "sealed", f"the newest canonical DB artifact is sealed: {where}"
    return "plain", (
        f"the newest canonical DB artifact is PLAIN: {where}. Any signed-in "
        "GitHub user can download it. Set the CANONICAL_DB_KEY secret "
        "(docs/SECRETS.md) so producers seal it."
    )


def main(argv: Optional[list[str]] = None, api: Callable[[str], Any] = _gh_api) -> int:
    repo = os.environ.get("GITHUB_REPOSITORY", "kwyjad/Pythia")
    state, msg = verdict(api, repo)
    if state == "sealed":
        print(msg)
    elif state == "plain":
        print(f"::warning title=Canonical DB not encrypted::{msg}")
    else:
        print(f"::warning title=Canonical DB seal unknown::{msg}")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(f"#### Canonical DB artifact: {state}\n\n{msg}\n\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
