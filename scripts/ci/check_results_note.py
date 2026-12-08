# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""A PR that adds or changes a scored experiment must change a results note
(prompt 10b Part E, Dec 2026).

Prompt 10 shipped four parts of scored work (the longer history, early
signals, the nowcast backtest, the scorecard) with no results note: the
numbers lived in PR descriptions and step summaries. This check fails a pull
request that touches the experiments register or a module that scores an
experiment, unless the same PR also changes ``docs/escalation_signals.md`` or
a named results file (``docs/*_results.md``). A pure refactor carries the
label ``no-results-note`` and is let through, with a notice saying so.

Stdlib only; run by ci-lint on every pull request::

    python scripts/ci/check_results_note.py --base origin/main [--labels a,b]
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import subprocess
import sys
from typing import Iterable, List, Optional, Sequence

SKIP_LABEL = "no-results-note"

#: Files whose change means a scored experiment was added or changed.
EXPERIMENT_PATHS = (
    "docs/experiments_register.yml",
    "pythia/tools/escalation_*.py",
    "pythia/tools/early_signals.py",
    "pythia/tools/local_news_signal.py",
    "pythia/tools/nowcast_backtest.py",
    "pythia/tools/conflict_backtest.py",
    "pythia/tools/conflict_scorecard.py",
    "pythia/tools/ref_pool_v2_oos.py",
    "pythia/tools/anchored_pool.py",
    "pythia/tools/hindcast.py",
    "pythia/tools/hindcast_rescore.py",
    "pythia/tools/departure_weight.py",
    "pythia/tools/acled_extended.py",
    "pythia/tools/rc_transition.py",
    "pythia/tools/relative_recalibration.py",
    "pythia/tools/signal_hit_rates.py",
    "pythia/tools/outside_forecasts.py",
    "pythia/tools/ace_routing.py",
    "forecaster/lane_selection.py",
    "forecaster/prompt_variants.py",
    "forecaster/prompt_variants_p10.py",
)

#: Files that count as a results note.
RESULTS_PATHS = (
    "docs/escalation_signals.md",
    "docs/*_results.md",
)


def _match(path: str, patterns: Sequence[str]) -> bool:
    return any(fnmatch.fnmatch(path, p) for p in patterns)


def decide(changed: Iterable[str], labels: Iterable[str] = ()) -> Optional[str]:
    """None when the PR passes; otherwise the failure message (pure)."""
    files = [f.strip() for f in changed if f and f.strip()]
    exp = [f for f in files if _match(f, EXPERIMENT_PATHS)]
    if not exp:
        return None
    if any(_match(f, RESULTS_PATHS) for f in files):
        return None
    if SKIP_LABEL in {str(x).strip() for x in labels}:
        return None
    return ("This PR changes a scored experiment (" + ", ".join(sorted(exp)) + ") and no results note. "
            "Add its results to docs/escalation_signals.md or a docs/*_results.md file, or, for a pure "
            f"refactor, label the PR '{SKIP_LABEL}'.")


def changed_files(base: str) -> List[str]:
    out = subprocess.run(["git", "diff", "--name-only", f"{base}...HEAD"], capture_output=True, text=True,
                         check=True).stdout
    return [line for line in out.splitlines() if line.strip()]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", required=True)
    ap.add_argument("--labels", default=os.getenv("PR_LABELS", ""))
    args = ap.parse_args(argv)
    labels = [x for x in args.labels.split(",") if x.strip()]
    msg = decide(changed_files(args.base), labels)
    if msg:
        print(f"::error title=Results note missing::{msg}")
        return 1
    if SKIP_LABEL in labels:
        print(f"::notice title=Results note skipped::the PR is labelled '{SKIP_LABEL}'.")
    print("results note check: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
