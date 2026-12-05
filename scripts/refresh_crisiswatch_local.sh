#!/usr/bin/env bash
# CrisisWatch on the owner's Mac, through the system Chrome.
#
#   bash scripts/refresh_crisiswatch_local.sh                         # this month's edition
#   bash scripts/refresh_crisiswatch_local.sh history 2021-12:2026-10 # past editions (prompt 8 Part F)
#
# History mode reads CrisisWatch's own database pages one month at a time,
# a page every few seconds, skips months already written and stops cleanly
# when refused; run it again to carry on. It commits the files in
# horizon_scanner/data/crisiswatch_history/ and pushes them; the next Resolver
# Update (or CrisisWatch History Backfill) stores them in the database.
set -euo pipefail

REPO_DIR="/Users/kevin/Documents/Github/Pythia"
PYTHON="/Library/Frameworks/Python.framework/Versions/3.13/bin/python3"

cd "$REPO_DIR"

git checkout main
git pull --ff-only

if [ "${1:-}" = "history" ]; then
    RANGE="${2:?give a range, e.g. 2021-12:2026-10}"
    $PYTHON -m scripts.refresh_crisiswatch \
        --channel chrome --history "$RANGE" --verbose \
        2>&1 | tee /tmp/crisiswatch_history.log
    git add horizon_scanner/data/crisiswatch_history
    if ! git diff --cached --quiet; then
        git commit -m "CrisisWatch history: editions read from the database (${RANGE})"
        git push
    else
        echo "No new editions written."
    fi
    exit 0
fi

$PYTHON -m scripts.refresh_crisiswatch \
    --channel chrome --auto-push --verbose \
    2>&1 | tee /tmp/crisiswatch_refresh.log
