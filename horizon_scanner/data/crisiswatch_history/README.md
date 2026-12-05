Past CrisisWatch editions read from CrisisWatch's own database pages on the
owner's machine (`bash scripts/refresh_crisiswatch_local.sh history FROM:TO`).
One `crisiswatch_YYYY-MM.json` per edition, in the format the live refresh
writes. Every store of backfilled editions reads this folder
(`horizon_scanner.crisiswatch.store_backfilled_editions`), and an edition the
database already holds from a page as published is never replaced.
