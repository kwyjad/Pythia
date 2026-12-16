# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""No table reaches the public release without a decision.

The release is built from an allow list (``PUBLISHED_TABLES``) beside a deny
list (``EXCLUDED_TABLES``) in ``scripts/ci/build_release_db.py``. These tests
fail the pull request that creates a table in neither, wherever in the repo
the table is created, so ci-lint runs them on every pull request.
"""

from __future__ import annotations

from scripts.ci import build_release_db as brd


def test_published_and_excluded_do_not_overlap():
    assert not (brd.PUBLISHED_TABLES & brd.EXCLUDED_TABLES)
    assert not [t for t in brd.PUBLISHED_TABLES if brd.is_excluded(t)]


def test_every_table_the_code_creates_is_classified():
    from scripts.ci import release_table_scan as rts

    missing = sorted(
        t for t in rts.tables_the_code_creates() if brd.is_unclassified(t)
    )
    assert not missing, (
        "These tables can be created in the canonical DB but are in neither "
        "PUBLISHED_TABLES nor EXCLUDED_TABLES (scripts/ci/build_release_db.py). "
        "Decide whether the public release carries each one: " + ", ".join(missing)
    )


def test_no_dynamic_table_name_goes_unclassified():
    from scripts.ci import release_table_scan as rts

    _, unresolved = rts.scan_sources()
    new = sorted(set(unresolved) - set(rts.KNOWN_UNRESOLVED))
    assert not new, (
        "A CREATE TABLE names its table through a constant the scan cannot "
        "resolve; classify it in release_table_scan.KNOWN_UNRESOLVED: " + ", ".join(new)
    )


def test_the_scan_resolves_a_constant_and_ignores_prose(tmp_path, monkeypatch):
    from scripts.ci import release_table_scan as rts

    src = tmp_path / "mod.py"
    src.write_text(
        'TABLE = "brand_new_table"\n'
        'DDL = f"""CREATE TABLE IF NOT EXISTS {TABLE} (x INT)"""\n'
        '# a CREATE TABLE IF NOT EXISTS cannot widen a table\n'
        'con.execute("CREATE TABLE _swap AS SELECT 1")\n'
        'con.execute("CREATE OR REPLACE TABLE other_table AS SELECT 1")\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(rts, "ROOT", tmp_path)
    found, unresolved = rts.scan_sources(["mod.py"])
    assert set(found) == {"brand_new_table", "other_table"}
    assert not unresolved


def test_every_served_table_is_published():
    from scripts.ci import release_table_scan as rts

    known = rts.tables_the_code_creates()
    # Read by a served route, deliberately not published.
    allowed = {
        "ui_runs": "/v1/ui_runs reads it for the in-process runner, which "
                   "is off in production (PYTHIA_ALLOW_INPROCESS_RUN)",
    }
    served = rts.served_tables(known)
    missing = sorted(t for t in served if t not in allowed and not brd.is_published(t))
    assert not missing, (
        "The API or dashboard reads these tables but the release does not "
        "publish them: " + "; ".join(f"{t} ({sorted(served[t])[0]})" for t in missing)
    )


def test_the_served_scan_sees_the_core_tables():
    from scripts.ci import release_table_scan as rts

    served = rts.served_tables(rts.tables_the_code_creates())
    for table in ("questions", "forecasts_ensemble", "scores", "llm_calls"):
        assert table in served
