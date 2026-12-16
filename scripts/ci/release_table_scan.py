# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Every table the code can create, found without running the pipeline.

The public release is built by a deny list (``EXCLUDED_TABLES``) beside an
allow list (``PUBLISHED_TABLES``) in ``scripts/ci/build_release_db.py``. A
table in neither is dropped from the release with a warning, and a CI test
reads this module to fail the pull request that adds such a table, so the
decision is made where the table is born rather than in the public asset.

Two sources: the schema pass every entry point runs (``ensure_schema``,
``init_schema``, ``ensure_haz_schema``) on an empty database, and a scan of
the source for the literal ``CREATE TABLE IF NOT EXISTS <name>``. A name
written as ``{CONSTANT}`` is resolved from a ``CONSTANT = "name"`` assignment
in the same file; one that cannot be resolved is reported so it can be
classified by hand.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
from typing import Dict, Iterable, List, Set, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[2]

# DDL only: the name must be followed by a column list or AS, so prose that
# happens to say "CREATE TABLE IF NOT EXISTS cannot ..." does not count.
# TEMP tables live for one connection and never reach a file.
_CREATE = re.compile(
    r"CREATE\s+(?:OR\s+REPLACE\s+)?TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?"
    r"(?:(?:main|work|src|dst)\.)?"
    r"(?:\"?(?P<name>[A-Za-z_][A-Za-z0-9_]*)\"?|\{(?P<const>[A-Za-z_][A-Za-z0-9_]*)\})"
    r"(?=\s*(?:\(|AS\b))",
    re.IGNORECASE | re.MULTILINE,
)
_ASSIGN = r"(?m)^\s*{name}\s*(?::\s*[A-Za-z_\[\], ]+)?=\s*[\"']([A-Za-z_][A-Za-z0-9_]*)[\"']"

# Directories whose CREATE statements build fixtures, archives or scratch
# tables, never a table of the canonical database.
_SKIP_PARTS = ("tests", "docs", "node_modules")


def _tracked_sources() -> List[str]:
    out = subprocess.run(
        ["git", "ls-files", "*.py", "*.sql"], cwd=ROOT, check=True,
        capture_output=True, text=True,
    ).stdout
    keep = []
    for rel in out.split():
        parts = pathlib.PurePosixPath(rel).parts
        if any(p in _SKIP_PARTS for p in parts) or parts[-1].startswith("test_"):
            continue
        keep.append(rel)
    return keep


# CREATE statements that build a table OUTSIDE the canonical database, with
# the reason. Anything here can never reach the release.
NOT_CANONICAL: Dict[str, str] = {
    "ledger": "the attribution bundle's own in-memory database (scripts/ai_bundle)",
    "component_performance": "legacy pythia/db/schema.sql, applied only by pythia/db/init.py, which nothing runs",
    "populations": "legacy pythia/db/schema.sql, applied only by pythia/db/init.py, which nothing runs",
}

# ``{CONSTANT}`` names the scan cannot resolve, each classified by hand.
KNOWN_UNRESOLVED: Dict[str, str] = {
    "resolver/hazard_resolution/schema.py: {table}": "the haz_raw_* caches, covered by the haz_ prefix",
    "resolver/snapshot/builder.py: {snapshot}": "the snapshot export CLI writes its own file, not the canonical DB",
    "resolver/snapshot/builder.py: {meta}": "the snapshot export CLI writes its own file, not the canonical DB",
}


def scan_sources(files: Iterable[str] | None = None) -> Tuple[Dict[str, Set[str]], List[str]]:
    """Return ({table: files}, ["file: {CONST}" that did not resolve])."""

    found: Dict[str, Set[str]] = {}
    unresolved: List[str] = []
    for rel in files if files is not None else _tracked_sources():
        try:
            text = (ROOT / rel).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for m in _CREATE.finditer(text):
            name = m.group("name")
            if name is None:
                const = m.group("const")
                hit = re.search(_ASSIGN.format(name=re.escape(const)), text)
                if not hit:
                    unresolved.append(f"{rel}: {{{const}}}")
                    continue
                name = hit.group(1)
            if name.startswith("_"):
                continue  # a swap table created and dropped in one function
            found.setdefault(name, set()).add(rel)
    return found, unresolved


def schema_pass_tables() -> Set[str]:
    """Tables the entry points' schema pass creates on an empty database."""

    import duckdb

    from pythia.db.schema import ensure_schema
    from resolver.db.duckdb_io import init_schema
    from resolver.hazard_resolution.schema import ensure_haz_schema

    con = duckdb.connect(":memory:")
    try:
        ensure_schema(con)
        init_schema(con)
        ensure_haz_schema(con)
        rows = con.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_type = 'BASE TABLE'"
        ).fetchall()
    finally:
        con.close()
    return {r[0] for r in rows}


def tables_the_code_creates() -> Set[str]:
    """Every canonical-database table the code can create."""

    found, _ = scan_sources()
    return (set(found) | schema_pass_tables()) - set(NOT_CANONICAL)


# Directories the public API and the dashboard are served from. A table name
# appearing in a FROM/JOIN, or as a quoted string, in these files is a table
# a public reader reads.
SERVED_GLOBS = (
    "pythia/api/*.py", "pythia/api/**/*.py",
    "resolver/query/*.py", "resolver/query/**/*.py",
    "web/src/**/*.ts", "web/src/**/*.tsx",
)
_FROM_JOIN = re.compile(r"\b(?:FROM|JOIN)\s+\"?([a-z_][a-z0-9_]*)", re.IGNORECASE)
_QUOTED = re.compile(r"[\"']([a-z_][a-z0-9_]*)[\"']")


def served_tables(known: Set[str]) -> Dict[str, Set[str]]:
    """{table: files} for known tables named in served code."""

    out = subprocess.run(
        ["git", "ls-files", *SERVED_GLOBS], cwd=ROOT, check=True,
        capture_output=True, text=True,
    ).stdout
    hits: Dict[str, Set[str]] = {}
    for rel in out.split():
        if "/tests/" in rel or "__tests__" in rel:
            continue
        text = (ROOT / rel).read_text(encoding="utf-8", errors="replace")
        for name in set(_FROM_JOIN.findall(text)) | set(_QUOTED.findall(text)):
            if name in known:
                hits.setdefault(name, set()).add(rel)
    return hits
