# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""The canonical DB is sealed for upload and opened on download.

Runs the shell script itself (zstd and gpg are on GitHub's runners), so what
is tested is what the workflows run.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import shutil
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "ci" / "canonical_crypto.sh"
KEY = "test-passphrase-not-a-secret-0123456789"

pytestmark = pytest.mark.skipif(
    not (shutil.which("zstd") and shutil.which("gpg")),
    reason="zstd and gpg are needed (both ship on GitHub's runners)",
)


def _run(*args, key=KEY):
    env = dict(os.environ)
    env.pop("CANONICAL_DB_KEY", None)
    if key is not None:
        env["CANONICAL_DB_KEY"] = key
    return subprocess.run(["bash", str(SCRIPT), *map(str, args)], env=env,
                          capture_output=True, text=True)


def _sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


@pytest.fixture()
def db(tmp_path):
    duckdb = pytest.importorskip("duckdb")
    path = tmp_path / "resolver.duckdb"
    con = duckdb.connect(str(path))
    con.execute("CREATE TABLE acled_political_events AS SELECT range AS i, md5(range::TEXT) AS notes FROM range(5000)")
    con.close()
    return path


def test_seal_then_open_gives_the_same_bytes(db, tmp_path):
    sealed = tmp_path / "out" / "resolver.duckdb.zst.gpg"
    sealed.parent.mkdir()
    assert _run("seal", db, sealed).returncode == 0
    assert b"acled_political_events" not in sealed.read_bytes()
    out = tmp_path / "opened.duckdb"
    res = _run("open", sealed, out)
    assert res.returncode == 0, res.stderr
    assert _sha(out) == _sha(db)
    assert not sealed.exists()  # open removes the sealed file


def test_a_wrong_key_fails_by_name_and_leaves_no_file(db, tmp_path):
    sealed = tmp_path / "s.gpg"
    assert _run("seal", db, sealed).returncode == 0
    out = tmp_path / "opened.duckdb"
    res = _run("open", sealed, out, key="the-wrong-passphrase")
    assert res.returncode == 3
    assert "Canonical DB open failed" in res.stderr
    assert not out.exists()
    assert not pathlib.Path(str(out) + ".opening").exists()


def test_a_damaged_file_fails_and_leaves_no_file(db, tmp_path):
    sealed = tmp_path / "s.gpg"
    assert _run("seal", db, sealed).returncode == 0
    truncated = tmp_path / "t.gpg"
    truncated.write_bytes(sealed.read_bytes()[:2000])
    out = tmp_path / "opened.duckdb"
    assert _run("open", truncated, out).returncode in (3, 4)
    assert not out.exists()


def test_no_key_is_a_named_error(db, tmp_path):
    res = _run("seal", db, tmp_path / "s.gpg", key=None)
    assert res.returncode == 2
    assert "CANONICAL_DB_KEY" in res.stderr


def test_locate_opens_a_sealed_artifact(db, tmp_path):
    art = tmp_path / "artifact"
    art.mkdir()
    assert _run("seal", db, art / "resolver.duckdb.zst.gpg").returncode == 0
    dest = tmp_path / "data" / "resolver.duckdb"
    dest.parent.mkdir()
    res = _run("locate", art, dest)
    assert res.returncode == 0, res.stderr
    assert _sha(dest) == _sha(db)


def test_locate_still_accepts_a_plain_artifact(db, tmp_path):
    art = tmp_path / "artifact" / "nested"
    art.mkdir(parents=True)
    want = _sha(db)
    shutil.move(str(db), art / "resolver.duckdb")
    dest = tmp_path / "data" / "resolver.duckdb"
    dest.parent.mkdir()
    res = _run("locate", tmp_path / "artifact", dest, key=None)
    assert res.returncode == 0, res.stderr
    assert "not sealed" in res.stdout
    assert _sha(dest) == want


def test_locate_with_no_database_is_exit_5(tmp_path):
    (tmp_path / "artifact").mkdir()
    assert _run("locate", tmp_path / "artifact", tmp_path / "x.duckdb").returncode == 5


def test_the_passphrase_never_reaches_a_command_line():
    text = SCRIPT.read_text()
    assert "--passphrase-fd 3" in text
    assert not [line for line in text.splitlines()
                if "--passphrase " in line or "--passphrase=" in line]
    # The key is read only inside a bash builtin feeding fd 3.
    uses = [line.strip() for line in text.splitlines()
            if "${CANONICAL_DB_KEY}" in line]
    assert uses and all(u.startswith("3< <(printf '%s' \"${CANONICAL_DB_KEY}\")") for u in uses)
