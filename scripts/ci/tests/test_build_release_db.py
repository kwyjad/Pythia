# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Guards for the published-DB builder.

Two incidents shaped this. On 2026-08-06 an unvalidated ``--clobber`` upload
deleted the working asset before GitHub rejected the oversized replacement; the
size guard is the answer to that. On 2026-09-01 the guard fired correctly but
the strip was too narrow to get under the limit -- only ``haz_raw_`` was
dropped, so the machine's working tables still shipped and the release copy was
5.1 GB. Hence the whole ``haz_`` family, and the per-table size report that
makes the next overrun attributable instead of a guess.
"""

from __future__ import annotations

import duckdb
from pathlib import Path
import pytest

from scripts.ci import build_release_db as brd


def _src(tmp_path, *, with_machine_tables=True):
    path = tmp_path / "canonical.duckdb"
    con = duckdb.connect(str(path))
    con.execute("CREATE TABLE questions (question_id TEXT, iso3 TEXT)")
    con.execute("INSERT INTO questions VALUES ('SOM_ACE_PA_2026-08', 'SOM')")
    con.execute("CREATE TABLE forecasts_ensemble (question_id TEXT, p DOUBLE)")
    con.execute("INSERT INTO forecasts_ensemble VALUES ('SOM_ACE_PA_2026-08', 0.4)")
    con.execute("CREATE TABLE interpretations (interpretation_id TEXT)")
    con.execute("INSERT INTO interpretations VALUES ('int_combined_x_v1')")
    if with_machine_tables:
        # The bulky caches: raw source payloads the API never reads.
        con.execute("CREATE TABLE haz_raw_reliefweb_docs (doc_id TEXT, body TEXT)")
        con.execute(
            "INSERT INTO haz_raw_reliefweb_docs SELECT 'd' || i, repeat('x', 4000) "
            "FROM range(400) t(i)"
        )
        con.execute("CREATE TABLE haz_raw_gdacs (event_id TEXT, payload_json TEXT)")
        con.execute("INSERT INTO haz_raw_gdacs VALUES ('g1', '{}')")
        # Also excluded since 2026-09-01: the machine's working and verdict
        # tables. haz_triggers carries one evidence_of_absence_json per
        # ASSESSED cell -- ~200 countries x 3 hazards x ~360 backcast months --
        # and no API or dashboard code reads any of them.
        con.execute("CREATE TABLE haz_resolutions (iso3 TEXT, status TEXT)")
        con.execute("INSERT INTO haz_resolutions VALUES ('SOM', 'RESOLVED_ZERO')")
        con.execute("CREATE TABLE haz_triggers (iso3 TEXT, evidence_of_absence_json TEXT)")
        con.execute(
            "INSERT INTO haz_triggers SELECT 'SOM', repeat('e', 2000) FROM range(200)"
        )
        con.execute("CREATE TABLE haz_base_rates_occurrence (iso3 TEXT, p DOUBLE)")
        con.execute("INSERT INTO haz_base_rates_occurrence VALUES ('SOM', 0.2)")
    con.close()
    return path


class TestExclusion:
    def test_machine_tables_dropped_served_tables_untouched(self, tmp_path):
        src = _src(tmp_path)
        out = tmp_path / "release.duckdb"
        stats = brd.build_release_db(str(src), str(out))
        assert sorted(stats["dropped_tables"]) == [
            "haz_base_rates_occurrence", "haz_raw_gdacs", "haz_raw_reliefweb_docs",
            "haz_resolutions", "haz_triggers",
        ]
        con = duckdb.connect(str(out), read_only=True)
        assert con.execute("SELECT COUNT(*) FROM questions").fetchone()[0] == 1
        assert con.execute("SELECT COUNT(*) FROM forecasts_ensemble").fetchone()[0] == 1
        assert con.execute("SELECT COUNT(*) FROM interpretations").fetchone()[0] == 1
        names = {r[0] for r in con.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema='main'").fetchall()}
        assert not any(n.startswith("haz_") for n in names)
        con.close()

    def test_the_machines_working_tables_are_gone_not_just_the_raw_caches(self, tmp_path):
        """The 2026-09-01 abort: haz_triggers alone was multi-GB and shipped."""
        src = _src(tmp_path)
        out = tmp_path / "release.duckdb"
        stats = brd.build_release_db(str(src), str(out))
        assert "haz_triggers" in stats["dropped_tables"]
        assert brd.is_excluded("haz_triggers")
        assert brd.is_excluded("haz_doc_extractions")
        assert brd.is_excluded("haz_impact_candidates")
        assert brd.is_excluded("haz_revisions")
        assert brd.is_excluded("haz_backcast_progress")

    def test_keep_all_drops_nothing(self, tmp_path):
        src = _src(tmp_path)
        out = tmp_path / "full.duckdb"
        stats = brd.build_release_db(str(src), str(out), keep_all=True)
        assert stats["dropped_tables"] == []
        con = duckdb.connect(str(out), read_only=True)
        assert con.execute("SELECT COUNT(*) FROM haz_raw_gdacs").fetchone()[0] == 1
        con.close()

    def test_excluding_shrinks_the_file(self, tmp_path):
        src = _src(tmp_path)
        out = tmp_path / "release.duckdb"
        stats = brd.build_release_db(str(src), str(out))
        assert stats["out_bytes"] < stats["src_bytes"]

    def test_a_db_without_machine_tables_still_builds(self, tmp_path):
        # The pre-PA-machine shape (e.g. the 2026-08-01 release): nothing to
        # drop, compaction only, no crash.
        src = _src(tmp_path, with_machine_tables=False)
        out = tmp_path / "release.duckdb"
        stats = brd.build_release_db(str(src), str(out))
        assert stats["dropped_tables"] == []
        con = duckdb.connect(str(out), read_only=True)
        assert con.execute("SELECT COUNT(*) FROM questions").fetchone()[0] == 1
        con.close()


class TestCompactDatabase:
    """The primitive the retention workflow shares with the release path."""

    def test_deleting_rows_does_not_shrink_but_copying_does(self, tmp_path):
        """DuckDB reuses freed blocks and never truncates the file.

        This is why retention needs two steps: collapsing the rows stops the
        growth, and only the copy gives the bytes back.
        """
        src = tmp_path / "bloat.duckdb"
        con = duckdb.connect(str(src))
        con.execute("CREATE TABLE t (a TEXT)")
        con.execute(
            "INSERT INTO t SELECT repeat(md5(i::TEXT), 40) FROM range(20000) t(i)"
        )
        con.execute("CHECKPOINT")
        full = src.stat().st_size
        con.execute("DELETE FROM t WHERE rowid % 10 != 0")
        con.execute("CHECKPOINT")
        con.close()
        assert src.stat().st_size == full, "delete is expected NOT to shrink the file"

        stats = brd.compact_database(str(src), str(tmp_path / "small.duckdb"))
        assert stats["out_bytes"] < full / 2
        assert stats["saved_bytes"] > 0

    def test_the_copy_preserves_every_row(self, tmp_path):
        src = _src(tmp_path)
        out = tmp_path / "compact.duckdb"
        brd.compact_database(str(src), str(out))
        con = duckdb.connect(str(out), read_only=True)
        # Nothing is dropped by compaction -- that is the strip's job.
        assert con.execute("SELECT COUNT(*) FROM questions").fetchone()[0] == 1
        assert con.execute("SELECT COUNT(*) FROM haz_triggers").fetchone()[0] == 200
        con.close()

    def test_missing_source_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            brd.compact_database(str(tmp_path / "nope.duckdb"),
                                 str(tmp_path / "out.duckdb"))


class TestSizeReport:
    """The 2026-09-01 abort could not be attributed to any table."""

    def test_sizes_are_reported_before_and_after(self, tmp_path):
        src = _src(tmp_path)
        stats = brd.build_release_db(str(src), str(tmp_path / "r.duckdb"))
        assert stats["sizes_before"] and stats["sizes_after"]
        assert any("haz_triggers" in line for line in stats["sizes_before"])
        assert not any("haz_triggers" in line for line in stats["sizes_after"])

    def test_the_error_log_carries_the_attribution(self, tmp_path, caplog):
        src = _src(tmp_path)
        with caplog.at_level("INFO"):
            brd.main(["--src", str(src), "--out", str(tmp_path / "r.duckdb"),
                      "--max-bytes", "1024"])
        assert "canonical |" in caplog.text
        assert "questions" in caplog.text

    def test_report_top_zero_disables_it(self, tmp_path):
        src = _src(tmp_path)
        stats = brd.build_release_db(
            str(src), str(tmp_path / "r.duckdb"), report_top=0
        )
        assert stats["sizes_before"] == [] and stats["sizes_after"] == []


class TestSizeGuard:
    """The guard whose absence deleted the release asset on 2026-08-06."""

    def test_over_limit_exits_nonzero_so_publish_stops(self, tmp_path, capsys):
        src = _src(tmp_path)
        out = tmp_path / "release.duckdb"
        rc = brd.main([
            "--src", str(src), "--out", str(out), "--max-bytes", "1024",
        ])
        assert rc == 1
        captured = capsys.readouterr()
        assert "::error::" in captured.out
        assert "exceeds" in captured.out
        # The message must say the publish was aborted BEFORE clobbering.
        assert "clobber" in captured.out.lower()

    def test_under_limit_exits_zero_and_reports_size(self, tmp_path, capsys):
        src = _src(tmp_path)
        out = tmp_path / "release.duckdb"
        rc = brd.main(["--src", str(src), "--out", str(out)])
        assert rc == 0
        assert "RELEASE_DB_BYTES=" in capsys.readouterr().out

    def test_default_limit_is_githubs_two_gib(self):
        assert brd.GITHUB_ASSET_LIMIT_BYTES == 2147483648

    def test_missing_source_raises_rather_than_publishing_nothing(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            brd.build_release_db(str(tmp_path / "nope.duckdb"),
                                 str(tmp_path / "out.duckdb"))


class TestExclusionListMatchesTheDocumentedSet:
    def test_the_whole_haz_family_is_excluded(self):
        # Widening this list is a decision about what the dashboard can ever
        # show, so it stays deliberate. It was widened on 2026-09-01 because
        # `grep haz_ pythia/api/ web/src/` returns nothing -- the API and
        # dashboard read no haz_* table at all -- while the machine's working
        # tables were pushing the release copy to 5.1 GB against a 2 GB cap.
        # The machine's own state lives in the canonical artifact, which this
        # script never touches. If a future dashboard view wants the verdicts,
        # narrow this back to what that view needs and say so here.
        assert brd.EXCLUDED_TABLE_PREFIXES == ("haz_",)

    @pytest.mark.parametrize("table", [
        "questions", "forecasts_ensemble", "forecasts_raw", "scores",
        "resolutions", "interpretations", "forecast_deviation", "hs_triage",
        "hs_runs", "facts_resolved", "facts_deltas", "sibyl_runs",
        "sibyl_forecasts", "calibration_weights", "calibration_advice",
        "llm_calls", "question_research", "bucket_centroids",
    ])
    def test_served_tables_are_never_excluded(self, table):
        assert not brd.is_excluded(table)

    def test_a_hazard_named_column_elsewhere_is_not_confused_for_the_prefix(self):
        """`haz_` is a table-name prefix, not a substring match."""
        assert not brd.is_excluded("hazard_lookup")
        assert not brd.is_excluded("questions_haz_raw_notes")


# ---------------------------------------------------------------------------
# Oct 2026 security audit: licensed and internal tables, and credentials.
# ---------------------------------------------------------------------------

GEMINI_KEY = "AIzaSyLEAKED0123456789abcdefghij"
ANTHROPIC_KEY = "sk-ant-api03-leakedleakedleaked"


def _src_with_secrets(tmp_path):
    path = _src(tmp_path, with_machine_tables=False)
    con = duckdb.connect(str(path))
    for table in sorted(brd.EXCLUDED_TABLES):
        con.execute(f"CREATE TABLE {table} (x TEXT)")
        con.execute(f"INSERT INTO {table} VALUES ('row')")
    con.execute(
        "CREATE TABLE llm_calls (call_id TEXT, prompt_text TEXT, error_text TEXT, usage_json JSON)"
    )
    con.execute(
        "INSERT INTO llm_calls VALUES "
        "('c1', 'assess the risk-assessment-framework', "
        f"'ConnectionError for url: https://g/v1beta/m:generateContent?key={GEMINI_KEY}', "
        f"'{{\"note\": \"{ANTHROPIC_KEY}\"}}'), "
        "('c2', 'a clean prompt', NULL, '{\"prompt_tokens\": 10}')"
    )
    con.execute("CREATE TABLE hs_country_reports (iso3 TEXT, grounding_debug_json TEXT)")
    con.execute(
        "INSERT INTO hs_country_reports VALUES "
        "('SOM', '{\"provider_error_message\": \"GET https://api.ipcinfo.org/population?key=deadbeef0123456789abcdef01234567\"}')"
    )
    con.close()
    return path


class TestLicensedAndInternalTables:
    @pytest.mark.parametrize("table", sorted(brd.EXCLUDED_TABLES))
    def test_each_listed_table_is_dropped(self, tmp_path, table):
        out = tmp_path / "r.duckdb"
        stats = brd.build_release_db(str(_src_with_secrets(tmp_path)), str(out))
        assert table in stats["dropped_tables"]
        con = duckdb.connect(str(out))
        try:
            assert table not in brd.tables_in(con, "r")
        finally:
            con.close()

    def test_the_licence_list_is_the_documented_one(self):
        assert brd.EXCLUDED_TABLES == {
            "acled_political_events", "emdat_pa", "facts_raw",
            "acaps_risk_radar", "acaps_daily_monitoring", "acaps_humanitarian_access",
            "llm_batches", "llm_batch_requests", "ui_runs",
            # Third-party page text Sibyl's trials read (Oct 2026).
            "sibyl_evidence",
            # Hindcast forecasts (Dec 2026): never a forecast of record.
            "hindcast_forecasts",
            # Prompt-lane internals and the dating pass's evidence text (Dec 2026).
            "hindcast_summary", "prompt_lane_selection", "lane_evidence_dating",
            # The whole prompts each Track 1 conflict question was sent (Dec 2026).
            "spd_prompt_version",
            # ACLED by event day and the partial month in progress (Dec 2026).
            "acled_daily_fatalities", "acled_partial_month_snapshots",
            "acled_partial_snapshot_runs",
            # ACLED event features' working tables (Dec 2026, prompt 8).
            "acled_actor_months", "acled_week_features", "acled_features_levels", "acled_conflict_cells",
            "early_signal_daily", "early_signal_fetch_log", "firms_cell_month", "local_news_signal",
            "acled_features_runs",
            # conflictforecast.org's per-period history (Dec 2026, prompt 8).
            "cf_forecast_history", "cf_history_imports",
            # Calendar triggers: quotes from third-party text (Dec 2026, prompt 8).
            "conflict_triggers", "conflict_trigger_docs",
            "escalation_precursors", "escalation_precursor_docs",
            "escalation_judgements", "escalation_screen_models",
            # Classified by the allow-list audit (Dec 2026): not in the
            # release of 13 Dec 2026, read by no served path.
            "acled_monthly_fatalities_extended", "acled_monthly_history",
            "gdacs_alert_history", "anchored_event_weights",
        }

    def test_nothing_served_reads_the_sibyl_evidence_table(self):
        root = Path(__file__).resolve().parents[3]
        for sub in ("pythia/api", "web/src"):
            for path in (root / sub).rglob("*"):
                if path.suffix in (".py", ".ts", ".tsx") and path.is_file():
                    assert "sibyl_evidence" not in path.read_text(encoding="utf-8"), path

    def test_aggregates_and_the_inform_index_still_ship(self):
        for table in ("acled_monthly_fatalities", "acled_country_month_features", "acled_border_month",
                      "acaps_inform_severity",
                      "acaps_inform_severity_trend", "facts_resolved"):
            assert not brd.is_excluded(table)


class TestCredentialScrub:
    def _build(self, tmp_path, *extra):
        out = tmp_path / "r.duckdb"
        stats = brd.build_release_db(str(_src_with_secrets(tmp_path)), str(out), *extra)
        con = duckdb.connect(str(out))
        try:
            calls = con.execute(
                "SELECT call_id, prompt_text, error_text, CAST(usage_json AS VARCHAR) "
                "FROM llm_calls ORDER BY call_id"
            ).fetchall()
            reports = con.execute("SELECT grounding_debug_json FROM hs_country_reports").fetchall()
        finally:
            con.close()
        return stats, calls, reports

    def test_planted_keys_are_removed_and_counted(self, tmp_path):
        stats, calls, reports = self._build(tmp_path)
        published = repr(calls) + repr(reports)
        for secret in (GEMINI_KEY, ANTHROPIC_KEY, "deadbeef0123456789abcdef01234567"):
            assert secret not in published
        assert stats["scrubbed"] == {
            "hs_country_reports.grounding_debug_json": 1,
            "llm_calls.error_text": 1,
            "llm_calls.usage_json": 1,
        }
        assert stats["residual"] == {}

    def test_text_without_a_credential_is_byte_identical(self, tmp_path):
        _, calls, _ = self._build(tmp_path)
        assert calls[0][1] == "assess the risk-assessment-framework"
        assert calls[1][1:] == ("a clean prompt", None, '{"prompt_tokens": 10}')

    def test_keep_all_still_scrubs(self, tmp_path):
        out = tmp_path / "r.duckdb"
        stats = brd.build_release_db(
            str(_src_with_secrets(tmp_path)), str(out), keep_all=True
        )
        assert stats["dropped_tables"] == []
        assert stats["scrubbed"]

    def test_a_scrub_warning_is_printed_so_the_key_gets_rotated(self, tmp_path, capsys):
        rc = brd.main(["--src", str(_src_with_secrets(tmp_path)),
                       "--out", str(tmp_path / "r.duckdb"), "--report-top", "0"])
        assert rc == 0
        assert "::warning title=Credentials scrubbed from release::" in capsys.readouterr().out

    def test_a_residual_match_stops_the_publish(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr(
            brd, "scrub_database",
            lambda con, alias: {"scrubbed": {}, "residual": {"llm_calls.error_text": 1}},
        )
        rc = brd.main(["--src", str(_src_with_secrets(tmp_path)),
                       "--out", str(tmp_path / "r.duckdb"), "--report-top", "0"])
        assert rc == 2
        out = capsys.readouterr().out
        assert "::error::" in out and "clobber" in out


class TestStorageVersion:
    """A release the API's DuckDB 1.x cannot open is refused before upload.

    The 2026-11-14 asset was written by DuckDB 2.0.0 as a fresh file, in
    storage version 999, and every DB route on the dashboard answered 500.
    """

    def test_the_release_and_the_compacted_file_are_1x_readable(self, tmp_path):
        brd.build_release_db(str(_src(tmp_path)), str(tmp_path / "out.duckdb"),
                             report_top=0)
        number, _ = brd.storage_version_of(tmp_path / "out.duckdb")
        assert number <= brd.MAX_READABLE_STORAGE_VERSION
        brd.compact_database(str(tmp_path / "out.duckdb"), str(tmp_path / "c.duckdb"))
        number, _ = brd.storage_version_of(tmp_path / "c.duckdb")
        assert number <= brd.MAX_READABLE_STORAGE_VERSION

    def test_a_2x_format_file_stops_the_publish(self, tmp_path, monkeypatch, capsys):
        src = _src(tmp_path)
        monkeypatch.setattr(brd, "storage_version_of", lambda p: (999, "v2.0.0"))
        rc = brd.main(["--src", str(src), "--out", str(tmp_path / "o.duckdb"),
                       "--report-top", "0"])
        assert rc == 3
        assert "storage version 999" in capsys.readouterr().out

    def test_the_header_reader_names_the_writer(self, tmp_path):
        path = tmp_path / "h.duckdb"
        duckdb.connect(str(path)).close()
        number, writer = brd.storage_version_of(path)
        assert number >= 64 and writer.startswith("v")

    def test_a_non_duckdb_file_is_refused(self, tmp_path):
        path = tmp_path / "x.duckdb"
        path.write_bytes(b"not a database" * 10)
        with pytest.raises(ValueError):
            brd.storage_version_of(path)


class TestReleaseReport:
    """Nov 2026: the inspect report on the release copy called four tables
    absent that the canonical DB held. The build now records what it dropped,
    with canonical row counts, for the report to cite."""

    def test_dropped_tables_carry_their_canonical_counts(self, tmp_path):
        src = _src(tmp_path)
        con = duckdb.connect(str(src))
        con.execute("CREATE TABLE acled_political_events (iso3 TEXT)")
        con.execute("INSERT INTO acled_political_events VALUES ('SOM'), ('ETH')")
        con.close()
        stats = brd.build_release_db(str(src), str(tmp_path / "out.duckdb"))
        assert stats["canonical_counts"]["acled_political_events"] == 2
        assert stats["canonical_counts"]["haz_resolutions"] == 1
        assert "questions" not in stats["canonical_counts"]
        assert stats["canonical_table_count"] == 9

    def test_report_json_is_written(self, tmp_path):
        import json

        src = _src(tmp_path)
        report = tmp_path / "release_build.json"
        assert brd.main([
            "--src", str(src), "--out", str(tmp_path / "out.duckdb"),
            "--report-json", str(report),
        ]) == 0
        data = json.loads(report.read_text())
        assert data["canonical_counts"]["haz_triggers"] == 200
        assert "haz_triggers" in data["dropped_tables"]


# ---------------------------------------------------------------------------
# Dec 2026 security audit: the release is an allow list.
# ---------------------------------------------------------------------------


class TestUnclassifiedTables:
    """The builder's half; the classification of every table is checked by
    test_release_tables_classified.py, which ci-lint runs on every PR."""

    def test_an_unclassified_table_is_dropped_and_reported(self, tmp_path, capsys):
        src = _src(tmp_path, with_machine_tables=False)
        con = duckdb.connect(str(src))
        con.execute("CREATE TABLE third_party_text_nobody_classified (body TEXT)")
        con.execute("INSERT INTO third_party_text_nobody_classified VALUES ('page text')")
        # A view is not a table of its own: the release keeps it (the real
        # release carries facts_monthly_deltas) and DROP TABLE would refuse it.
        con.execute("CREATE VIEW some_view AS SELECT * FROM questions")
        con.close()
        out = tmp_path / "release.duckdb"
        report = tmp_path / "report.json"
        rc = brd.main(["--src", str(src), "--out", str(out), "--report-json", str(report)])
        assert rc == 0  # the publish still succeeds
        published = duckdb.connect(str(out), read_only=True)
        try:
            names = {r[0] for r in published.execute(
                "SELECT table_name FROM information_schema.tables").fetchall()}
        finally:
            published.close()
        assert "third_party_text_nobody_classified" not in names
        assert "questions" in names
        assert "some_view" in names
        captured = capsys.readouterr().out
        assert "::warning title=Unclassified table::" in captured
        import json as _json

        body = _json.loads(report.read_text())
        assert body["unclassified_tables"] == ["third_party_text_nobody_classified"]
        assert body["canonical_counts"]["third_party_text_nobody_classified"] == 1
