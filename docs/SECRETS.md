# Secrets Reference

The ingestion connectors only reach their upstream APIs when the expected secrets are present. Export these values locally (for
example via `direnv` or a `.env` file) and configure the same names under **Settings → Secrets and variables → Actions** when
running in GitHub Actions.

| Secret | Used by | Notes |
|---|---|---|
| `DTM_API_KEY` | `resolver.ingestion.dtm_client` | Single IOM DTM subscription key passed to the official `dtmapi` SDK. Real runs exit with code `2` if the key is missing or invalid; use `--offline-smoke` / `DTM_OFFLINE_SMOKE=1` for header-only diagnostics without credentials. |

Remove any legacy references to `DTM_API_PRIMARY_KEY`, `DTM_API_SECONDARY_KEY`, or `DTM_SUBSCRIPTION_KEY`; the connector now reads only `DTM_API_KEY`.

## Canonical DB encryption (`CANONICAL_DB_KEY`)

Every workflow that produces the working database (the `pythia-resolver-db`, `-staged` and `-reset` artifacts) seals it before upload: zstd, then GnuPG symmetric AES-256 with this passphrase (`scripts/ci/canonical_crypto.sh`, `.github/actions/upload-canonical-db`). Every workflow that downloads it opens it with the same passphrase. The database carries licensed source data and full model transcripts, and in a public repository any signed-in GitHub user can download a run's artifacts for 90 days.

| Secret | Used by | Notes |
|---|---|---|
| `CANONICAL_DB_KEY` | every canonical-DB producer and consumer (through the two composite actions), `archive_to_drive.yml`, `publish_latest_data.yml`, `run_horizon_scanner.yml`, `inspect_resolver_duckdb.yml`, `mark_test_runs.yml`, `scripts/sync_db.py` | A passphrase, never printed or passed on a command line: gpg reads it from a file descriptor. |

**Create it.** Generate 32 random bytes, base64-encoded, on your own machine:

```bash
openssl rand -base64 32
```

(PowerShell: `[Convert]::ToBase64String((1..32 | ForEach-Object { Get-Random -Maximum 256 }))`, or the `openssl` that ships with Git for Windows.) Paste the output into **Settings → Secrets and variables → Actions → New repository secret**, name `CANONICAL_DB_KEY`. Keep a copy in your password manager.

**If you lose it**, every sealed artifact is unreadable. A download that cannot open the newest artifact moves on to an older candidate; a workflow that writes the database then stops red at the upload guard (a newer canonical DB exists), so a lost key fails loudly rather than rolling the database back. To recover, set a new key and restore the newest Drive snapshot (`Fred_archive/db_snapshots/`, plain zstd in your own Drive, not sealed with this key) as the canonical artifact; no workflow does that restore yet.

**Until it is set**, producers upload the database plain with a `::warning title=Canonical DB not encrypted::` and every run still works; the daily watchdog reports whether the newest artifact is sealed. Downloads accept both sealed and plain artifacts, so the switch needs no coordinated change.

**After it is set**: dispatch one producer (Ingest Structured Data is the cheapest), check the watchdog reports `sealed`, and once two sealed generations exist run **Purge plaintext canonical DB artifacts** (`purge_plaintext_canonical.yml`) with the sealed run's id, first as a dry run, then with `apply`.

**Rotating it** strands every artifact sealed with the old key. Rotate right after a producer run, then dispatch a producer at once so the newest artifact carries the new key; any run in between that downloads the old artifact fails with "wrong CANONICAL_DB_KEY".

## Google Drive archive (`RCLONE_CONF_B64`)

The **Archive Run to Drive** workflow (`.github/workflows/archive_to_drive.yml`) copies every finished chain into a `Fred_archive` folder at the root of your Google Drive: one zip per chain, loose summaries beside it, and a compressed DB snapshot after each forecast chain. It reaches Drive with [rclone](https://rclone.org), signed in as you, with the `drive.file` scope. That scope lets rclone see only the files and folders rclone itself created, nothing else in your Drive.

| Secret | Used by | Notes |
|---|---|---|
| `RCLONE_CONF_B64` | `archive_to_drive.yml`, `publish_decks.yml` | Base64 of an `rclone.conf` holding exactly one remote, named `pythia_drive`. Decoded to a file in one step of each job and deleted at the end of the job. |

The **Publish Slide Decks** workflow (`.github/workflows/publish_decks.yml`) uses the same remote to keep the eight slide decks in `Fred_archive/decks/`, each shared as "anyone with the link can view", for the About page. Without the secret it publishes the decks as direct downloads from the repository instead.

### One-time setup (Windows, PowerShell)

1. **Create a Google Cloud project and enable the Drive API.** In the [Google Cloud console](https://console.cloud.google.com/), create a project (any name, for example `fred-archive`). Open **APIs & Services → Library**, search for **Google Drive API** and click **Enable**.

2. **Configure the OAuth consent screen, then publish it.** Under **APIs & Services → OAuth consent screen** (shown as **Google Auth Platform → Branding / Audience** in newer consoles), choose **External**, give the app a name and your email, and add yourself under **Test users**. Then, under **Audience**, click **Publish app** so the status reads **In production**.
   Why: Google expires the refresh token of an app left in **Testing** after 7 days, and the archive would stop silently a week later. The `drive.file` scope is not a sensitive or restricted scope, so a published app that uses only it needs no Google verification; the consent screen may say the app is unverified, which is expected for your own app.

3. **Create a Desktop OAuth client and an rclone remote.** Under **APIs & Services → Credentials → Create credentials → OAuth client ID**, choose **Desktop app**. Copy the client ID and client secret. Then, in PowerShell:

   ```powershell
   winget install Rclone.Rclone
   ```

   Close and reopen PowerShell so `rclone` is on the path. Use a config file of its own, so no other rclone remote ends up in the secret:

   ```powershell
   $conf = "$env:USERPROFILE\pythia-rclone.conf"
   ```

   ```powershell
   rclone --config $conf config create pythia_drive drive client_id=PASTE_CLIENT_ID client_secret=PASTE_CLIENT_SECRET scope=drive.file
   ```

   A browser opens; sign in with the Google account whose Drive should hold the archive and allow access. Check the remote works (it lists nothing yet, which is right):

   ```powershell
   rclone --config $conf lsd pythia_drive:
   ```

4. **Save the config as a repository secret.** Base64-encode it and copy it to the clipboard:

   ```powershell
   [Convert]::ToBase64String([IO.File]::ReadAllBytes($conf)) | Set-Clipboard
   ```

   In GitHub, open **Settings → Secrets and variables → Actions → New repository secret**, name it `RCLONE_CONF_B64` and paste. Then delete the local file, which holds a token to your Drive:

   ```powershell
   Remove-Item $conf
   ```

5. **Remove any hand-made `Fred_archive` folder.** With the `drive.file` scope rclone cannot see a folder you made in the Drive web page, so it would create a second `Fred_archive` beside it. If you created one, delete it in Drive and empty it from **Trash**. The first archive run creates `Fred_archive` at the Drive root. If rclone ever sees two folders of that name, the run fails with an error and uploads nothing.

6. **Archive what GitHub still holds.** In GitHub, open **Actions → Archive Run to Drive → Run workflow**, set `backfill_days` to `80`, and run it. From then on, every Publish run dispatches the archive itself, and a weekly run catches any that were missed.

The daily **Cron Watchdog** checks that every Publish run older than 48 hours has been archived, and that Drive has at least 20 GB free and is under 85% full.

## Analysis reports (`RCLONE_REPORTS_CONF_B64`)

The **Sync Analysis Reports** workflow (`.github/workflows/sync_analysis_reports.yml`) copies the skill analyses, resolver reviews and forecast pipeline reviews from `Fred_archive/Performance_Reports/` in your Drive into the `analysis-reports` GitHub release, where the dashboard's Performance Analysis page reads them. Those reports are written by the Claude Drive connector, not by rclone, so the archive's `drive.file` remote cannot see them. This is a second, separate remote that can only read.

| Secret | Used by | Notes |
|---|---|---|
| `RCLONE_REPORTS_CONF_B64` | `sync_analysis_reports.yml` | Base64 of an `rclone.conf` holding exactly one remote, named `fred_reports`, scope `drive.readonly`, with `root_folder_id` set to the `Performance_Reports` folder. Decoded to a file in one step and deleted at the end of the job. Missing: the job writes a summary saying so and exits green. |

### One-time setup (Windows, PowerShell)

1. **Use the same Google Cloud project and Desktop OAuth client as the archive** (steps 1 to 3 above), or make a new one the same way. The OAuth consent screen must read **In production**, not **Testing**: Google expires the refresh token of an app in Testing after 7 days, and the sync would stop a week later. `drive.readonly` is a restricted scope, so the consent screen warns that the app is unverified. That is expected for your own app used by one account; click **Advanced → Go to (app name)**.

2. **Find the `Performance_Reports` folder id.** Open the folder in Drive; the id is the last part of the address, after `folders/`.

3. **Create the remote** in a config file of its own:

   ```powershell
   $conf = "$env:USERPROFILE\fred-reports-rclone.conf"
   ```

   ```powershell
   rclone --config $conf config create fred_reports drive client_id=PASTE_CLIENT_ID client_secret=PASTE_CLIENT_SECRET scope=drive.readonly root_folder_id=PASTE_FOLDER_ID
   ```

   Sign in with the Google account that owns the reports. Check that the remote lists the year folders and `template/`:

   ```powershell
   rclone --config $conf lsd fred_reports:
   ```

4. **Save it as a repository secret** named `RCLONE_REPORTS_CONF_B64`:

   ```powershell
   [Convert]::ToBase64String([IO.File]::ReadAllBytes($conf)) | Set-Clipboard
   ```

   ```powershell
   Remove-Item $conf
   ```

5. **Run it once.** **Actions → Sync Analysis Reports → Run workflow**. From then on it runs daily at 09:41 UTC. If the remote lists no four-digit year folder, the run fails and says its `root_folder_id` is wrong.

## NASA FIRMS fire detections (`FIRMS_MAP_KEY`)

Read by `pythia/tools/early_signals.py` (prompt 10 Part B): fire detections in each country's conflict cells, one of the early signals scored against ACLED's count. Without it the fire signal is skipped with a warning and nothing else changes.

1. Request a free MAP_KEY at https://firms.modaps.eosdis.nasa.gov/api/map_key/ (an email address is all it asks).
2. In the repository: Settings, Secrets and variables, Actions, New repository secret. Name `FIRMS_MAP_KEY`, value the key.
3. The next Resolver Update reads the trailing two months. For history, dispatch `escalation_features_backfill.yml` with `parts=early` and `since=2015-01` (resumable; FIRMS allows 5,000 requests per 10 minutes, and the backfill stays well under it with a pause between requests).

The key travels in the request path, as FIRMS requires; every error message that could quote the URL has the key replaced with `<key>` before it is logged or stored.
