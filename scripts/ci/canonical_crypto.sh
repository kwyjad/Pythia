#!/usr/bin/env bash
# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.
#
# Seal and open the canonical DuckDB for upload as a workflow artifact.
#
# Artifacts of a public repository can be downloaded by any signed-in GitHub
# user for as long as they are kept, and the canonical DB holds what the
# public release leaves out (raw ACLED events, EM-DAT, ACAPS narratives,
# facts_raw, sibyl_evidence). So the DB travels between workflows sealed:
# zstd-compressed, then encrypted with AES-256 under the passphrase in
# CANONICAL_DB_KEY.
#
#   canonical_crypto.sh seal <db> <sealed>   db  -> zstd -> gpg -> sealed
#   canonical_crypto.sh open <sealed> <db>   sealed -> gpg -> zstd -d -> db
#   canonical_crypto.sh locate <dir> <db>    find the DB in a downloaded
#       artifact: a sealed resolver.duckdb.zst.gpg is opened, a plain
#       resolver.duckdb (artifacts made before sealing, or with no key set)
#       is moved into place. Every download of the canonical DB goes here.
#
# Both verbs stream: no third copy of the file is ever written. The
# passphrase reaches gpg on file descriptor 3, from a bash builtin, never on
# a command line (where `ps` and the process table would show it). `open`
# writes to a temporary name and renames only after both stages succeed, so
# a wrong key or a damaged file leaves no output behind; it removes the
# sealed file only on success.
#
# Exit codes: 0 ok; 2 CANONICAL_DB_KEY unset; 3 encryption or decryption
# failed (wrong key, damaged or truncated file); 4 compression stage failed;
# 5 no database in the artifact; 64 usage.

set -euo pipefail

SEALED_SUFFIX=".zst.gpg"

usage() {
  echo "usage: $0 seal <db> <sealed> | open <sealed> <db>" >&2
  exit 64
}

need_key() {
  if [ -z "${CANONICAL_DB_KEY:-}" ]; then
    echo "::error title=Canonical DB key missing::CANONICAL_DB_KEY is not set, so the sealed canonical DB cannot be ${1}." >&2
    exit 2
  fi
}

gpg_home() {
  # A throwaway keyring: symmetric mode needs none, and this keeps gpg off
  # the runner's home directory.
  local home
  home=$(mktemp -d)
  chmod 700 "${home}"
  printf '%s' "${home}"
}

seal() {
  local db="$1" out="$2" home tmp
  [ -f "${db}" ] || { echo "seal: no such file ${db}" >&2; exit 64; }
  need_key "sealed"
  home=$(gpg_home)
  tmp="${out}.partial"
  rm -f "${tmp}"
  # pipefail: either stage failing fails the pipeline.
  if ! zstd -T0 -q -c -- "${db}" \
      | gpg --homedir "${home}" --batch --yes --quiet --no-tty \
            --pinentry-mode loopback --passphrase-fd 3 \
            --symmetric --cipher-algo AES256 --compress-algo none \
            --output "${tmp}" \
            3< <(printf '%s' "${CANONICAL_DB_KEY}"); then
    rm -f "${tmp}"; rm -rf "${home}"
    echo "::error title=Canonical DB seal failed::could not compress and encrypt ${db}" >&2
    exit 3
  fi
  rm -rf "${home}"
  mv -f "${tmp}" "${out}"
}

open_sealed() {
  local in="$1" db="$2" home tmp status
  [ -f "${in}" ] || { echo "open: no such file ${in}" >&2; exit 64; }
  need_key "opened"
  home=$(gpg_home)
  tmp="${db}.opening"
  rm -f "${tmp}"
  set +e
  gpg --homedir "${home}" --batch --quiet --no-tty \
      --pinentry-mode loopback --passphrase-fd 3 \
      --decrypt "${in}" \
      3< <(printf '%s' "${CANONICAL_DB_KEY}") \
    | zstd -d -q -c -o "${tmp}" -
  local -a codes=("${PIPESTATUS[@]}")
  set -e
  rm -rf "${home}"
  if [ "${codes[0]}" -ne 0 ]; then
    rm -f "${tmp}"
    echo "::error title=Canonical DB open failed::${in} could not be decrypted: wrong CANONICAL_DB_KEY, or a damaged or truncated file." >&2
    exit 3
  fi
  if [ "${codes[1]}" -ne 0 ]; then
    rm -f "${tmp}"
    echo "::error title=Canonical DB open failed::${in} decrypted but did not decompress: a damaged file." >&2
    exit 4
  fi
  mv -f "${tmp}" "${db}"
  rm -f "${in}"
}

locate() {
  local dir="$1" db="$2" found
  found=$(find "${dir}" -maxdepth 4 -type f -name "resolver.duckdb${SEALED_SUFFIX}" | head -n 1 || true)
  if [ -n "${found}" ]; then
    echo "Sealed canonical DB found: ${found}"
    open_sealed "${found}" "${db}"
    rm -f "${db}.wal"
    return 0
  fi
  found=$(find "${dir}" -maxdepth 4 -type f -name "resolver.duckdb" | head -n 1 || true)
  if [ -n "${found}" ]; then
    echo "::notice title=Canonical DB not sealed::${found} is a plain database (an artifact made before sealing, or uploaded with no CANONICAL_DB_KEY)."
    if [ "${found}" != "${db}" ]; then
      mv -f "${found}" "${db}"
    fi
    rm -f "${db}.wal"
    return 0
  fi
  echo "locate: no resolver.duckdb or resolver.duckdb${SEALED_SUFFIX} under ${dir}" >&2
  exit 5
}

[ $# -eq 3 ] || usage
case "$1" in
  seal) seal "$2" "$3" ;;
  open) open_sealed "$2" "$3" ;;
  locate) locate "$2" "$3" ;;
  *) usage ;;
esac
