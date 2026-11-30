#!/usr/bin/env bash
# Shared setup; runs from the repo root with the `specdb` env's python.
#   STAGE=all (default) or STAGE=a,b for just those stages
#   DRY_RUN=1 prints commands instead of running them
#   CACHED=1 uses only recorded model outputs (data/cache); a missing one is an error
#   SPECDB_DATA=<dir> another data directory (benchmarks, cache, results, logs under it)
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
PY="${PY:-python}"
export PYTHONPATH="$REPO/scripts:$REPO${PYTHONPATH:+:$PYTHONPATH}"
DATA="${SPECDB_DATA:-$REPO/data}"      # the data directory (common/paths.py reads the same variable)
B=$DATA/benchmarks; C=$DATA/cache; R=$DATA/results; LOGS=$DATA/logs
mkdir -p "$R" "$LOGS"
STAGE="${STAGE:-all}"
st() { [[ "$STAGE" == all || ",$STAGE," == *",$1,"* ]]; }
run() { printf '\033[2m$ %s\033[0m\n' "$*"; eval "$@"; }
RC=""; [[ "${CACHED:-0}" == 1 ]] && RC="--require-cached"
# API models (gpt-6-luna, gpt-6.1-sol) need OPENAI_API_KEY; loads <repo>/.env if there
api() { if [[ -f "$REPO/.env" ]]; then set -a; source "$REPO/.env"; set +a; fi; }
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  run() { printf '[dry-run] %s\n' "$*"; }
fi
