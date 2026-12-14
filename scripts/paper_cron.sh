#!/usr/bin/env bash
# Preserve the entrypoint used by the daily workflow and existing cron hosts.
set -euo pipefail
exec python "$(dirname "$0")/paper_cron.py" "$@"
