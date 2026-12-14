#!/usr/bin/env bash
# Only the generated public page belongs in the deployment directory.
set -euo pipefail
if [[ -z "${VERCEL_TOKEN:-}" ]]; then
  echo "VERCEL_TOKEN not set, skipping dashboard deployment"
  exit 0
fi
site="${RUNNER_TEMP:?}/paper-site"
shopt -s dotglob nullglob
files=("$site"/*)
if [[ -L "$site" || ! -f "$site/index.html" || ! -s "$site/index.html" ||
      -L "$site/index.html" || ${#files[@]} -ne 1 ]]; then
  echo "Refusing to deploy anything except a standalone public page." >&2
  exit 1
fi
if ! grep -Fq '<span class="badge">PUBLIC · PAPER ONLY</span>' "$site/index.html" ||
     grep -Fq '<span class="badge priv">PRIVATE · LOCAL BUILD</span>' "$site/index.html"; then
  echo "Dashboard is missing the public badge or contains private content." >&2
  exit 1
fi
npx --yes vercel@69.1.0 deploy "$site" --prod --yes --token "$VERCEL_TOKEN"
