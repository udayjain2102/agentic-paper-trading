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
# Also reject private markup if someone strips or swaps the badge. The
# production renderer separately limits the data it reads from paper-state.
private_scan=0
grep -Fq -e 'PRIVATE · LOCAL BUILD' -e 'id="page-tickets"' -e 'id="page-trades"' \
  -e 'data-tab="tickets"' -e 'data-tab="trades"' -e 'data-symbol=' \
  -e 'class="filters"' -e 'class="account-figures"' -e 'journal/paper_account.json' \
  -e 'decisions.jsonl' -e 'Agent memory · lessons' "$site/index.html" || private_scan=$?
# Only status 1 means no private markers were found. Fail closed on read errors.
if (( private_scan != 1 )) ||
   ! grep -Fq '<span class="badge">PUBLIC · PAPER ONLY</span>' "$site/index.html"; then
  echo "Could not verify a standalone public dashboard without private content." >&2
  exit 1
fi
npx --yes vercel@69.1.0 deploy "$site" --prod --yes --token "$VERCEL_TOKEN"
