# Durable daily paper-run (GitHub Actions)

Runs `refresh --fetch` + `forward` tick every weekday on GitHub's runners, so the
forward record grows without your laptop being on. The cumulative cache (`data/`)
and record (`journal/`) are gitignored, so they live on a dedicated `paper-state`
branch that the workflow reads and writes each run.

Workflow: `.github/workflows/daily-paper-run.yml` → `scripts/paper_cron.sh`.

Data comes from Yahoo's chart API — keyless, so **no secrets are required**. The
Robinhood MCP is used instead only if `ROBINHOOD_MCP_URL`/`ROBINHOOD_MCP_TOKEN`
are ever set (its OAuth only completes inside an interactive MCP client session, so
in practice CI always uses Yahoo).

## One-time setup

### 1. Seed `paper-state` with your current cache + record

CI must start from the cache you already have — mean-reversion needs the full
lookback history, and this preserves the existing forward anchor. Do **not** let
it cold-start. From your live checkout (which has `data/` and `journal/`), on a
clean working tree:

```bash
git fetch origin
git worktree add -f --detach /tmp/seed origin/main
cp -r data journal /tmp/seed/
( cd /tmp/seed
  git switch -c paper-state
  git add -Af data journal
  git -c user.name=paper-bot -c user.email=paper-bot@users.noreply.github.com \
      commit -m "seed paper-state: cache + forward record"
  git push -u origin paper-state )
git worktree remove -f /tmp/seed
```

### 2. Enable and smoke-test

- **Actions** tab → enable workflows if prompted.
- Open **daily-paper-run** → **Run workflow** (the `workflow_dispatch` button) to
  trigger a run now instead of waiting for the schedule. Watch the log: it should
  restore state, fetch, report `appended N day(s)`, and push `paper-state` only if
  something changed.

## Alerts

Alerting lives in `.github/workflows/paper-run-alert.yml`, not inside the run
itself — an in-job `if: failure()` step races the 6h cancellation cap and never
fires on `cancelled` conclusions. Two triggers feed one issue labeled
`paper-run-failure`:

- **`workflow_run`** fires when `daily-paper-run` finishes on `main` with any
  conclusion other than `success` (`failure`, `cancelled`, `timed_out`, ...)
  and opens/comments on the issue with the run URL. A `success` conclusion
  comments "Recovered" and closes the issue if one is open.
- **Dead-man's switch** (`37 20 * * 1-5` UTC, after the run's worst case): if no
  successful `daily-paper-run` in the last 30h — 78h on Mondays to span the
  weekend — it alerts "No successful daily-paper-run since <timestamp>". This
  also catches the workflow never starting.

GitHub emails the repo owner/watchers on new issues, so a broken run reaches
you without watching the Actions tab — though issue emails depend on the
owner's GitHub watch and notification settings. `workflow_run` alerts run
from the default branch's copy of `paper-run-alert.yml`, so they only take
effect once merged to `main`. To test: **Actions → paper-run-alert →
Run workflow** (`workflow_dispatch`) exercises the dead-man's check; the
`workflow_run` path fires automatically the next time `daily-paper-run`
completes.

### Notion mirror (Agent HQ)

A second, independent job (`notion`, `scripts/notion_notify.py`) posts the
same outcomes to the Agent HQ workspace in Notion so they show up live on
your phone between Claude sessions. It runs after the issue-alert job with
`if: always()` and a 3-minute cap, so a checkout or mirror problem can never
delay or silence the GitHub issue. It never touches the forward record and
can never fail anything (`continue-on-error` semantics in the script: it
exits 0 on any error).

- **Success** posts a status comment on the pinned "Daily paper run" thread —
  scored days, compounded cumulative return, and last scored date per judged
  record, read read-only from `journal/forward/*/returns.csv` on `paper-state`
  — then closes any open alert row as "Recovered".
- **Failure / dead-man alert** opens-or-comments a Threads row
  (`CI event key = daily-paper-run`, `Kind = Alert`) and @-mentions you, which
  is what actually reaches your phone.
- **Dead-man ok** posts nothing.

Setup: add a `NOTION_TOKEN` repo secret (Notion integration token with access
to the Threads data source and the project page). Without it the step prints a
note and exits 0. To prove the bridge live on demand: **Actions →
paper-run-alert → Run workflow** and pick `notion_test = success` or
`failure` — every Notion message gets a `[test]` prefix, test runs use the
separate `daily-paper-run-test` CI event key so they can never touch a real
alert row, and nothing else changes (the issue logic is untouched).

## Notes

- **Schedule is UTC.** `17 11 * * 1-5` = 11:17 UTC weekdays. Edit the cron in the
  workflow to move it; GitHub has no per-timezone cron and may start a few minutes
  late under load.
- **`appended 0 days` is normal** until the whole 65-name basket has settled the
  next trading day (the realized-day guard). Not an error.
- **Dead names.** A symbol Yahoo stops serving is skipped with a warning; the
  full-coverage guard in `forward.py` then freezes the record until the name is
  dropped from the universe.
- **Known drift line.** Every run prints `recorded 2026-07-09 = -0.000162203 but
  recomputes to -0.000164699` for `mean_reversion`. That day was averaged over 66
  names including XOM, dropped on 2026-07-14 (its leg was flat); the recompute
  uses today's 65 and the ratio is exactly 66/65. The record is left as written
  (decided 2026-09-17). Any *other* date or record drifting is real.
- **Reading the record.** The latest cache + record always sit on the
  `paper-state` branch; `git fetch && git show origin/paper-state:journal/...` or
  regenerate the dashboard from a checkout of it.
- **Paper only.** No broker token is set (`LIVE` unset), so nothing trades.
