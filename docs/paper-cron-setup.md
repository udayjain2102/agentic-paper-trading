# Daily paper collection and checkpoint recovery

The [daily workflow](../.github/workflows/daily-paper-run.yml) is configured
for 11:17 UTC on weekdays (`17 11 * * 1-5`). It shares a queue with the
[manual checkpoint workflow](../.github/workflows/paper-checkpoints.yml).
Only the daily workflow runs the collector. A manual dispatch of the daily
workflow **does** write paper state, but cannot select a verdict.

## Operating requirements

Use a full source checkout and an existing, reviewed `origin/paper-state`
history. Restrict writers, protect both branches from history rewrites and
maintain a separate backup. Report hashes catch accidental changes. The
repository and its authorized writers remain trusted. This repository is public. The `paper-state` branch contains simulated
account history, model decisions and memory. Only use simulated inputs and
keep personal information, brokerage records and credentials out of these
files. The collector explicitly selects files for publication. Local ignore
rules cannot protect files already committed or selected for publication.
Never seed or repair it by copying an entire working directory. If the state
branch is missing, stop and restore the verified history from backup.

The jobs run from `main` with repository contents write access and Actions
read access. They install Python 3.12.13 with `requirements.txt` and
`constraints-paper.txt`, run the offline tests and use the GitHub CLI for
scheduled-run history. `constraints-paper.txt` pins every package they install.
Prices always come from Yahoo, even if Robinhood credentials exist.
`NVIDIA_API_KEY` enables both agent ticks. A missing
model key skips those ticks and blocks their due assessments. Only the
deployment step needs `VERCEL_TOKEN`. Without it deployment is skipped.

## What a run saves

1. `scripts/paper_cron.sh` starts the Python collector. It restores only
   permitted cache and journal files to a temporary directory, leaving
   the local checkout alone. It checks settled prices for the entire
   configured universe. Yahoo can publish a settled close late, so an
   incomplete refresh is retried every 15 minutes within a 75-minute limit.
   If it is still incomplete, or only a retry on a later UTC day succeeds,
   all ticks are skipped and the next run catches up.
2. After refresh, each record can succeed or fail independently. A model
   outage can leave valid failed decisions for later retries. A complete
   staged update interrupted during replacement is finished before saving.
   If recovery fails the prior Git version of that record stays intact.
   The paper account runs with a mock broker and its own receipts.
   Old accounts used the UTC job date. On a repeated settlement the account
   requires a matching completed legacy run and skips duplicate execution.
3. Even without price changes, a scheduled attempt persists a state commit
   identifying the run, attempt, code, refresh coverage and per-record status.
   A stale push fails without forcing or rebasing. The local `--push` option
   is reserved for a deliberate paper-state writer and never certifies a run.
4. A separate commit records the due judgment under `checkpoints/YYYY-MM-DD/`.
   The public renderer reads only approved inputs and verified reports.
   The deploy step requires a single `index.html` with the public badge.
   It rejects symlinks, extra files and pages with a private badge.

## Read without collecting or deploying

From the source checkout, with the environment from the [README](../README.md)
installed, use the following commands.

```bash
git fetch origin main paper-state
PYTHONPATH=src .venv/bin/python scripts/verdict.py --checkpoint-repo .
.venv/bin/python scripts/checkpoint.py --render site/index.html
```

A nonzero verdict command exit flags a pending, blocked or due unavailable
checkpoint. Read the criteria to see the performance outcome. Local files
under `--state` and simulated dates under `--today` are previews.

## Recovery

- Select the first scheduled run created in UTC on or after each judgment
  date, attempt 1. Manual runs, reruns, subsequent daily ticks and backfills
  never replace it. No eligible attempt means pending. A completed attempt
  without a state commit blocks the judgment, even if setup or tests failed
  before collection. One unusable record blocks only results that need it.
- If state was saved but publication failed, select **paper-checkpoints**
  on main and choose **retry-publication**. It reuses the original evidence
  and requires matching evaluator code and scoring dependencies. If these
  changed, recover the original evaluator and environment under review.
  Never substitute a more recent data revision or regenerate frozen returns.
- For a display or deployment failure, choose **render**. This reads the
  current fetched history and deploys the public page if configured. It
  never runs a model or rewrites the decision. A conflicting report, edited
  history, ambiguous run or missing dependency requires investigation.
- On a local interrupted forward tick, preserve the record and its
  `.pending` directory together. Rerunning the same tick finishes that batch
  before deciding new dates. Stop if the decision log and positions disagree.
  Restore the consistent set from verified history. Do not delete the log.

## After February

First preserve the February 2, 2027 report. A failed rule means “no evidence
of edge” and calls for stopping daily collection. A passing rule with a failed
control calls for retiring that control. A report cannot change schedules.
The owner approves and applies the collection change on main.

If collection ends, **before the March checkpoint**, run **paper-checkpoints**
with **confirm-collection-ended**, the first stopped date (`YYYY-MM-DD`),
and the full main commit SHA of the approved change to the daily workflow or
collector. The date must fall on or after the February run and before March 2.
The command checks the February outcome and change history and rejects
contradictory successful ticks. The owner still verifies what the change
actually stopped. This records March as **unavailable**. A missing day alone
cannot prove a stop. An existing March result cannot be overwritten.

If the rule's February result is **blocked**, the
[README](../README.md#the-bar-written-down-2026-09-03) treats it like a fail. The
owner removes the daily `schedule` on main **before March 2**. Any scheduled run
on or after that date would still publish a March report. Do not run
**confirm-collection-ended**: it needs a reported result for the rule and refuses
a blocked one. With no scheduled run, March stays pending in the reports. Write
in the README that it is unavailable, and why. Never add or edit files under
`checkpoints/` by hand.

If all required records continue, the first scheduled run on or after
March 2, 2027 compares context to both controls on their shared days.
February remains unchanged.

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

## Reading daily output

A run may append zero days while the following bar is still missing. Review
new drift warnings against the preserved inputs. One documented exception
is the original `mean_reversion` record on 2026-07-09, calculated over 66
names including XOM before the universe changed to 65. Keep it as recorded.
