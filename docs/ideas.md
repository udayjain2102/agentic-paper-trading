# Ideas board

One entry per hypothesis: where it stands, the bar it is judged by, what to know
before trusting it, and what happened to it. Adapted from the card protocol in
GiacomoGhi/ath-quant-desk (2026-12-03), minus its agents and platform.

Rules:

- **Bar before data.** An idea gets an entry, with a link to its bar, before its
  first scored run. The bar is never edited after that.
- **Hold-out once.** A hold-out or judgment run happens once. A fail retires the
  idea; it is never retuned. A variant is a new entry with its own bar.
- **Warnings travel.** A finding that doesn't fail the bar but matters goes under
  Warnings, one dated line each. Nobody removes one; anything built on the idea
  repeats them.
- **Nothing is deleted.** Retired ideas move to the bottom with the date and reason.
- **Log every step.** One line per step, newest last:
  `2026-12-03 · who · what happened → stage`.

Stages: `spec` → `built` → `validation` → `hold-out` / `forward record` →
`judged` → `live` (guarded, small money) or `retired`.

## Direction

- 2026-12-04 · owner · option A, verdict only. No new builds or forward records
  after 2026-12-04; only maintenance of the daily run. The answer comes from
  the existing judgments: 2027-02-02 (`mean_reversion_real`, `agent`) and
  2027-03-02 (`agent_ctx`). If `mean_reversion_real` passes, small capped real
  money goes through the live bridge (PR #74). If all fail, write it up and
  close. `earnings_8k_drift` is kept as a future update.

## Active

### mean_reversion_real — forward record

- Bar: README, "The bar, written down (2026-09-03)". Judged on the first run on
  or after **2027-02-02**.
- Warnings:
  - 2026-11-13 · `pit_universe` · on a yearly-rebuilt top-65 list the backtest
    Sharpe was 0.36 vs 0.54 on the fixed 65: about a third of the fixed-list
    result is hindsight in picking the names. Delisted names are still missing,
    so even 0.36 is an upper bound.
  - 2026-11-13 · `other_markets` · the rule is weaker off the chosen names
    (Sharpe 0.38 on 200 other US stocks, CI -0.03 to 0.81).
  - 2026-12-04 · `backtest.net_returns(fill="next_open")` books no
    close-to-next-open gap on the exit leg of a position change. Measured
    read-only on the frozen series: cum return +0.95% recorded vs +1.49% with
    the gap booked. Codex ruling (owner's meeting chat, 2026-12-04, owner
    present): preserve the frozen series and publish the corrected figure
    alongside it at judgment.
  - 2026-12-26 · the conviction gate, not a price recovery, makes 94% of the
    sales (376 of 402), after a median hold of 3 trading days. The record tests
    the rule plus this gate, not plain mean reversion (`docs/ARCHITECTURE.md`).
- Log:
  - 2026-07-21 · forward record started (7bp, next-open fills)
  - 2026-09-03 · bar written down

### agent — forward record (control LLM)

- Bar: README, same section. Judged on or after **2027-02-02**.
- Warnings (the model switches also apply to `agent_ctx`):
  - The decider changed twice: the original 49b model until 2026-09-03,
    `nemotron-3-super-120b-a12b` until it stopped being served on 2026-10-19,
    then `nemotron-3.5-super-vl-120b-a12b` from 2026-11-12 (`docs/ARCHITECTURE.md`).
  - Every call failed from 2026-10-28 through 2026-11-04 (0 good decisions a
    day). That counts against bar criterion 3, fewer than 10% of candidate
    days excluded.
  - 2026-12-04 · from 2026-07-16 to 2026-11-13 the price cache held bad HON
    bars for 2026-04-01 to 2026-07-02: unadjusted for the 2026-06-29
    separation, plus thin when-issued quotes (06-15 close 200.0 on 401
    shares). That inflated HON's `vol_20d` in this record's six HON decisions
    from 2026-07-24 to 2026-07-31. Bound: about 0.2% of record return if every
    one had flipped. Rule records unchanged (positions recomputed, 0 diffs);
    `agent_ctx` starts after the window. Not re-decided: the decider is frozen.
  - 2026-12-04 · `backtest.net_returns(fill="next_open")` books no
    close-to-next-open gap on the exit leg of a position change. Measured
    read-only on the frozen series: cum return -7.91% recorded vs -8.69% with
    the gap booked. Codex ruling (owner's meeting chat, 2026-12-04, owner
    present): preserve the frozen series and publish the corrected figure
    alongside it at judgment.
  - 2026-12-26 · late decisions. Of 107 scored days, 7 had every decision saved
    before the market open they are credited with, 26 during that session and 74
    after it closed (save times from `paper-state` history, `2b75d290`). Prompts
    held only older prices, so nothing looked ahead, but most of these trades
    could not have been placed at the assumed price. The main cause is GitHub's
    timer: the last 80 scheduled runs started a median of 6.5 hours after 11:17
    UTC. Retries and outages add more.
  - 2026-12-26 · 6,039 of 6,076 long or short decisions (99.4%) match the
    direction of the stock's 5-day return, one of the four numbers in the
    prompt. The agent stayed flat 944 times. No plain 5-day momentum record was
    ever run beside it, so this record cannot show that the model adds anything.
- Log:
  - 2026-07-24 · forward record started
  - 2026-09-03 · bar written down; first model switch
  - 2026-11-12 · second model switch

### agent_ctx — forward record (LLM plus market context)

- Bar: README, same section, criterion 4 is the hypothesis. Judged on or after
  **2027-03-02**.
- Warnings:
  - 2026-12-03 · The pre-recovery snapshot had 39 of the 90 scored days it
    needs. With 59 trading days until 2027-03-02, it could miss at most 8 more.
    The same snapshot had 81 of 110 for `mean_reversion_real` and 64 of 90 for
    `agent`, with 40 trading days until their 2027-02-02 judgment.
  - 2026-12-04 · the daily run is repaired (hang fix, PR #79, merged
    2026-12-03) and scheduled run 47410979715 succeeded on 2026-12-04. Counted
    from `returns.csv` on `paper-state` after that run: `agent_ctx` 56 scored
    days (last 2026-11-20) of the 90 it needs; `agent` 85 (last 2026-11-27) of
    90; `mean_reversion_real` 95 (last 2026-12-02) of 110.
  - 2026-12-04 · `backtest.net_returns(fill="next_open")` books no
    close-to-next-open gap on the exit leg of a position change. Measured
    read-only on the frozen series: cum return -3.10% recorded vs -4.20% with
    the gap booked. Codex ruling (owner's meeting chat, 2026-12-04, owner
    present): preserve the frozen series and publish the corrected figure
    alongside it at judgment.
  - 2026-12-26 · late decisions. Of 78 scored days, 4 had every decision saved
    before the market open they are credited with, 22 during that session and 52
    after it closed (save times from `paper-state` history, `2b75d290`). Prompts
    held only older prices, so nothing looked ahead, but most of these trades
    could not have been placed at the assumed price. Same cause as `agent`.
  - 2026-12-26 · 3,758 of 3,828 long or short decisions (98.2%) match the
    direction of the stock's 5-day return. Same missing baseline as `agent`.
- Log:
  - 2026-09-03 · first scored day on `paper-state` (README says started 2026-09-04)

### earnings_8k_drift — parked; do not start as designed (owner 2026-12-22); bar frozen, no record started

- Bar: `docs/superpowers/specs/2026-12-03-earnings-8k-drift-design.md`, frozen
  2026-12-04. Objections and responses are in
  `.agents/tasks/earnings-8k-drift.md`. (Both files are not on main yet.)
- Warnings:
  - 2026-12-03 · survivorship, a hold-out shared with `text_signal`, and
    data provenance can't be closed on 2022–2025, so it is judged on a
    forward record only (option B, chosen by the owner).
  - 2026-12-03 · overlaps `mean_reversion`, which buys pullbacks, and big
    negative earnings reactions are pullbacks.
  - 2026-12-22 · the 18-month test has a low chance of passing even if the
    edge is real, because the sample is small and the lines are strict: about
    133 events are selected and 118 get a portfolio slot. In a simulation
    (`experiments/earnings_8k_power.py`, which lists every setting; synthetic
    returns, real filing dates from February 2019 to July 2020), a true 1%
    average drift before costs passed 7% of the time with line 3 waived, and
    3–21% across the eight settings tried. All five lines passed 0% by default
    and at most 11%, in an unusually calm market. Line 3 paired 65% of selected
    events by default (50–87%) against the required 80%. This is a check of the
    test, not evidence about the edge, and it does not replace the bar's
    pre-start checks.
- Log:
  - 2026-12-03 · owner picked it from Codex's three candidates → spec
  - 2026-12-03 · Codex gate 1, rounds 1–4: blocked. The timezone objection
    was resolved; it is fixed on `text-signal-b` (`bc322ee7`) and Claude
    checked it against SEC pages. Round 4 is still open on: announcement
    date, retroactive exits on delisting, how open positions are valued at
    forward judgment, NYSE calendar coverage past 2028, and benchmark
    membership fixed at entry.
  - 2026-12-03 · owner chose option B, forward only (no historical hold-out).
    From round 7 Codex authors the bar and Claude red-teams it (owner's
    choice). A parallel v3 from another session was dropped.
  - 2026-12-03 · gate 1 passed at round 9, with one FIX (an unresolved split
    should exclude a record, not void the judgment) for Codex to make before
    the bar is frozen. Next: owner's chain-B design approval. Nothing built
    or scored.
  - 2026-12-04 · Codex applied the FIX (round 10) and Claude checked it → bar
    frozen. Next: owner's chain-B approval of the daily-run design.
  - 2026-12-04 · owner deferred the chain-B build approval until the
    stock-split check on the existing forward records reports. No build before
    then; the 18-month clock starts only when the owner starts the record.
  - 2026-12-04 · stock-split check on the existing forward records: no judged
    record affected beyond the known HON July bound (see `agent`).
  - 2026-12-04 · owner chose option A (verdict only) → parked as a future
    update. Bar stays frozen as of gate 1 round 10; no build, no record started.
  - 2026-12-05 · owner un-parked the build only. A disabled engine is on
    `claude/earnings-8k-drift-2b9173` (`46b29ad1`); no record started.
  - 2026-12-22 · Claude simulated the test's chance of passing (see Warnings).
    Owner: do not start it as designed → stays parked. A redesign is a new
    entry with its own bar and a shown chance of passing at a stated edge size.
  - 2026-12-22 · Codex reviewed the simulation: conclusion stands, with fixes.
    It showed the first version overstated the matching problem (a calm market
    passes about 11%, not at most 2.5%). Fixed and rerun; figures above are final.

### own_neural_network — validation (development data only; exam sealed)

- Bar: `neuralnet/DESIGN.md`. The final exam (2025-01-01 on) is scored once, for
  one locked model, after Codex passes the exam bar.
- Warnings:
  - 2026-12-22 · delisted companies are missing before about October 2024, so
    every 2016-2024 figure is biased in a direction we can't be sure of.
  - 2026-12-22 · learning every quarter did not beat training once (rank
    correlation 0.0245 vs 0.0283, difference -0.0038 [-0.0109, 0.0031]).
  - 2026-12-22 · no portfolio rule met its bar. B10 is the only one ahead of the
    average stock after costs (+1.5% a year, 95% range -3.9% to 7.4%), and it was
    chosen after seeing B8 and B9 on the same years.
- Log:
  - 2026-12-22 · owner · build our own network, keep the NVIDIA agents → spec
  - 2026-12-22 · Codex · conditional go for development, exam sealed → built
  - 2026-12-22 · corrected run `f7f0191e`; B7, B8, B9, B10 dropped; 7 of 20
    recipe changes used; portfolio-rule experiments stopped → validation

### mean_reversion — forward record, continuity only (not judged)

- Warnings:
  - 2026-09-17 · the daily "2026-07-09 recomputes to" drift line is XOM leaving
    the universe (66 → 65 names). Known; the user chose to keep the line.
  - 1bp close fills flatter the result; `mean_reversion_real` is the honest number.

## Retired

- 2026-12-04 · `text_signal` · fails the tightened bar on the full filings
  cache (within-symbol IC and paired ΔIC vs symbol-only both fail); the text
  adds nothing beyond company identity. Hold-out never scored. Full entry below.
- 2026-12-04 · market-relative reversal · v1 bar failed Codex gate 1; v2 bar
  never re-reviewed, the recommendation was not to pick it, and the owner
  retired it. Never scored. Drafts kept on branch `claude/rnd-new-bars-39d0f7`
  at `b75e8b37` (`docs/superpowers/specs/2026-12-03-market-relative-reversal-design.md`).
- 2026-12-04 · 12-1 relative strength · v1 bar failed Codex gate 1 and Codex
  agreed to drop it; the owner retired it. Never scored. Draft kept on the
  same branch (`docs/superpowers/specs/2026-12-03-relative-strength-12-1-design.md`).
- 2026-12-03 · `model` · no judgment date, no days ever saved, backtest rank IC ≈ 0.
- 2026-12-03 · `agent_open` · no judgment date; spent rate limit the judged records need.
- 2026-12-03 · `agent_v2` · no judgment date; same rate-limit cost.
- 2026-12-03 · `momentum` · only used as a test fixture.
- 2026-11-13 · `trade_filter`, `trade_filter_split` · failed their bars
  (see `experiments/README.md`).

### text_signal — retired 2026-12-04 (owner): fails the tightened bar on the full cache; hold-out never scored

- Bar: `docs/superpowers/specs/2026-11-22-text-signal-model-design.md`,
  "Pass bar". Hold-out is 2022-01-01 to 2025-05-31, scored once with
  `experiments/text_signal_b.py --holdout`. Tightened 2026-12-04 (two added
  lines, see the Log); full text in `.agents/tasks/text-signal-stage-b.md`,
  not on main yet.
- Warnings:
  - 2026-11-22 · the 65 names are today's large caps over the whole window, so
    any backtest figure is an upper bound.
  - 2026-12-04 · the validation pass is company identity, not filing text:
    a symbol-only model scores the same (IC +0.071 vs +0.070 for the text
    model), and text scores demeaned within symbol give IC +0.021 with a CI
    that crosses 0. (Codex notes that +0.021 demeaned the scores only, a
    different statistic from the one in the tightened bar.)
  - 2026-12-04 · commit `97a85c36` on `text-signal-b` pre-registers a weaker
    hold-out gate (scores-only within-symbol demeaning, no paired ΔIC) that
    does not match the tightened bar. Do not run `--holdout` under it.
  - 2026-12-04 · the tightened bar was written after validation had already
    passed the original bar, and it was scored on the same 3,111 validation
    rows. That breaks this board's "bar before data" rule, so the fail is a
    post-hoc check, not a pre-registered one. The retirement is the owner's
    decision on that evidence. A future text variant needs a new entry with
    its own bar, written before any data is scored.
- Log:
  - 2026-11-22 · spec and Stage B plan written; staged B → A chosen by the user
  - 2026-11-22 · EDGAR fetch, labels, splits, pass bar and Stage B harness built
    (branch `text-signal-model`) → validation
  - 2026-12-03 · Stage B pre-run fixes landed on `text-signal-b`. There were no
    `text_signal_b` rows in `experiments/results.jsonl` for validation or hold-out.
  - 2026-12-04 · validation (2019–2021, n=3111) passed all 8 grid points on the
    original bar; best C=10, mf=100k, IC +0.070 [+0.028, +0.116].
  - 2026-12-04 · owner tightened the bar, Codex wrote the lines: a pass also
    needs within-symbol IC with CI lower bound > 0, and paired ΔIC vs the
    symbol-only model with point and CI lower bound > 0. Reported ΔIC is about
    −0.001. A partial check on n=436 fails both new lines. Retirement waits for
    the rerun on the full filings cache (running in another session). Hold-out
    stays sealed.
  - 2026-12-04 · full-cache rerun (20,942 filings, 3,111 validation rows,
    63 symbols, 36 months; locked C=10, mf=100k, no grid re-pick): pooled IC
    +0.0704 [+0.0275, +0.1158] pass; tercile spread +0.00753 pass; within-symbol
    IC +0.0541 [−0.0479, +0.1654] FAIL; paired ΔIC vs symbol-only −0.0010
    [−0.0404, +0.0375] FAIL. Codex, an independent script and
    `ts.tightened_bar` agree to 4 dp. The filing text adds nothing beyond
    company identity. Hold-out gate fixed (`001d7f7e`, `text-signal-b`) and
    never run → retired (owner sign-off 2026-12-04)
