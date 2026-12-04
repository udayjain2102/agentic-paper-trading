# Earnings 8-K drift — design and pass bar

Date: 2026-12-03. Status: **draft bar v2, not picked.** Proposed by Codex
2026-12-03; bar drafted by Claude (rnd-team step 1), revised after Codex gate
1 (FAIL on v1; objections and responses in `.agents/tasks/rnd-new-bars.md`).
Not on `docs/ideas.md`.

## Hypothesis

After a large cap files its earnings 8-K, its price keeps moving for some
weeks in the direction of the reaction around the filing (post-earnings
drift). We have no consensus estimates and no press-release timestamps, so
the surprise is proxied by the **stock's market-adjusted reaction over the
two sessions ending at the first close after the 8-K is public**. The claim is
narrowed to **post-filing drift on a frozen basket of 64 large caps**, not a
general US large-cap claim.

Hypothesis: **holding a name for 20 sessions after a positive reaction beats
holding every reporting name over the same windows, after cost, and beats a
beta-matched control.**

Prior, stated before any data: the literature finds the drift has shrunk to
near zero in large, liquid US stocks since the 2000s (e.g. Chordia et al.
2009; Martineau 2022). A null result is the expected one.

## Events (fixed now)

- Source: SEC EDGAR 8-Ks for the 64 non-SPY names, fetched by CIK.
  `src/rhagent/edgar.py` (branch `text-signal-model`) is reference only.
- Earnings event: an 8-K whose `items` include `2.02`. If a symbol has
  several 2.02 filings within 10 sessions, only the first counts. 8-Ks with an
  empty `items` field are counted and reported, never guessed.
- **Timestamp:** `acceptanceDateTime` is **UTC** (the trailing `Z` is real;
  corrected on `text-signal-b` in `bc322ee7`, pinned on AAPL
  0000320193-24-000120; the `text-signal-model` branch still has the old
  New-York reading). Parse the offset and convert to America/New_York.
- **Event day d0** = the first NYSE session whose actual close (16:00, or
  13:00 on early-close days) is strictly after acceptance.
- **Reaction** (beta-adjusted): `R = r_i(d0−2 close → d0 close) − β_i ×
  r_SPY(same window)`, with β_i the OLS beta of daily returns over the 252
  sessions ending d0−3. The two-session window covers a press release issued
  up to one session before the 8-K (release Monday after close, 8-K Wednesday
  morning). Known at d0's close.
- **Holding window:** buy at the open of d0+1, sell at the open of d0+21 (20
  full sessions held, overnight gaps included). Sessions counted on the NYSE
  calendar, not on each ticker's bars.

## Sleeves (fixed now, no grid)

- **Signal sleeve:** each event with R > 0 opens a position of 1/64 of NAV at
  d0+1 open, closed at d0+21 open. Overlapping windows on one symbol extend
  the hold (union).
- **All-event sleeve:** same, for every event regardless of R.
- **Beta-matched control:** the signal sleeve's positions, each paired with a
  short SPY leg of β_i × the position (β as above), so the residual is the
  stock-specific drift. Used for the event-level test below; it is an
  analysis leg, not a tradeable claim.
- Scoring: one holdings-and-cash replay per sleeve. Old holdings earn close →
  next open, new holdings earn open → close; 7 bp per side on traded
  notional; no rebalancing between entries and exits (weights drift).
  `backtest.net_returns(fill="next_open")` is **not** used (it drops the
  overnight gap on exits, gate 1). P&L dated by realisation session; drawdown
  includes opening NAV.
- Synthetic tests before any scored run: next-open entry; exit at the d0+21
  open earning the overnight gap; both fees; an early-close day moving d0; a
  UTC acceptance at 19:05Z (15:05 ET) staying on its own session; a missing
  ticker bar not shifting the window.

## Pass bar

**Universe.** The 64 non-SPY names at the lock date, as a named cohort.
Standing warning: today's large caps over the whole history; delisted and
acquired names are missing, and on an event spread the bias can go either way
(an omitted −25% delisting in one sign group can flip the spread). Historical
figures are survivor-conditional screening. Confirmation claims are about this
cohort only; a name that leaves during confirmation is carried to its actual
terminal proceeds.

**Primary metric (all three must hold).**
1. Sharpe(signal sleeve) − Sharpe(all-event sleeve) on common realisation
   dates; 95% two-sided CI from a paired circular block bootstrap (21-session
   blocks, 2000 draws, seed 0, ≥ 10 blocks); CI lower bound > 0.
2. Event level: mean 20-session **beta-adjusted** return (stock minus β ×
   SPY, open d0+1 → open d0+21, net of 14 bp) for R > 0 events minus R < 0
   events; 95% CI from a bootstrap that resamples **calendar weeks of d0**
   with all their events and overlapping windows together (so adjacent-session
   entries across a month boundary stay in one draw); lower bound > 0.
3. Signal sleeve's own Sharpe 95% CI lower bound > 0 and cumulative net
   return > 0 (an after-cost edge, not "less bad than the benchmark").

Reported, not criteria: SPY over the same days; signal sleeve at 15 bp per
side (a fail there is a Warning).

**Costs.** 7 bp per side at the open, paper-scale notional (standing
assumption, not validated against auction data here).

**Multiplicity.** One rule, one horizon, one threshold (sign of R), one
reaction window, declared here. Related on the same events: `text_signal`
Stage B scores all 8-Ks (2.02 included) on 5-day labels relative to the
equal-weight 65, and its harness selects among **8** validation fits. The
"8-K events predict returns" family therefore holds up to 9 candidate rules
on shared historical windows. Historical results here are screening only;
confirmation is on post-lock events with one frozen rule, so its own 95%
threshold stands.

**Splits.** An event belongs to a split only if its acceptance time **and**
its whole holding window (d0+1 open → d0+21 open) fall inside it; straddlers
are dropped. Earlier bars may be used for β and reaction warm-up.
- *Screen 1* (seen): acceptance 2005-01-01 → 2021-12-31. One run. Fails any
  primary line → retired.
- *Embargoed:* acceptance 2022-01-01 → 2025-05-31 (`text_signal`'s hold-out).
  Not touched until Stage B's hold-out verdict is written. Afterwards it is
  seen data and may be reported, never as confirmation.
- *Screen 2* (prices seen, filings unscored): acceptance 2025-06-01 → lock
  timestamp L. Reported, not confirmation: the locked mean-reversion preset
  was selected on prices from 2025-06-02, and the forward records watch them.
- *Confirmation:* events accepted after L (UTC, recorded in this file's
  commit when picked), with full windows closed by the judge date J. J is
  fixed at pick time as the first date giving **≥ 500 confirmation events**
  (about two years). Scored once, retrospectively from caches; nothing on the
  daily path. Fewer than 500 events at J → inconclusive.

**Who has already seen each data window.**

| Window | Seen by | Status for this idea |
|---|---|---|
| 8-K events 2005-01 → 2018-12 | `text_signal` Stage B training labels (5-day, all items) | seen, close kin |
| 8-K events 2019-01 → 2021-12 | `text_signal` Stage B validation, being run by another session | seen |
| 8-K events 2022-01 → 2025-05 | reserved `text_signal` hold-out | **embargoed** |
| 8-K events 2025-06 → L | filings unscored; prices seen (forward records, since_selection, ft15, preset selection) | screen 2 only |
| Fixed 65 prices 1995–2026 | mean-reversion family, retired price model, momentum replay runs | seen, other signals |
| Events after L | nobody | **only confirmation** |

**Power.** Draft arithmetic only. Per-event SD of 20-session beta-adjusted
returns ≈ 7% (assumed). With 500 balanced independent events the spread's SE
≈ 0.63%; an observed spread of ≈ 1.23% clears the bar, a true 1.2% passes
about half the time, and 80% power needs a true spread ≈ 1.75% per 20
sessions — before season clustering and the two other primary lines, which
lower joint power further. Published large-cap drift is below that. **Even
at 500 events this is a pilot sized for a large effect only.**

**Data preconditions (build checks and records before any scored run).**
- Timestamps: verify the UTC reading on ≥ 20 earnings 8-Ks across 2005–2025
  and both DST regimes, against the EX-99.1 dateline or release time; record
  the share of filings accepted more than one session after the release (the
  two-session reaction window misses those).
- Total return for stock and SPY (dividends credited on ex-date).
- `SEC_USER_AGENT` from the environment; no personal details in code.

## Note for the `text_signal` owner (not this idea's to fix)

Gate 1 reported that Stage B's hold-out builds labels before applying its end
date filter, so a filing accepted 2025-05-30 after the close can enter the
printed count with a label in June. Relayed via the tracker, not changed here.

## Warnings that travel

- 2026-12-03 · fixed cohort = survivorship-conditional; delisted names missing.
- 2026-12-03 · no press-release timestamps; the reaction is anchored to the
  8-K plus one prior session.
- 2026-12-03 · events 2022-01 → 2025-05 embargoed for `text_signal`.
- 2026-12-03 · literature prior is ≈ 0 drift in large caps; confirmation sized
  for a large effect only.
