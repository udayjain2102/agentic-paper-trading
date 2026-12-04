# Earnings 8-K drift — design and pass bar

Date: 2026-12-03. Status: **draft bar, not picked.** Proposed by Codex
2026-12-03; bar drafted by Claude (rnd-team step 1). Not on `docs/ideas.md`.

## Hypothesis

After a large cap reports earnings, its price keeps moving in the direction
of the first-day reaction for some weeks (post-earnings announcement drift).
We have no consensus estimates, so the surprise is proxied by the
**announcement reaction**: the stock's return net of SPY across the first
session close after the earnings 8-K is public. The hypothesis: **holding
names after a positive reaction, for 20 trading days from the next open,
beats holding every earnings name over the same windows, after cost.**

Prior, stated before any data: the literature finds the drift has shrunk to
near zero in large, liquid US stocks since the 2000s (e.g. Chordia et al.
2009; Martineau 2022). A null result is the expected one.

## Events (fixed now)

- Source: SEC EDGAR 8-Ks for the 64 non-SPY names, fetched by CIK.
  `src/rhagent/edgar.py` on branch `text-signal-model` is reference only; the
  build may import from it once that branch is merged, or copy the fetch.
- Earnings event: an 8-K whose `items` include `2.02`. If one symbol has
  several 2.02 filings within 10 trading days, only the first counts.
- Timestamp: EDGAR `acceptanceDateTime`, read as America/New_York wall time
  (the `text_signal` convention, `ACCEPTED_TZ`).
- **Event day d0** = the first trading session whose 16:00 close is strictly
  after acceptance. (Accepted 07:00 or 09:45 → that day; accepted 16:05 →
  next session.) Using the session close rather than the open avoids the trap
  where a pre-market press release is followed by an 8-K accepted after 09:30:
  the reaction happened that day, and an open-based rule would skip it.
- Reaction: `R = close_i(d0)/close_i(d0−1) − close_SPY(d0)/close_SPY(d0−1)`.
  Known at d0's close.
- Holding window: open of d0+1 through close of d0+20 (20 sessions). Entry is
  always at least one full session after acceptance.

## Sleeves (fixed now, no grid)

- **Signal sleeve:** symbol i is held (1) on every day in an event window with
  R > 0, else 0. Overlapping windows for a symbol are a union.
- **Benchmark sleeve:** symbol i is held on every day in every event window,
  regardless of R.
- Both: binary 0/1 positions, `backtest.net_returns(..., cost_bps=7,
  fill="next_open")`, basket = equal-weight mean over the 64 names (k/64
  gross). Same days, same names, same cost path.

## Pass bar

**Universe.** Fixed 64 non-SPY names of `config.yaml`. Standing warning:
today's large caps across the whole window, so figures are survivorship upper
bounds; delisted names missing. Drift that exists only because these names
went on to be winners is not separable here.

**Benchmark.** The benchmark sleeve above (isolates "drift follows the
reaction sign" from "earnings windows earn a premium"). SPY over the same days
is reported, not a criterion.

**Primary metric.** Sharpe(signal) − Sharpe(benchmark) on common days, paired
**moving-block bootstrap** (blocks of 21 trading days, 2000 draws, seed 0;
the build adds a block option to `ledger.compare`). Pass requires **CI lower
bound > 0**.

**Secondary (must also hold).** Event-level: mean 20-day SPY-relative return
net of 14 bp round trip for R > 0 events minus the same for R < 0 events,
with a calendar-month block bootstrap CI (the `text_signal.pass_bar`
convention), lower bound > 0. Signal sleeve cumulative net return > 0.

**Costs.** 7 bp per side, next-open fills.

**Multiplicity.** One rule, one horizon, one threshold (sign of R), declared
here. No horizon, threshold or item-code variants. Related tests already run:
`text_signal` Stage B scores all 8-Ks (2.02 included) on 5-day SPY-free
equal-weight-relative labels; this idea is a second test on the same events,
so the cover report counts k = 2 for the "8-K events predict returns" family.

**Splits.**
- *Screen* (seen, see table): acceptance 2005-01-01 → 2021-12-31. One run.
  Fails the primary → retired.
- *Embargoed:* acceptance 2022-01-01 → 2025-05-31 is `text_signal`'s hold-out.
  **Not touched by this idea until `text_signal` Stage B's hold-out has been
  scored and its verdict written**, so no result here can inform that
  session's locked setup. After that it is seen data and may be reported as a
  second screen, never as confirmation.
- *Confirmation:* acceptance 2025-06-01 onward with full 20-session windows
  closing by the judge date, plus events after the pick date. Judge date fixed
  at pick time; scored once, retrospectively from the caches, nothing on the
  daily path.

A label window may not cross a split boundary: an event belongs to the split
containing d0+20; events whose window straddles a boundary are dropped.

**Who has already seen each data window.**

| Window | Seen by | Status for this idea |
|---|---|---|
| 8-K events 2005-01 → 2018-12 | `text_signal` Stage B training labels (5-day, all items) | seen, close kin |
| 8-K events 2019-01 → 2021-12 | `text_signal` Stage B validation, **being run now** by another session | seen |
| 8-K events 2022-01 → 2025-05 | reserved `text_signal` hold-out | **embargoed** |
| 8-K events 2025-06 → today | nobody has scored filings here; the **prices** are seen (forward records, `trade_filter` since_selection, `trade_filter_split` ft15) | **unseen as an earnings test; only usable confirmation** |
| Fixed 65 prices 1995–2026 | mean-reversion family, retired price model | seen, unrelated signal |
| Events after the pick date | nobody | unseen |

**Power, stated now.** About 64 names × 4 reports a year ≈ 250 events a year,
≈ 125 per sign. Twenty-day SPY-relative returns of large caps have a
per-event SD of roughly 6–8%. The R>0 − R<0 spread over one year then has SE
≈ 7% × √(2/125) ≈ 0.9%, before clustering by season widens it. Confirmation
from 2025-06 to a judge date ~2027-06 (~2 years, ~500 events) gives SE ≈ 0.6%:
it detects a spread above ~1.2% per 20 days. Published large-cap drift is
below that. **Underpowered for the effect the literature expects; adequate
only for a large one.**

**Data preconditions (build checks before any scored run).**
- `ACCEPTED_TZ` was set from one known filing. Before scoring, check it on at
  least 20 earnings 8-Ks spread across 2005–2025 (pre- and post-EDGAR changes)
  against the press-release time, and record the check.
- `items` must be populated for every 8-K kept; filings with an empty `items`
  field are counted and reported, not guessed.
- Price vs total return: dividends over a 20-day window are small but not zero
  and the ex-date can fall inside the window. Record which the pinned price
  pull is; use the same series for both sleeves.
- `SEC_USER_AGENT` comes from the environment; no personal details in code.

## Warnings that travel

- 2026-12-03 · fixed 65 = survivorship upper bound; delisted names missing.
- 2026-12-03 · acceptance timezone assumed from one filing until checked.
- 2026-12-03 · events 2022-01 → 2025-05 embargoed for `text_signal`.
- 2026-12-03 · literature prior is ≈ 0 drift in large caps.
