# Market-relative reversal — design and pass bar

Date: 2026-12-03. Status: **draft bar v2, not picked; recommendation: do not
pick** (see "Power"). Proposed by Codex 2026-12-03; bar drafted by Claude
(rnd-team step 1), revised after Codex gate 1 (FAIL on v1; objections and
responses in `.agents/tasks/rnd-new-bars.md`). Not on `docs/ideas.md`: the
owner picks which idea is queued.

## Hypothesis

The locked `mean_reversion` rule buys a name when its close sits more than one
20-day standard deviation below its 20-day mean. Part of every such dip is the
whole market falling, and market-wide dips are what the agent shorted into on
2026-07-29. The hypothesis: **measuring the dip on the stock's price relative
to the market, instead of its raw price, improves the rule after cost.** It is
one change to one input; nothing else moves.

## Rule (fixed now, no grid)

- Market: **SPY** (one of the 65 cached symbols). SPY is never traded by this
  rule; the tradeable set is the other 64 names.
- Relative price: `rel_i(t) = close_i(t) / close_SPY(t)` on the same total-return
  basis for both legs (see preconditions).
- Signal and targets: exactly `MeanReversion(lookback=20, entry=1.0,
  exit=0.0, allow_short=False, stop=None)` applied to `rel_i` in place of
  `close_i`. Long-only, binary 0/1 per name, unhedged (the holding is the
  stock). Equal target weight 1/64 per held name, as in the forward records.
- Missing data: a session where the stock or SPY has no bar carries the prior
  session's target unchanged and places no order; the rolling window skips the
  missing day for that name rather than emitting a flat target.

Parameters are copied from the locked rule, not chosen. No other setting is
run; a second setting is a new idea with its own bar.

## Scoring requirements (gate 1, apply to rule and benchmark alike)

`backtest.net_returns(fill="next_open")` is **not** used: on a day the target
goes from 1 to 0 it books no return for the close-to-open gap the old holding
still carries (a $100 close sold at a $90 open records −0.07% instead of
−10.07%). Instead:

- One self-financing holdings-and-cash replay per sleeve. Targets decided from
  closes through session t; orders execute at session t+1's open. The old
  holdings earn close(t) → open(t+1); the new holdings earn open(t+1) →
  close(t+1). Cost 7 bp per side on traded notional, including drift
  rebalancing back to 1/64 if that is done (no rebalancing between signals is
  allowed; weights drift until the name's next trade).
- P&L is dated by the session it is realised in, on the NYSE calendar
  (holidays and early closes).
- Drawdown includes the opening NAV.
- Synthetic tests before any scored run: entry at next open; exit earning the
  overnight gap; both fees; exit on the last bar of a window; a missing SPY
  bar; a split on one leg of `rel_i`; an ex-dividend day.

## Pass bar

**Universe.** The 64 non-SPY names of `config.yaml` `strategy.universe` at the
lock date, frozen as a named cohort. Standing warning: these are today's large
caps, so every historical figure is a survivorship upper bound (the
`pit_universe` run: Sharpe 0.36 on a yearly-rebuilt top 65 vs 0.54 on the
fixed 65; delisted names still missing), and the direction of that bias on a
*difference* between two rules is unknown. A name acquired, suspended or
delisted during confirmation is carried to its actual cash or terminal
proceeds, never dropped or held at zero return.

**Benchmark.** The locked rule on raw closes, **`overlay: none`** (the clean
comparator for a one-input change), same cohort, same replay. The configured
incumbent (`overlay: conviction`) and buy-and-hold of the 64 are reported, not
criteria.

**Primary metric.** Sharpe(variant) − Sharpe(benchmark) on common realisation
dates; 95% two-sided CI from a **paired circular block bootstrap** (21-session
blocks, 2000 draws, seed 0, at least 10 blocks of data). The build adds this
option to `experiments/ledger.compare` and checks its coverage on a synthetic
autocorrelated series of the confirmation length. Pass requires **CI lower
bound > 0**.

**Also required (after-cost edge, not just "less bad").** The variant's own
Sharpe 95% CI lower bound > 0 (same block bootstrap); cumulative net return >
0; max drawdown no deeper than the benchmark's. Cumulative net return at
**15 bp per side** is reported as the stress line; a fail there is a Warning.

**Costs.** 7 bp per side at the open, next-open fills, at paper scale (the
forward records' notional; opening-auction cost for these mega caps at that
size is the project's standing assumption, not validated here).

**Multiplicity.** Not a first test. Prior settings in this family on
overlapping data: the locked rule (raw and conviction) on the fixed 65,
2003–2025-05; `trade_filter` 6 rows, `trade_filter_split` 6, `other_markets`
6, `pit_universe` 4 (several are repeated controls); stop levels 3–20% and
time stops 5–15 bars on the 400-day cache (module docstring); the retired
price model (`zscore20`, market ret1/ret5; rank IC ≈ 0); and the **NVDA/SPY
log-ratio pairs rule** (`ebb82d2d`, picked as the ~1-year backtest winner at
~33% in `93ebd009`, 2026-07-06), a direct predecessor of a relative-price
reversal. No quantitative deflation is applied: the family's paired trials
cannot be reconstructed. Consequence: historical results are **screening
only**; only post-lock confirmation can pass the idea.

**Splits.**
- *Screen* (seen data): the cohort, 2003-01-02 → 2025-05-30, from a re-fetch
  of `data_long` pinned to defeatbeta revision `5b1616de`; rule and benchmark
  both re-run on that pull. One run. Fails the primary → retired.
- *Confirmation*: lock timestamp L (UTC, recorded in this file's git commit
  when the owner picks it). First eligible decision: the close of the first
  full session after L, using earlier bars only as warm-up; holdings at L are
  flat. Window: the next 252 NYSE sessions of realised P&L, terminal
  valuation at the last close (positions marked, not liquidated). Scored once,
  retrospectively from the price cache on the date that 252nd session's bar
  is cached; nothing is added to `paper_cron.sh`. Fewer than 252 sessions of
  bars for SPY or more than 3 missing sessions for any name → scored as
  **inconclusive**, not pass or fail. No change to this bar after L,
  whatever the watched forward records show.

**Who has already seen each data window.**

| Window | Seen by | Status for this idea |
|---|---|---|
| Fixed 65, 1995–2002 | `trade_filter_split` training (1995–2009) | seen |
| Fixed 65, 2003-01 → 2025-05 | locked rule, `trade_filter`, `pit_universe`; base rule's equity curve known | **seen, by this exact family** |
| Fixed 65, 2016-11 → 2026-11 | retired price model (zscore20, market ret1/ret5); batch replay panels | seen, close kin |
| Fixed 65 ~2025-07 → 2026-07 | NVDA/SPY pairs backtest (`93ebd009`) | seen, direct predecessor |
| Fixed 65, 2025-01/06 → 2026-11-10 | `trade_filter_split` ft15, `trade_filter` since_selection; the locked preset was selected on data from 2025-06-02 | seen |
| Fixed 65, 2026-07-21 → today | forward records, watched daily | seen |
| 200 other US 2006–2025-05; HK 60; yearly top-65/200 2003–2025-05 | `other_markets`, `pit_universe` | seen, same family |
| ~18,890 symbols incl. delisted (`siddharthmb/stocks-ohlcv`) | retired pretrain run (next-day IC, ret1–ret120) | seen, next-day horizon |
| Sessions after L | nobody | **only unseen window** |

There is no unseen historical window for a mean-reversion variant on US large
caps. `data_long` pre-2016 is **not** fresh.

**Power.** Draft arithmetic only; no data computed. For two rules whose daily
returns correlate at ρ, SE of an annualised Sharpe difference over T years ≈
√(2(1−ρ)/T). With ρ ≈ 0.7 and T = 1, SE ≈ 0.77. The observed difference
needed to clear the bar is ≈ 1.52 (a true gain of that size passes about half
the time); 80% power needs a true gain of ≈ 2.17. For true gains of 0.3, 0.2
and 0.1, T for even 50% power is ≈ 52, 118 and 471 years, before the other
pass conditions and serial dependence. **The one-year confirmation is a pilot:
a fail is inconclusive for any plausible effect, and the cover report does not
recommend picking this idea.**

**Data preconditions (build checks and records before any scored run).**
- Total return: the `other_markets` rows note "dividends excluded". The bar
  requires dividend-inclusive returns for stock and SPY (cash dividends
  credited on ex-date, or a total-return adjusted series for both signal and
  P&L). If the source cannot give that, the build stops and reports.
- Splits adjusted identically on opens and closes for both legs.
- Exchange calendar, not each ticker's own index, defines sessions.

## Warnings that travel

- 2026-12-03 · fixed cohort = survivorship upper bound; delisted names missing.
- 2026-12-03 · every historical window of these names has been scored by this
  family; historical results are screening only.
- 2026-12-03 · defeatbeta dataset unpinned until revision `5b1616de` is named
  in the fetch; 2026-11-13 rows cannot be matched exactly.
- 2026-12-03 · `backtest.net_returns(fill="next_open")` drops the overnight
  gap on exits (gate 1); this bar does not use it.
- 2026-12-03 · confirmation is underpowered for realistic effects.
