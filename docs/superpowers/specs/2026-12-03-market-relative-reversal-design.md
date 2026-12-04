# Market-relative reversal — design and pass bar

Date: 2026-12-03. Status: **draft bar, not picked.** Proposed by Codex
2026-12-03; bar drafted by Claude (rnd-team step 1). Not on `docs/ideas.md`:
the owner picks which idea is queued.

## Hypothesis

The locked `mean_reversion` rule buys a name when its close sits more than one
20-day standard deviation below its 20-day mean. Part of every such dip is the
whole market falling, and market-wide dips are what the agent shorted into on
2026-07-29. The hypothesis: **measuring the dip on the stock's price relative
to the market, instead of its raw price, improves the rule's risk-adjusted
return after cost.** It is one change to one input; nothing else moves.

## Rule (fixed now, no grid)

- Market: **SPY** (it is one of the 65 cached symbols). SPY itself is never
  traded by this rule; the tradeable set is the other 64 names.
- Relative price: `rel_i(t) = close_i(t) / close_SPY(t)`, both from the same
  cache, same dates. A day where either close is missing gives no signal.
- Signal and positions: exactly `MeanReversion(lookback=20, entry=1.0,
  exit=0.0, allow_short=False, stop=None)` applied to `rel_i` in place of
  `close_i`. Long-only, binary 0/1, unhedged (the position is the stock, not
  stock-minus-SPY). Basket = equal-weight mean over the 64 names, same
  convention as the forward records (holding k names is k/64 gross).
- Returns, cost, fill: `backtest.net_returns(bars_i, pos_i, cost_bps=7,
  fill="next_open")` on the stock's own bars. The signal uses closes through
  day t; the fill is day t+1's open.

Parameters are copied from the locked rule, not chosen. No other setting is
run for this idea; a second setting is a new idea with its own bar.

## Pass bar

**Universe.** The fixed 64 non-SPY names of `config.yaml`
`strategy.universe`. Standing warning: these are today's large caps across the
whole window, so every figure is a survivorship upper bound (the
`pit_universe` run found about a third of the base rule's fixed-list Sharpe
was hindsight in picking the names; delisted names are still missing).

**Benchmark.** The locked rule (same parameters) on raw closes of the same 64
names, same cost and fill, same days. Buy-and-hold of the 64 is reported, not
a criterion (it scored Sharpe 0.97 on the 2016–2026 cache; a mostly-flat
long-only rule trails it by construction).

**Primary metric.** Sharpe(variant) − Sharpe(benchmark) on common days, with a
**paired moving-block bootstrap** (blocks of 21 trading days, 2000 draws,
seed 0). `experiments/ledger.compare` resamples single days, which understates
the CI for multi-day holds; the build adds a block option to it rather than a
second implementation. Pass requires **CI lower bound > 0**.

**Secondary (all must hold too).** Variant's own cumulative net return > 0;
variant's max drawdown no deeper than the benchmark's.

**Costs.** 7 bp per side, next-open fills. Same basis as `mean_reversion_real`.

**Multiplicity.** This is not a first test. The mean-reversion family has
already been run in at least these forms on overlapping data: the locked rule
(raw and conviction overlay) on the fixed 65, 2003–2025-05; `trade_filter` and
`trade_filter_split` (6 rows); `other_markets` (6 rows); `pit_universe` (4
rows); stop-loss levels 3–20% and time stops of 5–15 bars on the 400-day cache
(module docstring); and the retired price model, whose features included
`zscore20` and the market's 1- and 5-day return (rank IC ≈ 0). Count k ≥ 25
prior settings in this family. Consequence: a historical pass is reported with
its deflated Sharpe (`evaluate_robust.deflated_sharpe`, all 22 ledger Sharpes
plus this one as the trial set) and is **screening evidence only**. It never
passes the idea by itself; only the confirmation step below can.

**Splits.**
- *Screen* (historical, seen data): fixed 64, 2003-01-02 → 2025-05-30, from a
  re-fetch of `data_long` pinned to defeatbeta revision `5b1616de` (the
  2026-11-13 revision is gone, so the base rule must be re-run on the same
  pull, not read from `results.jsonl`). One run, no tuning. Fails the primary
  → idea retired, confirmation never started.
- *Confirmation* (unseen): see below.

**Who has already seen each data window.**

| Window | Seen by | Status for this idea |
|---|---|---|
| Fixed 65, 1995–2002 | `trade_filter_split` training (1995–2009) | seen |
| Fixed 65, 2003-01 → 2025-05 | locked rule, `trade_filter`, `pit_universe`; the base rule's equity curve is known | **seen, by this exact family** |
| Fixed 65, 2016-11 → 2026-11 | retired price model (zscore20, market ret1/ret5), batch replay panels | seen, close kin |
| Fixed 65, 2025-01/06 → 2026-11-10 | `trade_filter_split` ft15, `trade_filter` since_selection | seen |
| Fixed 65, 2026-07-21 → today | forward records, watched daily | seen |
| 200 other US names 2006–2025-05; HK 60; yearly top-65/200 2003–2025-05 | `other_markets`, `pit_universe`, locked rule | seen, same family |
| ~18,890 symbols incl. delisted (`siddharthmb/stocks-ohlcv`) | retired pretrain run, next-day IC, ret1–ret120 features | seen, next-day horizon |
| Bars after the owner picks this idea | nobody | **only unseen window** |

There is no unseen historical window for a mean-reversion variant on US large
caps. `data_long` pre-2016 is **not** fresh: it is where the base rule and
both trade filters were scored.

**Confirmation data.** Bars dated after the day the owner picks this idea
(lock date L). The rule is deterministic and parameter-free given the bars, so
it is scored **once, retrospectively, from the price cache on a date fixed at
pick time** (L + 252 trading days). Nothing is added to `paper_cron.sh` and
the daily path is untouched. Pass = the primary and secondaries hold on the
window (L, L+252].

**Power, stated now.** For two rules whose daily returns correlate at ρ, the
SE of an annualised Sharpe difference over T years is about √(2(1−ρ)/T). With
ρ ≈ 0.7 (same names, overlapping entries) and T = 1, SE ≈ 0.77: a one-year
confirmation detects only a Sharpe gain above ~1.5. A plausible gain (0.1–0.3)
needs decades. **The confirmation as specified is underpowered for any
realistic effect; a pass would be surprising and a fail would be
uninformative.** This is the main reason the cover report does not recommend
picking this idea.

**Data preconditions (build must check before any scored run).**
- Price vs total return: `other_markets` rows note "dividends excluded".
  Confirm whether the pinned pull is dividend-adjusted. Ex-dividend drops look
  like dips; on a raw-price series they trigger entries in both rule and
  variant. Record which, and run both rule and variant on the same series.
- Splits: same adjustment for the stock and SPY on every date (a split on one
  leg of `rel_i` fakes a 50% dip).

## Warnings that travel

- 2026-12-03 · fixed 65 = survivorship upper bound; delisted names missing.
- 2026-12-03 · every historical window of these names has been scored by this
  family; historical results are screening only.
- 2026-12-03 · defeatbeta dataset unpinned until revision `5b1616de` is named
  in the fetch; logged 2026-11-13 rows cannot be matched exactly.
