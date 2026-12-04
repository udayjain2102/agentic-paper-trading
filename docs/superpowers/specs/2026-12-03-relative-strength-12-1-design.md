# 12-1 relative strength — design and pass bar

Date: 2026-12-03. Status: **draft bar, not picked; recommendation: do not
pursue as specified** (see "Recommendation"). Proposed by Codex 2026-12-03;
bar drafted by Claude (rnd-team step 1). Not on `docs/ideas.md`.

## Is this new? (`momentum` was retired 2026-12-03)

Yes, as a hypothesis. The retired `strategies/momentum.py` was a
**per-symbol time-series** rule: long when the symbol's own trailing 40-day
return is positive, daily. It was kept only as a test fixture and never
scored in the ledger. This idea is **cross-sectional**: rank names on their
return from 12 months ago to 1 month ago (skipping the latest month, which
reverses), hold the top of the ranking, rebalance monthly. Different signal,
horizon, ranking and turnover. The retired price model (ret1–ret20) and the
retired pretrain run (ret60/ret120 on ~18,890 symbols, next-day rank IC ≈ 0
on liquid names) scored shorter windows on a next-day label; neither scored
a 12-1 monthly ranking.

## Why the fixed 65 cannot test it

The 65 names are today's largest companies. A name is in the list because
its price rose a lot over the following years. Ranking that list on past
winners and holding them tests "today's giants kept winning", which the
selection already guarantees. The bias is in the same direction as the
signal, so for momentum the fixed list is not an upper bound to be discounted
but a **result baked into the sample**. A fixed-65 run is not allowed for
this idea, not even as a screen.

A valid test needs a point-in-time universe that includes names later
delisted, bought out or shrunk. The only source the project has touched with
delisted names is `siddharthmb/stocks-ohlcv` (~18,890 symbols, used by the
retired pretrain run). Its date range, split and dividend adjustment are
**not recorded in the repo** and must be checked before any bar based on it
is locked.

## Rule (fixed now, no grid)

- Universe each month-end M: the top 200 companies (no funds) by median daily
  dollar volume over the 252 sessions ending M, close ≥ $5, at least 273
  sessions of history, from a point-in-time source with delisted names.
- Score: `close(M−21 sessions) / close(M−252 sessions) − 1`.
- Signal sleeve: equal-weight the top third by score (≈ 67 names), held from
  the open of the first session after M to the open of the first session
  after the next month-end. A name delisted mid-month exits at its last price;
  its return to that point is kept (delisting return not set to zero by
  omission).
- Benchmark sleeve: equal-weight all ~200 names, same dates, same cost path.
- Cost: 7 bp per side on actual turnover, next-open fills.

## Pass bar

**Universe.** As above. Not the fixed 65.

**Benchmark.** Equal-weight universe sleeve; SPY reported.

**Primary metric.** Sharpe(top third) − Sharpe(universe) on common days,
paired moving-block bootstrap (21-day blocks, 2000 draws, seed 0). Pass
requires **CI lower bound > 0**.

**Secondary.** Top third cumulative net return above the universe's; worst
12-month relative return reported (momentum crashes, e.g. 2009).

**Costs.** 7 bp per side, next-open fills. For large caps monthly one-way
turnover of a top-third sleeve is plausibly 20–40%, so cost is ≈ 0.3–0.7% a
year: small next to the effect size question.

**Multiplicity.** One lookback (12-1), one skip, one cut (top third), one
rebalance. Standard published settings, chosen without looking at our data.
Related: retired fixture (unscored), price model and pretrain (next-day IC,
shorter lookbacks). k = 1 for this horizon.

**Splits.** No tuning, so no validation split. One historical run over the
whole source range, then confirmation on bars after the pick date.

**Who has already seen each data window.**

| Window | Seen by | Status |
|---|---|---|
| Fixed 65, any date | everyone; and invalid for this idea (see above) | excluded |
| 200 other US names (2015–2019 dollar volume, listed through 2025) | `other_markets` | seen, and also survivor-only → excluded |
| Yearly top-65/200, 2003–2025-05 (defeatbeta) | `pit_universe` | seen; survivor-only source → excluded |
| `siddharthmb/stocks-ohlcv`, full range | retired pretrain run: next-day rank IC with ret60/ret120 features | seen at a different horizon; partially fresh |
| US equities 1927–~2020 | the academic literature: 12-1 momentum is among the most-studied anomalies | **prior knowledge, not confirmation** |
| Bars after the pick date | nobody | only strictly unseen window |

**Power, stated now.** A long-only top-third sleeve of large caps against its
equal-weight universe has tracking error of roughly 5–8% a year and, if the
published large-cap premium holds, an active return of 1–3% a year: an
information ratio of 0.2–0.4. Detecting IR 0.3 at 95% needs about
(1.96/0.3)² ≈ 43 years. A 20-year historical run cannot pass on a real but
typical effect; a 1-year forward confirmation cannot either.

## Recommendation

**Do not pursue.** It is new relative to the retired fixture, but:

1. The only data where it is valid (point-in-time with delistings) is a
   source whose range and adjustments are unknown here.
2. Even on clean data it is underpowered by an order of magnitude for a
   realistic effect.
3. Either answer is already known: momentum exists across US history in the
   literature and is weak in mega caps after the 2009 crash. A pass would
   replicate a published factor on data the literature has mined; a fail
   would match the large-cap evidence. Neither moves the project's question.

If the owner wants it anyway, the minimum precondition is a recorded check
of `siddharthmb/stocks-ohlcv` (date range, delisting coverage, adjustment)
before this bar is locked; a bar on the fixed 65 or on any survivor-only
source must be refused.

## Warnings that travel

- 2026-12-03 · fixed 65 invalid for momentum (selection bias in the signal's
  direction), not merely an upper bound.
- 2026-12-03 · point-in-time source unchecked (range, adjustment, delisting
  returns).
