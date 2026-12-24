# Our own neural network: design

2026-12-22. Owner's direction: build and train our own neural network, in its own
folder, one that learns from its own results. The NVIDIA agents keep running
unchanged. This replaces the untested tree-model draft in
`docs/superpowers/specs/2026-12-22-own-model-design.md`.

**Nothing here trades, touches the daily run, or approves real money.**

## What it predicts

Each day, for every liquid US stock: how will it rank against the others over
the next five sessions? Bought at the next open, sold at the open five sessions later.
Ranking against peers removes the market's own direction.

The retired `model` guessed tomorrow's up/down for 65 of today's winners. This
uses about 600 to 2,600 stocks a day, five sessions ahead, relative returns, and
learns its own patterns from raw 60-day sequences.

## Data

- `data/stock_prices.parquet`, Hugging Face `defeatbeta/yahoo-finance-data` at
  `e7b4f2ce`, SHA-256 `1987b6ff8b6ce8d6d2047ee5fcd68b89ccc2be2a6ddb552fc6f7608b078d7cbd`.
  Split-adjusted. Dividends are not included.
- A session needs valid bars for at least 100 distinct symbols before any liquidity filter.
  Equal values share the average rank in both features and targets.
- Eligibility requires 253 consecutive prior sessions plus today and a 20-day
  median dollar volume of at least $10M, using data through t only.
- The source lists some renamed companies under old and new tickers. When open and
  close both match exactly on at least 90% of the 254 sessions ending at t, only the
  alphabetically first eligible ticker stays eligible. Runs before 2026-12-22 18:30 IST
  (4d6fa647, e1facd2a, d886b724, addb670c) used the uncorrected panel. About 0.5 pairs
  a day remain whose prices differ often or are scaled differently.
- Every report adds top-20 results with returns clipped to +/-100% for the portfolio
  and the universe, because a few corporate actions are wrong in the source.
- Funds stay in for development. The file has no point-in-time label for them, and
  the obvious filters use hindsight: 96 of the 228 liquid names that stopped
  trading since 2025 have no sector, so requiring one deletes failed and acquired companies.
- **Before about October 2024 delisted companies are missing**, so development results
  are biased, in a direction we can't be sure of. From then on they are present.
- A stock that stops trading mid-week is valued at its last price for training, and
  results are reported twice: at that price, and as a total loss.

## Three periods

| Period | Dates | Use |
|---|---|---|
| Train | 2004 to 2015 | first fit |
| Development | 2016 to 2024 | walk forward, compare ideas. Every run is logged in `runs.jsonl`, failures too. Budget: 20 real changes, then review |
| **Final exam** | 2025-01-01 on | sealed. Scored once, for one locked model |

The builder stops at 2024-12-31. The loader checks all cached dates before reading other arrays. No exam code exists until the model is
locked and Codex has passed the exam bar.

## The network

- Input: 60 days of 5 channels (return, overnight return, day range, relative
  volume, return minus the day's average), scaled by the stock's own volatility.
- Plus 5 slow facts as daily cross-sectional ranks: 5-day, 20-day and 12-minus-1
  month return, volatility, dollar volume.
- Three dilated 1-D convolutions, pooled, joined to the slow facts, a small
  dense layer, one score. PyTorch, random starting weights, no pretrained model.
- Loss: minus the correlation between scores and realised ranks within each day.
- The answer is the average of three seeds.

## How it learns from its mistakes

After the first fit, the network walks forward one quarter at a time. Before each
subsequent quarter it takes one pass at learning rate 0.0001 over the last eight
quarters of resolved labels. The exit open must be available by the prior session,
or the last price rule applies at that time. The initial fit uses four passes at 0.001.
Both sample up to 768 names per day. The optional experiments change only the
update seed, the neural sample cap or the replay length as described in README.md.
A **frozen** twin starts from the identical checkpoint and never updates. The gap between the two shows
whether learning helps. If it doesn't, we say so.

## Checks that keep us honest

- **Ridge** on the five slow facts: the network must beat something simple.
- **Shuffled targets** follow the same initial fit and quarterly updates as learn.
  A separate random stream permutes labels within each sampled day. Evaluation uses
  genuine returns. The control is read across seeds, not from one average: scatter
  on both sides of zero is fine, but every seed on the same side is a warning.
  Persistent skill warrants a leakage check.
- **Truncation test**: features for day t are identical when later rows are deleted.
- Report by year, never only the total.

## Measures

Measure rank correlation every fifth session from the first test session. Missing
scores never move the next date. The exit at t+6 must fall within the test window.
Report a four-week block bootstrap and a Newey-West t-statistic with up to four
weekly lags. Compare learn, frozen and ridge in pairs on identical ordered weeks.

Each top-20 slot gets 5%. A missing entry open leaves that slot in cash for free.
Charge 10 basis points on each buy and sale from the prior weights after price
moves, including sales at the final exit or before a gap in scores. The final fee
uses the exit value of the shares. Compare with the equal-weight universe.

## Final exam bar (proposed; Codex must pass it before the exam is written)

Skill passes if the one-sided 95% lower bound on mean weekly IC is above zero over
2025-01 to 2026-12, about 100 weeks. The pass rate at a stated true IC, and at zero, is
simulated on synthetic data first. IC alone does not justify money: the 20-stock
portfolio must also be ahead of the universe after costs, and a forward paper record follows
before the owner considers anything else.

Codex (CTO) reviewed this on 2026-12-22: conditional go for development, exam sealed.
Before the exam: at most 6% false passes and at least 80% power in simulation with serial
dependence and heavy tails (its estimate: 91% at a true IC of 0.03, 64% at 0.02), and
delistings, identifiers, corporate actions, funds and dividends verified.

## Evaluation-only portfolio experiments (2026-12-22)

Learning experiments are suspended. B6 one-quarter replay remains the only learning
challenger for a future locked comparison. B7-B9 are evaluation-only recipes scored from
saved frozen scores: B7 keeps held names ranked 1-60 and fills to 20, B8 holds the top
floor(10%) of eligible names, and B9 averages five sessions of scores while requiring
today's score. A recipe is kept only with positive net excess and positive paired mean
under both stopped-stock assumptions, a positive paired one-sided 95% lower bound on
8-week blocks under the last-price assumption, and the stated turnover condition for B7
or B9. Credibility uses a one-sided 0.0025 lower bound on absolute net excess. Historical
survivorship bias remains unresolved regardless of significance.

Result on corrected run `f7f0191e`: B7, B8 and B9 all improved on the control and all lost to
the average stock after costs, so all three were dropped (Codex confirmed the verdicts).

B10, authorised by Codex after seeing those results and fixed before it was run: B8's top
floor(10%) chosen on B9's five-session mean scores. Keep only with positive net excess under
both assumptions, positive paired mean against both B8 and B9 under both assumptions, a
positive paired one-sided 95% lower bound on 8-week blocks against both under last price, and
turnover below B8. It combines two recipes already scored on 2016-2024, so it is an adaptive,
exploratory result whatever its margin. It uses one slot; if it fails, this line of
portfolio-construction experiments stops.

Result (`8a0ee2d4`, same source run): dropped. Net excess was +1.5% a year (+1.4% with stopped
stocks as total losses), the first positive figure, on turnover of 1.25 against B8's 1.50. The
paired lower bounds against B8 and B9 were below zero, and the one-sided 0.0025 lower bound on
net excess was -6.0%. An independent script reproduced every deterministic figure. This line
stops here; 13 recipe slots remain.

## B6-R: does learning help? (chosen by Codex and fixed 2026-12-24, before the run)

B6 repeated on the corrected panel. After each quarter the network updates on the latest
quarter of resolved outcomes instead of eight. Everything else matches `f7f0191e`. B6 already
used its slot, so this uses none: 7 used, 13 left. The learning suspension is lifted for this
one run.

Why this one: B6 took away most of the harm from updating (learn minus frozen went from
-0.0036 to -0.0003) but never showed a gain, and it was scored on the panel with repeat
tickers. Codex preferred it to a 20-session horizon, which leaves only about 112 separate
periods and cannot say whether learning helps this network, and to stopping now.

The primary measure is the mean weekly difference in rank correlation, learn minus frozen, over
452 weeks. **Keep only if all three one-sided 95% lower bounds are above zero** (four-week
blocks, 5,000 resamples, seed 0): learn minus frozen, learn minus ridge, and learn itself.
`verdict.py` applies the rule. It first refuses a run with other settings, another panel,
missing, unequal or nonfinite weeks, a missing seed, summaries that don't match their weeks,
any seed of learn or shuffled whose 35 updates didn't train on exactly the scheduled sessions
(none for the other two), a frozen network or ridge that differs from `f7f0191e` in any week,
or a learning network that differs from its frozen twin before the first update, or never does.
A broken run is neither a pass nor a rejection. If the run stops early or is refused, find and
record the cause, fix only that, and repeat the same command. No setting or rule may change,
whatever the unfinished run showed. The first run that `verdict.py` accepts is final. Eight and
sixteen-week blocks, a 0.0025 lower bound from 50,000 resamples, results by year and seed,
turnover and net excess are reported and can't change the verdict.

What the test can see: about 0.0031 of extra correlation at 80% power, 11% more than the frozen
network's 0.0283. Codex calls that possible but unlikely. Each update skips the last six
sessions of its quarter, whose outcomes are not known yet and which the next update no longer
covers. That is part of the B6 recipe, and the finished record counts them.

If the shuffled control has a lower bound above zero, or all three of its seeds fall on the
same side of zero (about one time in four by chance), there is no verdict until this is done:

1. Recompute the shuffled weekly values, their lower bound and the three seed means
   independently, from full-precision scores or by repeating the training.
2. Check the within-day shuffle, the unchanged sampled names, the separate first fit, the
   resolved-label cutoffs and the scoring against genuine returns.
3. Run 12 more shuffled seeds, 3 to 14, with the same recipe and code, and nothing else:
   `python train.py --modes shuffled --first-seed 3 --seeds 12 --replay-quarters 1`.
4. Take the two-sided 95% t interval of the 12 seed means (11 degrees of freedom), since the
   question is luck between seeds on one fixed history. `python verdict.py <run> <extra run>`
   releases the original verdict only if it contains zero. Otherwise learning stays suspended
   until the cause is found. The weekly block interval of their average is reported only.

No further seeds, other thresholds or repeat of an accepted run. This uses no slot and can't
improve the main result.

A pass would be exploratory, since B6 was picked after seeing these same years. It would not
show a profit or open the exam. If it fails, B6 is retired and learning stays suspended with
all 13 slots kept. Either way the next priority is a history that includes delisted companies.

### Result: drop

Run `7429eb1f`, 2026-12-24, on commit `d9a9cbd0`. `verdict.py` accepted it. The frozen network and
ridge equal `f7f0191e` in all 452 weeks. Mean weekly rank correlation, 2016 to 2024:

| Comparison | Mean | 95% interval | One-sided 95% lower bound | Above zero? |
|---|---|---|---|---|
| Learn minus frozen | -0.0009 | -0.0029 to 0.0010 | -0.0026 | no |
| Learn minus ridge | 0.0126 | -0.0002 to 0.0258 | 0.0018 | yes |
| Learn | 0.0274 | 0.0148 to 0.0399 | 0.0168 | yes |

The shuffled control scored 0.0001 (-0.0098 to 0.0101), so it needed no extra seeds. The top-20
portfolio trailed the average stock after costs in every mode: learn by 5.6% a year, frozen by
8.2%, ridge by 7.6% and shuffled by 9.2%. That can't change the verdict.

B6 is retired. Learning stays suspended, with 7 recipe slots used and 13 left.
