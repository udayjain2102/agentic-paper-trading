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
weekly lags. Compare learn, frozen and ridge in pairs on common dates.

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
