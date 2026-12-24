# A local stock selector | 22 December 2026

**Proposed, unscored, likely blocked on power.** The owner reopened research for this hypothesis alone. No change to production, judged records or real-money authority.

## What learns

Today neither agent learns from its mistakes. Lessons are disabled, both latest runs used zero memory characters and none of 40 entries reached a decision. Ten-day summaries can reverse within days.

**Hypothesis.** The interaction of sustained buying pressure, trading activity and trend persistence predicts which liquid stocks will outperform their contemporaries over five sessions. A locally refitted nonlinear ranker should earn positive net excess over equal weight in a two-stock account. This tests a replacement decision process. It cannot establish superiority to an LLM trading different names.

At each settled US session close t, use these four inputs only, each converted to its average percentile rank within that day's eligible pool.

- Mean over 20 sessions of (2 close − high − low)/(high − low), zero for flat bars.
- Median dollar volume over five sessions divided by its 60-session median.
- Absolute 60-session close change divided by the sum of absolute daily changes over those sessions, zero if constant.
- Close divided by the highest high over 60 sessions.

For every eligible name, rank gross total wealth change from open t+1 to open t+6 within that same cohort. Target (average rank ascending − 0.5)/cohort size − 0.5. Include failed entries as cash. This learns relative outcomes across hundreds of names, unlike the retired 65-name next-day logistic cost classifier, boosted rule-entry filters and identity-sensitive text model. No ticker input, entry rule or additional candidate.

Use scikit-learn HistGradientBoostingRegressor, squared error, 80 iterations, learning rate 0.05, seven leaves, minimum 100 samples per leaf, L2 1, 63 bins, early stopping off, seed 22. Pin installed versions and remaining defaults before validation. Weight each date equally, normalizing weights to mean one.

Fit on the first signal and first session close each subsequent month using expanding daily cohorts from January 2025. Purge unresolved cohorts and require the entire cohort's last outcome known by t−2, leaving one full intervening session. Discard cohorts whose entry-to-resolution interval or signal-to-entry interval crosses a window boundary. Delay resolution until the last required payment terms and liquidation prices are public. Within confirmation the sealed runner alone can incorporate newly matured cohorts. Errors across all eligible names inform subsequent fits, including missed opportunities.

Freeze an identical copy at confirmation's first fit. Compare paired daily net wealth changes in percentage terms against this copy with the interval below. Claim evidence for refitting only if the lower bound exceeds zero. Otherwise report benefit unproven. Never substitute the copy.

## Data contract before scoring

Claude must preserve an immutable local copy of defeatbeta/yahoo-finance-data, data/US/stock_prices.parquet at e7b4f2ce6e3795516cf56f058f9828ce67712998. Record SHA-256, schema, exact counts and dates. Expect 12,741 symbols, about 37.9 million rows through 2026-12-21. Hub history can disappear. Avoid fetch_prices.py's mutable revision and fixed list. Stream date partitions through DuckDB with a 4 GB limit.

**Prices alone are insufficient.** Require hashed, effective-dated listing, issuer, trading-status and corporate-action records with publication times. Reconcile security identifiers and listing intervals against exchange records, including ANSS and PARA transitions. Reject post-termination padding, restart history on identifier changes and never splice tickers. Verify October 2024 onward termination coverage monthly against independent listings, including CTLT, MRO and WBA. Missing eligible histories or unresolved identities block scoring. Earlier history has severe survivor bias. Use it only for trailing inputs.

Check vendor adjustment flags and sampled OHLC and volume levels against official raw prints around splits and ex-dates. Restore contemporaneous dollar volume and nominal prices. Adjust trailing bars only for splits effective by t. Apply splits to shares and accrue dividends once on entitlement, cash on payment. Value spin-offs at first tradable open and liquidate with costs. Unknown basis or unresolved distributions block scoring.

Each close select US exchange-listed common shares only. Exclude funds, units, warrants, suspended names and the union of the previously judged 65 identifiers and fetch_prices.py list, including aliases. Require 61 consecutive NYSE sessions of unique, finite, positive, internally consistent OHLC and positive volume, no three identical consecutive OHLCV rows, nominal close ≥ $5 and trailing 20-session median dollar volume ≥ $10 million. Keep each issuer's most liquid class by that median, breaking all ties by ascending permanent ID. Require ≥500 issuers every signal day. Never require future presence.

Before fitting, publish only counts by date, rejection reason, action type, unmatched event and membership overlap. Require zero unexplained missing opens or terminations. Cancel unavailable buys. Carry halted holdings at last valid mark until executable, retry sells each open and block new baskets while stuck. On confirmed delisting book documented cash or stock consideration, liquidating stock as above. Assign zero to undocumented proceeds and flag every case. Block a pass if any such case affects either portfolio or a label, or an exit remains unresolved at period end.

## Chronology and custody

Rules and filters saw wide lists through May 2025. Live records cover 65 names from July 2026. No known broad cross-sectional model saw 2025–26 scores. Common market conditions still overlap. Audit prior lists and access logs before release. Any additional scored overlap blocks confirmation.

- Train January–March 2025. Validate April–May 2025 once for implementation integrity, with no selection. Start each evaluation flat using its first close.
- Reserve June 2025 through December 21, 2026 inclusive. Schedule a cycle only if its planned exit falls inside the window. Keep trailing idle days. Seal all later rows away from validation.

Claude registers the bar in docs/ideas.md, carries warnings and red-teams it before Codex gate 1. Require synthetic clearance before any real score. Claude logs every validation attempt. Codex gate 2 checks the complete log and locks code, environment, calendar, inputs and configuration by hash.

Only Claude's controlled runner may read confirmation data. Require signed gate receipts for gates 1 and 2 and a passing power report and atomic create-if-absent in a durable shared write-once registry keyed by hypothesis and window, independent of checkout, configuration and run ID. Claim before opening data. Fail closed on missing registry, mismatch, concurrent attempt or existing claim. A crash consumes the window. Release all outputs together. Use ledger.record for each series, preserving results.jsonl and runs/<run_id>/returns.csv. Include ledger.compare for context only because it resamples individual days.

## Portfolio and decision

Start with $100 cash earning zero. Every sixth session close select the two highest predictions. Buy fractional dollar amounts at the next regular open, each the lesser of $50 and 49% of cash, rounded down to cents. Skip buys below $5. Sell each entire position five opens later at its opening dollar value. No leverage or replacement buys. Charge each side 7 basis points plus 3 if decision-time median dollar volume is at least $50 million, otherwise plus 10. Use the last known tier for forced exits. These are assumed opening costs. Two orders per run require separate execution review under docs/going-live.md.

Track shares and cash through every intervening overnight gap including exit, avoiding backtest.py's exit omission. Use one observation per session from the second session through the final session, comparing post-trade opening wealth with the previous post-trade open, initially $100. Include first entry and terminal fees. Compare with frictionless equal weight across that signal's pool on the identical schedule and cash days, and separately SPY buy-and-hold over the same opens.

**Only pass test.** Mean daily net portfolio return minus equal-weight daily return must have a strictly positive one-sided 95% lower confidence bound. Resample paired calendar days in circular contiguous 21-session blocks, uniform starts with replacement, truncate to original length, take fifth percentile of 4,999 means, seed 2201. Preserve overlap and idle days. One hypothesis, one test. SPY, frozen comparison, turnover, drawdown and doubled costs are descriptive only. No subgroup, alternative horizon or diagnostic can rescue failure.

**Power stop.** Before validation, use the exact planned daily count and identical test on 10,000 synthetic paths per cell, seed 2202. Generate stationary AR(1) excess with coefficients 0 and 0.2, standardized Student-t(5) innovations scaled for 1% marginal daily volatility. Set daily means to zero and 1%/√252 (annualized information ratio 1). Reuse fixed bootstrap indices as in earnings_8k_power.py, batching paths. Publish simulated false-pass and true-pass percentages with Wilson 95% intervals for both regimes. Require observed false passes ≤6% and true passes ≥80% in each. Rates are **unmeasured** under this assignment's scoring prohibition. Even independent days need roughly 1,560 sessions versus fewer than 400 available. Expect to park without scoring. Never lower the bar or count stocks as independent days.

Codex gate 3 reviews any result before Claude appends the verdict. Unresolved validity disputes block passage. Failure retires the idea. Variants require fresh data. Only after passage and owner approval, run 60 separate paper sessions to reconcile inputs, decisions, orders and fills as an operational check only. No live authorization follows.

## Removing hosted inference

scripts/paper_cron.py passes NVIDIA_API_KEY to both agent and agent_ctx and skips their ticks without it. Refresh, both rule ticks and paper_run do not require it. Run the selector separately against settled local files with local CPU fits and predictions, no credentials, broker, hosted fallback or network inference. Fresh market data still needs separate ingestion.

Keeping both records through their February 2 and March 2, 2027 checkpoints preserves the planned comparisons and requires continued key access. Only the owner can end them early to stop NVIDIA use immediately and forfeit affected judgments.

## Offline build ownership

Devin owns only experiments/own_model.py and tests/test_own_model.py across three slices. Use fabricated fixtures without data access. Codex reviews the diff.

1. Build ingestion and cohorts. Test stale reuse, future truncation, duplicate rejection, split consistency, dividend timing, missing proceeds and boundary embargoes.
2. Build fits and accounting. Test immutable frozen parameters, monthly cutoff logs, deterministic ties, cash limits, halted exits, exit gaps, both cost tiers and inference with sockets denied and key absent.
3. Build inference statistics and custody. Test circular wrap and pairing, synthetic gate rejection, tamper refusal, concurrent claims, crash replay and ledger completeness in isolated storage.

Claude independently verifies each slice before real access. No scheduler or frozen record edits.
