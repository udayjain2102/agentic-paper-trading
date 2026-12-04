# rnd-new-bars — gate 1 on three Codex-proposed hypotheses

Branch `claude/rnd-new-bars-39d0f7`. Scope: rnd-team steps 1–2 only (propose,
gate 1). No ideas-board entries, no data touched, nothing scored, no Devin, no
NVIDIA calls. The owner picks which idea (if any) is queued.

| Stage | Evidence |
|---|---|
| 1. Bars drafted (v1) | commit `63f2b088` |
| 2. Codex gate 1 on v1 | three runs, `codex-companion.mjs task --prompt-file`, review only; `git status` clean after |
| Bars revised (v2) | commit `56f4d4ab`; each objection below marked accepted / partial / rejected |
| Codex gate 1 round 2, earnings v2 only | FAIL: 6 of 10 closed, 4 open, 3 new; `git status` clean after |
| Earnings v3 | commits `db3654e1`, `15baf9ab` |
| Codex gate 1 round 3, earnings v3 (owner asked via parent session) | FAIL: 3 still open, 2 new; `git status` clean after |
| Earnings v4 | **not written: on hold** (see round 3) |

Gate-1 verdicts on v1: **all three FAIL.** Codex agreed with the do-not-pick
recommendations for reversal and 12-1. v2 has not been re-reviewed by Codex
unless a line below says so.

Facts Claude verified before accepting objections (read-only git):
- `backtest.net_returns(fill="next_open")`: on a 1→0 target change the day
  earns `pos[t]·fwd = 0`, so the old holding's close→open gap is never
  booked (src/rhagent/backtest.py:52-64). Confirmed by reading the code; `forward.py:342` scores the forward records through it.
- `bc322ee7` on `text-signal-b`: "EDGAR accepted times are real UTC (pinned
  from AAPL 0000320193-24-000120)". The `text-signal-model` branch v1 relied
  on still reads them as New York time.
- `origin/paper-state` `journal/papertrade/*/run.json`: 4 runs with engine
  `momentum`, 2025-06-02 → 2026-07-06/07-10, 1 bp.
- `ebb82d2d` (2026-07-06) adds a pairs strategy; `93ebd009` sets "pairs
  (NVDA/SPY)" as the ~1-year backtest winner (~33%).

## Idea 1 — market-relative reversal: FAIL (v1)

| # | Objection (Codex) | Sev. | Response |
|---|---|---|---|
| 1 | Next-open exits erase the overnight P&L; no cost on drift rebalancing | B | **Accepted.** v2 bans `net_returns(next_open)`, requires a holdings-and-cash replay, no between-signal rebalancing, synthetic tests. |
| 2 | Confirmation boundaries, P&L dating and drawdown peak are inconsistent | B | **Accepted.** v2: lock L, first decision after L, flat at L, 252 realised sessions on NYSE calendar, terminal mark, drawdown from opening NAV, missing-data → inconclusive. |
| 3 | Missing bars / dividends / splits manufacture trades or P&L | B | **Accepted.** v2: carry prior target on missing bars, total-return precondition (stop if source can't give it), common calendar, synthetic cases. |
| 4 | Survivor selection; delisted leg carried at zero | B | **Accepted.** v2: named lock-date cohort, terminal proceeds booked, historical = survivor-conditional screening. |
| 5 | Comparator vs incumbent ambiguous; can pass while losing money | B | **Accepted.** v2 names `overlay: none` as benchmark, conviction reported; adds own-Sharpe CI > 0 and cum > 0. |
| 6 | "Power" figures were a 50%-power cutoff | B | **Accepted.** v2 restates (1.52 cutoff, 2.17 at 80%, 52/118/471 years); confirmation labelled a pilot. |
| 7 | Inventory missed NVDA/SPY pairs; deflation trial set wrong | M | **Accepted.** Pairs added; quantitative deflation dropped. |
| 8 | Legacy `trade_filter(_split)` splits purge on exit signal date, not fill | M | **Accepted as a note**, not this idea's to fix: those ledger rows are not clean OOS evidence. For the owner. |

Status: v2 not re-reviewed. **Known open** (round-2 earnings objections that
apply here too, not yet fixed in this bar): sizing at 1/64 of NAV can need
borrowing; no rule for a missing execution open (only missing closes).
Recommendation unchanged: **do not pick** (no unseen historical data,
confirmation hopelessly underpowered).

## Idea 2 — earnings 8-K drift: FAIL (v1)

| # | Objection (Codex) | Sev. | Response |
|---|---|---|---|
| 1 | Acceptance times are UTC, not NY; early closes ignored | B | **Accepted.** v2 parses UTC, uses actual NYSE closes incl. 13:00; synthetic 19:05Z test. |
| 2 | Filing time can pick the wrong reaction (release precedes 8-K) | B | **Partial.** No press-release timestamps exist in our data. v2 narrows the claim to post-filing drift and widens the reaction to 2 sessions; build must record the share of 8-Ks lagging release by >1 session. Residual risk stays a Warning. |
| 3 | Scorer shifts the holding window and can skip the exit fee | B | **Accepted.** v2: explicit open d0+1 → open d0+21, holdings-and-cash replay, synthetic tests. |
| 4 | Split assignment by d0+20 leaks embargoed filings; per-ticker bar counting | B | **Accepted.** v2: acceptance and whole window in one split; NYSE calendar counting. |
| 5 | 2025-06 → now is not unseen (preset selection, since_selection) | B | **Accepted.** v2: that span is screen 2; confirmation = events after lock L only, J fixed for ≥ 500 events. |
| 6 | Survivor selection can flip the spread | B | **Accepted.** Claim narrowed to the named cohort; terminal proceeds booked. |
| 7 | Benchmark passes on market beta / regime | B | **Accepted.** v2: β-adjusted reaction and event returns, beta-matched control, own-Sharpe CI > 0. Matched non-earnings dates not added (claim is drift after earnings, not earnings-specific vs any event). |
| 8 | Rebalancing and cost understated | B | **Partial.** No between-signal rebalancing (weights drift, so no hidden turnover); 15 bp stress reported. Opening-auction cost at size not validated: same 7 bp standing assumption as every forward record — **open, owner-level**. |
| 9 | Power overstated; month bootstrap splits overlapping windows | B | **Accepted.** v2 restates (1.23 cutoff, 1.75% at 80%), resamples calendar weeks of d0 with overlapping windows together, ≥ 500 events. |
| 10 | k = 2 understates (Stage B selects among 8 fits) | M | **Accepted.** v2 counts up to 9 on shared history; confirmation is one frozen rule on fresh events. |

Also from this run, for the `text_signal` owner (not changed here): Stage B's
hold-out builds labels before its end-date filter, so a 2025-05-30
after-close filing can appear in the printed count. Not verified by Claude.

### Round 2 (Codex on v2): FAIL

Closed: #1, #3, #4, #5, #6, #10.

| # | Still open / new (Codex) | Sev. | Response in v3 |
|---|---|---|---|
| 2 | Release-to-filing lag can flip the sign; a lag count doesn't measure that | B | **Accepted (Codex's option 2).** Signal defined as the filing-window return; the earnings-surprise interpretation is dropped and the sign-disagreement risk is a Warning. |
| 7 | Beta can still drive a pass (−20 bp hedged selected, −150 bp rejected, +100 bp market) | B | **Accepted.** Primary is now the hedged signal sleeve on its actual holdings and dates (lines 1–2), plus a required paired line 0 against the **hedged all-event sleeve** (named as Benchmark), so a pass needs the sign of R to matter, not just hedged selection alpha (advisor caught that v3's first draft dropped this control). Both examples worked into the spec. |
| 8 | Strategy can pass at 7 bp and lose at 15 bp | B | **Accepted.** 15 bp per side on both legs is binding; 7 bp reported. |
| 9 | Week resampling still splits overlapping windows | B | **Accepted.** Circular 21-session block bootstrap of the daily hedged P&L, with a required coverage check on simulated clustered, overlapping zero-drift data. |
| new | Judge date defined two ways | B | **Accepted.** J = L + 2 calendar years, fixed; < 500 completed events → inconclusive. |
| new | NAV-based entries can need borrowing | B | **Accepted.** Each position = 1/64 of starting capital, no reinvestment; max 64 open ⇒ no borrowing; cash-ledger assertion and the 32-doubling test. |
| new | Missing entry/exit open leaves P&L undefined | B | **Accepted.** Missing entry → event dropped; missing exit → next available open, logged; > 1% affected → inconclusive; both cases tested. |

### Round 3 (Codex on v3, 2026-12-03): FAIL

Closed: #2, #7, #8, judge date.

| # | Still open / new (Codex) | Sev. | Response |
|---|---|---|---|
| 9 | Coverage is recorded but has no tolerance or consequence; 21-session blocks split holds that start one session apart | B | Pending: on hold. |
| NAV | Loss-and-refill: 32 slots halve, 64 new entries need $64k with $48k cash; ledger can run a deficit | B | Pending: on hold. |
| Missing price | An exit open missing on J itself (0.2% of events) has no as-of-J outcome | B | Pending: on hold. |
| new | Hedged paired-Sharpe line can pass on entry *timing* alone (all events +1.5% hedged, different start clustering) | B | Pending: on hold. Likely fix: make line 0 an event-return comparison, not a Sharpe difference. |
| new | Hedge size undefined when an overlapping filing extends a hold with a new β | B | Pending: on hold. |

**Hold (2026-12-03):** session `local_8d7003db` ("R&D team creation")
reported that the owner already picked earnings 8-K drift with option B
(forward only), and that a separate version on the main checkout
(`text-signal-model`, uncommitted, `.agents/tasks/earnings-8k-drift.md`) has
been through gate 1 rounds 1–6. Claude confirmed both files exist. Round 3
here was already running and is recorded; **no v4 is written and no further
round is run until the owner says which version carries on.** If this
version is dropped, the round-3 objections above may still apply to the
other one.

## Idea 3 — 12-1 relative strength: FAIL (v1)

Codex agreed with the spec's **do not pursue**. All ten objections accepted:
v2 lists six preconditions that a v3 would have to close before the bar is
lockable (security master and delisting proceeds; price fields and cutoff
replay; holdings replay; market-cap eligibility, absolute hurdle and matched
control; notional, cost stress, lock and decision date; bootstrap minimum
sample), corrects the inventory (4 scored `momentum` replay runs; pretrain
cross-sectional ranks) and the power figures (≈ 87 years for 80% at IR 0.3).
#10 (a missing ticker bar shifts a `text_signal` label) is relayed to the
`text_signal` owner, not changed here.

## For the owner (outside these bars)

- **`backtest.net_returns(fill="next_open")` drops the close→open gap on every
  exit** (found by reading the code; magnitude not measured). `forward.py:342`
  scores the forward records with it (`mean_reversion_real` and the others on
  the next-open basis); `trade_filter` (at `630ae350`) and `pit_universe` (at
  `32276eb5`) call it directly; `trade_filter_split` and `other_markets` were
  not checked transitively. Their numbers can be off in either direction. Not
  changed here: the judged records are frozen and any fix changes their
  output. Needs its own decision.
- Codex ran Python one-liners during gate 1 (it calls them synthetic fill and
  arithmetic checks; the log truncates them). "Nothing scored" is verified for
  Claude's own actions only; `git status` was clean after every run.
