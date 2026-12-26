# Agentic Paper Trading

A US-equities strategy research system that paper-trades rule-based strategies
and an LLM agent (Nemotron, via NVIDIA's OpenAI-compatible API) side by side,
one day at a time against real prices, and scores the resulting track record.

**Paper only.** The four forward records measure strategy returns. A separate
simulated account tests order limits. The manual swing command previews orders.
Real submission is disabled throughout. Passing a research criterion never
authorizes an order.

## How it actually runs

The weekday [workflow](.github/workflows/daily-paper-run.yml) tests the code,
restores an isolated copy of `paper-state` and refreshes prices. It requires
coverage through the latest settled exchange session before running the
forward records and the simulated account. It saves the state revision before
capturing any due verdicts and rendering the public dashboard.
See [operation and recovery](docs/paper-cron-setup.md).

The four records exist on purpose, on different cost/fill bases:

| Record | Cost | Fill | Why |
|---|---|---|---|
| `mean_reversion` | 1 bp | `close` | The original record, pinned to its seed basis so its curve has no discontinuity. Flattering fills. |
| `mean_reversion_real` | 7 bp | `next_open` | Frozen rule benchmark. The assumed fill and cost have not been verified at a broker. |
| `agent` | config | config | The LLM engine, only when `NVIDIA_API_KEY` is set. |
| `agent_ctx` | config | config | The same LLM with a two-line market block (SPY 1d/5d, breadth, momentum rank) in every prompt. Started 2026-09-04; see the bar below. |

## Layout

| File | Role |
|------|------|
| `scripts/paper_cron.sh` | Starts `scripts/paper_cron.py` to refresh, simulate and persist paper state. |
| `scripts/checkpoint.py` | Captures the first eligible scheduled attempt and renders public aggregates from Git. |
| `src/rhagent/verdict.py` | Shared scoring and presentation for the dashboard and `scripts/verdict.py`. |
| `src/rhagent/checkpoints.py` | Verifies the evidence revision, report history and February stop confirmation. |
| `src/rhagent/refresh.py` | Historical bars: Yahoo by default, RH MCP if secrets are set. Cached to `data/*.csv`. |
| `src/rhagent/forward.py` | Ticks the four forward paper-trade records the scheduled run and dashboard read from. |
| `src/rhagent/memory.py` | The agent's one-block lessons file and the post-tick reflection that rewrites it. |
| `src/rhagent/engine.py` | The two decision engines: `StrategyEngine` (rules) and `AgentEngine` (LLM). |
| `src/rhagent/backtest.py` | `net_returns` — the one place a position series becomes a return series. |
| `src/rhagent/evaluate.py` | Scorecard, failure buckets, SPY benchmark. |
| `src/rhagent/evaluate_robust.py` | Fold Sharpe, bootstrap Sharpe CI (the judgment command below), deflated Sharpe. |
| `src/rhagent/overlay.py` | `apply_conviction` — the conviction gate on the forward path. |
| `src/rhagent/strategies/` | The rule-based strategy: mean-reversion (the locked preset). |
| `src/rhagent/guardrails.py` | Checks account and order limits for simulated orders. |
| `src/rhagent/paper_run.py` | The guardrail-gated daily order tick: target positions → `strategy_runner` → `executor` → `MockBroker`, state in `paper_account`, audit in `journal`. |
| `src/rhagent/broker.py` | Broker interfaces, the simulator, and the provisional Robinhood adapter. |
| `src/rhagent/mcp_session.py` | Restricts historical reads to the official endpoint. The schema check lists read tools only. |
| `scripts/make_dashboard.py` | Renders the judged records, hypothesis pipeline, ledger and health to a static HTML page, deployed to Vercel by CI. `--private` adds local ticket and trade review. |
| `scripts/golden_replay.py` | Replays the four judged records on a frozen bar set with a stub agent and writes their outputs for hashing (`tests/test_golden_replay.py`). |
| `config.yaml` | Guardrail limits, model config, and the locked-in strategy preset. |

More detail is in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Setup

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -c constraints-paper.txt
```

## How a strategy is graded

The scheduled job uses Python 3.12.13. No credentials are required for the
offline tests. The two model records require `NVIDIA_API_KEY` for new decisions.

The frozen criteria below use `returns.csv`, the relevant price and position
calendars, and the original configuration. Both readers use the same evaluator.
Benchmark returns, backtests, the simulated account and the optional exit-gap
correction are separate diagnostics. In particular, the frozen next-open
calculation omits the overnight gap on exits. The original returns stay intact.

## The road to real money

1. Preserve the paper record and its original scoring rules.
2. Check the dated verdict against the evidence revision recorded with it.
3. Compare the agent with the rule on shared days. If the rule fails, stop
   the daily collection and record “no evidence of edge.”
4. A passing candidate can go to the owner for review. Broker verification,
   tracking of actual fills and the owner's separate approval are still
   required. See [the outstanding checks](docs/going-live.md).

### The bar, written down (2026-09-03)

Judge the rule and the control on the first scheduled run on or after **2027-02-02**, against the records on
`origin/paper-state`, with no edits to the numbers below after this date.

**`mean_reversion_real` passes only if all four hold:**

1. At least 110 scored days (started 2026-07-21; roughly 135 trading days
   are possible, so this tolerates a couple of weeks of outage, not a month).
2. Cumulative net return above zero.
3. Bootstrap 95% CI lower bound on Sharpe above zero
   (`rhagent.evaluate_robust.bootstrap_sharpe_ci`, default 1000 draws, seed 0).
4. Max drawdown no deeper than -3%.

SPY buy-and-hold over the same window is reported alongside but is not a
criterion: the strategy is long-only and mostly flat, so it will trail a
rising index by construction. If it fails, the conclusion is written here as
"no evidence of edge" and the daily run stops. No new strategy search starts
without a new bar written down first.

**`agent` passes only if all three hold:**

1. At least 90 scored days (started 2026-07-24; it loses days to failed
   decisions, so its bar is lower).
2. On the days both records scored, its cumulative net return is at least
   `mean_reversion_real`'s.
3. Fewer than 10% of candidate days excluded for failed decisions.

If the rule passes and the agent fails, review the rule and retire the
control agent. If both pass, review the agent and keep the rule as control.
If the rule fails, neither qualifies. Once a February decision ends collection
of a required record, [confirm the stop](docs/paper-cron-setup.md#after-february)
and mark March **unavailable**. Never grade a shortened comparison.

**If the rule's February result is blocked** (added 2026-12-26, no number above
changed), do what a fail requires. Neither record qualifies, the daily run
stops, and the conclusion written here is "no evidence of edge, February run
blocked" with the reason. No later run, rerun or backfill replaces it. This
cannot hide a pass: the rule's recorded drawdown reached 3.11% on 2026-11-19,
past criterion 4, and later days cannot undo a maximum. The miss is narrow
(2.93% if the incomplete prices scored on 2026-09-21 are replaced), but the
record is frozen as scored. If only the agent is blocked, the rule's own result
decides. The [stop steps](docs/paper-cron-setup.md#after-february) differ slightly.

**`agent_ctx` (added 2026-09-03, judged on the first scheduled run on or
after 2027-03-02) passes only if all four hold:**

1. At least 90 scored days.
2. On the days both it and `mean_reversion_real` scored, its cumulative net
   return is at least `mean_reversion_real`'s.
3. Fewer than 10% of candidate days excluded for failed decisions.
4. On the days both it and the control `agent` scored, its cumulative net
   return is above the control's. **This is the hypothesis**: that seeing
   the market's own move stops the agent shorting into broad rebounds like
   2026-07-29.

Fails 4: market context did not help; its tick is removed and the next
experiment is news. Passes 4 but fails 2: context helped, the agent is still
not fundable; it becomes the new control. Passes all four: it replaces the
control agent in the ladder above.

The model behind the agent changed on 2026-09-03 (the original was retired
by NVIDIA) and again on 2026-11-12 (its replacement stopped being served on
2026-10-19; the 18 trading days in between were decided afterwards by the
third model through the retry rule, from the same lookahead-free prompt).
The record is continuous but the decider is not. That is a caveat on the
agent's result, not a reason to restart its clock.

Two more caveats apply to both agent records, measured on 2026-12-26. Most
decisions were saved after the market open they are credited with, so most of
those trades could not have been placed at the assumed price. And almost every
long or short call matches the direction of the stock's last five days, a
simple rule that was never run beside them. The figures are under Warnings on
the [ideas board](docs/ideas.md).

Read the saved judgment from a full source checkout with fetched history.
These commands leave local paper files in place.

```bash
git fetch origin main paper-state
PYTHONPATH=src .venv/bin/python scripts/verdict.py --checkpoint-repo .
```

`--state <directory>` selects local preview files. `--today YYYY-MM-DD`
simulates a display date. Neither can create a verified result. A missing
scheduled attempt stays pending. A completed first attempt without usable
evidence blocks the affected judgment. Later backfills cannot replace it.

## Dashboard

[Open the public dashboard](https://trading-dashboard-five-pied.vercel.app/)
or [read the guide](docs/dashboard-options.md).

- **Decision brief** shows the rule's status, its four requirements and the
  next checkpoint. Switch between drawdown and net return and move across
  the plot with the pointer or arrow keys. The 3% limit applies to drawdown.
  Saved checkpoint reports stay separate from the changing preview.
- **Compare** plots two strategies on dates both scored. Choosing **Last 30**
  starts each series over on the last 30 shared dates, or all shared dates
  when fewer are available. The table retains the full comparison.
- **Records** keeps the progress bars and individual checks for all four
  records. Open **Behind the scenes** for the hypothesis pipeline, ledger,
  activity log, excluded-day calculation and GitHub Actions history.

The banner shows the last scored session and the latest cached price date.
An amber dot flags missing dates or prices more than two weekdays behind.

Build a public page from the fetched Git history in an empty output directory.

```bash
.venv/bin/python scripts/checkpoint.py --render site/index.html
```

The public builder reads verified reports, returns, positions, metadata, prices
and public experiment summaries. It excludes account, order, decision and
memory files. The workflow deploys only the generated HTML.

```bash
# Local only. Never pass --private in the deployment workflow.
.venv/bin/python scripts/make_dashboard.py --private
```

Private builds add **Tickets** and **Trade details** with searchable simulated
trades, account figures, orders, decision reasons and agent memory. They
default to `state/private.html`, readable only by the owner.
Keep custom `--out` files outside the public `site/` directory. Inside the
repository the private path must be untracked and ignored by Git.

The dashboard controls what appears on the site. Access to the underlying
paper records depends separately on the repository's visibility. Keep real
account information and credentials out of the paper records.

## Safety

The simulator checks cash, exposure, new positions, order count, realized
loss and the local `HALT` file before each order. A sale can halt the remaining
batch. Order counts and fill receipts survive restarts in the same session.
Missing marks, conflicting receipts and incomplete decision inputs block
the scheduled tick. A local `HALT` only affects the checkout where it exists.

The scheduled paper run always constructs `MockBroker`. The separate
[manual swing command](docs/swing-live.md) defaults to a preview. Tests
exercise its submission guards, fill reconciliation, and retry protection
with a mock broker. Real submission is disabled pending verification of the
Robinhood adapter.

## Tests

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q
```

The tests exercise the simulator, concurrent starts, interruptions, stale data,
ambiguous order receipts and retry protection against mock brokers. Checkpoint
and workflow tests use disposable local repositories.

`tests/test_golden_replay.py` pins the four judged records: it replays them
through `rhagent.forward` on seeded synthetic bars with a deterministic stub
agent and asserts SHA-256 hashes against
`tests/fixtures/golden_replay_hashes.json`. Per record it hashes `returns.csv`,
`pos_*.csv`, `decisions.jsonl`, `run.json` and `trades.jsonl`, plus the
reflection memory files the agent records write. The stub sees the full
request, including the system message and request settings. A changed hash
means a judged record changed. To check against real cached bars, run it on two
checkouts with two different output dirs (each run wipes its `--out`), then
diff the two `hashes.json` files:
`PYTHONPATH=src python scripts/golden_replay.py --data-dir data --out /tmp/golden-main`
on main, and
`PYTHONPATH=src python scripts/golden_replay.py --data-dir data --out /tmp/golden-branch`
on the branch.
CI (`.github/workflows/tests.yml`) runs this suite on every push and PR; the
daily paper run also runs it first and fails fast if it doesn't pass.

## Out of scope (v1)

Options, crypto, real-time streaming. The only UI is the static dashboard
`scripts/make_dashboard.py` generates. The rule-based strategies are
long-only (`config.yaml`). The LLM agent's `allow_short` is a
config knob (`config.yaml: agent.allow_short`, default `true`) — shorting is
not blanket out of scope there.
