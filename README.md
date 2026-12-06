# Agentic Paper Trading

A US-equities strategy research system that paper-trades rule-based strategies
and an LLM agent (Nemotron, via NVIDIA's OpenAI-compatible API) side by side,
one day at a time against real prices, and scores the resulting track record.

- **Runs itself:** a GitHub Actions cron (Mon-Fri) refreshes prices, ticks four
  forward records, and publishes a dashboard.
- **Honest numbers:** each record has an explicit cost and fill basis, scored
  with Sharpe, drawdown, profit factor, bootstrap CIs and deflated Sharpe.
- **Read-only by construction:** the scheduled path only ever uses `MockBroker`
  and passes every tick through a guardrail funnel. No code path places a real
  order (details in [Safety](#safety)).

## How it actually runs

The scheduled path is a GitHub Actions cron (`.github/workflows/daily-paper-run.yml`,
Mon-Fri) that runs `scripts/paper_cron.sh`: it refreshes the price cache
(Yahoo's keyless chart API by default; the Robinhood MCP only if
`ROBINHOOD_MCP_URL`/`ROBINHOOD_MCP_TOKEN` secrets are set), ticks four forward
paper-trade records (`rhagent.forward`), runs `rhagent.paper_run` through the
guardrail funnel (dry-run, `MockBroker` only), and renders the dashboard.
Nothing here places a real order — there is no code path that can.

The four records exist on purpose, on different cost/fill bases:

| Record | Cost | Fill | Why |
|---|---|---|---|
| `mean_reversion` | 1 bp | `close` | The original record, pinned to its seed basis so its curve has no discontinuity. Flattering fills. |
| `mean_reversion_real` | 7 bp | `next_open` | **The honest go-forward number** — a cost and a fill you could actually get. |
| `agent` | config | config | The LLM engine, only when `NVIDIA_API_KEY` is set. |
| `agent_ctx` | config | config | The same LLM with a two-line market block (SPY 1d/5d, breadth, momentum rank) in every prompt. Started 2026-09-04; see the bar below. |

## Layout

| File | Role |
|------|------|
| `scripts/paper_cron.sh` | **The real scheduled entry point** — refresh, the four forward ticks above, guardrail-gated `paper_run` tick, state push. |
| `src/rhagent/refresh.py` | Historical bars: Yahoo by default, RH MCP if secrets are set. Cached to `data/*.csv`. |
| `src/rhagent/forward.py` | Ticks the four forward paper-trade records the scheduled run and dashboard read from. |
| `src/rhagent/memory.py` | The agent's one-block lessons file and the post-tick reflection that rewrites it. |
| `src/rhagent/engine.py` | The two decision engines: `StrategyEngine` (rules) and `AgentEngine` (LLM). |
| `src/rhagent/backtest.py` | `net_returns` — the one place a position series becomes a return series. |
| `src/rhagent/evaluate.py` | Scorecard, failure buckets, SPY benchmark. |
| `src/rhagent/evaluate_robust.py` | Fold Sharpe, bootstrap Sharpe CI (the judgment command below), deflated Sharpe. |
| `src/rhagent/overlay.py` | `apply_conviction` — the conviction gate on the forward path. |
| `src/rhagent/strategies/` | The rule-based strategy: mean-reversion (the locked preset). |
| `src/rhagent/guardrails.py` | Pure, exhaustively-tested safety checks, called on every `paper_run` tick (see Safety). |
| `src/rhagent/paper_run.py` | The guardrail-gated daily order tick: target positions → `strategy_runner` → `executor` → `MockBroker`, state in `paper_account`, audit in `journal`. |
| `src/rhagent/broker.py` | `MockBroker` / `McpBroker` — `paper_run.py` only ever constructs `MockBroker`; `McpBroker` has no caller. |
| `src/rhagent/mcp_session.py` | Connects to the Robinhood MCP (streamable HTTP). Used for data, not orders. |
| `scripts/make_dashboard.py` | Renders the judged records, hypothesis pipeline, ledger and health to a static HTML page, deployed to Vercel by CI. `--private` adds the local-only Tickets tab. |
| `scripts/golden_replay.py` | Replays the four judged records on a frozen bar set with a stub agent and writes their outputs for hashing (`tests/test_golden_replay.py`). |
| `config.yaml` | Guardrail limits, model config, and the locked-in strategy preset. |

Full detail — every module, flag and known weak point — is in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env   # then fill in NVIDIA_API_KEY (needed for the LLM agent path)
```

## How a strategy is graded

The scorecard (win rate, avg win/loss, profit factor, Sharpe, max drawdown)
and failure buckets (`rhagent.evaluate`), plus fold Sharpe, bootstrap CI and
deflated Sharpe (`rhagent.evaluate_robust`), are the tools used to grade a
record. They are **not** yet
confirmed against the live forward paper-trade record: as of this writing
that record (`origin/paper-state`) holds 10, 6, and 2 realized return-days
across its three tracked strategies, and all three `trades.jsonl` files are
0-1 bytes — zero trade records. The forward record is meant to be the thing
that eventually earns a `LIVE=true` flip, but it does not yet have enough
history to confirm or reject anything. The original trust-ladder proposal
was the 2026-07-16 audit, now in git history only.

The offline IC/ICIR research pipeline (`factor/`, `search/`, `gate/`) was
deleted on 2026-09-03: its one real-data verdict was `viable: 0`, nothing on
the scheduled path imported it, and it had not run since July. The `model`,
`agent_open` and `agent_v2` records, the batch replay harness
(`papertrade.py`, `learn.py`) and the `momentum` strategy were retired later.
All of it lives in git history.

## The road to real money

Trust is a ladder, and each rung is evidence, not code:

1. **Forward record growing daily, unattended** — the system runs itself and
   the numbers are honest. (This rung is met; the records are on `paper-state`.)
2. **The record clears a bar defined in advance.** Months, not days, and the
   bar written down *before* the data exists — e.g. "3+ months, positive net of
   costs on the `mean_reversion_real` basis, max drawdown within the backtest's,
   bootstrap CI lower bound above zero." At the current daily mean this takes
   years, not weeks; that is the honest timeline.
3. **The agent beats or matches the rule baseline** on the same cadence —
   otherwise the honest conclusion is to fund the rule, not the agent.
4. **Small real money behind the existing guardrail-gated order path**
   (`paper_run.py`), with the `config.yaml` caps tightened further than their
   defaults, and `MockBroker` swapped for a real one. See
   [`docs/going-live.md`](docs/going-live.md) for the runbook.

### The bar, written down (2026-09-03)

Rung 2 requires the bar to exist before the data does. This is it. Judged on
the first scheduled run on or after **2027-02-02**, against the records on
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

If the rule passes and the agent fails, the rule is what gets rung 4 and the
agent tick is removed from `scripts/paper_cron.sh`. If both pass, the agent
gets rung 4 and the rule stays running as the control. If the agent passes
and the rule fails, nothing goes live: 90 days of an LLM beating a strategy
that itself shows no edge is not evidence of anything.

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

To judge, from a checkout of `paper-state`:

```bash
PYTHONPATH=src python -c "
import pandas as pd
from rhagent.evaluate_robust import bootstrap_sharpe_ci
for r in ['mean_reversion_real', 'agent', 'agent_ctx']:
    s = pd.read_csv(f'journal/forward/{r}/returns.csv', parse_dates=['date']).set_index('date')['net']
    eq = (1 + s).cumprod()
    print(r, 'days', len(s), 'cum %.2f%%' % ((eq.iloc[-1] - 1) * 100),
          'maxdd %.2f%%' % ((eq / eq.cummax() - 1).min() * 100),
          'sharpe CI', bootstrap_sharpe_ci(s))
"
```

For reference, on the day this was written `mean_reversion_real` had 31
days, +0.90% cumulative, -0.43% max drawdown, and a bootstrap Sharpe CI
lower bound below zero; the agent had 18 days at -1.56%. Neither would pass
today. That is the point of writing it now.

Longer reasoning behind this ladder: the 2026-07-16 audit (git history).

## Dashboard

`scripts/make_dashboard.py` renders one self-contained HTML page (no external
fetches). CI runs exactly

```bash
PYTHONPATH=src python scripts/make_dashboard.py --out site/index.html
```

and deploys the result to a public URL. The **public build is an allowlist**:
it contains only aggregates computed from `journal/forward/*/returns.csv` and
`pos_*.csv`, `run.json`, the price cache (`--data-dir`, default `data/`),
`bars.yaml` and `experiments/results.jsonl`. It never reads `agent_memory.md`,
`decisions.jsonl`, `paper_orders.jsonl` or `paper_account.json`.

```bash
# local only — adds the Tickets tab (decision tickets, order tickets,
# agent memory/lessons). Never wire --private into CI.
PYTHONPATH=src python scripts/make_dashboard.py --private --out .tmp/private.html
```

What the Overview tab shows:

- A staleness banner: last scored session, the latest bar in the price cache,
  and how many weekday sessions behind today that is (red past 2).
- A plain-language answer at the top of the Overview gives the mean-reversion
  rule’s verdict or judgment date and compares it with the AI agent on the
  days both were scored. When cached SPY prices are available, it also compares
  the rule’s after-cost return with S&P 500 buy-and-hold over its scored window.
- The four paper-trading records show scored-day progress and returns on shared
  days. Criteria say “on track,” “behind,” or “can’t pass.” A record that can
  no longer meet a requirement shows “Can no longer pass” and the reason.
- The collapsed **Behind the scenes** section contains the hypothesis pipeline
  from `bars.yaml`, the experiments ledger summary, the activity log, how skipped
  days are counted, and the link to GitHub Actions run and cancellation history.

## Safety

The guardrail funnel described above (`check_halted` → `validate_order`)
executes on every scheduled run, in code, not just in tests:

- Per-trade cap, total-deployed cap, max new positions/run, max orders/run —
  defined in `config.yaml`, implemented in `guardrails.validate_order`.
- Daily realized-loss kill switch and `HALT` file — implemented in
  `guardrails.check_halted`, called from `paper_run.run()` on every tick.
- US equities only — non-equity symbols are rejected.

The property that keeps this repo from placing a real order today is not the
guardrails — it's that `paper_run.py` hardcodes `MockBroker` unconditionally
and `McpBroker` (the only broker that can reach Robinhood) has no caller
anywhere in this repo. If you ever wire a live broker into `paper_run.py`,
that hardcoding is the thing you'd be removing, and the guardrail funnel is
already upstream of it — verify the caps end to end when you do. Do not
assume the `LIVE` flag gates anything on this path; it does not (see above).

## Tests

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q
```

The guardrails are covered exhaustively (every rejection path), and
`tests/test_paper_run.py` is an end-to-end dry-run smoke test against the real
`paper_run.run()` path: it asserts zero real orders are placed, rejected
orders never reach the broker, the `HALT` file and daily-loss kill switch
both stop execution, and positions persist across runs.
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
