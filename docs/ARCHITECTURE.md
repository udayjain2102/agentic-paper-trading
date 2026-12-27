# Architecture

How this system decides what to trade, and the math it uses to judge a
strategy.

The four forward records estimate returns for a rule and two language model
variants. They never send orders. The daily paper account uses the configured
rule, enforces limits and books mock fills. A separate [swing command](swing-live.md)
previews orders from one record. All real order submission is disabled.

---

## 1. The model

### 1a. The two decision engines (`engine.py`)

There is no standalone tool-calling `agent.py` loop — that design was replaced.
Both engines satisfy the same `DecisionEngine` Protocol —
`decide(symbol, history, current_pos) -> Decision` — where `Decision` carries a
`target` in `{-1, 0, +1}`, a `reason`, and a `status` (`"ok"` or `"failed"`).
Neither proposes a broker order; they propose a *position*.

- **`StrategyEngine`** wraps a rule-based `Strategy` (`strategies/`, §1b) and returns
  `strat.target(history)` with `strat.signal(history).iloc[-1]` as conviction.
- **`AgentEngine`** asks Nemotron (`nvidia/nemotron-3.5-super-vl-120b-a12b` via
  NVIDIA's OpenAI-compatible API; the third decider: the 49b original reached end of life on
  2026-09-03 and `nemotron-3-super-120b-a12b` stopped being served on
  2026-10-19) for a verdict from a compact, lookahead-free prompt
  (`last_close`, `momentum_5d`, `vol_20d`, `current_pos`, and the lessons
  string). `decide_all(symbols, histories, current_pos)` is the production
  entry point: **one model call per symbol**, fanned out across a small thread
  pool and paced at the client seam to NVIDIA's burst-then-~18/min token
  bucket. Batching several symbols into one prompt was measured and rejected
  on 2026-07-26 (the `decide_all` docstring has the numbers): the model's
  preamble is the same length either way, and one failed batched call
  excluded the whole day. A failed call now costs one symbol, which holds
  `current_pos` with `status="failed"`. `complete(prompt) -> str` is an
  injectable seam, so tests never hit the API.

### 1b. The paper strategy preset

The shipped configuration (`config.yaml`) is **mean\_reversion with params: {}
(all defaults), the conviction overlay, long-only, over the 65-name universe.**
The empty `params` means every knob below is the strategy default in code, not a
tuned value.

**Entry / exit (strategies/mean\_reversion.py).** A trade is driven entirely by the
z-score `z = (close − 20-day mean) / 20-day std`:

| Knob       | Value                 | Meaning                                                                                                          |
| ---------- | --------------------- | ---------------------------------------------------------------------------------------------------------------- |
| `lookback` | 20                    | rolling window for the z-score mean/std                                                                          |
| `entry`    | 1.0                   | **enter long** when `z < −1.0` — price ≥ 1σ below its own 20-day mean (a "statistically cheap" dip)              |
| `exit`     | 0.0                   | **exit to flat** when `z ≥ 0` — price has reverted back to the mean. The conviction gate below usually sells first |
| hysteresis | −1.0 enter / 0.0 exit | the gap between the two thresholds is a dead-band, so price wobbling around one level doesn't churn the position |
| direction  | long-only             | short signals are clamped to flat (`clamp_short`); the position is `0` or `+1`                                   |

**There is no per-trade price stop-loss.** On its own, this rule holds a position
until `z` climbs back to `0`, however far the price falls. The conviction gate below
often sells earlier, but it reacts to the signal, not to the size of a loss. That is
the strategy's tail risk. The simulated account checks realized losses.
The forward calculation has no portfolio kill switch.

**Conviction gate (`overlay.apply_conviction`, applied on the forward path).** The gate
is checked on every bar, not only at entry. A long position is taken, and kept, only
while `|signal|` (= `|z|`) strictly exceeds the **60th percentile** (`pctile = 0.60`) of
that symbol's own `|signal|` over the prior **120 bars** (`window = 120`). Bars without
that much history pass through. So the judged rule mostly sells when the signal fades,
not when the price has recovered. In `mean_reversion_real` through 2026-12-23, 376 of
402 sales (94%) came from the gate while the plain rule still held, and the median hold
was 3 trading days (positions recomputed on 2026-12-26 from the prices saved at
`paper-state` `2b75d290`).

**Costs and sizing.** The forward curves average per-symbol net returns
across the universe. The reference notional is $10,000. Cost and fill
assumptions differ by record. The frozen next-open calculation omits
overnight exit gaps. The dashboard reports a separate diagnostic correction.
Prices are adjusted for splits only. Dividends are not counted, in the records
or in the SPY comparison.

**Simulated account limits** come from `config.yaml`.

| Guardrail                   | Value          | Effect                                                                                   |
| --------------------------- | -------------- | ---------------------------------------------------------------------------------------- |
| `per_trade_max_usd`         | $250           | maximum buy size                                                |
| `total_deployed_max_usd`    | $2,000         | new buys rejected if total deployed would exceed this                                    |
| `max_new_positions_per_run` | 2              | new positions per session, including retries                                                      |
| `max_orders_per_run`        | 5              | orders per session, including retries                                                                    |
| `daily_loss_limit_usd`      | $200           | **kill switch** — if realized P\&L for the day ≤ −$200, the remaining batch stops |
| `HALT` file                 | present → halt | operator manual stop                                                                     |

The prospective pilot has separate [owner limits](going-live.md).

### 1c. The four forward records

`scripts/paper_cron.py` defines four records, each a
`python -m rhagent.forward` call writing `journal/forward/<eval_id>/`:

| Record | Engine | Cost / fill |
|---|---|---|
| `mean_reversion` | `StrategyEngine` (locked preset) | 1 bp / `close` |
| `mean_reversion_real` | `StrategyEngine` (locked preset) | 7 bp / `next_open` |
| `agent` | `AgentEngine` (control) | `config.yaml` |
| `agent_ctx` | `AgentEngine` with `--market-context` (SPY 1d/5d, breadth, momentum rank in every prompt) | `config.yaml` |

`config.yaml`'s `agent.allow_short` (default `true`) and `agent.use_lessons`
(default `false`) are passed at every production `AgentEngine` construction
(`forward._build_agent`). When `use_lessons` is true the prompt gets exactly
one thing: the current block in `journal/agent_memory.md`.

`tests/test_golden_replay.py` pins all four: it replays them through
`rhagent.forward` on seeded synthetic bars with a deterministic stub agent and
compares the SHA-256 of every output file to
`tests/fixtures/golden_replay_hashes.json`. `scripts/golden_replay.py` runs
the same replay on a real cache.

---

## 2. Simulated order processing

1. `paper_run.py` locks the account directory, loads the account and checks
   the journal against the saved fill receipts. A missing journal tail can
   be restored from the account. Conflicting entries stop execution.
2. Use the latest settled session. An older account used the UTC job date
   instead. A matching journal end entry establishes which session it already
   covered. Repeating that session leaves both files untouched.
3. Require complete marks and a current decision from every configured
   symbol. Check the local `HALT` file and the daily realized loss before
   planning and during the batch.
4. Rebuild the account snapshot before each order. `validate_order` checks
   symbol syntax, side, dollars and remaining order count. Buys also require
   cash, marked exposure and new-position capacity. An exit can exceed the
   buy cap but cannot exceed the marked holding. The simulator sells only
   whole positions.
5. `OrderExecutor` requires a matching, fully filled mock receipt. Save the
   receipt with the account change, then append it to `paper_orders.jsonl`.
   Earlier fills survive a halt or restart. Same-session retries retain
   counters, completed symbols and rejections.

The manual swing command previews orders. Only an injected mock exercises
submission. Its separate SQLite ledger records intents, execution details
and account reconciliations. [Execution checks](../src/rhagent/swing_risk.py)
compare individual fills with the next open and compounded returns with
dated paper results. See [sizing and recovery](swing-live.md).

---

## 3. The forward track record (`forward.py`, `refresh.py`, `memory.py`)

A backtest scores a strategy on *history*. `forward.py` builds the one thing a backtest
cannot: a **genuine out-of-sample record that accrues going forward**. `forward.py`
ticks once per trading day, computing the configured strategy's (conviction-gated)
net return for each newly-realized day and appending it to a single growing record
under `journal/forward/<eval_id>/`, in the same format `evaluate.py` and the
dashboard already read. It is **anchored** at first run — the curve reflects the
go-forward period, not backfilled history — and reuses `backtest.net_returns`, so
forward numbers match a backtest exactly.

- **Fully-realized-day guard.** `net_returns` records a day's return at its *entry*
  date (the position on day *t* earns *t→t+1*), so a day is trustworthy only once
  the next bar exists for **every** universe name. The tick appends a day only when
  the whole basket has settled it (`df.notna().sum(axis=1) == len(universe)`);
  ticking mid-update would otherwise bake in a thin partial-day mean. A corollary:
  one chronically-missing name would freeze the record — which is why the dead XOM
  listing was dropped (universe is 65 names).
- **Conviction on the forward path.** `overlay.apply_conviction` is the
  vectorized form of the bar-by-bar `ConvictionGate` (tested bit-identical); the
  forward path applies it whenever `strategy.overlay == "conviction"`.
- **Exclusion rule for the agent engine.** `_agent_positions` decides every
  symbol for a bar via `decide_all` (one call per symbol, §1a) and freezes each verdict
  to `eval_dir/pos_<sym>.csv` (columns `date,pos,status`). A date is dropped
  from the net-return series if **any** symbol's decision for it is not
  `status == "ok"` — a failed call holds the prior position, so that P&L
  belongs to an outage, not a decision, and the net series is the basket
  mean, so one leg's verdict missing isn't a basket decision at all. Rows
  with no status (pre-`status`-column caches, and the seeded anchor bars) are
  legacy/unknown, treated the same as failed.
- **Data refresh.** The scheduled collector requires each symbol's received
  and cached bars to reach the last session completed by UTC midnight.
  It validates dates and prices, rejects ambiguous input and refuses a split
  refetch that loses previously settled sessions.
- **Restart behavior.** Each forward tick checks the identity and frozen
  history before calling a model. It stages a batch in the record directory.
  Once committed as `.pending`, a batch can finish after a crash without
  deciding its successful rows again. The runner keeps an unrecoverable
  partial batch out of the Git commit.
- **Publication.** A scheduled run stores its evidence on `paper-state`
  before assessment. Both viewers read the shared evaluator and verify
  committed reports. Later progress cannot amend the saved verdict.
  See [checkpoint recovery](paper-cron-setup.md).
- **Self-written memory loop (`memory.py`).** The agent's education is one file:
  `journal/agent_memory.md` holds a single current lessons block (at most 5
  one-line bullets under a `## <date>` header), and it is the only memory a
  prompt can see, and only when `agent.use_lessons` is true. After an agent
  tick appends a new day, `tick_and_reflect` has the model review its recent
  genuine decisions and realized outcomes (`recent_outcomes`, failed-call days
  skipped) and rewrite that block; non-bullet text is discarded. Every block
  ever written is appended to `journal/agent_memory_archive.md`, the audit
  trail, which nothing reads back. The first write moves the old append-forever
  log into the archive. Because `journal/` persists on `paper-state`, this
  memory carries forward across CI runs for free; `run.json` records
  `memory_chars`/`reflected` per run as an audit trail of what education it got.

The [frozen criteria](../README.md#the-bar-written-down-2026-09-03)
determine which candidate, if any, the owner may review. The backtest and
verdict measure drawdown from starting capital until the first new peak,
so a loss on the first scored day counts. A verified February stop makes
the March comparison unavailable.

---

## 4. Known weak points

Named here so nobody has to rediscover them.

- **Sampling uncertainty.** A short return history can give a wide interval
  for Sharpe. The frozen checks use the actual scored days.
- **Recovery depends on Git history.** Keep a separate backup. The verifier
  trusts maintainers of the source and state branches.
- **Model outages.** Failed calls exclude a date and can also invalidate the
  next session until a retry succeeds. A complete outage on the newest bar
  fails that tick. Partial failures can still reduce the sample.
- **The universe is survivorship-selected**: today's mega-caps, chosen recently.
