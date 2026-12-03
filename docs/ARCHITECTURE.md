# Architecture

How this system decides what to trade, and the math it uses to judge a
strategy.

The project has **two decision brains**, but only one of them runs through
the guardrail funnel today:

1. **The LLM agent** — Nemotron (via NVIDIA's API) reasons over the account
   each forward tick (`rhagent.forward --engine agent`) and computes a target
   position for the paper ledger directly. This path never calls
   `OrderExecutor` or `guardrails.py` — verified: `forward.py` has no
   reference to either. There is no order to guard because it never proposes
   a broker order, only a position size for its own paper track.
2. **The quant strategy pipeline** — the locked strategy (`mean_reversion`,
   `config.yaml`) is what `paper_run.py`'s scheduled tick turns into orders
   and routes through `OrderExecutor → guardrails` (§2) before
   `broker.place_order` — which is always `MockBroker` (see the README's
   "Safety" section).

The code-enforced funnel in §2 is real and exercised daily, but it sits on
the quant-strategy path only, not the LLM agent's.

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

### 1b. The trade setup — the live preset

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
| `exit`     | 0.0                   | **exit to flat** when `z ≥ 0` — price has reverted back to the mean                                              |
| hysteresis | −1.0 enter / 0.0 exit | the gap between the two thresholds is a dead-band, so price wobbling around one level doesn't churn the position |
| direction  | long-only             | short signals are clamped to flat (`clamp_short`); the position is `0` or `+1`                                   |

**There is no per-trade price stop-loss.** Exit is purely mean-reversion: a position
is held until `z` climbs back to `0`. If price keeps falling (`z` goes *more*
negative) the position is **held, not cut** — that is the strategy's thesis and also
its tail risk. The only loss backstop is the portfolio-level kill switch below, and
it exists only on the live-order path, not in the paper forward record.

**Conviction gate (`overlay.apply_conviction`, applied on the forward path).** Of the raw
long entries, only the higher-conviction ones are taken: an entry is vetoed unless
`|signal|` (= `−z`) strictly exceeds the **60th percentile** (`pctile = 0.60`) of that
symbol's own `|signal|` over the trailing **120 bars** (`window = 120`).

**Costs / sizing (paper eval).** Turnover (`|Δposition|`) is charged `cost_bps = 1.0`
(1 bp); paper P\&L is scaled to a `notional` of $10,000; the forward record equal-
weights the per-name net returns across the universe.

**Live-execution guardrails (guardrails.py, §2 — apply only when actually placing
orders, LIVE=true; they do not touch the paper record).** These are the real
"when to stop" limits:

| Guardrail                   | Value          | Effect                                                                                   |
| --------------------------- | -------------- | ---------------------------------------------------------------------------------------- |
| `per_trade_max_usd`         | $250           | max dollars committed to any single order                                                |
| `total_deployed_max_usd`    | $2,000         | new buys rejected if total deployed would exceed this                                    |
| `max_new_positions_per_run` | 2              | cap on newly-opened symbols per run                                                      |
| `max_orders_per_run`        | 5              | cap on orders per run                                                                    |
| `daily_loss_limit_usd`      | $200           | **kill switch** — if realized P\&L for the day ≤ −$200, the run halts and places nothing |
| `HALT` file                 | present → halt | operator manual stop                                                                     |

These are deliberately conservative starter values (`config.yaml` says "tighten
before going live").

### 1c. The four forward records

`scripts/paper_cron.sh` ticks exactly four records, each a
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

## 2. How it decides (the safety funnel)

Every *order* passes through the same gauntlet — and today only the quant
strategy path produces orders (see the top of this doc; the LLM agent writes
positions to its own paper ledger and never reaches here). `guardrails.py`
is pure, does no I/O, holds no state, and is exhaustively tested on every
rejection path.

```javascript
                proposed order (symbol, side, notional)
                              │
                              ▼
            ┌─────────  OrderExecutor.execute  ─────────┐
            │  check_halted (top of run):               │
            │    • HALT file present?      → abort run   │
            │    • daily realized loss ≤ −limit? → abort │
            ├───────────────────────────────────────────┤
            │  validate_order (per order):               │
            │    1. valid side + US-equity ticker        │
            │       (1–5 uppercase letters; rejects      │
            │        crypto/options/anything else)       │
            │    2. notional > 0                          │
            │    3. notional ≤ per_trade_max_usd          │
            │    4. orders_placed < max_orders_per_run    │
            │    buys only:                               │
            │    5. notional ≤ buying_power               │
            │    6. deployed + notional ≤ total_dep_cap   │
            │    7. new-symbol count < max_new_positions  │
            └───────────────────────────────────────────┘
                              │
                 ok? ─── no ──► REJECTED (logged, not placed)
                  │
                 yes
                  ▼
        DRY-RUN: log intent, place nothing   │   LIVE: broker places, record fill
                  │                                     │
                  └──────────► journal/runs.jsonl ◄─────┘  (append-only audit)
```

Design choices worth noting:

- **Dry-run by default.** `LIVE` must equal the literal string `true`; anything
  else stays paper.
- **Sells skip the exposure checks** (5–7) — selling reduces risk.
- **A sell that closes a held position is exempt from the per-trade cap** (3):
  an exit sells the whole position, so capping it made any holding that
  appreciated past the cap unsellable. A sell larger than the held value is
  still capped.
- `validate_order` is a *pure function* — it doesn't mutate the run counters. The
  executor bumps `orders_placed`/`new_positions` only after an order is actually
  accepted and acted on.
- Limits live in `config.yaml` (per-trade $250, total-deployed $2000, 2 new
  positions/run, 5 orders/run, $200 daily-loss kill switch) — all conservative
  defaults.

The scheduled path today is `paper_run.py`, not a standalone `runner.py`
(that module no longer exists): load config → `check_halted` → turn the
day's target positions into orders → `OrderExecutor` → journal to
`journal/paper_orders.jsonl`. `paper_run.py` hardcodes `MockBroker`
unconditionally, so this path never reaches a real broker regardless of
`LIVE`. See the README's "Safety" section for the verified call chain.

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
- **Data refresh.** `get_bars` is cache-first and never refetches, so a live
  loop updates the cache itself. The fetch chain degrades Robinhood MCP →
  Yahoo's keyless v8 chart API → absent; it never fabricates a number. In
  practice CI always lands on Yahoo, because the MCP's OAuth only completes
  inside an interactive MCP client session and `ROBINHOOD_MCP_URL`/`TOKEN` are
  unset there. `refresh.py --fetch` merges fresh bars into `data/<SYM>.csv`
  (dedup by date, dropping volume-0 snapshot placeholders); a stale cache is
  used silently, `update_cache` is last-row-wins on a date collision, and a
  symbol the source can't serve is skipped with a stderr line, run still green.
- **Durable cadence.** A weekday GitHub Actions workflow (`daily-paper-run.yml` →
  `scripts/paper_cron.sh`) runs `refresh --fetch` + tick on GitHub's runners, so the
  record grows without a live laptop or interactive session. The cumulative cache and
  record (both gitignored) persist on a dedicated `paper-state` branch. One-time
  setup in `docs/paper-cron-setup.md`.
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

This record is the evidence the promotion decision (below) waits on: it is what turns
"the backtest looks good" into "it held up out-of-sample," before anyone flips
`LIVE=true`.

---

## 4. Known weak points

Named here so nobody has to rediscover them.

- **The forward record is tiny.** At this daily mean, distinguishing the
  conviction gate from zero takes years of data, not weeks. The pre-committed
  keep/kill bar is in the README ("The bar, written down"), judged 2027-02-02.
- **`paper-state` is the only copy** of the track record, with no backup.
  The unauthenticated Vercel trigger endpoint and the on-demand
  `research-run.yml` workflow that could append to it were both deleted.
- **The agent's failure mode is excluded, not silent, but still lossy.** A
  failed per-symbol call marks that symbol `status="failed"` and holds
  `current_pos`; the forward record then drops that date entirely
  (§1a's exclusion rule) rather than booking it as a flat verdict. That is
  more honest than silently counting it as a real decision, but a chronic
  outage still starves the record of days without raising anywhere except a
  decisions.jsonl scan.
- **The universe is survivorship-selected**: today's mega-caps, chosen recently.
