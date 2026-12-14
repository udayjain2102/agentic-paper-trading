# Preview swing orders

The [manual command](../src/rhagent/swing_trade.py) reads a local forward
record and previews orders against a simulated account. **Real trading is
disabled.** Neither `--live` nor `--reconcile-only` opens a Robinhood session.
The provisional adapter also refuses direct order placement. Only tests can
inject a mock broker to exercise the submission and recovery paths.

## Run a preview

Run from the repository root with the price cache and forward record present.
The command never downloads missing bars or silently switches records.

```bash
PYTHONPATH=src python -m rhagent.swing_trade --eval-id mean_reversion_real --dry-run

PYTHONPATH=src python -m rhagent.swing_trade --eval-id agent --dry-run \
  --managed-symbol "$STRATEGY_OWNED_SYMBOL" --decision-date "$LATEST_COMPLETED_SESSION"
```

An unscoped preview uses the whole configured universe. A scoped preview
requires both flags. Repeat `--managed-symbol` for each owned symbol. Use
`YYYY-MM-DD` for the latest completed New York Stock Exchange session. The
calendar accounts for holidays and early closes. Unavailable calendars, stale
decisions and missing symbols stop the preview.

Previews log intended and rejected orders to `state/swing_preview.jsonl` in
the checkout. New logs are owner-only. Existing logs keep their permissions.
A custom `--journal` must be a direct, private-use `.jsonl` path outside
the paper record, price cache and public site. Avoid sharing a file with
other writers. A preview never opens the submission ledger.

## How the command selects and sizes orders

- The record's `run.json` must match its name, engine, symbol list, costs and
  fill convention. The two agent records also require the matching market
  context flag. Duplicate metadata keys, duplicate CSV columns and malformed
  rows block selection.
- `agent` and `agent_ctx` use frozen `pos_<SYMBOL>.csv` decisions. Each file
  needs ordered, unique session dates and a successful latest decision on the same
  session. Permitted targets are −1, 0 and 1. A failed or legacy final row
  blocks the batch.
- `mean_reversion` and `mean_reversion_real` use the configured rule and
  overlay on local prices. Bars must cover consecutive exchange sessions
  through the decision date. The command refuses stray frozen decisions,
  unpriced bars and missing or nonfinite signals.
- The planner divides the deployed capital limit among **all** long names,
  sizes each change, then filters orders by ownership. With 15 longs and a
  $2,000 limit, a $150 position calls for a sale of about $16.67 even when
  only that symbol is managed. A zero or negative target means flat. The
  planner never opens a short and ignores changes below $5 by default.
- The forward record averages across the universe, the scheduled paper
  simulator buys fixed amounts, and this preview divides the budget across
  longs. A forward verdict alone cannot validate these execution assumptions.

## What the mock tests verify

The [order ledger](../src/rhagent/swing_orders.py) uses a private directory
at `~/.rhagent/swing/` shared by checkouts under one operating-system account.
Tests redirect it to temporary storage. The SQLite file and its lock are
bound to one simulated broker and account. Missing or replaced files, unsafe
links, conflicting accounts and old checkout-local ledgers block submission.
There is no automatic migration. Preserve old ledgers for reconciliation.

The client order ID depends on broker, account, session and symbol. Changing
the journal, amount, record or authorized subset cannot reset an attempt.
Before dispatch the command saves its intent, checks the session and account
again, and honors `HALT` in the working directory, project root or private
state directory. It compares the configuration, record metadata and all
decision inputs with the files used for planning. A change stops the batch
even if it leaves a signal unchanged. The command rechecks realized loss
after a sale. The session's order and new-position counts survive retries.

An unknown, submitted or partially filled order blocks further submissions.
Reconciliation looks up the original client ID and requires matching account,
symbol, side, amount, broker order ID and nondecreasing cumulative fills.
A malformed receipt with matching order details still pins its broker ID.
The ledger keeps any plausible disputed amount separate from confirmed fills
and refuses a subsequent receipt that reports less.
A cancellation retains any executed portion. Unbooked buys reserve cash and
exposure across sessions. Booking claims for unknown or unfilled orders
stop the run, as does a booked buy without a corresponding holding or later
booked sale. A sale blocks new buys until the broker confirms
that the account includes its result. Even a booked sale cannot fund a new
buy during that batch.

SQLite commits each transition with its audit event. The JSON Lines export
defaults to `~/.rhagent/swing/swing_trades.jsonl`. An export failure stops the
batch. The next run retries pending events by ID without duplicating a
confirmed order. Reconciliation can run during a halt without reading targets
or submitting an order.

## Execution checks in the simulator

The version 3 ledger stores each execution ID, quantity, price, fee and
session. Preserve older databases for manual reconciliation. Opening a
version 2 database for submission is blocked. The simulation assumes a
dedicated account with a known opening snapshot and no external transfers.

Each fill, including a partial fill, is compared with the opening price of
the next New York Stock Exchange session. A buy more than 0.5% above it or
a sale more than 0.5% below it halts the simulation. Favorable fills cannot
offset a breach. A missing reference keeps verification pending. A changed
confirmed execution or reference blocks retries across restarts.

The daily return divides the change in holdings value plus sale proceeds
minus purchases and fees by the prior close's holdings value plus purchases.
Idle cash is excluded. Compare compounded returns over the corresponding
dated paper decisions. A lag greater than one percentage point halts the
simulation.

With separately authorized local read access, the following command lists
[Robinhood tool metadata](https://robinhood.com/us/en/support/articles/trading-with-your-agent/).
It cannot verify account balances, order behavior or fill semantics.

```bash
PYTHONPATH=src .venv/bin/python -m rhagent.mcp_session --schema-only
```

## Remaining boundaries

This is a single-host simulation. It cannot coordinate other computers,
recover a destroyed ledger, authenticate a real account or prove Robinhood's
receipt and accounting behavior. An interruption with no broker confirmation
can leave an order blocked indefinitely. Keep the ledger intact and resolve
the discrepancy before considering further activity. Any future integration
would require independent verification and separate owner approval under the
[going-live runbook](going-live.md).
