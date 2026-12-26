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
  planner never opens a short and ignores buys and trims below $5 by default. It
  orders full exits of any size, then trims, then buys so a small order cap
  cannot starve an exit.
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
the journal, amount, record or authorized subset cannot reset an attempt. Three
identifiers stay distinct: our client order ID, the approval ID and the
broker's order ID. Once any is observed it is pinned, must be nonempty and
trimmed, and is unique across intents. Approval evidence must carry both its ID
and status; order evidence must carry both its ID and raw state. A pending
approval can progress to an approved outcome or a final declined/expired
result, but a verified approval outcome is final and must be repeated
identically, and a known order or approval never disappears. The first trusted
broker order fixes for good whether there was an approval, so one that first
appears later blocks the run while it is reported, but it is not remembered.
The same holds for a broker order that first appears after the approval was
declined or expired, even if other details of that receipt were missing or
unreadable. Such a receipt is remembered, but only one without unreadable
details settles the order. If the receipt shows an order ID, a known order
state, a positive amount or a well-formed execution, but no complete order
evidence, the outcome of its approval is not remembered. Approval-only orders
have no broker order ID yet; direct orders may have no approval evidence at
all. Approval disappearance is not proof of decline, and approval success is
not permission to submit again.

The version 6 ledger stores the normalized lifecycle state, the ordered and
cumulative filled shares, their executed dollars, the pinned identifiers, the
raw approval status and the raw broker order state. An order moves through
`approval_pending`, `awaiting_order`, `submitted`, `inactive`,
`partially_filled`, `cancel_pending` and the terminal states `filled`,
`canceled`, `rejected`, `failed`, `voided`, `declined` and `expired`. Raw
broker spellings such as `pending_cancelled`, `cancelled` and
`partially_filled_rest_cancelled` map to `cancel_pending` or `canceled`. A
final state may change its spelling, for example from `cancelled` to
`partially_filled_rest_cancelled`; the audit log keeps both. Every nonterminal
state blocks further submissions globally until reconciliation confirms a
terminal receipt; a `pending_cancelled` order can still end `filled`. Declined
and expired approvals close as terminal zero-fill attempts: they count toward
the session order count and block their symbol for that decision date only.

Outside previews and reconciliation-only runs, the command requires the first
regular session after the decision date to be open before saving an intent and
again before dispatch. It also rechecks the confirmed session and account, and
honors `HALT` in the working directory, project root or private state
directory. It compares the configuration, record metadata, decision inputs,
paper returns and every file in the price cache with the bytes read before
planning. It does so after every account statement, before it applies the loss
limit or compares the results with paper, and again right before dispatch. A
change stops the batch even if it leaves a limit or signal unchanged, but it
ends neither the session nor the simulation: a run that waited while a file was
corrected is refused, and a rerun uses the new file. Each comparison reads the
paper record last and refuses a record whose update is not finished. It takes
no lock on it, because the daily paper run fails if it finds one. A file that
changes after the last comparison, within moments of dispatch, therefore counts
as changed after the order. The limits, strategy, targets and the comparison
with paper all come from private temporary copies of those same bytes, so
swapping one of these files while it is read and then restoring it cannot
affect an order. The session opens are the exception: they may arrive during a
batch, so they are read when needed. A missing `config.yaml` stops the command.
The command rechecks realized loss after a sale. The ledger keeps the lowest
realized P&L that any statement showed in each session, even if a delayed run
for an earlier day read it. Every run judges its session by that number and its
own limit. Once the limit is hit, the session has ended: no later order is
sent, exits included, even if another sale brings the total back or the limit
is raised. A delayed run for an earlier day cannot replace that stop, and is
refused too. Reconciliation still runs, and the next session starts afresh. A
halt for bad fills or for lagging the paper record is different: it has no end
date. The session's order and new-position counts survive retries.

An unknown, in-flight or partially filled order blocks further submissions.
Reconciliation uses the mock-only logical `lookup_order(client_order_id)`
returning combined approval and order evidence; it makes no claim about
Robinhood lookup capabilities. It requires matching account, client key,
symbol, side, original request, share quantity and pinned identifiers, plus
nondecreasing cumulative fills. A receipt with a malformed identifier or size,
an unknown state, a changed pinned identifier, a swapped approval outcome or an
identifier already owned by another intent is not trusted. Neither is an
approval that claims shares or executions without a broker order. The first
trusted broker order also settles whether there was an approval: afterwards a
receipt that lacks it, or that adds one, is not trusted. An untrusted receipt
never rewrites the stored status, approval outcome, raw broker state, fill or
executions. It can only fill an empty order or approval pin with a credible
unused identifier and raise the disputed quantity. A receipt whose identity,
state and size are sound but whose execution list is missing or malformed still
pins its approval outcome, share quantity and conversion price. Its executions
are not stored, but the shares in its well-formed entries raise the disputed
quantity, whatever stands beside them. A receipt that claims more shares than
the order without proving it stays disputed for good, because no later receipt
can explain it. A person has to resolve that order. Every unaccepted receipt
reports `unknown`, blocks the run and adds a `swing_order_unresolved` event
with selected observed fields: states and identifiers if they are text, else
only their type, and quantities and the conversion price if they are finite
numbers. The event does not include the executions.

A receipt that cannot be processed is tried once more. If that also fails, the
order is marked `unreadable` and blocks until a person checks it, because no
later receipt can show what was lost. The cause can be a storage error, unsafe
ledger file permissions, or an order quantity, conversion price or filled
quantity without an exact floating-point value. A quoted price without one
rejects its order before it is sent. Execution quantities, prices and fees are
stored as exact fractions and need none. The mark is separate from every
quantity. If the ledger cannot be written at all, the command stops with an
error. That receipt is then gone, as after a crash, and only the broker's next
answer can show it again. Storing a daily-loss stop, or a halt from the
comparison with paper, is also tried twice. If both tries fail, the command
stops with an error and does not remember the stop.

Trusted evidence is stored even when it cannot settle the order. Approval
outcomes, final states and well-formed executions are remembered from the first
trusted receipt that shows them, including while a larger amount is disputed,
some execution details are missing, the list is ahead of the reported fill, the
fill itself is unusable or the next open is unavailable. A disputed quantity
stays on the order, and blocks the run, until a trusted receipt explains at
least that much. The final state of a broker order is only remembered from a
receipt with a valid list of executions, which may be empty or incomplete. A
receipt whose list is absent or malformed proves no final state of a broker
order. The outcome of an approval needs no such list.

Fills only accumulate, so all trusted receipts of one order must fit a single
history, apart from the exceptions below. If receipts with the same identity,
approval and conversion resolve an order, the same receipts in another sequence
never halt it. Receipts that disagree about any of these prove nothing against
each other: the first one decides, and the others only block. A list is
complete when it adds up to the reported fill. A final receipt that contradicts
itself, such as one listing more than its fill, one without a usable fill or a
canceled order with nothing left to cancel, proves no final state: its
executions are kept, and it only blocks. These contradictions halt the
simulation:

- a changed execution, or one reused for another order;
- executions that together exceed the ordered shares, or the final quantity;
- two complete lists where the smaller is not contained in the larger;
- a different final state;
- a final receipt with a different final quantity, or one below the confirmed
  fill. While its list explains less than its fill, it only blocks, but the
  smaller of two final quantities is remembered, so neither can settle the order;
- a fill above the ordered shares.

Everything a late or stale report could explain only blocks: stale open states,
missing details, older complete lists, lists ahead of the reported fill, and
late or swapped approvals. This assumes that the fill and the list in one
receipt describe the same moment. If an old fill of 0.4 shares came with a list
of other executions that also add up to 0.4, two complete lists would
contradict each other and the halt would be permanent. Whether the real broker
rules that out is unverified and must be settled before real use.

Contradictions that rest on incomplete details are accepted. One is a partial
fill that no combination of the final executions could have produced, such as
0.2 shares reported before a single execution of 0.4. Another is an incomplete
list that does not fit a complete one: a fill of 0.6 shares that lists only
execution A of 0.4, then the same fill listing Z of 0.4 and B of 0.2, and a
final 1.0 listing all three. In both, the final executions still decide the
shares and dollars, and the account must agree with them.

A cancellation retains any executed portion. The account is reconciled against
stored executions rather than broker-supplied booking claims. For every symbol,
holdings must equal the opening shares plus all stored executions, or that
total without its newest ones: executions from the session after this decision
that no earlier account has reflected. Cash must then equal the opening cash
plus the reflected executions and fees within one cent, plus half a cent for
each of those executions, because a broker may book each one in whole cents.
That booking is an assumption. Above about $70 trillion, neighboring floats are
more than a cent apart, and one such step is allowed as well. The lower cash
figure is always the one used. Shares moving without the matching cash, or the
reverse, block the run, as does a fill still missing once its own session is
the decision session. The allowance grows with every execution, so a small
unrelated amount can pass unnoticed: after 100 executions, anything below
$0.51. Pending buys reserve their actual cost, fees and half a cent for each
execution from cash. They count toward exposure at the current quote or the
account's mark per share, whichever is higher, and so do shares of the same
symbol already held. Without a quote the run blocks. An execution seen in the
account is recorded permanently and can never count as pending again, even if
the comparison with paper then fails. Even a reflected sale cannot fund a new
buy during that batch: purchases and their fees must fit in the cash it opened
with.

A pending sale blocks new buys because its realized loss is not yet known. A
statement from before the sale could match the shares and cash after it and
still lack that loss. So every statement must carry a time inside the session
being traded, no earlier than the last one used. The simulated broker has no
clock of its own, because one that restarts with the process would make a later
statement look old. Whoever simulates the account supplies the time. One that
shows an execution for the first time must be later. An order is sent only
after a statement that includes every earlier trade of its symbol, and a symbol
trades one way in a session. A later statement with matching shares therefore
includes the sale.

SQLite commits each transition with its audit event. The JSON Lines export
defaults to `~/.rhagent/swing/swing_trades.jsonl`. An export failure stops the
batch. The next run retries pending events by ID without duplicating a
confirmed order. Reconciliation can run during a halt without reading targets
or submitting an order.

## Order sizes

Buys are dollar orders and sales are share orders. The simulator assumes that
the broker converts a buy once, at a reported price, into shares cut or rounded
at the sixth decimal. It reads that price before the final checks and fills at
it, so nothing is read between those checks and the order. An order without a
quote, or one too small to buy any shares, is rejected before anything is
stored. So is an order worth more than $1 quadrillion, by the dollars of a
purchase or by its converted shares, a purchase whose rounded shares would cost
more than 0.5% above the order, and one whose price or shares do not belong to
the order that was checked. The other orders continue and a rerun can try it
again. That conversion is only simulated: the ledger does not store it or
compare it with the receipt. A receipt for a broker order must report its own
quantity, and for a purchase its own conversion price. The two must fit the
order's dollars. Because the real rounding is unknown, any quantity that
differs by strictly less than one millionth of a share is accepted. The first
receipt with a recognized state pins both, even if the price is not the one
read before dispatch, and a missing, inconsistent or changed conversion then
blocks the run. An order is complete when its filled shares equal its ordered
shares. Shares are added as exact decimals, so nothing is rounded away. A
statement writes each holding as a float, so a ledger only opens with holdings
of up to a billion shares in whole millionths, and with at most a trillion
dollars in cash and positions. A purchase that would leave any other holding is
rejected before it is sent. Within those limits a statement can write every
holding that a fill in whole millionths leaves. A real broker that filled in
finer parts could leave one that no statement writes exactly, and that would
block the ledger. The real broker's rounding, and whether it reports either
number, are unverified.

Dollars come from the executions. A purchase can therefore cost slightly more
or less than its order. Its cost with fees may exceed the order by at most
0.5%, and every purchase must leave that much cash free. A purchase that does
not fit is reduced to the largest whole-cent amount that does; with $100, two
$50 purchases become $50 and at most $49.74. Below the $5 minimum it is
refused. The cash is the lesser of the reported amount and the amount
reconstructed from the opening cash and every execution, so a rounded statement
adds none. Cash, allocations and trims stay exact fractions until the final
rounding down. Within the limit no purchase, including the last one, can spend
more than the batch opened with, apart from the half cent per execution that
whole-cent booking may add to the last one. If that takes the reported cash
below zero, purchases stay blocked but sales continue. A purchase that breaks
the limit halts the simulation. That limit also catches a wrong conversion that
buys too many shares at fair prices. It adds up every trusted execution seen so
far and does not wait for the next open.

Within a batch, the dollars actually paid, plus fees, reduce the cash left for
the next buy. Exposure is measured differently: it is the current market value
of the shares, and never less than the opening exposure plus the dollars the
batch has paid. The new purchase is added to the higher of the two. It is added
up exactly, in previews too, so rounding can neither hide an amount above the
limit nor refuse one that just fits. Once a purchase has a price, its rounded
shares and those of the same symbol already held count at that price or the
account's mark per share, whichever is higher. The purchase never counts for
less than its dollars. One that would fill the limit can therefore be refused.
The per-trade limit applies to the order's dollars, so a purchase may cost up
to 0.5% more than that limit. An overrun blocks the next buy if it no longer
fits the limits.

An exit sells the entire holding, including a remainder below the minimum
trade. A trim is cut down to six decimals. It is refused if those shares are
worth less than the minimum trade at the price read before sending. A preview
plans in dollars, so it can still list such a trim. A changed price alone does
not stop a planned order: it is valued again at the latest marks and must pass
every limit before dispatch. A changed share count does stop it, and so does a
sale of shares the account does not report as available. An execution that
sells more than the holding halts the simulation.

## Execution checks in the simulator

The version 6 ledger stores each execution ID, quantity, price, fee and
session, the smallest complete fill that contained it, plus a durable record of
every execution already inferred as reflected. Opening any other version —
including versions 3 to 5 — is refused without migration, deletion or
recreation; preserve older databases for manual reconciliation. The simulation
assumes a dedicated account with a known opening snapshot and no external
transfers. A dividend is not handled either. Its cash blocks the run unless it
is small enough to pass as rounding, and nothing clears that yet.

Each fill, including a partial fill, is compared with the opening price of the
next New York Stock Exchange session. A buy more than 0.5% above it or a sale
more than 0.5% below it halts the simulation. Favorable fills cannot offset a
breach. If the open is already known, a purchase priced past that limit is
rejected instead of sent. The last check before sending looks again, in case
the open has arrived since. A refusal there ends the run, and a rerun can
continue. A sale is still sent, because refusing it would keep a falling
position. The opens come from `state/swing_opens/<SYMBOL>.csv`, with the
columns `date` and `open`. They are separate from the price cache because a
rule decision needs a cache that ends on the decision day, while its fills need
the open of the day after. The file may be added or extended during a batch.
The first valid open read for an order is saved for good, and every receipt is
judged by it. The command reads it when it prices an order, just before sending
and with every receipt that is about the order, even one that proves nothing
else. A different one later halts the simulation. An open that was never read
keeps the run blocked after an execution, while the receipt itself is stored,
and a rerun continues once the open is there. Nothing writes these files yet,
so real use needs an independent source for them. A changed confirmed execution
blocks retries across restarts.

The daily return divides the change in holdings value plus sale proceeds minus
purchases and fees by the prior close's holdings value plus purchases. Idle
cash is excluded. A day without any holdings or purchases earns nothing, but
the paper return of that day still counts. Returns are compounded over the
corresponding dated paper decisions and compared. A lag greater than one
percentage point halts the simulation. Every run measures all days again from
the current closing prices, so a corrected close changes the comparison without
stopping it. The ledger keeps each day as first measured, even if a later day
cannot be measured yet. Each comparison starts with the paper returns it has
already measured. A changed one halts, even if a closing price or another day
is missing. A run that ends before the comparison, for example because its
targets cannot be chosen, does not check them. A change that is put back before
the next comparison can therefore go unnoticed, but that comparison uses the
original return. The ledger can only start once the paper record has a return
for the session before the first decision. The record never adds a day before
its first one, or a day right after an unsettled decision, so any other start
could wait forever. A later paper day that is never scored, because its
decision kept failing, blocks further orders, exits included, until the owner
decides how to treat it. No command records such a decision yet.

With separately authorized local read access, the following command lists
[Robinhood tool metadata](https://robinhood.com/us/en/support/articles/trading-with-your-agent/).
It cannot verify account balances, order behavior or fill semantics.

```bash
PYTHONPATH=src .venv/bin/python -m rhagent.mcp_session --schema-only
```

## Remaining boundaries

This is a single-host simulation. It cannot coordinate other computers, recover
a destroyed ledger, authenticate a real account or prove Robinhood's receipt
and accounting behavior. Whether a real broker updates realized P&L together
with shares and cash is unverified, and so is whether its statements carry a
time precise enough to put them in order. If realized P&L lags, or a whole
statement is older than it claims, a buy could pass before the daily-loss stop
sees the sale. Both must be settled before any live use. So must amounts that
no real broker could send, such as fees or sale proceeds near the largest
number a computer can hold, or a purchase of a quadrillion shares. A receipt
with one can leave cash or a holding that no statement can write. The ledger
then blocks every later order without recording why. An interruption with no
broker confirmation can leave an order blocked indefinitely. A first run that
fails while it sets up the ledger removes the files it created. If it is killed
at that moment, if the removal fails too or if SQLite leaves its own journal
file behind, the remaining files block every later run until someone checks and
removes them. Keep the ledger intact and resolve the discrepancy before
considering further activity. Any future integration would require independent
verification and separate owner approval under the [going-live
runbook](going-live.md).
