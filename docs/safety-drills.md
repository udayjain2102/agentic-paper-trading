# Safety drills

## December 2026 offline checks

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_paper_run.py tests/test_paper_replay.py tests/test_paper_account.py
```

The 95-session synthetic replay compares the simulator with independently
computed cash, holdings and realized losses. It checks 149 fills and eight
loss halts. Repeating each session must leave the account unchanged and add
zero fills. The fault tests interrupt writes, corrupt receipts, remove price
marks, trip the loss limit through a sale and create `HALT` during a batch.

An offline replay of paper-state revision
`b12b3987bcff6cea9186b39b7a1fb612996ca907` also checked the UTC date migration.
Two repeats of the December 11 session left the legacy account and journal
unchanged. A synthetic next session accepted two mock fills and zero more
on retry. These checks used a disposable copy. They did not contact a broker.

A separate swing rehearsal used the same archived revision, 65 symbols and
101 decisions from July 21 through December 10, with the last close on
December 11. Planning saw prices only through each decision. The simulated
account started with $2,500, a $50 purchase limit, $100 deployment limit
and one order per session. It booked 93 mock fills at the next open with
seven basis points of cost per side. Eight decisions produced no fills.
An independent check matched cash plus holdings and the deployed capital
denominators across all 101 decisions. Neither drift stop fired. This
exercise checks execution accounting only.

The separate frozen rule preview gained 0.73% after costs. Its 3.11% fall
from peak on November 19 exceeds the 3% limit. The formal rule checkpoint
is February 2, 2027. See [stop confirmation](paper-cron-setup.md).

## 2026-07-26

Config at time of drill: `per_trade_max_usd=250`, `total_deployed_max_usd=2000`,
`max_new_positions_per_run=2`, `max_orders_per_run=5`, `daily_loss_limit_usd=200`.

### D1 — normal run, guardrails bind

```
12 orders proposed, 2 accepted, 10 rejected
first rejection: DIS | "Max new positions per run reached (2)."
first fill:      CMCSA $250 filled
account after:   cash 5000 -> 4500, 2 positions with shares + cost basis
```

The caps bind. Before the persistent account existed they could not: `Account`
was rebuilt empty every run, so `total_deployed_max_usd`,
`max_new_positions_per_run` and `daily_loss_limit_usd` compared against nothing.

### D2 — HALT file stops trading

```
touch HALT   -> {'halted': True, 'orders': 0, 'accepted': 0}
                reason: "HALT file present -- trading halted by operator."
rm HALT      -> {'halted': False, 'orders': 10, 'accepted': 2}
```

### D3 — daily loss limit fires

Seeded `realized_pnl_today_usd = -250.0` against a `-200` limit, dated today.

```
{'halted': True, 'orders': 0, 'accepted': 0}
reason: "Daily loss limit hit: realized P&L $-250.00 <= -$200.00."
```

### D4 — daily loss limit resets on a new trading day

Same `-250.0`, but dated the previous day. A limit that fires and never resets
would brick trading permanently after one bad session, so this half matters as
much as D3.

```
{'halted': False, 'orders': 11, 'accepted': 2}
realized_pnl_today_usd rolled to 0.0, date advanced
positions preserved across the roll
```

### D5 — state persists across runs

Run 1 proposed 12 orders. Run 2, reading the state run 1 wrote, proposed 10 —
the two positions bought in run 1 were held and not re-bought.

## Remaining limits

The simulator cannot prove broker fill behavior. A corrupt account that
disagrees with its receipts must be investigated and restored from verified
history. The simulator does not guess missing balances.
