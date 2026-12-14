# Real-money readiness

**Paper only.** The scheduled simulator always uses `MockBroker`. The manual
[swing preview](swing-live.md) and the provisional Robinhood adapter refuse
real orders. Setting `LIVE=true` cannot enable trading.

Use the [verified February checkpoint](paper-cron-setup.md) for the decision.
If the rule fails, record “no evidence of edge,” stop the daily collection
and confirm its end. March becomes unavailable when any required record ends.
A blocked or pending result provides no approval. Even a pass permits review
only. The project remains on paper until the owner approves a separate pilot.

## The money plan, written down (2026-12-04)

Written before the 2027-02-02 verdict, so the result can't push the limits up.

**Applies only if** `mean_reversion_real` passes its [README bar](../README.md#the-bar-written-down-2026-09-03)
at the February checkpoint. A candidate also needs separate owner approval.

- **Funding:** $2,500 total, an amount the owner is prepared to lose entirely.
  Never topped up during the first phase.
- **First live weeks** (`limits:` in `config.yaml`): `per_trade_max_usd` $50
  (default today: 250), `max_orders_per_run` 1 (default: 5).
  `total_deployed_max_usd` $100 (default: 2000), room for two $50 trades.
  `swing_trade.py` splits this cap across every name held long and skips orders
  under $5, so with more than 20 names long it would place no buys.
- **Halt rule: live drifts from paper.** Halt if either happens:
  - cumulative live return trails the paper record over the same days by more
    than 1 percentage point, with live return measured on deployed capital, not on
    the whole $2,500 *(confirmed by the owner 2026-12-04)*;
  - any fill is more than 0.5% worse than the price the paper record assumed,
    here the next open *(confirmed by the owner 2026-12-04)*.
- **On halt:** stop orders, keep the paper record running, and judge again only
  against a new written bar.

## Evidence still required before a pilot

- [ ] Review the exact dated result, control comparisons, missing days, model
      changes and warnings. The frozen rule calculation omits the overnight
      price change on exits. Compare the separate corrected calculation.
- [ ] Check the execution model. The research curve weights the universe,
      the simulator uses fixed orders and the swing preview sizes across long
      positions. Reconcile the proposed capital, cash, costs, limits and fill
      prices against the actual strategy being considered.
- [ ] Verify broker account identity, cash, holdings, outstanding orders and
      the meanings of every order and status field in an authorized test
      environment. Verify durable client identifiers, ambiguous timeouts,
      rejects, partial fills, corrections and restarts. Mock tests only prove
      the local logic. Reconcile external activity before accepting new orders.
- [ ] Verify both drift limits against independently authenticated data.
      The checks currently run only with injected mocks. Demonstrate an
      independent live monitor, stop, cancellation
      and reconciliation procedure. A local `HALT` file reaches only the host
      that sees it and cannot cancel outstanding orders.
- [ ] Check applicable account terms and obligations. Review controls for
      credential access, durable storage, backup and recovery. The local
      SQLite ledger coordinates a single host.
- [ ] Obtain explicit owner approval for the account, limits, execution
      design and supervision. Preserve the paper workflow independently.
      Any pilot requires its own implementation and acceptance tests.

No live-order procedure is available in this repository.
