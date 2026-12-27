# Real-money readiness

**Paper only.** The scheduled simulator always uses `MockBroker`. The manual
[swing preview](swing-live.md) and the provisional Robinhood adapter refuse
real orders. Setting `LIVE=true` cannot enable trading.

Use the [verified February checkpoint](paper-cron-setup.md) for the decision.
If the rule fails, record “no evidence of edge,” stop the daily collection
and confirm its end. March becomes unavailable when any required record ends.
A blocked or pending result provides no approval. Even a pass permits review
only. The project remains on paper until the owner approves a separate pilot.

## The money plan (written 2026-12-04, changed 2026-12-27)

Written before the 2027-02-02 verdict, so the result can't push the limits up.

**Applies only if** `mean_reversion_real` passes its [README bar](../README.md#the-bar-written-down-2026-09-03)
at the February checkpoint. A candidate also needs separate owner approval.
The formal verdict is still due on that date, but on 2026-11-19 the saved record
stood 3.11% below its earlier peak and the bar allows at most 3%. This plan is
therefore not expected to start for this rule. A later candidate needs its
own written bar and a new owner decision.

- **Funding:** $2,500 total, an amount the owner is prepared to lose entirely.
  Never topped up during the first phase.
- **First live weeks:** $5 for each stock the rule holds, $100 in total, up to
  20 orders a day. Purchases that would pass $100 are skipped. The amounts are
  small because the aim is to test order handling and real costs.
- **Approval:** the owner approves every order. One not approved the same day
  is dropped, not retried.
- **Stop buying** when any of these is reached:
  - the pilot is down $10 overall or $5 in one day, open positions included;
  - it is $2 (2% of the $100) behind its own orders in total, with those orders
    priced as the paper record prices them: the next open and 7 bp a side;
  - one fill is 2% worse than the next open.
- **After such a stop:** no purchases, only the rule's own sales. Keep the paper
  record running, and judge again only against a new written bar.
- **If the broker's records do not match ours:** nothing is sent, sales
  included, until the owner has looked at the mismatch.

**Still to settle before anyone builds this:** whether the $10 is measured from
the start or from the highest value, when the account is valued for the daily
limit, whether buying may resume the day after a $5 daily loss, what must be
true before orders restart after a mismatch with the broker, how partial
fills enter the $2 comparison, and whether an order that was skipped or not
approved may be proposed again on a later day. That includes a sale the rule
still calls for, which would otherwise leave the stock held indefinitely.

### What changed on 2026-12-27

The first version allowed $50 a trade and one order a run within the same $100.
It halted when the live return on deployed capital trailed the full paper record
by more than 1 percentage point, or when a fill was more than 0.5% worse than the
open, and then sent nothing at all.

Simulated with perfect fills, one run a day and up to 60 trading days, its
1-point halt came from 75% of 89 tested start dates in the paper period (some of
those windows are shorter than 60 days) and 83% of 244 sampled over ten years. The rule changes about
seven positions a day, so one order a day cannot follow it. The ten-year figure
uses today's 65 large companies, which flatters the past.

The new version allows more orders a day and a worse single fill. It makes each
purchase smaller and adds the two loss limits. It also replaces the comparison:
the full paper record mostly measured holding fewer stocks and dollars, while
the pilot's own orders at paper prices measure execution.

None of the new limits is implemented. The first version's two halts exist only
in the mock [swing preview](swing-live.md); the scheduled simulator does not
have them.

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
- [ ] Implement the limits above and verify them against independently
      authenticated data. Only the first version's two drift checks exist, and
      they run only with injected mocks. Demonstrate an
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
