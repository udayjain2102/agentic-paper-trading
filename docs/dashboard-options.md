# Reviewing paper performance

The public overview keeps the existing dark panels, progress bars and
thresholds. It opens with the decision, dates and the reason a rule can
or cannot pass. Switch between drawdown and net return to inspect the
same daily history. The screenshot uses an archived paper record through
December 10, 2026. It is a preview before the formal checkpoint.

![Public paper overview with a November drawdown beyond the limit](images/paper-dashboard.png)

## Three ways to review the evidence

- **Start with risk.** Compare losses from peak with the written limit.
  [TradingView's Strategy Report](https://www.tradingview.com/support/solutions/43000764138-tradingview-strategy-report-how-to-start/)
  illustrates how to examine returns and drawdowns together.
- **Compare strategies.** Read the shared dates before comparing the rule
  with the agent. The full rule history has a different start date.
  [PortfolioAnalyst, page 4](https://www.interactivebrokers.com/campus/wp-content/uploads/sites/2/2024/12/2025-WB-0010-Interactive-Brokers-January-14-2025.pdf#page=4)
  shows a benchmark comparison with a selected period.
- **Investigate execution locally.** Use the private filters to inspect
  individual tickets and trades. [QuantConnect reconciliation](https://www.quantconnect.com/docs/v2/cloud-platform/live-trading/reconciliation)
  illustrates comparing expected and observed execution. The project uses
  mock executions only.

[Build the dashboard](../README.md#dashboard). Publish only the aggregate
page. Keep private builds and screenshots of individual tickets local.
