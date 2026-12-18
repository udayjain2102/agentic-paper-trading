# Reviewing paper performance

The [public dashboard](https://trading-dashboard-five-pied.vercel.app/)
opens on **Decision brief**. Check the scored date, review the four
requirements and inspect the drawdown or net return chart. The summary
includes a buy-and-hold comparison when the necessary SPY prices are
available. A verified checkpoint report takes precedence over the preview.

## Three ways to review the evidence

- **Start with risk.** Compare losses from peak with the written limit.
  [TradingView's Strategy Report](https://www.tradingview.com/support/solutions/43000764138-tradingview-strategy-report-how-to-start/)
  illustrates how to examine returns and drawdowns together.
- **Compare strategies.** Pick any two records on **Compare**. Check the
  shared dates and count before reading the difference in percentage
  points. Switching to **Last 30** recalculates both returns from the
  beginning of that shorter window.
  [PortfolioAnalyst, page 4](https://www.interactivebrokers.com/campus/wp-content/uploads/sites/2/2024/12/2025-WB-0010-Interactive-Brokers-January-14-2025.pdf#page=4)
  shows a benchmark comparison with a selected period.
- **Investigate execution locally.** Use the private filters to inspect
  individual tickets and trades. [QuantConnect reconciliation](https://www.quantconnect.com/docs/v2/cloud-platform/live-trading/reconciliation)
  illustrates comparing expected and observed execution. The project uses
  mock executions only.

[Build the dashboard](../README.md#dashboard). Publish only the aggregate
page. Keep private builds and screenshots of individual tickets local.

The [archived overview](images/paper-dashboard.png) shows the previous
design with simulated records through December 10, 2026.
