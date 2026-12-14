"""Validate and journal swing previews and synchronous paper fills.

Only a mock broker may execute here. A successful preview or verified
full fill consumes the shared order counters.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

from .broker import Broker, Fill, MockBroker
from .guardrails import Account, Limits, Order, RunState, finite_amount, validate_order
from .journal import Journal


@dataclass
class ExecuteResult:
    accepted: bool
    placed: bool
    reason: str | None = None
    broker_order_id: str | None = None

    def as_tool_text(self) -> str:
        if not self.accepted:
            return f"REJECTED: {self.reason}"
        if not self.placed:
            return "ACCEPTED (dry-run): order logged, nothing placed."
        return f"PLACED: broker_order_id={self.broker_order_id}"


class OrderExecutor:
    def __init__(
        self,
        *,
        broker: Broker,
        account: Account,
        limits: Limits,
        run_state: RunState,
        journal: Journal,
        dry_run: bool,
    ) -> None:
        self._broker = broker
        self._account = account
        self._limits = limits
        self._run = run_state
        self._journal = journal
        self._dry_run = dry_run

    def execute(self, symbol: str, side: str, notional_usd: float) -> ExecuteResult:
        order = Order(symbol=symbol, side=side, notional_usd=notional_usd)

        ok, reason = validate_order(order, self._account, self._run, self._limits)
        if not ok:
            return self._reject(order, reason)

        if self._dry_run:
            self._journal.record("order_intended", **_order_fields(order))
            self._advance_counters(order)
            return ExecuteResult(accepted=True, placed=False)

        if not isinstance(self._broker, MockBroker):
            return self._reject(order, "Only mock execution is enabled.")
        fill = self._broker.place_order(order)
        if (not isinstance(fill, Fill) or fill.status != "filled"
                or fill.symbol != order.symbol or fill.side != order.side
                or not finite_amount(fill.notional_usd) or fill.notional_usd != order.notional_usd
                or not isinstance(fill.broker_order_id, str) or not fill.broker_order_id.strip()):
            return self._reject(order, "Mock broker did not confirm a matching full fill.")
        self._journal.record(
            "order_placed",
            **_order_fields(order),
            status=fill.status,
            broker_order_id=fill.broker_order_id,
        )
        self._advance_counters(order)
        return ExecuteResult(
            accepted=True, placed=True, broker_order_id=fill.broker_order_id
        )

    def _reject(self, order: Order, reason: str) -> ExecuteResult:
        self._journal.record("order_rejected", **_order_fields(order), reason=reason)
        return ExecuteResult(accepted=False, placed=False, reason=reason)

    def _advance_counters(self, order: Order) -> None:
        self._run.orders_placed += 1
        if order.side == "buy" and order.symbol not in self._account.positions:
            self._run.new_positions += 1


def _order_fields(order: Order) -> Dict[str, Any]:
    return {
        "symbol": order.symbol if isinstance(order.symbol, str) else None,
        "side": order.side if isinstance(order.side, str) else None,
        "notional_usd": order.notional_usd if finite_amount(order.notional_usd) else None,
    }
