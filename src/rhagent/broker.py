"""Broker abstraction over the Robinhood trading MCP.

This is the ONLY module that touches the broker. Everything else works against
the ``Broker`` protocol, which keeps the rest of the system testable (inject a
``MockBroker``) and keeps all network/auth concerns in one place.

The provisional ``McpBroker`` is read-only. Only the simulation implements
the identity, receipt and booking contracts required by the swing ledger.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Dict, List, Protocol
from uuid import uuid4

from .guardrails import Account, Order, positive_amount


@dataclass(frozen=True)
class Fill:
    symbol: str
    side: str
    notional_usd: float
    status: str
    broker_order_id: str


class Broker(Protocol):
    def get_account(self) -> Account: ...
    def get_quote(self, symbol: str) -> float: ...
    def place_order(self, order: Order) -> Fill: ...


@dataclass(frozen=True)
class BrokerIdentity:
    broker: str
    account_id: str


@dataclass(frozen=True)
class SwingAccount:
    """Only terminal orders fully reflected in this snapshot may be marked booked."""

    identity: BrokerIdentity
    account: Account
    booked_order_ids: frozenset[str]
    open_order_ids: frozenset[str]
    position_shares: dict[str, float]


@dataclass(frozen=True)
class Execution:
    """One execution, never an order's average price."""

    execution_id: str
    session: str
    quantity: float
    price_usd: float
    fee_usd: float = 0


@dataclass(frozen=True)
class OrderSnapshot:
    """Broker-confirmed order status and total executed notional to date."""

    client_order_id: str
    broker_order_id: str
    status: str
    filled_notional_usd: float
    identity: BrokerIdentity
    symbol: str
    side: str
    requested_notional_usd: float
    executions: tuple[Execution, ...]


class SwingBroker(Protocol):
    def get_swing_identity(self) -> BrokerIdentity: ...
    def get_swing_account(self) -> SwingAccount: ...
    def submit_order(self, order: Order, client_order_id: str) -> OrderSnapshot: ...
    def lookup_order(self, client_order_id: str) -> OrderSnapshot | None: ...


class MockBroker:
    """In-memory broker for tests and dry-run development.

    Seeded with a starting account; records any order passed to ``place_order``
    so tests can assert on what would have been sent.
    """

    def __init__(
        self,
        *,
        buying_power_usd: float = 10_000,
        total_position_value_usd: float = 0,
        positions: Dict[str, float] | None = None,
        realized_pnl_today_usd: float = 0,
        quotes: Dict[str, float] | None = None,
        account_id: str = "simulation",
        fill_session: str | None = None,
    ) -> None:
        self._buying_power = buying_power_usd
        self._deployed = total_position_value_usd
        self._positions = dict(positions or {})
        self._realized_pnl = realized_pnl_today_usd
        self._quotes = dict(quotes or {})
        self.placed: List[Order] = []
        self._orders: dict[str, OrderSnapshot] = {}
        self.account_id = account_id
        self.fill_session = fill_session
        self.booked_order_ids: set[str] = set()
        self.open_order_ids: set[str] = set()

    def get_swing_identity(self) -> BrokerIdentity:
        return BrokerIdentity("mock", self.account_id)

    def get_swing_account(self) -> SwingAccount:
        # A fill does not mutate this mock's account. Tests must explicitly
        # update the snapshot and attest which orders are reflected in it.
        account = self.get_account()
        shares = {}
        for symbol, value in account.position_values.items():
            quote = self.get_quote(symbol)
            if not positive_amount(quote) or not positive_amount(value):
                raise ValueError("missing simulated position mark")
            shares[symbol] = value / quote
        return SwingAccount(self.get_swing_identity(), account, frozenset(self.booked_order_ids),
                            frozenset(self.open_order_ids), shares)

    def get_account(self) -> Account:
        return Account(
            buying_power_usd=self._buying_power,
            total_position_value_usd=self._deployed,
            positions=frozenset(self._positions),
            realized_pnl_today_usd=self._realized_pnl,
            position_values=dict(self._positions),
        )

    def get_quote(self, symbol: str) -> float:
        return self._quotes.get(symbol, 0.0)

    def submit_order(self, order: Order, client_order_id: str) -> OrderSnapshot:
        existing = self.lookup_order(client_order_id)
        if existing is not None:
            return existing
        fill = self.place_order(order)
        price = self.get_quote(order.symbol)
        executions = ()
        if self.fill_session and positive_amount(price) and positive_amount(fill.notional_usd):
            executions = (Execution(fill.broker_order_id, self.fill_session,
                                    fill.notional_usd / price, price),)
        snapshot = OrderSnapshot(
            client_order_id, fill.broker_order_id, fill.status, fill.notional_usd,
            self.get_swing_identity(), fill.symbol, fill.side, order.notional_usd, executions,
        )
        self._orders[client_order_id] = snapshot
        return snapshot

    def lookup_order(self, client_order_id: str) -> OrderSnapshot | None:
        return self._orders.get(client_order_id)

    def cancel_simulated(self, client_order_id: str, broker_order_id: str) -> None:
        """Only mutate the in-memory order. Keep any partial execution intact."""
        order = self._orders[client_order_id]
        if (order.broker_order_id != broker_order_id or order.identity != self.get_swing_identity()
                or order.status not in {"submitted", "partially_filled"}):
            raise ValueError("cannot confirm the mock order to cancel")
        self._orders[client_order_id] = replace(order, status="canceled")
        self.open_order_ids.discard(client_order_id)

    def place_order(self, order: Order) -> Fill:
        self.placed.append(order)
        return Fill(
            symbol=order.symbol,
            side=order.side,
            notional_usd=order.notional_usd,
            status="filled",
            broker_order_id=f"mock-{uuid4().hex}",
        )


class McpBroker:
    """Offline validator for normalized account fixtures, never a live session."""

    def __init__(self, statement: dict | None = None) -> None:
        if statement is not None and not isinstance(statement, dict):
            raise ValueError("Robinhood account mapping is unverified")
        self._statement = statement

    def get_account(self) -> Account:
        data = self._statement
        if not isinstance(data, dict):
            raise ValueError("Robinhood account mapping is unverified")
        positions = data.get("positions")
        if not isinstance(positions, dict):
            raise ValueError("live account requires a positions mapping")
        position_values = {
            symbol: _account_amount(value, f"positions[{symbol}]")
            for symbol, value in positions.items()
        }
        total = _account_amount(data.get("total_position_value_usd"), "total_position_value_usd")
        # This adapter treats both fields as the full portfolio market value.
        if not math.isclose(sum(position_values.values()), total, rel_tol=0, abs_tol=0.01):
            raise ValueError("live account total_position_value_usd does not match reported positions")
        return Account(
            buying_power_usd=_account_amount(data.get("buying_power_usd"), "buying_power_usd"),
            total_position_value_usd=total,
            positions=frozenset(positions),
            realized_pnl_today_usd=_account_amount(
                data.get("realized_pnl_today_usd"), "realized_pnl_today_usd", signed=True),
            position_values=position_values,
        )

    def get_quote(self, symbol: str) -> float:
        raise ValueError("Robinhood quote mapping is unverified")

    def place_order(self, order: Order) -> Fill:
        raise ValueError("Robinhood order submission is disabled")


def _account_amount(value: object, field: str, *, signed: bool = False) -> float:
    try:
        amount = float(value) if not isinstance(value, bool) else float("nan")
    except (TypeError, ValueError, OverflowError):
        amount = float("nan")
    if not math.isfinite(amount) or (not signed and amount < 0):
        raise ValueError(f"live account has missing or invalid {field}")
    return amount
