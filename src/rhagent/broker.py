"""Broker abstraction over the Robinhood trading MCP.

This is the ONLY module that touches the broker. Everything else works against
the ``Broker`` protocol, which keeps the rest of the system testable (inject a
``MockBroker``) and keeps all network/auth concerns in one place.

The provisional ``McpBroker`` is read-only. Only the simulation implements
the identity, receipt and booking contracts required by the swing ledger.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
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
    """Account evidence. The ledger infers reflected executions; nothing is attested."""

    identity: BrokerIdentity
    account: Account
    open_order_ids: frozenset[str]
    position_shares: dict[str, float]
    available_shares: dict[str, float]
    # When the broker's shares, cash and realized P&L were as described.
    as_of: datetime | None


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
    """Combined order evidence: raw simulated state plus approval details.

    ``status`` is the broker's own spelling (``None`` when no order was
    observed). A dollar order becomes ``order_quantity`` shares at
    ``conversion_price_usd``; a share order has neither dollars nor a conversion.
    ``approval_id``/``approval_status`` describe the separate
    approval request. This is a mock-only logical lookup, not a claim about
    Robinhood lookup capabilities.
    """

    client_order_id: str
    broker_order_id: str | None
    status: str | None
    filled_quantity: float
    identity: BrokerIdentity
    symbol: str
    side: str
    requested_notional_usd: float | None
    order_quantity: float | None
    conversion_price_usd: float | None
    executions: tuple[Execution, ...]
    approval_id: str | None = None
    approval_status: str | None = None


@dataclass(frozen=True)
class PricedOrder(Order):
    """An order with everything its simulated fill needs, read before the final checks."""

    shares: float = 0.0
    price_usd: float = 0.0
    session: str = ""


_statements = itertools.count()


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
        self.fill_session = fill_session  # the simulated day: orders fill and statements are dated in it
        self.open_order_ids: set[str] = set()

    def get_swing_identity(self) -> BrokerIdentity:
        return BrokerIdentity("mock", self.account_id)

    def get_swing_account(self) -> SwingAccount:
        # A fill does not mutate this mock's account. Tests must explicitly
        # update the snapshot; the ledger infers which executions it reflects.
        account = self.get_account()
        shares = {}
        for symbol, value in account.position_values.items():
            quote = self.get_quote(symbol)
            if not positive_amount(quote) or not positive_amount(value):
                raise ValueError("missing simulated position mark")
            shares[symbol] = round(value / quote, 6)
            if abs(shares[symbol] * quote - value) > 4 * math.ulp(value):  # float noise only
                raise ValueError("simulated holding needs more than six decimals")
        # Each statement is later than the last. 15:00 UTC is always inside the regular session.
        as_of = self.fill_session and (datetime.fromisoformat(f"{self.fill_session}T15:00+00:00")
                                       + timedelta(microseconds=next(_statements)))
        return SwingAccount(self.get_swing_identity(), account,
                            frozenset(self.open_order_ids), shares, dict(shares), as_of or None)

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

    def price(self, order: Order) -> PricedOrder:
        """Read the one price an order converts and fills at, or raise if it could never fill."""
        price, shares = self.get_quote(order.symbol), order.quantity
        if shares is None:
            # Assumption: six decimals at the last price. The real rounding is unverified.
            shares = round(order.notional_usd / price, 6) if positive_amount(price) else 0
        if not positive_amount(price) or not positive_amount(shares) or not self.fill_session:
            raise ValueError(f"no simulated price, shares or session for {order.symbol}")
        return PricedOrder(**vars(order), shares=shares, price_usd=price, session=self.fill_session)

    def submit_order(self, order: PricedOrder, client_order_id: str) -> OrderSnapshot:
        existing = self.lookup_order(client_order_id)
        if existing is not None:
            return existing
        fill, dollars = self.place_order(order), order.quantity is None
        snapshot = OrderSnapshot(
            client_order_id, fill.broker_order_id, fill.status, order.shares,
            self.get_swing_identity(), fill.symbol, fill.side,
            order.notional_usd if dollars else None, order.shares, order.price_usd if dollars else None,
            (Execution(fill.broker_order_id, order.session, order.shares, order.price_usd),),
        )
        self._orders[client_order_id] = snapshot
        return snapshot

    def lookup_order(self, client_order_id: str) -> OrderSnapshot | None:
        return self._orders.get(client_order_id)

    def cancel_simulated(self, client_order_id: str, broker_order_id: str) -> None:
        """Only mutate the in-memory order. Keep any partial execution intact."""
        order = self._orders[client_order_id]
        if (order.broker_order_id != broker_order_id or order.identity != self.get_swing_identity()
                or order.status not in {"new", "locate_completed", "queued", "unconfirmed",
                                        "confirmed", "partially_filled"}):
            raise ValueError("cannot confirm the mock order to cancel")
        self._orders[client_order_id] = replace(order, status="cancelled")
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
