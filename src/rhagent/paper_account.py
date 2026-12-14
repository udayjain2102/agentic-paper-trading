"""Persistent paper-trading account state.

MockBroker alone starts fresh every run -- empty positions, zero P&L -- which
makes ``total_deployed_max_usd`` and ``daily_loss_limit_usd`` meaningless: a
cap can never be approached and a loss can never accumulate if nothing ever
carries over. This module is the missing day-over-day layer: it persists
positions (as shares + cost basis, so they can be marked to market), cash, and
today's realized P&L as JSON under ``journal/``, so the guardrails compare
against the real accumulated account, not an empty one.

DRY-RUN ONLY. This file has no broker, no network, no LIVE check -- it just
reads/writes JSON and does arithmetic. The only prices it ever sees are the
last cached close from ``data/`` (the same cache ``forward.py`` reads).
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Dict

from .evidence import atomic_output, read_json
from .guardrails import Account, finite_amount, positive_amount

DEFAULT_STARTING_CASH_USD = 5_000.0


@dataclass
class Position:
    shares: float
    cost_basis_usd: float


@dataclass
class AccountState:
    date: str
    cash_usd: float
    realized_pnl_today_usd: float
    positions: Dict[str, Position] = field(default_factory=dict)
    # A booking and its receipt are committed together. Replaying the same
    # session can repair missing journal entries and reconstruct both limits.
    session_fills: list[dict] = field(default_factory=list)
    session_rejections: list[str] = field(default_factory=list)
    # The journal anchor survives session rollovers, when session_fills reset.
    last_event_id: str | None = None
    dated_by_run: bool = field(default=False, repr=False, compare=False)

    @classmethod
    def initial(
        cls, *, starting_cash_usd: float = DEFAULT_STARTING_CASH_USD, today: date | None = None
    ) -> "AccountState":
        if not finite_amount(starting_cash_usd) or starting_cash_usd < 0:
            raise ValueError("Invalid starting cash")
        return cls(
            date=str(today or date.today()),
            cash_usd=starting_cash_usd,
            realized_pnl_today_usd=0.0,
            positions={},
        )

    @classmethod
    def load(
        cls, path: str | Path, *, starting_cash_usd: float = DEFAULT_STARTING_CASH_USD
    ) -> "AccountState":
        path = Path(path)
        if not path.exists():
            return cls.initial(starting_cash_usd=starting_cash_usd)
        raw = read_json(path)
        try:
            legacy = raw.keys() == {"date", "cash_usd", "positions", "realized_pnl_today_usd"}
            state = cls(
                date=raw["date"],
                cash_usd=raw["cash_usd"],
                realized_pnl_today_usd=raw["realized_pnl_today_usd"],
                positions={s: Position(**p) for s, p in raw["positions"].items()},
                session_fills=[] if legacy else raw["session_fills"],
                session_rejections=[] if legacy else raw["session_rejections"],
                last_event_id=None if legacy else raw["last_event_id"],
                dated_by_run=legacy,
            )
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("Invalid paper account structure") from exc
        state._validate()
        return state

    def _validate(self) -> None:
        if not isinstance(self.date, str) or date.fromisoformat(self.date).isoformat() != self.date:
            raise ValueError("Invalid paper account date")
        if (not finite_amount(self.cash_usd) or self.cash_usd < 0
                or not finite_amount(self.realized_pnl_today_usd)):
            raise ValueError("Invalid paper cash or realized P&L")
        for symbol, pos in self.positions.items():
            if not positive_amount(pos.shares) or not positive_amount(pos.cost_basis_usd):
                raise ValueError(f"Invalid paper position for {symbol}")
        if not isinstance(self.session_fills, list):
            raise ValueError("Invalid paper session fills")
        if (not isinstance(self.session_rejections, list)
                or any(not isinstance(s, str) or not s for s in self.session_rejections)
                or len(set(self.session_rejections)) != len(self.session_rejections)):
            raise ValueError("Invalid paper session rejections")
        if self.last_event_id is not None and (
                not isinstance(self.last_event_id, str) or not self.last_event_id):
            raise ValueError("Invalid last paper receipt")
        symbols, ids = set(), set()
        for fill in self.session_fills:
            if (not isinstance(fill, dict) or fill.get("event") != "order_placed"
                    or fill.get("status") != "filled" or fill.get("session") != self.date
                    or fill.get("side") not in ("buy", "sell")
                    or not all(isinstance(fill.get(k), str) and fill[k].strip()
                               for k in ("symbol", "event_id", "broker_order_id", "ts"))
                    or not positive_amount(fill.get("notional_usd"))
                    or not positive_amount(fill.get("price"))
                    or fill["event_id"] in ids or fill["symbol"] in symbols
                    or fill["symbol"] in self.session_rejections
                    or (fill["side"] == "buy") != (fill["symbol"] in self.positions)):
                raise ValueError("Inconsistent paper fill receipt")
            if fill["side"] == "buy":
                pos = self.positions[fill["symbol"]]
                if (pos.cost_basis_usd != fill["notional_usd"]
                        or pos.shares != fill["notional_usd"] / fill["price"]):
                    raise ValueError("Paper buy receipt does not match the booked position")
            ids.add(fill["event_id"])
            symbols.add(fill["symbol"])
        if self.session_fills:
            last = self.session_fills[-1]
            if (self.last_event_id != last["event_id"]
                    or last.get("cash_after_usd") != self.cash_usd
                    or last.get("realized_after_usd") != self.realized_pnl_today_usd):
                raise ValueError("Paper account balances disagree with last receipt")

    def save(self, path: str | Path) -> None:
        self._validate()
        raw = {
            "date": self.date,
            "cash_usd": self.cash_usd,
            "realized_pnl_today_usd": self.realized_pnl_today_usd,
            "session_fills": self.session_fills,
            "session_rejections": self.session_rejections,
            "last_event_id": self.last_event_id,
            "positions": {
                s: {"shares": p.shares, "cost_basis_usd": p.cost_basis_usd}
                for s, p in self.positions.items()
            },
        }
        with atomic_output(Path(path)) as tmp:
            tmp.write_text(json.dumps(raw, indent=2, sort_keys=True, allow_nan=False),
                           encoding="utf-8")

    def roll_to_day(self, today: date | None = None) -> None:
        """Reset the daily realized-P&L counter the first time a new
        trading day is seen. Idempotent within the same day."""
        today_s = str(today or date.today())
        if self.date != today_s:
            self.date = today_s
            self.realized_pnl_today_usd = 0.0
            self.session_fills.clear()
            self.session_rejections.clear()

    def position_values(self, prices: Dict[str, float]) -> Dict[str, float]:
        """Mark every held (nonzero) symbol to market using `prices` (last
        cached close). A symbol missing from `prices` is skipped rather than
        priced at zero -- a stale/missing quote must never look like a loss."""
        values = {}
        for symbol, pos in self.positions.items():
            price = prices.get(symbol)
            if positive_amount(price):
                value = pos.shares * price
                if positive_amount(value):
                    values[symbol] = value
        return values

    def to_guardrail_account(self, prices: Dict[str, float]) -> Account:
        values = self.position_values(prices)
        return Account(
            buying_power_usd=self.cash_usd,
            total_position_value_usd=sum(values.values()),
            positions=frozenset(self.positions),
            realized_pnl_today_usd=self.realized_pnl_today_usd,
            position_values=values,
        )

    def apply_fill(self, symbol: str, side: str, notional_usd: float, price: float) -> None:
        """Book an accepted, filled paper order against this account.

        Buys and sells here are always whole-position moves (see
        ``strategy_runner``: enter flat->1 at fixed notional, exit 1->flat at
        the full held value), so a sell always fully closes the symbol and
        realizes its P&L against cost basis in one step.
        """
        if not positive_amount(notional_usd) or not positive_amount(price):
            raise ValueError("A fill requires a finite positive notional and price")
        if side == "buy":
            if notional_usd > self.cash_usd:
                raise ValueError("Paper purchase exceeds available cash")
            pos = self.positions.get(symbol, Position(0.0, 0.0))
            shares = pos.shares + notional_usd / price
            basis = pos.cost_basis_usd + notional_usd
            if not positive_amount(shares) or not positive_amount(basis):
                raise ValueError("Invalid resulting paper position")
            self.positions[symbol] = Position(shares, basis)
            self.cash_usd -= notional_usd
        elif side == "sell":
            pos = self.positions.get(symbol)
            if pos is None or notional_usd != pos.shares * price:
                raise ValueError("A paper sale must close exactly the held position")
            pnl = self.realized_pnl_today_usd + (notional_usd - pos.cost_basis_usd)
            cash = self.cash_usd + notional_usd
            if not finite_amount(pnl) or not finite_amount(cash):
                raise ValueError("Invalid resulting paper P&L or cash")
            del self.positions[symbol]
            self.realized_pnl_today_usd = pnl
            self.cash_usd = cash
        else:
            raise ValueError(f"unknown side {side!r}")


def _selfcheck() -> None:
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "account.json"

        s = AccountState.load(path)
        assert s.cash_usd == DEFAULT_STARTING_CASH_USD
        s.apply_fill("AAPL", "buy", 250.0, price=100.0)
        assert s.positions["AAPL"].shares == 2.5
        assert s.cash_usd == DEFAULT_STARTING_CASH_USD - 250.0
        s.save(path)

        # round-trip: a fresh load sees the same position + cash.
        s2 = AccountState.load(path)
        assert s2.positions["AAPL"].shares == 2.5
        assert s2.cash_usd == DEFAULT_STARTING_CASH_USD - 250.0

        # mark to market at a higher price, then exit -- realized P&L booked.
        acct = s2.to_guardrail_account({"AAPL": 120.0})
        assert acct.total_position_value_usd == 300.0
        s2.apply_fill("AAPL", "sell", 300.0, price=120.0)
        assert s2.realized_pnl_today_usd == 50.0
        assert "AAPL" not in s2.positions

        # new day resets today's realized P&L, not the cash it already booked.
        s2.roll_to_day(date(2026, 1, 2))
        assert s2.realized_pnl_today_usd == 0.0
        assert s2.cash_usd == DEFAULT_STARTING_CASH_USD + 50.0

    print("paper_account selfcheck ok")


if __name__ == "__main__":
    _selfcheck()
