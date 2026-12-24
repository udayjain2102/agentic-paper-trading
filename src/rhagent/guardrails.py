"""Pure, side-effect-free safety checks.

The scheduled simulator and the manual swing command share these checks.
Every input is passed in, every output is a decision.
"""

from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass, field
from typing import FrozenSet, Mapping, Optional, Tuple

# A plain US equity ticker: 1-5 uppercase letters. Rejects crypto pairs
# ("BTC-USD"), option symbols, and anything with digits or punctuation.
_EQUITY_SYMBOL = re.compile(r"^[A-Z]{1,5}$")

_SIDES = {"buy", "sell"}


def finite_amount(value: object) -> bool:
    """Accept only numbers representable as finite floats, including JSON integers."""
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and -sys.float_info.max <= value <= sys.float_info.max)


def positive_amount(value: object) -> bool:
    return finite_amount(value) and value > 0


@dataclass(frozen=True)
class Limits:
    per_trade_max_usd: float
    total_deployed_max_usd: float
    max_new_positions_per_run: int
    max_orders_per_run: int
    daily_loss_limit_usd: float


@dataclass(frozen=True)
class Account:
    """Account snapshot. Ownership includes holdings without a current price."""

    buying_power_usd: float
    total_position_value_usd: float
    positions: FrozenSet[str]
    realized_pnl_today_usd: float
    # Only priced holdings can be sold. A missing mark blocks new exposure.
    position_values: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Order:
    symbol: str
    side: str  # "buy" | "sell"
    notional_usd: float
    quantity: float | None = None  # exact shares to sell; the dollars are then only an estimate


@dataclass
class RunState:
    """Mutable counters scoped to a single run (one cron tick)."""

    orders_placed: int = 0
    new_positions: int = 0


def check_halted(
    account: Account,
    limits: Limits,
    halt_file_present: bool,
) -> Tuple[bool, Optional[str]]:
    """Gate used before planning and throughout an order batch."""
    if halt_file_present:
        return True, "HALT file present — trading halted by operator."
    if (not positive_amount(limits.per_trade_max_usd)
            or not positive_amount(limits.daily_loss_limit_usd)
            or not finite_amount(limits.total_deployed_max_usd)
            or limits.total_deployed_max_usd < 0
            or any(type(n) is not int or n < 0 for n in
                   (limits.max_orders_per_run, limits.max_new_positions_per_run))):
        return True, "Invalid trading limits."
    if not finite_amount(account.realized_pnl_today_usd):
        return True, "Cannot check daily loss with invalid realized P&L."
    # Products of fractional shares and prices can leave an exact loss one
    # floating-point step above the limit. Err on the side of stopping.
    if (account.realized_pnl_today_usd <= -limits.daily_loss_limit_usd
            or math.isclose(account.realized_pnl_today_usd, -limits.daily_loss_limit_usd,
                            rel_tol=1e-12)):
        return (
            True,
            f"Daily loss limit hit: realized P&L "
            f"${account.realized_pnl_today_usd:.2f} <= "
            f"-${limits.daily_loss_limit_usd:.2f}.",
        )
    return False, None


def validate_order(
    order: Order,
    account: Account,
    run_state: RunState,
    limits: Limits,
) -> Tuple[bool, Optional[str]]:
    """Return (ok, reason). ``ok`` is True only if every check passes.

    ``reason`` is a human-readable rejection message when ok is False, and None
    when ok is True. Pure function — does not mutate ``run_state``; the caller
    updates counters only after an order is actually accepted and acted on.
    """
    # 1. Input sanity.
    if not isinstance(order.side, str) or order.side not in _SIDES:
        return False, f"Invalid side {order.side!r}; expected 'buy' or 'sell'."
    if not isinstance(order.symbol, str) or not _EQUITY_SYMBOL.fullmatch(order.symbol):
        return False, (
            f"Invalid symbol {order.symbol!r}; only US equity tickers "
            "(1-5 uppercase letters) are allowed."
        )
    if not positive_amount(order.notional_usd):
        return False, "Notional must be finite and positive."
    halted, reason = check_halted(account, limits, halt_file_present=False)
    if halted:
        return False, reason

    # 2. Per-trade dollar cap. One exception: a sell no larger than the held
    # position's own value. An exit liquidates the whole position, so capping
    # it made any holding that appreciated past the cap unsellable forever
    # (paper account, Oct-Nov 2026: 3 fills in six weeks).
    held_value = account.position_values.get(order.symbol)
    closes_held = (
        order.side == "sell"
        and order.symbol in account.positions
        and positive_amount(held_value)
        and order.notional_usd <= held_value
    )
    if order.notional_usd > limits.per_trade_max_usd and not closes_held:
        return False, (
            f"Order ${order.notional_usd:.2f} exceeds per-trade cap "
            f"${limits.per_trade_max_usd:.2f}."
        )
    if order.side == "sell" and not closes_held:
        return False, "Sale exceeds the verified held value or lacks a current price."

    # 3. Per-run order rate limit.
    if run_state.orders_placed >= limits.max_orders_per_run:
        return False, (
            f"Max orders per run reached "
            f"({limits.max_orders_per_run})."
        )

    # Buy-only exposure checks. Sells reduce risk, so they skip these.
    if order.side == "buy":
        if not finite_amount(account.buying_power_usd) or account.buying_power_usd < 0:
            return False, "Invalid buying power."
        if (not finite_amount(account.total_position_value_usd)
                or account.total_position_value_usd < 0
                or set(account.position_values) != set(account.positions)
                or any(not positive_amount(value) for value in account.position_values.values())):
            return False, "Cannot verify deployed capital. A holding or total lacks a valid mark."
        marked = sum(account.position_values.values())
        if (marked > account.total_position_value_usd
                and not math.isclose(marked, account.total_position_value_usd, rel_tol=1e-12)):
            return False, "Reported deployed capital is below the verified position values."
        if order.notional_usd > account.buying_power_usd:
            return False, (
                f"Insufficient buying power: order ${order.notional_usd:.2f} > "
                f"available ${account.buying_power_usd:.2f}."
            )
        if (
            account.total_position_value_usd + order.notional_usd
            > limits.total_deployed_max_usd
        ):
            return False, (
                f"Order would push deployed capital to "
                f"${account.total_position_value_usd + order.notional_usd:.2f}, "
                f"over cap ${limits.total_deployed_max_usd:.2f}."
            )
        is_new_position = order.symbol not in account.positions
        if (
            is_new_position
            and run_state.new_positions >= limits.max_new_positions_per_run
        ):
            return False, (
                f"Max new positions per run reached "
                f"({limits.max_new_positions_per_run})."
            )

    return True, None
