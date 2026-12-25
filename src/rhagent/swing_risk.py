"""Check simulated executions against independent prices and the selected paper record."""
from __future__ import annotations

import json
import math
import re
import sqlite3
import sys
from collections import defaultdict
from datetime import date, datetime, timezone
from fractions import Fraction
from pathlib import Path

import exchange_calendars as xcals
import pandas as pd

from .bar_lock import dated_frame
from .broker import Execution, PricedOrder, SwingAccount
from .evidence import parse_json
from .guardrails import finite_amount, positive_amount
from .refresh import _valid_prices
from .sessions import in_next_regular_session
from .verdict import read_returns

MAX_SLIPPAGE = Fraction(5, 1000)
MAX_LAG = Fraction(1, 100)
# Assumption: a broker may book each execution in whole cents, up to this much off.
HALF_CENT = Fraction(1, 200)
# Millionths of a share up to this many have at most 15 digits, which every float keeps. So whatever
# part of an order fills, a statement can still write the holding. Below this many dollars it can
# write every cent, with room to grow tenfold.
MAX_SHARES, MAX_DOLLARS = 10**9, 10**12
# Apart from the price cache, which must end on the decision day until that whole session is over.
OPENS = Path("state/swing_opens")


class Breach(ValueError):
    """A verified breach or correction must survive retries and process restarts."""


def _number(amount):
    # Compare the written decimal amounts, including exactly 50 and 100 basis points.
    return Fraction(str(amount))


def exact_float(value):
    """A broker's whole number as a float, or refuse one that no float equals and is written as.

    Neither SQLite nor a comparison with a float could be trusted with it.
    """
    if not isinstance(value, int) or isinstance(value, bool):
        return value
    if not finite_amount(value) or float(value) != value or _number(float(value)) != value:
        raise ValueError("broker number has no exact float")
    return float(value)


def writable(shares: Fraction) -> bool:
    """Can a statement write this holding, and any part of it in millionths?"""
    return shares <= MAX_SHARES and (shares * 1_000_000).denominator == 1


def stored(exact: Fraction, *, up: bool) -> float:
    """The nearest float on the safe side of an exact amount. The largest one stands for any above it."""
    exact = min(exact, _number(sys.float_info.max))
    amount = float(exact)
    if _number(amount) < exact if up else _number(amount) > exact:
        amount = math.nextafter(amount, math.inf if up else -math.inf)
    return amount


def cut(amount: Fraction, parts: int = 100) -> float:
    """Round down to whole cents, or to other equal parts of one."""
    return stored(Fraction(math.floor(amount * parts), parts), up=False)


def affordable(cash: Fraction) -> float:
    """The largest order in whole cents whose highest allowed cost, fees included, fits the cash."""
    return cut(max(Fraction(0), cash) / (1 + MAX_SLIPPAGE))


def unit_value(price, held, marked) -> Fraction:
    """What one share counts for: this price or the account's own mark per share, whichever is higher."""
    price, held = _number(price), _number(held)
    return max(price, _number(marked) / held) if held else price


def _dated(folder: Path, symbol: str, columns: list[str]) -> pd.DataFrame:
    if not re.fullmatch(r"[A-Z]{1,5}", symbol):
        raise ValueError("invalid position symbol")
    return dated_frame(folder / f"{symbol}.csv", columns)


def _opens(symbol: str) -> pd.Series:
    opens = _dated(OPENS, symbol, ["open"])["open"]
    if not opens.map(positive_amount).all():
        raise ValueError("invalid session opens")
    return opens


def _prices(symbol: str, bars: Path) -> pd.DataFrame:
    frame = _dated(bars, symbol, ["open", "high", "low", "close", "volume"])
    if any(dtype.kind not in "iuf" for dtype in frame.dtypes) or not _valid_prices(frame):
        raise ValueError("invalid swing reference prices")
    return frame


def session(decision_date: str) -> str:
    """The only session in which orders of this decision may trade."""
    return xcals.get_calendar("XNYS").next_session(decision_date).date().isoformat()


def well_formed(intent, executions) -> bool:
    """Judge structure before content, so one malformed entry never decides what another proves."""
    if not isinstance(executions, tuple) or not all(isinstance(f, Execution) for f in executions):
        return False
    day = session(intent.decision_date)
    ids = [f.execution_id for f in executions]
    return (all(isinstance(i, str) and i and i == i.strip() and i.isprintable() for i in ids)
            and len(set(ids)) == len(ids)
            and all(f.session == day and positive_amount(f.quantity) and positive_amount(f.price_usd)
                    and finite_amount(f.fee_usd) and f.fee_usd >= 0 for f in executions))


def claimed(intent, executions) -> float:
    """Shares in the well-formed entries of any list, rounded up. Nothing beside them can hide those trades."""
    entries = executions if isinstance(executions, (tuple, list)) else ()
    exact = sum(dict(sorted((f.execution_id, _number(f.quantity)) for f in entries
                            if well_formed(intent, (f,)))).values())
    if exact > sys.float_info.max:
        raise OverflowError("claimed shares have no float")
    return stored(Fraction(exact), up=True)


def _row(intent, fill: Execution) -> tuple:
    return (fill.execution_id, intent.client_order_id, fill.session,
            *(str(_number(v)) for v in (fill.quantity, fill.price_usd, fill.fee_usd)))


def reference_open(symbol: str, decision_date: str) -> Fraction | None:
    """The independent next open, or None while it is missing."""
    day = pd.Timestamp(session(decision_date))
    try:
        opens = _opens(symbol)
        return _number(opens.at[day]) if day in opens.index else None
    except (ValueError, OSError):
        return None


def sized(ordered, dollars, quantity, price) -> bool:
    """Do the broker's shares follow from the order? A buy converts its dollars at one price."""
    if not positive_amount(quantity):
        return False
    if ordered is not None:
        return quantity == ordered and price is None
    return positive_amount(price) and abs(
        _number(quantity) - _number(dollars) / _number(price)) < Fraction(1, 1_000_000)


def unexplained(executions: tuple[Execution, ...], quantity) -> Fraction:
    """Filled shares that the listed executions leave out. Negative if they exceed the fill."""
    return _number(quantity) - sum(_number(f.quantity) for f in executions)


def dollars(executions: tuple[Execution, ...]) -> Fraction:
    return sum((_number(f.quantity) * _number(f.price_usd) for f in executions), Fraction(0))


def merge(db, intent, executions: tuple[Execution, ...], reference: Fraction | None, *,
          amount, limit) -> tuple[list, list]:
    """Combine a trusted receipt with every execution stored before it, or prove a contradiction.

    Fills only accumulate, so the receipts of one honest order satisfy three rules in any
    order of arrival. An execution never changes and belongs to one order. All executions
    ever listed fit in the order, or in its final quantity. Of two complete lists, the
    smaller is contained in the larger. A list is complete when it adds up to the fill.
    Without an amount nothing is known to be complete.
    Returns all rows and the changed ones. Each row ends with the reference price and the
    smallest fill whose complete list held the execution, which preserves the whole chain.
    """
    stored = {r["execution_id"]: tuple(r) for r in db.execute(
        "SELECT * FROM swing_fills WHERE client_order_id = ?", (intent.client_order_id,))}
    seen = {key: row[:6] for key, row in stored.items()}
    for fill in executions:
        row = _row(intent, fill)
        if seen.setdefault(fill.execution_id, row) != row:
            raise Breach("previous execution changed")
        if fill.execution_id not in stored and db.execute(
                "SELECT 1 FROM swing_fills WHERE execution_id = ?", (fill.execution_id,)).fetchone():
            raise Breach("execution reused for a different order")
    if limit is not None and sum(Fraction(row[3]) for row in seen.values()) > _number(limit):
        raise Breach("executions exceed the order or its final quantity")

    chain = {key: Fraction(row[7]) for key, row in stored.items() if row[7]}
    if amount is not None and not unexplained(executions, amount):
        level, listed = _number(amount), {f.execution_id for f in executions}
        for other in set(chain.values()):
            held = {key for key, first in chain.items() if first <= other}
            if not (held <= listed if other <= level else listed <= held):
                raise Breach("complete execution lists contradict each other")
        chain.update({key: min(level, chain.get(key, level)) for key in listed})

    mark = "" if reference is None else str(reference)
    rows = [(*row, mark or (stored[key][6] if key in stored else ""), str(chain.get(key, "")))
            for key, row in seen.items()]
    return rows, [row for row in rows if row != stored.get(row[0])]


def _worse(side: str, price: Fraction, reference: Fraction) -> bool:
    """Is a price more than the limit worse than the open?"""
    return (price - reference if side == "buy" else reference - price) > reference * MAX_SLIPPAGE


def purchase_breach(order: PricedOrder, reference: Fraction | None) -> str | None:
    """The cost limit that this purchase is already certain to break, if any."""
    price = _number(order.price_usd)
    if _number(order.shares) * price > _number(order.notional_usd) * (1 + MAX_SLIPPAGE):
        return "The shares this buys cost more than 0.5% above the order."
    if reference is not None and _worse("buy", price, reference):
        return "The price is already more than 0.5% above the open."
    return None


def cost_breach(intent, rows, reference: Fraction | None) -> str | None:
    """The cost limit that the known executions broke, if any (None: next open missing)."""
    # The share quantity rests on the broker's conversion price, so check the spending itself.
    # The batch keeps this much cash free for every purchase, fees included.
    if (intent.side == "buy" and sum(Fraction(row[3]) * Fraction(row[4]) + Fraction(row[5]) for row in rows)
            > _number(intent.requested_notional_usd) * (1 + MAX_SLIPPAGE)):
        return "purchase cost more than 0.5% above its order"
    if rows and reference is None:
        return None
    if any(_worse(intent.side, Fraction(row[4]), reference) for row in rows):
        return "execution more than 0.5% worse than next open"
    return ""


def statement_time(snapshot: SwingAccount, decision: str) -> str:
    """The time of a statement from the session that follows this decision."""
    if not isinstance(snapshot.as_of, datetime) or not in_next_regular_session(
            snapshot.as_of, date.fromisoformat(decision)):
        raise ValueError("account statement is not from this trading session")
    return snapshot.as_of.astimezone(timezone.utc).isoformat(timespec="microseconds")


def review(db: sqlite3.Connection, snapshot: SwingAccount, decision: str,
           record: Path, bars: Path = Path("data")) -> tuple[dict, Fraction]:
    """Infer which executions the account reflects, then measure performance.

    Returns {client_order_id: (shares, highest cost)} for the purchases and sales still pending,
    and the exact cash before them: the lesser of the reported and the reconstructed amount.
    """
    as_of = statement_time(snapshot, decision)
    if not isinstance(snapshot.open_order_ids, frozenset) or snapshot.open_order_ids:
        raise ValueError("outstanding or unknown broker orders")
    shares = snapshot.position_shares
    if (not isinstance(shares, dict) or set(shares) != snapshot.account.positions
            or any(not isinstance(s, str) or not re.fullmatch("[A-Z]{1,5}", s)
                   or not positive_amount(q) for s, q in shares.items())):
        raise ValueError("invalid position quantities")
    free = snapshot.available_shares
    if (not isinstance(free, dict) or set(free) != set(shares)
            or any(not finite_amount(q) or not 0 <= q <= shares[s] for s, q in free.items())):
        raise ValueError("invalid sellable quantities")
    start = db.execute("SELECT * FROM swing_start").fetchone()
    if start is None:
        if db.execute("SELECT 1 FROM swing_orders").fetchone():
            raise ValueError("missing opening account")
        # The paper record scores a day only after an earlier one, and not after an unsettled one.
        # Starting anywhere else could wait forever for the return of the first day.
        if xcals.get_calendar("XNYS").previous_session(decision) not in read_returns(record):
            raise ValueError("paper record has no return for the session before the start")
        if snapshot.account.buying_power_usd < 0:
            raise ValueError("a ledger cannot start with negative cash")
        invested = max(_number(snapshot.account.total_position_value_usd),
                       sum(map(_number, snapshot.account.position_values.values())))
        if (_number(snapshot.account.buying_power_usd) + invested > MAX_DOLLARS
                or not all(writable(_number(q)) for q in shares.values())):
            raise ValueError("a ledger cannot start with amounts that later statements may not write exactly")
        db.execute("INSERT INTO swing_start VALUES (?, ?, ?, ?, ?)",
                   (decision, record.name, snapshot.account.buying_power_usd, json.dumps(shares), as_of))
        return {}, _number(snapshot.account.buying_power_usd)
    if start["record"] != record.name or decision < start["day"]:
        raise ValueError("changed swing record or earlier session")

    # Start from every stored execution. A symbol may instead lack all of its newest ones:
    # those after the decision session that no earlier account ever reflected. Reflection is
    # recorded per execution, so a reflected one can never count as pending again.
    cash = _number(start["cash"])
    opening = {s: _number(q) for s, q in parse_json(start["shares"]).items()}
    expected = defaultdict(Fraction, opening)
    fills, newest, pending, stored = defaultdict(list), defaultdict(list), {}, []
    reflected = {r[0] for r in db.execute("SELECT execution_id FROM swing_bookings")}
    for row in db.execute("""
        SELECT f.*, o.side, o.symbol FROM swing_fills f JOIN swing_orders o USING(client_order_id)
        ORDER BY f.session, f.rowid
    """):
        qty, price, fee = map(Fraction, (row["quantity"], row["price"], row["fee"]))
        signed = qty if row["side"] == "buy" else -qty
        expected[row["symbol"]] += signed
        cash -= signed * price + fee
        fills[row["session"]].append((row["symbol"], signed, price, fee))
        stored.append((row["execution_id"], row["client_order_id"]))
        if row["session"] > decision and row["execution_id"] not in reflected:
            newest[row["symbol"]].append((row["client_order_id"], signed, price, fee))
    for symbol in set(shares) | set(expected):
        missing = expected[symbol] - _number(shares.get(symbol, 0))
        if not missing:
            continue
        if missing != sum(f[1] for f in newest[symbol]):
            raise ValueError("share quantities disagree with stored executions")
        for order, signed, price, fee in newest[symbol]:
            qty, cost = pending.get(order, (0, 0))
            pending[order] = qty + abs(signed), cost + abs(signed) * price + fee + HALF_CENT
            cash += signed * price + fee
    reported = _number(snapshot.account.buying_power_usd)
    booked = [(execution,) for execution, order in stored if order not in pending]
    # Above about $70 trillion floats are more than a cent apart, so no statement is closer than one step.
    step = Fraction(math.ulp(snapshot.account.buying_power_usd))
    if abs(cash - reported) >= Fraction(1, 100) + len(booked) * HALF_CENT + (step if step > Fraction(1, 100) else 0):
        raise ValueError("cash disagrees with the executions the shares reflect")
    # A statement from before a sale can match the shares and cash after it, yet lack its loss.
    # Every order follows a statement that reflects all earlier trades of its symbol, which trades
    # one way in a session. So only a later statement with matching shares proves that it includes the order.
    if as_of < start["as_of"] or as_of == start["as_of"] and any(row[0] not in reflected for row in booked):
        raise ValueError("account statement is not newer than the last one used")
    db.execute("UPDATE swing_start SET as_of = ?", (as_of,))
    db.executemany("INSERT OR IGNORE INTO swing_bookings VALUES (?)", booked)
    last = db.execute("SELECT max(day) FROM swing_days").fetchone()[0]
    if last and decision < last:
        raise ValueError("swing performance history is ahead of this session")
    if start["day"] != decision:
        db.commit()  # a comparison that fails must not undo what this statement proved
        _performance(db, start["day"], decision, record, bars, opening, fills)
    return pending, min(cash, reported)


def _performance(db, start, decision, record, bars, opening, fills):
    """Pair each forward return dated t with the execution session t+1."""
    days = xcals.get_calendar("XNYS").sessions_in_range(start, decision)
    paper = read_returns(record)
    held = defaultdict(Fraction, opening)
    prices = {}
    periods = [(prev, day, day.date().isoformat()) for prev, day in zip(days, days[1:])]
    saved = dict(db.execute("SELECT day, net FROM swing_days").fetchall())
    # Check this first. A missing price or day must not hide that the record was changed.
    if any(key in saved and prev in paper and saved[key] != str(_number(paper.at[prev]))
           for prev, _, key in periods):
        raise Breach("previously measured paper return changed")

    def value(day):
        total = 0
        for symbol, qty in held.items():
            if not qty:
                continue
            if symbol not in prices:
                prices[symbol] = _prices(symbol, bars)
            if day not in prices[symbol].index:
                raise ValueError("missing closing price for deployed capital")
            total += qty * _number(prices[symbol].at[day, "close"])
        return total

    actual = benchmark = Fraction(1)
    for prev, day, key in periods:
        if prev not in paper:
            raise ValueError("missing paper comparison day")
        deployed = value(prev)
        pnl = -deployed
        for symbol, qty, price, fee in fills[key]:
            held[symbol] += qty
            if held[symbol] < 0:
                raise Breach("executions exceed the holding")
            deployed += max(0, qty * price)
            pnl -= qty * price + fee
        pnl += value(day)
        net = _number(paper.at[prev])
        actual *= 1 + (pnl / deployed if deployed else 0)  # an idle day earns nothing, whatever the paper did
        benchmark *= 1 + net
        # The saved row stays as first measured. A corrected close counts from now on, on both days it
        # touches: keeping the old profit beside the new starting value would invent or hide a gain.
        if key not in saved:
            db.execute("INSERT INTO swing_days VALUES (?, ?, ?, ?)", (key, str(deployed), str(pnl), str(net)))
            db.commit()  # nor may a missing later day undo this one
        if benchmark - actual > MAX_LAG:
            raise Breach("cumulative underperformance exceeded 1 percentage point")
