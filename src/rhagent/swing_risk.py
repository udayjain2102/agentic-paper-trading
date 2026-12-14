"""Check simulated executions against independent prices and the selected paper record."""
from __future__ import annotations

import json
import re
import sqlite3
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import exchange_calendars as xcals
import pandas as pd

from .bar_lock import dated_frame
from .broker import Execution, SwingAccount
from .evidence import parse_json
from .guardrails import finite_amount, positive_amount
from .refresh import _valid_prices
from .verdict import read_returns

MAX_SLIPPAGE = Fraction(5, 1000)
MAX_LAG = Fraction(1, 100)


class Breach(ValueError):
    """A verified breach or correction must survive retries and process restarts."""


def _number(amount):
    # Compare the written decimal amounts, including exactly 50 and 100 basis points.
    return Fraction(str(amount))


def _prices(symbol: str) -> pd.DataFrame:
    if not re.fullmatch(r"[A-Z]{1,5}", symbol):
        raise ValueError("invalid position symbol")
    frame = dated_frame(Path("data") / f"{symbol}.csv", ["open", "high", "low", "close", "volume"])
    if any(dtype.kind not in "iuf" for dtype in frame.dtypes) or not _valid_prices(frame):
        raise ValueError("invalid swing reference prices")
    return frame


def check_executions(db, intent, executions: tuple[Execution, ...], amount) -> tuple[list, bool | None]:
    """Pin cumulative executions. None means the independent next open is still missing."""
    if not isinstance(executions, tuple) or bool(executions) != bool(amount):
        raise ValueError("missing or unexpected execution details")
    if not executions:
        return [], False
    day = xcals.get_calendar("XNYS").next_session(intent.decision_date)
    try:
        bars = _prices(intent.symbol)
        reference = _number(bars.at[day, "open"]) if day in bars.index else None
    except (ValueError, OSError):
        reference = None
    prior = {r["execution_id"]: tuple(r) for r in db.execute(
        "SELECT * FROM swing_fills WHERE client_order_id = ?", (intent.client_order_id,))}
    seen = set()
    new = []
    total = 0
    breached = False
    for fill in executions:
        if (not isinstance(fill, Execution) or not isinstance(fill.execution_id, str)
                or not fill.execution_id.strip() or fill.execution_id != fill.execution_id.strip()
                or fill.execution_id in seen or fill.session != day.date().isoformat()
                or not positive_amount(fill.quantity) or not positive_amount(fill.price_usd)
                or not finite_amount(fill.fee_usd) or fill.fee_usd < 0):
            raise ValueError("invalid execution")
        seen.add(fill.execution_id)
        price, qty, fee = map(_number, (fill.price_usd, fill.quantity, fill.fee_usd))
        total += qty * price
        if reference is not None:
            adverse = price - reference if intent.side == "buy" else reference - price
            breached |= adverse > reference * MAX_SLIPPAGE
        row = (fill.execution_id, intent.client_order_id, fill.session,
               str(qty), str(price), str(fee), str(reference) if reference is not None else "")
        if fill.execution_id in prior:
            old = prior.pop(fill.execution_id)
            if old[:-1] != row[:-1] or (old[-1] and row[-1] and old[-1] != row[-1]):
                raise Breach("previous execution or reference price changed")
            if not old[-1] and row[-1]:
                new.append(row)
        elif db.execute("SELECT 1 FROM swing_fills WHERE execution_id = ?", (fill.execution_id,)).fetchone():
            raise Breach("execution reused for a different order")
        else:
            new.append(row)
    if prior:
        raise Breach("previous execution disappeared")
    if abs(total - _number(amount)) > Fraction(1, 1_000_000):
        raise ValueError("execution quantities and prices do not support the reported fill")
    return new, breached if reference is not None else None


def review(db: sqlite3.Connection, snapshot: SwingAccount, decision: str, record: Path) -> None:
    """Rebuild cash and shares from booked executions before measuring performance."""
    if not isinstance(snapshot.open_order_ids, frozenset) or snapshot.open_order_ids:
        raise ValueError("outstanding or unknown broker orders")
    shares = snapshot.position_shares
    if (not isinstance(shares, dict) or set(shares) != snapshot.account.positions
            or any(not isinstance(s, str) or not re.fullmatch("[A-Z]{1,5}", s)
                   or not positive_amount(q) for s, q in shares.items())):
        raise ValueError("invalid position quantities")
    booked = snapshot.booked_order_ids
    if any(r[0] not in booked for r in db.execute("SELECT client_order_id FROM swing_bookings")):
        raise Breach("previous booking disappeared")
    start = db.execute("SELECT * FROM swing_start").fetchone()
    if start is None:
        if db.execute("SELECT 1 FROM swing_orders").fetchone():
            raise ValueError("missing opening account")
        db.execute("INSERT INTO swing_start VALUES (?, ?, ?, ?)",
                   (decision, record.name, snapshot.account.buying_power_usd, json.dumps(shares)))
        return
    if start["record"] != record.name or decision < start["day"]:
        raise ValueError("changed swing record or earlier session")

    cash = _number(start["cash"])
    opening = {s: _number(q) for s, q in parse_json(start["shares"]).items()}
    expected = defaultdict(Fraction, opening)
    fills = defaultdict(list)
    for row in db.execute("""
        SELECT f.*, o.side, o.symbol FROM swing_fills f JOIN swing_orders o USING(client_order_id)
        ORDER BY f.session, f.rowid
    """):
        if row["client_order_id"] not in booked:
            if row["session"] <= decision:
                raise ValueError("settled executions not fully booked")
            continue
        qty, price, fee = map(Fraction, (row["quantity"], row["price"], row["fee"]))
        signed = qty if row["side"] == "buy" else -qty
        expected[row["symbol"]] += signed
        cash -= signed * price + fee
        fills[row["session"]].append((row["symbol"], signed, price, fee))
    if (abs(cash - _number(snapshot.account.buying_power_usd)) >= Fraction(1, 100)
            or any(abs(expected[s] - _number(shares.get(s, 0))) > Fraction(1, 100_000_000)
                   for s in set(shares) | set(expected))):
        raise ValueError("cash or share quantities disagree with booked executions")
    db.executemany("INSERT OR IGNORE INTO swing_bookings VALUES (?)", [(k,) for k in booked])
    last = db.execute("SELECT max(day) FROM swing_days").fetchone()[0]
    if last and decision < last:
        raise ValueError("swing performance history is ahead of this session")
    if start["day"] != decision:
        _performance(db, start["day"], decision, record, opening, fills)


def _performance(db, start, decision, record, opening, fills):
    """Pair each forward return dated t with the execution session t+1."""
    days = xcals.get_calendar("XNYS").sessions_in_range(start, decision)
    paper = read_returns(record)
    held = defaultdict(Fraction, opening)
    prices = {}

    def value(day):
        total = 0
        for symbol, qty in held.items():
            if not qty:
                continue
            if symbol not in prices:
                prices[symbol] = _prices(symbol)
            if day not in prices[symbol].index:
                raise ValueError("missing closing price for deployed capital")
            total += qty * _number(prices[symbol].at[day, "close"])
        return total

    actual = benchmark = Fraction(1)
    for prev, day in zip(days, days[1:]):
        if prev not in paper:
            raise ValueError("missing paper comparison day")
        key = day.date().isoformat()
        deployed = value(prev)
        pnl = -deployed
        for symbol, qty, price, fee in fills[key]:
            held[symbol] += qty
            if held[symbol] < 0:
                # One float-sized rounding error from summing fractional lots
                # can leave a tiny negative balance on an otherwise exact exit.
                if -held[symbol] > abs(qty) * Fraction(1, 10**14) or -held[symbol] * price > Fraction(1, 10**6):
                    raise Breach("executions exceed the holding")
                held[symbol] = Fraction(0)
            deployed += max(0, qty * price)
            pnl -= qty * price + fee
        pnl += value(day)
        net = _number(paper.at[prev])
        if not deployed and (pnl or net):
            raise ValueError("cannot compare returns without deployed capital")
        actual *= 1 + (pnl / deployed if deployed else 0)
        benchmark *= 1 + net
        row = (key, str(deployed), str(pnl), str(net))
        saved = db.execute("SELECT * FROM swing_days WHERE day = ?", (key,)).fetchone()
        if saved and tuple(saved) != row:
            raise Breach("previously measured session changed")
        if not saved:
            db.execute("INSERT INTO swing_days VALUES (?, ?, ?, ?)", row)
        if benchmark - actual > MAX_LAG:
            raise Breach("cumulative underperformance exceeded 1 percentage point")
