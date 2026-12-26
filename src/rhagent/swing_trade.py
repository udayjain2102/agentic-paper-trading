"""Preview a validated forward record. Only injected mock brokers can submit."""

from __future__ import annotations

import argparse
import csv
import math
import re
import sqlite3
import sys
import tempfile
from dataclasses import fields, replace
from datetime import date, datetime
from fractions import Fraction
from pathlib import Path
from typing import Callable
from zoneinfo import ZoneInfo

import pandas as pd

from . import swing_orders, swing_risk
from .bar_lock import dated_frame
from .broker import MockBroker, PricedOrder
from .config import Config, load
from .evidence import POSITION_PATTERN, csv_source, in_directory, read_json
from .guardrails import (
    Account, Limits, Order, RunState, check_halted, finite_amount, positive_amount, validate_order,
)
from .journal import Journal
from .sessions import in_next_regular_session, latest_completed_session, valid_sessions

ROOT = Path(__file__).resolve().parents[2]
HALT_FILE = Path("HALT")
CONFIG = Path("config.yaml")
SWING_STATE = Path.home() / ".rhagent" / "swing"


def _halted() -> bool:
    return any(p.exists() or p.is_symlink() for p in
               (HALT_FILE, ROOT / "HALT", SWING_STATE / "HALT"))


def _now() -> datetime:
    return datetime.now(ZoneInfo("America/New_York"))


def _confirmed_decision_day(value: str | None) -> date:
    latest = latest_completed_session(_now())
    if value != latest.isoformat():
        raise ValueError(f"--decision-date must match the latest completed NYSE session ({latest})")
    return latest


def _target(value: object) -> float:
    if not finite_amount(value) or value not in (-1, 0, 1):
        raise ValueError("position must be -1, 0 or 1")
    return float(value)


def latest_targets(eval_dir: Path) -> tuple[dict[str, float], pd.Timestamp | None]:
    """Read a complete, synchronous decision. Never carry over a failed or stale row."""
    targets = {}
    latest = None
    for path in sorted(eval_dir.glob("pos_*.csv")):
        symbol = path.stem[4:]
        if not re.fullmatch("[A-Z]{1,5}", symbol) or path.is_symlink() or not path.is_file():
            raise ValueError("invalid frozen position file")
        with csv_source(path) as file:
            reader = csv.reader(file, strict=True)
            if next(reader, None) != ["date", "pos", "status"]:
                raise ValueError(f"{symbol}: expected date, pos and status")
            dates = []
            for raw, pos, status in reader:
                day = date.fromisoformat(raw)
                if day.isoformat() != raw or (dates and day <= dates[-1]):
                    raise ValueError(f"{symbol}: invalid, duplicate or unordered decision date")
                dates.append(day)
                # Validate before conversion. A tiny nonzero could round to an exit.
                if not re.fullmatch(POSITION_PATTERN, pos):
                    raise ValueError(f"{symbol}: expected position -1, 0 or 1")
                target = float(pos)
                if status not in {"ok", "legacy", "failed"}:
                    raise ValueError(f"{symbol}: unknown decision status")
            if (not valid_sessions(pd.DatetimeIndex(dates)) or status != "ok"
                    or (latest and latest != dates[-1])):
                raise ValueError(f"{symbol}: missing, failed or mixed-date latest decision")
            targets[symbol] = target
            latest = dates[-1]
    return targets, pd.Timestamp(latest) if latest else None


def _live_record_targets(eval_dir: Path, symbols: list[str], decision_day: date) -> dict[str, float]:
    targets, day = latest_targets(eval_dir)
    if day != pd.Timestamp(decision_day) or set(targets) != set(symbols):
        raise ValueError(f"expected all configured decisions for {decision_day}")
    return targets


def strategy_targets(cfg, cache_dir: str | Path = "data", *,
                     decision_day: date) -> tuple[dict[str, float], pd.Timestamp]:
    """Compute the configured rule over local bars for the entire universe."""
    from .overlay import apply_conviction
    from .strategies import build

    strat = build(cfg.strategy.name, cfg.strategy.params)
    overlay = getattr(cfg.strategy, "overlay", "none")
    if overlay not in ("none", "", "conviction"):
        raise ValueError(f"unsupported swing overlay {overlay!r}")
    targets = {}
    expected = pd.Timestamp(decision_day)
    for symbol in cfg.strategy.universe:
        frame = dated_frame(Path(cache_dir) / f"{symbol}.csv", ["close"])
        if frame.empty or frame.index[-1] != expected:
            raise ValueError(f"{symbol}: cache must end with a unique bar for {decision_day}")
        if not valid_sessions(frame.index, consecutive=True):
            raise ValueError(f"{symbol}: missing or non-session price bar")
        if not frame["close"].map(positive_amount).all():
            raise ValueError(f"{symbol}: cached closes must be finite and positive")
        signal = strat.signal(frame)
        if not math.isfinite(float(signal.get(expected, float("nan")))):
            raise ValueError(f"{symbol}: no finite strategy signal for {decision_day}")
        pos = strat.positions(frame)
        if overlay == "conviction":
            pos = apply_conviction(pos, signal)
        targets[symbol] = _target(float(pos.get(expected, float("nan"))))
    return targets, expected


def _read(path: Path) -> bytes:
    if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
        raise ValueError(f"missing or unsafe swing input {path.name}")
    return path.read_bytes()


def _configuration() -> tuple[bytes, Config]:
    """Parse a private copy, so the limits in use are those of the bytes that later checks compare."""
    content = _read(CONFIG)
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder) / CONFIG.name
        copy.write_bytes(content)
        return content, load(copy)


def _inputs(cfg, eval_dir: Path) -> dict[Path, bytes]:
    """Everything a decision or the comparison with paper depends on.

    Prices can move without flipping the final target, and an account may hold any symbol.
    """
    inputs = {path: _read(path) for path in (CONFIG, *Path("data").glob("*.csv"))}
    # The record comes last, because a tick may publish while the prices are read. Its writer shows
    # `.pending` until every file is in place. Taking its lock instead could fail the daily paper run.
    inputs |= {path: _read(path) for path in (
        eval_dir / "run.json", *eval_dir.glob("returns.csv"), *eval_dir.glob("pos_*.csv"))}
    if (eval_dir / ".pending").exists() or (eval_dir / ".pending").is_symlink():
        raise ValueError("forward record update pending")
    return inputs


def _copies(inputs: dict[Path, bytes], eval_dir: Path, root: Path) -> tuple[Path, Path]:
    """The run reads only these copies, so a file swapped and restored while it is read changes nothing."""
    record, bars = root / "record" / eval_dir.name, root / "data"
    for path, content in inputs.items():
        copy = {eval_dir: record, Path("data"): bars}.get(path.parent, root) / path.name
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_bytes(content)
    return record, bars


def _select_targets(cfg, eval_dir: Path, day: date, bars: Path) -> tuple[dict[str, float], str]:
    strategy = cfg.strategy
    agent = eval_dir.name in {"agent", "agent_ctx"}
    path = eval_dir / "run.json"
    run = read_json(path)
    legacy = eval_dir.name == strategy.name
    expected = {
        "run_id": eval_dir.name, "engine": "agent" if agent else strategy.name,
        "symbols": strategy.universe,
        "cost_bps": 1 if legacy else getattr(strategy, "cost_bps", 7),
        "fill_mode": "close" if legacy else getattr(strategy, "fill_mode", "next_open"),
    }
    if (not isinstance(run, dict) or not finite_amount(run.get("cost_bps"))
            or any(run.get(k) != v for k, v in expected.items())
            or (agent and run.get("market_context") is not (eval_dir.name == "agent_ctx"))):
        raise ValueError("run.json does not match the requested record and strategy")
    if agent:
        return _live_record_targets(eval_dir, strategy.universe, day), "pos_*.csv"
    if any(eval_dir.glob("pos_*.csv")):
        raise ValueError("unexpected frozen decisions in rule record")
    targets, _ = strategy_targets(cfg, bars, decision_day=day)
    return targets, "local strategy recompute"


def plan_orders(
    targets: dict[str, float],
    account: Account,
    limits: Limits,
    *,
    min_trade_usd: float = 5.0,
) -> list[tuple[str, str, float | Fraction]]:
    """Size the whole portfolio first, exactly. Only a flat or negative target permits a full exit."""
    longs = sum(_target(t) > 0 for t in targets.values())
    per_name = Fraction(str(limits.total_deployed_max_usd)) / longs if longs else Fraction(0)
    smallest = Fraction(str(min_trade_usd))
    orders = []
    for symbol, target in sorted(targets.items()):
        target_val = per_name if target > 0 else 0
        cur_val = Fraction(str(account.position_values.get(symbol, 0.0)))
        delta = target_val - cur_val
        if delta >= smallest:
            notional = swing_risk.cut(min(delta, Fraction(str(limits.per_trade_max_usd)),
                                          Fraction(str(account.buying_power_usd))))
            if notional >= min_trade_usd:
                orders.append((symbol, "buy", notional))
        elif target <= 0 and cur_val > 0:
            orders.append((symbol, "sell", cur_val))  # an exit leaves no remainder, however small
        elif delta <= -smallest and target_val > 0:
            orders.append((symbol, "sell", -delta))

    def rank(order):
        symbol, side, _ = order
        if side == "buy":
            return 2
        return 0 if targets[symbol] <= 0 else 1

    return sorted(orders, key=lambda order: (rank(order), order[0]))


def _shares_to_sell(held: float, amount: float | Fraction, value: float, target: float) -> float:
    """The entire holding on an exit. Otherwise the planned part of it, cut to six decimals."""
    if target <= 0:
        return held
    part = Fraction(str(held)) * Fraction(str(amount)) / Fraction(str(value))
    return swing_risk.cut(part, 1_000_000)


def _marked(order: Order, budget: swing_orders.Budget) -> Order:
    """Value a share order at the latest marks. A dollar order keeps its amount."""
    if order.quantity is None:
        return order
    held = budget.snapshot.position_shares[order.symbol]
    value = budget.available.position_values[order.symbol]
    return replace(order, notional_usd=value * (order.quantity / held))


def _fit(order: Order, available: Account, min_trade_usd: float) -> Order:
    """Shrink a purchase to the cash that earlier ones left, with room for the most it may cost.

    The ledger halts on one that costs more. Below the minimum trade it stays as planned and fails validation.
    """
    if order.side == "sell" or available.buying_power_usd < min_trade_usd:
        return order
    return replace(order, notional_usd=min(order.notional_usd, available.buying_power_usd))


def _priced(broker: MockBroker, order: Order, decision_date: str) -> PricedOrder:
    """Price an order without letting that change what was checked."""
    priced = broker.price(order)
    dollar_order = order.quantity is None
    names = [f.name for f in fields(Order)]
    if (not isinstance(priced, PricedOrder)
            or any(getattr(priced, n) != getattr(order, n) for n in names)
            or any(type(getattr(priced, n)) is not type(getattr(order, n)) for n in names)  # True == 1.0
            or not positive_amount(priced.price_usd) or priced.session != swing_risk.session(decision_date)
            or not swing_risk.sized(order.quantity, order.notional_usd, priced.shares,
                                    priced.price_usd if dollar_order else None)):
        raise ValueError("the simulated price does not belong to this order")
    worth = Fraction(str(priced.shares)) * Fraction(str(priced.price_usd))
    if max(worth, Fraction(str(order.notional_usd)) if dollar_order else 0) > 10**15:
        raise ValueError("the order is worth more than any statement could show")
    swing_risk.exact_float(priced.price_usd)  # the receipt will repeat it
    return priced


def _validate(order: Order, budget: swing_orders.Budget, limits: Limits) -> tuple[bool, str | None]:
    """The shared checks, but with the exposure cap added up exactly instead of as floats."""
    cap = limits.total_deployed_max_usd
    allowed, reason = validate_order(order, budget.available, budget.state,
                                     replace(limits, total_deployed_max_usd=sys.float_info.max))
    if not allowed or order.side == "sell":
        return allowed, reason
    current, added = budget.exposure, Fraction(str(order.notional_usd))
    if isinstance(order, PricedOrder):
        # The rounded shares, and those already held, may be worth more than counted so far.
        shares = Fraction(str(order.shares))
        held = Fraction(str(budget.snapshot.position_shares.get(order.symbol, 0)))
        marked = Fraction(str(budget.snapshot.account.position_values.get(order.symbol, 0)))
        if not swing_risk.writable(held + shares):
            return False, "Order would leave a holding that a statement may not write exactly."
        unit = swing_risk.unit_value(order.price_usd, held, marked)
        current += held * unit - marked
        added = max(added, shares * unit)
    exposure = max(current, budget.floor) + added
    if exposure > Fraction(str(cap)):
        return False, f"Order would push deployed capital to ${float(exposure):.2f}, over cap ${cap:.2f}."
    return allowed, reason


def _build_broker(dry_run: bool) -> MockBroker:
    if not dry_run:
        raise ValueError("Robinhood submission and client-order lookup mappings are unverified")
    return MockBroker()


def _audit(ledger, journal, event, **fields):
    if ledger is None:
        journal.record(event, **fields)
    else:
        with ledger:
            swing_orders.record(ledger, event, **fields)
        swing_orders.flush(ledger, journal)


def _check_account(account, limits, ledger, journal):
    halted, reason = check_halted(account, limits, _halted())
    if halted:
        _audit(ledger, journal, "swing_halted", reason=reason)
        raise ValueError(reason)
    # Whole-cent booking can take the last purchase below zero. The ledger still checks that cash
    # and keeps purchases blocked, but the position must stay sellable.
    if (not finite_amount(account.buying_power_usd) or (ledger is None and account.buying_power_usd < 0)
            or not finite_amount(account.total_position_value_usd)
            or account.total_position_value_usd < 0
            or set(account.position_values) != account.positions
            or not all(positive_amount(v) for v in account.position_values.values())
            or not math.isclose(math.fsum(account.position_values.values()),
                                account.total_position_value_usd, rel_tol=1e-15, abs_tol=0.01)):
        raise ValueError("missing or inconsistent account marks, cash or exposure")


def _read_account(broker, limits, ledger, journal, decision_date, revalidate):
    """Read a statement. A daily loss ends the session, even if a later sale wins the money back."""
    snapshot = broker.get_swing_account()
    account = snapshot.account
    # Save what it shows before refusing a delayed run, which may be the only one to see a loss.
    if isinstance(snapshot.as_of, datetime) and finite_amount(account.realized_pnl_today_usd):
        account = replace(account, realized_pnl_today_usd=swing_orders.lowest_pnl(ledger, snapshot))
    swing_risk.statement_time(snapshot, decision_date)
    # This run may have waited for the ledger. Its old limits or paper returns must not stop a later one.
    if revalidate is None:
        raise ValueError("missing swing evidence verification")
    revalidate()
    halted, reason = check_halted(account, limits, False)
    if halted and reason.startswith("Daily loss"):
        swing_orders.stop_session(ledger, snapshot.identity, decision_date, reason)
    _check_account(account, limits, ledger, journal)
    swing_orders.check_session(ledger, decision_date)
    return snapshot


def _run_order_batch(broker: MockBroker, journal: Journal, limits: Limits, targets: dict[str, float],
                     min_trade_usd: float, *, managed: set[str], decision_date: str,
                     eval_dir: Path, bars: Path = Path("data"),
                     ledger: swing_orders.Ledger | None = None,
                     revalidate: Callable[[], None] | None = None) -> int:
    if ledger is None:
        opening = broker.get_account()
        _check_account(opening, limits, ledger, journal)
    else:
        snapshot = _read_account(broker, limits, ledger, journal, decision_date, revalidate)
        opening = snapshot.account
    cash = Fraction(str(opening.buying_power_usd))
    if ledger is not None:
        capacity = swing_orders.budget(ledger, snapshot, decision_date, eval_dir, broker.get_quote, bars=bars)
        cash = capacity.cash
    orders = []
    for symbol, side, amount in plan_orders(targets, opening, limits, min_trade_usd=min_trade_usd):
        if symbol in managed:
            orders.append(Order(symbol, side, float(amount), None if ledger is None or side == "buy" else
                                _shares_to_sell(snapshot.position_shares[symbol], amount,
                                                opening.position_values[symbol], targets[symbol])))
    print(f"{len(orders)} order(s) planned ({'DRY-RUN' if ledger is None else 'SIMULATION'})")
    state = RunState()
    reserved = fees = Fraction(0)

    def current_budget(exclude=""):
        snapshot = _read_account(broker, limits, ledger, journal, decision_date, revalidate)
        budget = swing_orders.budget(ledger, snapshot, decision_date, eval_dir, broker.get_quote,
                                     exclude=exclude, bars=bars)
        # Even a freshly reflected sale cannot finance another ticket in this batch.
        floor = capacity.exposure + reserved
        available = replace(budget.available, buying_power_usd=swing_risk.affordable(
            min(budget.cash, cash - reserved - fees)))
        return replace(budget, available=available, floor=floor)

    for order in orders:
        symbol, side, amount = order.symbol, order.side, order.notional_usd
        if ledger is None:
            _check_account(opening, limits, ledger, journal)
            exposure = max(Fraction(str(opening.total_position_value_usd)),
                           sum(Fraction(str(v)) for v in opening.position_values.values())) + reserved
            available = replace(opening, buying_power_usd=swing_risk.affordable(cash - reserved),
                                total_position_value_usd=float(exposure))
            order = _fit(order, available, min_trade_usd)
            amount = order.notional_usd
            allowed, reason = _validate(
                order, swing_orders.Budget(available, state, set(), False, None, cash, exposure), limits)
            journal.record("order_intended" if allowed else "order_rejected", symbol=symbol, side=side,
                           notional_usd=amount, **({} if allowed else {"reason": reason}))
            if allowed:
                state.orders_placed += 1
                if side == "buy":
                    state.new_positions += symbol not in opening.positions
                    reserved += Fraction(str(amount))
            print(f"  {'INTENDED' if allowed else 'REJECTED'} {side} {symbol} ${amount:.2f} {reason or ''}")
            continue

        budget = current_budget()
        available = budget.available
        if budget.state.orders_placed >= limits.max_orders_per_run:
            print("  Session order limit reached.")
            break
        if symbol in budget.blocked:
            print(f"  SKIPPED {symbol}: prior attempt or unreflected fill")
            continue
        order = _fit(_marked(order, budget), available, min_trade_usd)
        amount = order.notional_usd
        allowed, reason = _validate(order, budget, limits)
        if allowed and side == "buy" and budget.pending_sale:
            allowed, reason = False, "A sale has not reached the account's realized P&L."
        if allowed:
            try:
                order = _priced(broker, order, decision_date)
            except ValueError as exc:  # the other orders do not depend on this price
                allowed, reason = False, str(exc)
            else:
                opened = swing_orders.next_open(ledger, symbol, decision_date)
                swing_orders.check_stop(ledger)  # a changed open halts, even if this order is refused
                # Only purchases: a refused exit would keep a falling position.
                if side == "buy":
                    allowed, reason = _validate(order, budget, limits)
                    reason = reason or swing_risk.purchase_breach(order, opened)
                    allowed = reason is None
                # An exit has no minimum. A trim may fall below it through rounding or a lower price.
                elif targets[symbol] > 0 and (Fraction(str(order.shares)) * Fraction(str(order.price_usd))
                                              < Fraction(str(min_trade_usd))):
                    allowed, reason = False, "The shares of this trim are worth less than the minimum trade."
        if not allowed:
            _audit(ledger, journal, "order_rejected", symbol=symbol, side=side,
                   notional_usd=amount, quantity=order.quantity, reason=reason)
            print(f"  BLOCKED {side} {symbol} ${amount:.2f}: {reason}")
            continue
        if not in_next_regular_session(_now(), date.fromisoformat(decision_date)):
            raise ValueError("outside the regular session following the decision date")
        new_position = side == "buy" and symbol not in available.positions
        intent = swing_orders.reserve(ledger, decision_date, order, new_position)

        def preflight():
            if not swing_orders.reconcile(ledger, broker, journal, exclude=intent.client_order_id):
                raise ValueError("broker history changed before dispatch")
            fresh = current_budget(intent.client_order_id)
            # The review inside the budget already refused any change in shares, and no other
            # order or sale can have started under this ledger's lock.
            if side == "sell" and fresh.snapshot.available_shares[symbol] < order.quantity:
                raise ValueError("some shares are not available to sell")
            allowed, reason = _validate(_marked(order, fresh), fresh, limits)
            if not allowed:
                raise ValueError(reason)
            swing_orders.verify_identity(ledger, broker.get_swing_identity())
            # The open may have arrived since the order was priced.
            opened = swing_orders.next_open(ledger, symbol, decision_date)
            if side == "buy" and (reason := swing_risk.purchase_breach(order, opened)):
                raise ValueError(reason)
            revalidate()
            if _confirmed_decision_day(decision_date).isoformat() != decision_date or _halted():
                raise ValueError("HALT or session change before dispatch")
            swing_orders.check_stop(ledger)
            if not in_next_regular_session(_now(), date.fromisoformat(decision_date)):
                raise ValueError("regular session closed before dispatch")

        receipt = swing_orders.submit(ledger, broker, journal, intent, order, preflight)
        swing_orders.check_stop(ledger)
        filled = receipt.filled_notional_usd
        if receipt.status in ("unknown", "approval_pending", "awaiting_order") or filled is None:
            progress = {"unknown": "fill unknown", "approval_pending": "approval pending",
                        "awaiting_order": "awaiting order"}.get(receipt.status, "fill unknown")
        elif filled:
            progress = f"confirmed executed {receipt.filled_quantity:g} shares for ${filled:.2f}"
        else:
            progress = "no fill confirmed"
        print(f"  {receipt.status.upper()} {side} {symbol} (requested ${amount:.2f}, {progress})")
        if not swing_orders.is_terminal(receipt.status):
            print("Trading paused until the order is reconciled.", file=sys.stderr)
            return 1
        if side == "buy":
            principal, fee = swing_orders.spent(ledger, receipt)
            reserved, fees = reserved + principal, fees + fee
        current_budget()  # Check a late halt or realized loss even on the last ticket.
    return 0


def _run_swing(journal_path: Path, *, limits: Limits | None = None,
               targets: dict[str, float] | None = None, min_trade_usd: float = 5.0,
               managed: set[str] | None = None, decision_date: str = "", dry_run: bool = False,
               eval_dir: Path | None = None, bars: Path = Path("data"),
               revalidate: Callable[[], None] | None = None) -> int:
    try:
        swing_orders.check_journal(journal_path)
        if any(in_directory(journal_path, base / folder)
               for base in {ROOT, Path.cwd()} for folder in ("data", "journal", "site")):
            raise ValueError("swing audit cannot write into paper records, prices or public pages")
        ledger_path = SWING_STATE / "swing_orders.sqlite3"
        if not dry_run:
            for base in {ROOT, Path.cwd()}:
                legacy = base / "state" / ledger_path.name
                if legacy == ledger_path:
                    continue
                for path in swing_orders.ledger_files(legacy):
                    if path.exists() or path.is_symlink():
                        raise ValueError("legacy checkout ledger requires manual reconciliation")
        broker = _build_broker(dry_run)
        if not isinstance(broker, MockBroker):
            raise ValueError("only injected mock brokers are supported")
        if dry_run:
            return _run_order_batch(broker, Journal(journal_path), limits, targets, min_trade_usd,
                                    managed=managed, decision_date=decision_date, eval_dir=eval_dir)
        with swing_orders.locked_ledger(ledger_path, broker.get_swing_identity()) as ledger:
            journal = Journal(journal_path)
            resolved = swing_orders.reconcile(ledger, broker, journal)
            swing_orders.check_stop(ledger)
            if not resolved:
                print("Trading paused: unresolved swing orders remain.", file=sys.stderr)
                return 1
            if targets is None:
                print("No unresolved swing orders remain.")
                return 0
            try:
                return _run_order_batch(broker, journal, limits, targets, min_trade_usd,
                                        managed=managed, ledger=ledger, decision_date=decision_date,
                                        eval_dir=eval_dir, bars=bars, revalidate=revalidate)
            finally:
                swing_orders.flush(ledger, journal)
    except (ValueError, ArithmeticError, OSError, sqlite3.Error) as exc:
        print(f"Trading blocked: {exc}", file=sys.stderr)
        return 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="rhagent.swing_trade")
    p.add_argument("--eval-id", default="mean_reversion_real", help="forward record under --out-dir")
    p.add_argument("--out-dir", default="journal/forward")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="preview orders (default)")
    mode.add_argument("--live", action="store_true", help="disabled pending broker verification")
    mode.add_argument("--reconcile-only", action="store_true", help="requires a verified test adapter")
    p.add_argument("--managed-symbol", action="append", help="repeat for each strategy-owned symbol")
    p.add_argument("--decision-date", help="latest completed NYSE session (YYYY-MM-DD)")
    p.add_argument("--journal", type=Path)
    p.add_argument("--min-trade-usd", type=float, default=5.0)
    args = p.parse_args(sys.argv[1:] if argv is None else argv)
    if args.reconcile_only:
        return _run_swing(args.journal or SWING_STATE / "swing_trades.jsonl")
    dry_run = not args.live
    if not positive_amount(args.min_trade_usd):
        p.error("--min-trade-usd must be finite and positive")
    if _halted():
        print("HALT file present — trading halted by operator.", file=sys.stderr)
        return 1
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        return _decide_and_run(args, dry_run, Path(folder))


def _decide_and_run(args: argparse.Namespace, dry_run: bool, folder: Path) -> int:
    try:
        config, cfg = _configuration()
        if (not cfg.strategy or not cfg.strategy.universe
                or not all(isinstance(s, str) and re.fullmatch("[A-Z]{1,5}", s)
                           for s in cfg.strategy.universe)
                or len(set(cfg.strategy.universe)) != len(cfg.strategy.universe)):
            raise ValueError("invalid strategy universe")
        if args.live or args.managed_symbol is not None or args.decision_date is not None:
            day = _confirmed_decision_day(args.decision_date)
            managed = set(args.managed_symbol or [])
            if not managed or not managed <= set(cfg.strategy.universe):
                raise ValueError("provide --managed-symbol from the configured strategy universe")
        else:
            day = latest_completed_session(_now())
            managed = set(cfg.strategy.universe)
        if (args.eval_id != Path(args.eval_id).name or args.eval_id not in
                {"agent", "agent_ctx", cfg.strategy.name, f"{cfg.strategy.name}_real"}):
            raise ValueError("unknown forward record")
        eval_dir = Path(args.out_dir) / args.eval_id
        # A file that changed since it was parsed fails the first comparison below.
        inputs = {**_inputs(cfg, eval_dir), CONFIG: config}

        def revalidate():
            if inputs != _inputs(cfg, eval_dir):
                raise ValueError("swing decision inputs changed since selection")

        record, bars = _copies(inputs, eval_dir, folder)
        targets, src = _select_targets(cfg, record, day, bars)
        revalidate()
        if args.journal and in_directory(args.journal, eval_dir.parent):
            raise ValueError("swing audit cannot share the forward record")
    except (ValueError, OSError, TypeError, KeyError, csv.Error, OverflowError) as exc:
        print(f"Target selection blocked: {exc}", file=sys.stderr)
        return 1
    print(f"record {args.eval_id} ({src}): {len(targets)} symbols, "
          f"{sum(t > 0 for t in targets.values())} long, decision {day}")
    if _halted():
        print("HALT file present — trading halted by operator.", file=sys.stderr)
        return 1
    default = ROOT / "state" / "swing_preview.jsonl" if dry_run else SWING_STATE / "swing_trades.jsonl"
    return _run_swing(args.journal or default, limits=cfg.limits, targets=targets,
                      managed=managed, min_trade_usd=args.min_trade_usd,
                      dry_run=dry_run, decision_date=day.isoformat(), eval_dir=record, bars=bars,
                      revalidate=revalidate)


if __name__ == "__main__":
    sys.exit(main())
