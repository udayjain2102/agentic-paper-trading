"""Daily simulated trading tick.

Every weekday: mark the persisted paper account to market, check the kill
switch (HALT file / daily loss limit) against the *accumulated* account, turn
today's target positions (the same series ``forward._positions`` computes,
overlay included) into buy/sell orders, and run priced orders through
``OrderExecutor`` with current cash, exposure and realized P&L.

DRY-RUN ONLY, unconditionally: the broker constructed here is always the
in-memory mock broker. This module has no import of the live broker class and
never reads the live-trading env var -- there is no branch in this file that
can place a real order, regardless of config or environment.

Usage:
    PYTHONPATH=src python -m rhagent.paper_run
"""

from __future__ import annotations

import argparse
import shutil
import sys
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pandas as pd

from .bar_lock import dated_frame
from .broker import MockBroker
from .config import load
from .data import get_bars
from .evidence import atomic_output, directory_writer, parse_json
from .executor import OrderExecutor
from .forward import _positions
from .guardrails import RunState, check_halted, finite_amount, positive_amount
from .journal import Journal
from .paper_account import AccountState
from .sessions import latest_completed_session, valid_sessions
from .strategy_runner import orders_from_positions

HALT_FILE = Path("HALT")
STATE_PATH = Path("journal/paper_account.json")
JOURNAL_PATH = Path("journal/paper_orders.jsonl")


class _PaperJournal(Journal):
    """Publish a fill only after its account change is durable."""

    pending: dict | None = None

    def __init__(self, path):
        super().__init__(path)
        self.broker_ids: set[str] = set()

    def record(self, event, **fields):
        if event != "order_placed":
            return super().record(event, **fields)
        self.pending = dict(event=event, event_id=uuid4().hex,
                            ts=datetime.now(timezone.utc).isoformat(), **fields)
        return self.pending

    def book(self, state: AccountState, state_path: Path, price: float) -> None:
        ticket = self.pending
        if ticket is None:
            raise ValueError("Missing paper fill receipt")
        if ticket["broker_order_id"] in self.broker_ids:
            raise ValueError("Refusing duplicate paper broker receipt")
        state.apply_fill(ticket["symbol"], ticket["side"], ticket["notional_usd"], price)
        ticket.update(session=state.date, price=price, previous_event_id=state.last_event_id,
                      cash_after_usd=state.cash_usd, realized_after_usd=state.realized_pnl_today_usd)
        state.last_event_id = ticket["event_id"]
        state.session_fills.append(ticket)
        state.save(state_path)
        self.pending = None
        self.recover(state)

    def recover(self, state: AccountState, *, account_exists: bool = True,
                current_session: str | None = None) -> None:
        """Repair a crash between the account and journal replacements, once."""
        missing = {fill["event_id"]: fill for fill in state.session_fills}
        self.last_row = {}
        seen = set()
        self.broker_ids.clear()
        last = None
        last_cash = None
        if self.path.exists():
            with self.path.open(encoding="utf-8") as file:
                for line in file:
                    row = parse_json(line)
                    if not isinstance(row, dict) or not line.endswith("\n"):
                        raise ValueError("Incomplete paper order journal")
                    self.last_row = row
                    if row.get("event") == "order_placed" and not account_exists:
                        raise ValueError("Existing paper fills have no matching account")
                    # Older journal rows predate per-session receipts.
                    if "event_id" not in row and "session" not in row:
                        if row.get("event") == "order_placed":
                            if "price" in row or "previous_event_id" in row or last is not None:
                                raise ValueError("Incomplete paper receipt in journal")
                            if state.dated_by_run and current_session == state.date and (
                                    not isinstance(row.get("ts"), str) or row["ts"][:10] == current_session):
                                raise ValueError("Cannot verify same-session legacy fill limits")
                        continue
                    event_id, session = row.get("event_id"), row.get("session")
                    broker_id = row.get("broker_order_id")
                    if (row.get("event") != "order_placed" or not isinstance(event_id, str)
                            or not event_id or event_id in seen or not isinstance(session, str)
                            or row.get("previous_event_id") != last
                            or not isinstance(broker_id, str) or not broker_id or broker_id in self.broker_ids
                            or date.fromisoformat(session).isoformat() != session):
                        raise ValueError("Invalid or duplicate paper ticket")
                    seen.add(event_id)
                    self.broker_ids.add(broker_id)
                    last = event_id
                    last_cash = row.get("cash_after_usd")
                    if event_id in missing or session >= state.date:
                        if missing.pop(event_id, None) != row:
                            raise ValueError("Paper account and journal disagree")
        for ticket in missing.values():
            if (ticket.get("previous_event_id") != last
                    or ticket["broker_order_id"] in self.broker_ids):
                raise ValueError("Missing or duplicate paper journal entry")
            self.broker_ids.add(ticket["broker_order_id"])
            last = ticket["event_id"]
            last_cash = ticket["cash_after_usd"]
        if last != state.last_event_id:
            raise ValueError("Missing or mismatched paper journal history")
        if last is not None and last_cash != state.cash_usd:
            raise ValueError("Paper cash disagrees with the last recorded fill")
        if missing:
            with atomic_output(self.path) as tmp:
                if self.path.exists():
                    shutil.copyfile(self.path, tmp)
                output = Journal(tmp)
                for ticket in missing.values():
                    output.record(**ticket)


def _settled_session() -> date:
    # Refresh deliberately excludes bars from the current UTC day.
    midnight = datetime.combine(datetime.now(timezone.utc).date(), time.min, timezone.utc)
    return latest_completed_session(midnight)


def run(
    cfg=None,
    *,
    today: date | None = None,
    cache_dir: str | Path = "data",
    state_path: str | Path = STATE_PATH,
    journal_path: str | Path = JOURNAL_PATH,
    halt_file: Path = HALT_FILE,
    fetch=None,
    strict_cache: bool | None = None,
) -> dict:
    cfg = cfg or load()
    if today is None:
        today = _settled_session()
        strict_cache = True
    if strict_cache is None:
        strict_cache = fetch is None  # historical test fixtures may inject their own feed
    state_path, journal_path = Path(state_path), Path(journal_path)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    with directory_writer(state_path.parent):
        if (state_path.resolve() == journal_path.resolve()
                or any(p.is_symlink() or (p.exists() and (not p.is_file() or p.stat().st_nlink > 1))
                       for p in (state_path, journal_path))):
            raise ValueError("Paper state and journal require separate regular files")
        journal = _PaperJournal(journal_path)
        return _tick(cfg, today, cache_dir, state_path, journal, halt_file, fetch, strict_cache)


def _tick(cfg, today, cache_dir, state_path, journal, halt_file, fetch, strict_cache):
    existing = state_path.exists()
    state = AccountState.load(state_path)
    # The old job labeled the account with its UTC run date and excluded
    # that day's prices. Only a matching end receipt establishes the cutoff.
    overlap = strict_cache and state.dated_by_run and today.isoformat() <= state.date
    if existing and not overlap and today.isoformat() < state.date:
        raise ValueError("Cannot replay an earlier session against a later account")
    journal.recover(state, account_exists=existing, current_session=None if overlap else today.isoformat())
    if overlap:
        end = journal.last_row
        if (end.get("event") not in ("paper_run_end", "paper_run_halted")
                or not isinstance(end.get("ts"), str) or end["ts"][:10] != state.date
                or datetime.fromisoformat(end["ts"]).utcoffset() != timedelta(0)):
            raise ValueError("Cannot establish the legacy run date")
        cutoff = datetime.combine(date.fromisoformat(state.date), time.min, timezone.utc)
        covered = latest_completed_session(cutoff)
        if today < covered:
            raise ValueError("Cannot replay an earlier session against a later account")
        if today == covered:
            return {"halted": True, "reason": "Session covered by legacy run",
                    "orders": 0, "accepted": 0}
        state.date = covered.isoformat()
    state.roll_to_day(today)

    halted, reason = check_halted(state.to_guardrail_account({}), cfg.limits, halt_file.exists())
    if halted:
        state.save(state_path)
        journal.record("paper_run_halted", reason=reason)
        return {"halted": True, "reason": reason, "orders": 0, "accepted": 0}

    universe = list(cfg.strategy.universe)
    if strict_cache:
        from .strategies import build

        strategy = build(cfg.strategy.name, cfg.strategy.params)
        bars = {}
        for symbol in universe:
            frame = dated_frame(Path(cache_dir) / f"{symbol}.csv", ["close"])
            if (frame.empty or frame.index[-1] != pd.Timestamp(today)
                    or not valid_sessions(frame.index, consecutive=True)
                    or not frame["close"].map(positive_amount).all()):
                raise ValueError(f"{symbol}: expected valid closes ending on {today}")
            if len(frame) < getattr(strategy, "lookback", 1):
                raise ValueError(f"{symbol}: insufficient price history")
            # A zero-variance window makes the rule's z-score undefined.
            if strategy.name == "mean_reversion" and not finite_amount(float(strategy.signal(frame).iloc[-1])):
                raise ValueError(f"{symbol}: no finite strategy signal for {today}")
            bars[symbol] = frame
    else:
        start = (today - timedelta(days=400)).isoformat()
        bars = get_bars(universe, start, today.isoformat(), fetch=fetch, cache_dir=cache_dir)
        # Missing bars mean no decision. An existing holding remains unpriced.
        for symbol in universe:
            if symbol not in bars or "close" not in bars[symbol]:
                bars[symbol] = pd.DataFrame(columns=["close"], dtype=float)
    prices = {s: float(df["close"].iloc[-1]) for s, df in bars.items() if len(df)}

    account = state.to_guardrail_account(prices)
    eval_dir = Path("journal/forward") / cfg.strategy.name
    pos_by_symbol, excluded = _positions(cfg, cfg.strategy.name, bars, eval_dir)
    session = pd.Timestamp(today)
    if strict_cache and (set(pos_by_symbol) != set(universe) or session in excluded
                         or any(pos.empty or pos.index[-1] != session for pos in pos_by_symbol.values())):
        raise ValueError(f"Missing or stale strategy decision for {today}")
    orders = orders_from_positions(
        pos_by_symbol,
        held=set(account.positions),
        notional_usd=cfg.limits.per_trade_max_usd,
        held_values=account.position_values,
    )

    # Always a MockBroker: nothing in this function can place a real order.
    broker = MockBroker(
        buying_power_usd=account.buying_power_usd,
        total_position_value_usd=account.total_position_value_usd,
        positions=dict(account.position_values),
        realized_pnl_today_usd=account.realized_pnl_today_usd,
        quotes=prices,
    )
    # A preview would return no fills. Require the in-memory mock here and
    # again in the executor before allowing any submission.
    if not isinstance(broker, MockBroker):
        raise RuntimeError(
            f"paper_run is dry-run-only, but broker is {type(broker).__name__}, "
            "not MockBroker. Refusing to run: dry_run=False with a live broker "
            "would place real orders."
        )
    booked = {ticket["symbol"]: ticket["side"] for ticket in state.session_fills}
    counters = RunState(orders_placed=len(booked), new_positions=list(booked.values()).count("buy"))
    n_accepted = 0
    for symbol, side, notional in orders:
        # Never use the proceeds of a later sale to fund an earlier rejection.
        # A retry can only continue with candidates that were never decided.
        if symbol in state.session_rejections:
            continue
        account = state.to_guardrail_account(prices)
        halted, reason = check_halted(account, cfg.limits, halt_file.exists())
        if halted:
            break

        price = prices.get(symbol)
        rejection = None
        if symbol in booked:
            rejection = "Symbol already traded in this session."
        elif side == "buy" and symbol in account.positions:
            rejection = "A paper entry requires a flat position."
        elif (not positive_amount(price) or not positive_amount(notional)
                or not positive_amount(notional / price)):
            rejection = "Invalid paper price, notional or share count."
        elif side == "sell" and notional != account.position_values.get(symbol):
            rejection = "A paper sale must close exactly the held position."
        if rejection:
            journal.record("order_rejected", symbol=symbol, side=side,
                           notional_usd=notional if finite_amount(notional) else None,
                           reason=rejection)
            if symbol not in booked:
                state.session_rejections.append(symbol)
                state.save(state_path)
            continue
        executor = OrderExecutor(
            broker=broker,
            account=account,
            limits=cfg.limits,
            run_state=counters,
            journal=journal,
            dry_run=False,  # mock fills only
        )
        result = executor.execute(symbol, side, notional)
        if not (result.accepted and result.placed):
            state.session_rejections.append(symbol)
            state.save(state_path)
            continue

        journal.book(state, state_path, price)
        booked[symbol] = side
        n_accepted += 1
        halted, reason = check_halted(state.to_guardrail_account(prices), cfg.limits,
                                      halt_file.exists())
        if halted:
            break

    if not n_accepted:
        state.save(state_path)
    if halted:
        journal.record("paper_run_halted", reason=reason)
        return {"halted": True, "reason": reason, "orders": len(orders), "accepted": n_accepted}
    journal.record("paper_run_end", n_orders=len(orders), n_accepted=n_accepted)
    return {"halted": False, "orders": len(orders), "accepted": n_accepted}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="rhagent.paper_run")
    parser.add_argument("--session", help="expected settled session YYYY-MM-DD")
    args = parser.parse_args(argv)
    try:
        latest = _settled_session()
        if args.session is not None and args.session != latest.isoformat():
            raise ValueError(f"--session must match the settled session {latest}")
        result = run(today=latest, strict_cache=True)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"[paper_run] blocked: {exc}", file=sys.stderr)
        return 1
    print(f"[paper_run] {result}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
