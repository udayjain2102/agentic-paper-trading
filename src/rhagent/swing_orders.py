"""Account-bound, local simulation ledger. SQLite is the authoritative audit log."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import sqlite3
import stat
import tempfile
from contextlib import ExitStack, closing, contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Callable, Iterator
from uuid import uuid4

from . import swing_risk
from .broker import BrokerIdentity, MockBroker, OrderSnapshot, PricedOrder, SwingAccount, SwingBroker
from .evidence import parse_json, private_destination
from .guardrails import Account, Order, RunState, finite_amount, positive_amount
from .journal import Journal
from .sessions import in_next_regular_session, latest_completed_session

# What an approval means while no order has been observed.
_APPROVAL_STATUS = {
    "pending": "approval_pending", "approved": "awaiting_order", "auto-approved": "awaiting_order",
    "declined": "declined", "expired": "expired",
}
# Conservative simulation mappings for the published order vocabulary. The enum
# alone does not establish real terminal semantics.
_ORDER_STATUS = {
    "new": "submitted", "locate_completed": "submitted", "queued": "submitted",
    "unconfirmed": "submitted", "confirmed": "submitted",
    "inactive": "inactive", "partially_filled": "partially_filled",
    "pending_cancelled": "cancel_pending",
    "filled": "filled",
    "rejected": "rejected", "failed": "failed", "voided": "voided",
    "cancelled": "canceled", "partially_filled_rest_cancelled": "canceled",
}
_TERMINAL = frozenset({"filled", "canceled", "rejected", "failed", "voided",
                       "declined", "expired"})
_ZERO_EVIDENCE = frozenset({"approval_pending", "awaiting_order", "submitted",
                            "declined", "expired", "rejected", "failed", "voided"})
_FILL_UPSERT = """
    INSERT INTO swing_fills VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(execution_id) DO UPDATE SET reference = excluded.reference, complete_at = excluded.complete_at
"""


def normalize_status(approval_status, order_status) -> str:
    """Map approval and order evidence to one lifecycle state. Contradictions are unknown."""
    if order_status is not None:
        if approval_status not in (None, "approved", "auto-approved"):
            return "unknown"
        return _ORDER_STATUS.get(order_status, "unknown") if isinstance(order_status, str) else "unknown"
    return _APPROVAL_STATUS.get(approval_status, "unknown") if isinstance(approval_status, str) else "unknown"


def _usable(ledger: Ledger, column: str, value, client_order_id: str) -> bool:
    """A well-formed identifier that no other intent owns."""
    return (isinstance(value, str) and bool(value) and value == value.strip() and value.isprintable()
            and ledger.execute(
                f"SELECT 1 FROM swing_orders WHERE {column} = ? AND client_order_id != ?",
                (value, client_order_id)).fetchone() is None)


def _observed(value):
    """Event-safe rendering: strings verbatim, only the type of anything else."""
    if value is None or isinstance(value, str):
        return value
    return f"<{type(value).__name__}>"


def _observed_fields(snapshot) -> dict:
    numbers = {f"observed_{name}": getattr(snapshot, name, None)
               for name in ("filled_quantity", "order_quantity", "conversion_price_usd")}
    return {
        "observed_order_status": _observed(getattr(snapshot, "status", None)),
        "observed_approval_status": _observed(getattr(snapshot, "approval_status", None)),
        "observed_broker_order_id": _observed(getattr(snapshot, "broker_order_id", None)),
        "observed_approval_id": _observed(getattr(snapshot, "approval_id", None)),
        **{name: value if finite_amount(value) else None for name, value in numbers.items()},
    }


class Ledger(sqlite3.Connection):
    """Remember which local files the process actually opened and locked."""

    files: dict[Path, os.stat_result]

    def check_files(self) -> None:
        for path, original in self.files.items():
            _check_file(path, private=True)
            if not os.path.samestat(original, path.stat()):
                raise ValueError("swing ledger or lock replaced during run")


@dataclass(frozen=True)
class Budget:
    available: Account
    state: RunState
    blocked: set[str]
    pending_sale: bool
    snapshot: SwingAccount
    # Exact, after pending purchases. The account holds the same amounts as rounded floats.
    cash: Fraction
    exposure: Fraction
    # What a batch may not count below, whatever the marks do: its opening exposure and the dollars it paid.
    floor: Fraction = Fraction(0)


@dataclass(frozen=True)
class Intent:
    client_order_id: str
    decision_date: str
    symbol: str
    side: str
    requested_notional_usd: float
    requested_quantity: float | None
    new_position: bool
    status: str = "unknown"
    order_quantity: float | None = None
    conversion_price_usd: float | None = None
    filled_quantity: float | None = None
    filled_notional_usd: float | None = None
    broker_order_id: str | None = None
    disputed_quantity: float = 0.0
    final_quantity: float | None = None
    approval_id: str | None = None
    approval_status: str | None = None
    broker_status: str | None = None
    # A receipt that arrived but could not be processed. No later one can clear this.
    unreadable: bool = False


class Foreign(ValueError):
    """Proof that evidence belongs to another account or another order."""


def _owner(identity: BrokerIdentity) -> str:
    if (not isinstance(identity, BrokerIdentity) or identity.broker != "mock"
            or not isinstance(identity.account_id, str) or not identity.account_id
            or identity.account_id != identity.account_id.strip()):
        raise Foreign("missing or unverified simulation account")
    return hashlib.sha256(f"{identity.broker}\0{identity.account_id}".encode()).hexdigest()


def _check_file(path: Path, *, private: bool = False) -> None:
    try:
        attrs = path.lstat()
    except FileNotFoundError:
        return
    if (not stat.S_ISREG(attrs.st_mode) or attrs.st_nlink != 1
            or attrs.st_uid != os.getuid() or (private and attrs.st_mode & 0o077)):
        raise ValueError(f"unsafe swing state or journal file: {path}")


def check_journal(path: Path) -> None:
    """Reject aliases before touching the file, including dangling symlinks."""
    if path.suffix != ".jsonl" or path.absolute().parent != path.parent.resolve():
        raise ValueError("swing audit journal requires a direct .jsonl path")
    if not private_destination(path):
        raise ValueError("swing audit inside a repository requires an untracked, ignored destination")
    _check_file(path)


def ledger_files(path: Path) -> tuple[Path, ...]:
    return (path, path.with_suffix(".lock"),
            *(path.with_name(path.name + suffix) for suffix in ("-journal", "-wal", "-shm")))


@contextmanager
def locked_ledger(path: Path, identity: BrokerIdentity) -> Iterator[Ledger]:
    """A missing half of a bound lock/database pair must never reset history."""
    owner = _owner(identity)
    if path.parent.absolute() != path.parent.resolve():
        raise ValueError("swing state directory cannot be a link")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    attrs = path.parent.stat()
    if attrs.st_uid != os.getuid() or attrs.st_mode & 0o077:
        raise ValueError("swing state directory must be private")
    _, lock_path, *sidecars = ledger_files(path)
    for file in (path, lock_path, *sidecars):
        _check_file(file, private=True)
    new = not lock_path.exists()
    if new and any(file.exists() for file in (path, *sidecars)):
        raise ValueError("unbound swing ledger requires manual reconciliation")
    unused = new

    def discard(file, descriptor):
        # The setup of a new ledger failed. Nothing was ever recorded in it, and left behind it would block
        # every later run. Only its creator gets here, so no other run can be using these files.
        if unused and os.path.samestat(os.fstat(descriptor), file.lstat()):
            file.unlink()

    with ExitStack() as cleanup:  # runs in reverse, so the lock is removed and released last
        def opened(file):
            flags = os.O_RDWR | os.O_NOFOLLOW | (os.O_CREAT | os.O_EXCL if new else 0)
            descriptor = os.open(file, flags, 0o600)
            cleanup.callback(os.close, descriptor)
            if new:
                cleanup.callback(discard, file, descriptor)
            return descriptor

        lock = opened(lock_path)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("another swing reconciliation or submission is running") from exc
        if new:
            opened(path)
        files = {lock_path: os.fstat(lock), path: path.stat()}
        with closing(sqlite3.connect(path.absolute().as_uri() + "?mode=rw", uri=True,
                                     factory=Ledger)) as ledger:
            ledger.files = files
            ledger.check_files()
            ledger.row_factory = sqlite3.Row
            ledger.execute("PRAGMA synchronous = FULL")
            if new:
                binding = uuid4().hex
                ledger.executescript("""
                    CREATE TABLE swing_owner (
                        owner TEXT PRIMARY KEY, binding TEXT NOT NULL, halt TEXT, loss_day TEXT
                    );
                    CREATE TABLE swing_orders (
                        client_order_id TEXT PRIMARY KEY, decision_date TEXT NOT NULL,
                        symbol TEXT NOT NULL, side TEXT NOT NULL,
                        requested_notional_usd REAL NOT NULL, requested_quantity REAL,
                        new_position INTEGER NOT NULL, status TEXT NOT NULL,
                        order_quantity REAL, conversion_price_usd REAL,
                        filled_quantity REAL, filled_notional_usd REAL,
                        broker_order_id TEXT UNIQUE, disputed_quantity REAL NOT NULL,
                        final_quantity REAL,
                        approval_id TEXT UNIQUE, approval_status TEXT, broker_status TEXT,
                        unreadable INTEGER NOT NULL,
                        UNIQUE(decision_date, symbol)
                    );
                    CREATE TABLE swing_events (
                        event_id TEXT PRIMARY KEY, payload TEXT NOT NULL, exported INTEGER DEFAULT 0
                    );
                    CREATE TABLE swing_start (day TEXT, record TEXT, cash REAL, shares TEXT, as_of TEXT);
                    CREATE TABLE swing_bookings (execution_id TEXT PRIMARY KEY);
                    CREATE TABLE swing_cancels (client_order_id TEXT PRIMARY KEY);
                    CREATE TABLE swing_fills (
                        execution_id TEXT PRIMARY KEY, client_order_id TEXT NOT NULL,
                        session TEXT NOT NULL, quantity TEXT NOT NULL, price TEXT NOT NULL,
                        fee TEXT NOT NULL, reference TEXT NOT NULL, complete_at TEXT NOT NULL
                    );
                    CREATE TABLE swing_lows (decision_date TEXT PRIMARY KEY, realized REAL NOT NULL);
                    CREATE TABLE swing_opens (
                        symbol TEXT, decision_date TEXT, open TEXT NOT NULL, PRIMARY KEY(symbol, decision_date)
                    );
                    CREATE TABLE swing_days (day TEXT PRIMARY KEY, deployed TEXT, pnl TEXT, net TEXT);
                    PRAGMA user_version = 6;
                """)
                with ledger:
                    ledger.execute("INSERT INTO swing_owner VALUES (?, ?, NULL, NULL)", (owner, binding))
                if os.write(lock, binding.encode()) != len(binding):
                    raise OSError("cannot write the swing ledger lock")
                os.fsync(lock)
            else:
                if ledger.execute("PRAGMA user_version").fetchone()[0] != 6:
                    raise ValueError("unrecognized or missing swing ledger")
                binding = os.read(lock, 100).decode()
                row = ledger.execute("SELECT owner, binding FROM swing_owner").fetchone()
                if not binding or not row or tuple(row) != (owner, binding):
                    raise ValueError("swing ledger lock or account identity mismatch")
            unused = False
            yield ledger


def verify_identity(ledger: Ledger, identity: BrokerIdentity) -> None:
    ledger.check_files()
    if ledger.execute("SELECT owner FROM swing_owner").fetchone()[0] != _owner(identity):
        raise Foreign("swing account changed during the batch")


def record(ledger: Ledger, event: str, **fields) -> None:
    """Called inside the same transaction as the state change it describes."""
    event_id = uuid4().hex
    payload = dict(event_id=event_id, ts=datetime.now(timezone.utc).isoformat(),
                   event=event, **fields)
    ledger.execute("INSERT INTO swing_events (event_id, payload) VALUES (?, ?)",
                   (event_id, json.dumps(payload, allow_nan=False)))


def flush(ledger: Ledger, journal: Journal) -> None:
    """Atomically publish pending events. A crash after rename can replay safely."""
    events = ledger.execute(
        "SELECT event_id, payload FROM swing_events WHERE exported = 0 ORDER BY rowid"
    ).fetchall()
    if not events:
        return
    path = journal.path
    check_journal(path)
    pending = {}
    for row in events:
        entry = parse_json(row["payload"])
        if (not isinstance(entry, dict) or entry.get("event_id") != row["event_id"]
                or not isinstance(entry.get("event"), str)):
            raise ValueError("invalid swing ledger event")
        pending[row["event_id"]] = entry
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".swing-audit-")
    temp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as output:
            if path.exists():
                with path.open(encoding="utf-8") as old:
                    for line in old:
                        entry = parse_json(line)
                        if (not isinstance(entry, dict) or not line.endswith("\n")
                                or not isinstance(entry.get("event_id", ""), str)):
                            raise ValueError("invalid swing journal")
                        existing = pending.pop(entry.get("event_id"), None)
                        if existing is not None and existing != entry:
                            raise ValueError("conflicting swing audit event")
                        output.write(line)
        projected = Journal(temp)
        for entry in pending.values():
            projected.record(**entry)
        with temp.open("rb") as output:
            os.fsync(output.fileno())
        os.replace(temp, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        with ledger:
            ledger.execute("UPDATE swing_events SET exported = 1 WHERE exported = 0")
    finally:
        temp.unlink(missing_ok=True)


def _halt(ledger: Ledger, reason: str) -> None:
    if ledger.execute("UPDATE swing_owner SET halt = ? WHERE halt IS NULL", (reason,)).rowcount:
        record(ledger, "swing_risk_halted", reason=reason)


def check_stop(ledger: Ledger) -> None:
    reason = ledger.execute("SELECT halt FROM swing_owner").fetchone()[0]
    if reason is not None:
        raise ValueError(f"Persistent swing stop: {reason}")


def _twice(step: Callable):
    """A storage error can pass, so try once more: a later run may not see this evidence again."""
    try:
        return step()
    except Exception:
        return step()


def lowest_pnl(ledger: Ledger, snapshot: SwingAccount) -> float:
    """The lowest realized P&L that any statement showed in this statement's own session.

    Which run read it does not matter: a delayed one may have an older date and older limits.
    """
    realized, day = float(snapshot.account.realized_pnl_today_usd), latest_completed_session(snapshot.as_of)
    if not in_next_regular_session(snapshot.as_of, day):
        return realized

    def keep():
        verify_identity(ledger, snapshot.identity)
        with ledger:
            ledger.execute("""INSERT INTO swing_lows VALUES (?, ?)
                ON CONFLICT(decision_date) DO UPDATE SET realized = min(realized, excluded.realized)""",
                           (day.isoformat(), realized))
        return ledger.execute("SELECT realized FROM swing_lows WHERE decision_date = ?",
                              (day.isoformat(),)).fetchone()[0]
    return _twice(keep)


def stop_session(ledger: Ledger, identity: BrokerIdentity, decision_date: str, reason: str) -> None:
    """End the session that follows this decision. Unlike a halt, it does not outlast the day."""
    def store():
        verify_identity(ledger, identity)
        with ledger:  # a delayed run for an earlier day must not replace a newer stop
            if ledger.execute("UPDATE swing_owner SET loss_day = ? WHERE loss_day IS NULL OR loss_day < ?",
                              (decision_date, decision_date)).rowcount:
                record(ledger, "swing_session_stopped", decision_date=decision_date, reason=reason)
    _twice(store)


def check_session(ledger: Ledger, decision_date: str) -> None:
    stopped = ledger.execute("SELECT loss_day FROM swing_owner").fetchone()[0]
    if stopped is not None and decision_date <= stopped:
        raise ValueError(f"the daily loss limit was already hit in the session after {stopped}")


def next_open(ledger: Ledger, symbol: str, decision_date: str) -> Fraction | None:
    """The independent next open, or None while it is missing. The first one read counts for good."""
    read = swing_risk.reference_open(symbol, decision_date)

    def keep():
        saved = ledger.execute("SELECT open FROM swing_opens WHERE symbol = ? AND decision_date = ?",
                               (symbol, decision_date)).fetchone()
        first = Fraction(saved[0]) if saved else read
        with ledger:
            if saved is None and read is not None:
                ledger.execute("INSERT INTO swing_opens VALUES (?, ?, ?)", (symbol, decision_date, str(read)))
            elif read not in (None, first):
                _halt(ledger, "reference price changed")
        return first
    return _twice(keep)


def budget(ledger: Ledger, snapshot: SwingAccount, decision_date: str, eval_dir: Path,
           quote: Callable[[str], float], *, exclude: str = "", bars: Path = Path("data")) -> Budget:
    """Retain pending fills across dates. Count submissions per decision session."""
    verify_identity(ledger, snapshot.identity)
    check_stop(ledger)
    account = snapshot.account
    intents = [Intent(**dict(row)) for row in ledger.execute(
        "SELECT * FROM swing_orders WHERE client_order_id != ? ORDER BY rowid", (exclude,))]
    if any(i.status not in _TERMINAL or i.disputed_quantity or i.unreadable for i in intents):
        raise ValueError("outstanding swing order requires reconciliation")
    if ledger.execute("SELECT 1 FROM swing_fills WHERE reference = ''").fetchone():
        raise ValueError("an execution is still waiting for its next open")

    def review():
        with ledger:
            try:
                return swing_risk.review(ledger, snapshot, decision_date, eval_dir, bars)
            except swing_risk.Breach as exc:
                _halt(ledger, str(exc))
    reviewed = _twice(review)
    check_stop(ledger)
    pending, cash = reviewed
    values = {symbol: Fraction(str(value)) for symbol, value in account.position_values.items()}
    exposure = max(Fraction(str(account.total_position_value_usd)), sum(values.values(), Fraction(0)))
    state = RunState()
    blocked = set()
    pending_sale = False
    for intent in intents:
        if intent.decision_date == decision_date:
            blocked.add(intent.symbol)
            state.orders_placed += 1
            if intent.new_position and intent.filled_quantity > 0:
                state.new_positions += 1
        if intent.client_order_id in pending:
            shares, cost = pending[intent.client_order_id]
            if intent.side == "buy":
                mark = quote(intent.symbol)
                if not positive_amount(mark):
                    raise ValueError("no current price for a pending purchase")
                cash -= cost
                # One price for the whole symbol, whether the quote or the account's mark is newer.
                held, marked = snapshot.position_shares.get(intent.symbol, 0), values.get(intent.symbol, 0)
                mark = swing_risk.unit_value(mark, held, marked)
                held = Fraction(str(held)) * mark
                exposure += shares * mark + held - marked
                if held:
                    values[intent.symbol] = held
            else:
                # Until the sale reaches this snapshot its realized loss is unknown.
                pending_sale = True
    available = replace(account, buying_power_usd=max(0, float(cash)),
                        total_position_value_usd=float(exposure),
                        position_values={symbol: float(value) for symbol, value in values.items()})
    return Budget(available, state, blocked, pending_sale, snapshot, cash, exposure)


def spent(ledger: Ledger, intent: Intent) -> tuple[Fraction, Fraction]:
    """The exact dollars of an order's stored executions, and the most that fees and rounding add."""
    rows = [tuple(map(Fraction, row)) for row in ledger.execute(
        "SELECT quantity, price, fee FROM swing_fills WHERE client_order_id = ?", (intent.client_order_id,))]
    return (sum((q * p for q, p, _ in rows), Fraction(0)),
            sum((fee + swing_risk.HALF_CENT for *_, fee in rows), Fraction(0)))


def reserve(ledger: Ledger, decision_date: str, order: Order, new_position: bool) -> Intent:
    """Commit before dispatch. The key is stable across sizes, scopes and checkouts."""
    check_stop(ledger)
    owner = ledger.execute("SELECT owner FROM swing_owner").fetchone()[0]
    key = f"swing:{owner}:{decision_date}:{order.symbol}"
    intent = Intent(hashlib.sha256(key.encode()).hexdigest(), decision_date, order.symbol,
                    order.side, order.notional_usd, order.quantity, new_position)
    with ledger:
        ledger.execute("""
            INSERT INTO swing_orders VALUES (
                :client_order_id, :decision_date, :symbol, :side, :requested_notional_usd,
                :requested_quantity, :new_position, :status, :order_quantity, :conversion_price_usd,
                :filled_quantity, :filled_notional_usd, :broker_order_id, :disputed_quantity,
                :final_quantity,
                :approval_id, :approval_status, :broker_status, :unreadable
            )
        """, asdict(intent))
        record(ledger, "swing_order_intent", **asdict(intent))
    return intent


def observe(ledger: Ledger, intent: Intent, snapshot: OrderSnapshot) -> Intent:
    """Accept a validated cumulative receipt without forgetting verified fills."""
    reference = next_open(ledger, intent.symbol, intent.decision_date)  # whatever the receipt turns out to prove
    approval_id = getattr(snapshot, "approval_id", None)
    approval_status = getattr(snapshot, "approval_status", None)
    raw_status = getattr(snapshot, "status", None)
    broker_id = getattr(snapshot, "broker_order_id", None)
    size = swing_risk.exact_float(getattr(snapshot, "order_quantity", None))
    rate = swing_risk.exact_float(getattr(snapshot, "conversion_price_usd", None))
    amount = swing_risk.exact_float(getattr(snapshot, "filled_quantity", None))
    sound = finite_amount(amount)
    executions = getattr(snapshot, "executions", None)
    # Without a readable sign of an order or a trade, only an approval is left. Its outcome counts,
    # but whatever could not be read beside it keeps the receipt from settling the order.
    alone = not (isinstance(broker_id, str) and broker_id.strip()
                 or isinstance(raw_status, str) and raw_status in _ORDER_STATUS
                 or any(map(positive_amount, (size, rate, amount))) or swing_risk.claimed(intent, executions))
    garbled = alone and any(detail is not None for detail in (broker_id, raw_status, size, rate))
    if alone:
        broker_id = raw_status = size = rate = None
    confirmed = intent.filled_quantity or 0
    minimum = max(confirmed, intent.disputed_quantity)
    terminal = intent.status in _TERMINAL
    status = normalize_status(approval_status, raw_status)
    # The final state already seen, if any, even when its fill could not be verified.
    final = normalize_status(intent.approval_status, intent.broker_status)
    final = final if final in _TERMINAL else None

    # Is this evidence about our order? Each ID comes with its status, belongs to
    # no other intent and never changes. Only a pending approval may change outcome.
    # An order also comes with the share quantity it converts to, which never changes either.
    broker_ok = _usable(ledger, "broker_order_id", broker_id, intent.client_order_id)
    approval_ok = _usable(ledger, "approval_id", approval_id, intent.client_order_id)
    trusted = ((broker_id is None) == (raw_status is None)
               and (approval_id is None) == (approval_status is None)
               and (broker_ok or broker_id is None) and (approval_ok or approval_id is None)
               and (swing_risk.sized(intent.requested_quantity, intent.requested_notional_usd, size, rate)
                    if broker_id is not None
                    else alone)
               and intent.order_quantity in (None, size)
               and intent.conversion_price_usd in (None, rate)
               and intent.broker_order_id in (None, broker_id)
               # The first trusted order receipt settles whether there was an approval. Without this,
               # a receipt that disagrees could prove a contradiction in one order of arrival only.
               and (approval_id == intent.approval_id
                    or intent.approval_id is None and intent.order_quantity is None)
               and intent.approval_status in (None, "pending", approval_status))

    # Only trusted, recognized evidence can prove a contradiction and halt. Anything else
    # blocks, including an honest but stale state or a fill whose details have not arrived.
    rows, changed, breach, accepted, coherent = [], [], None, False, False
    known = trusted and status != "unknown"
    requested = intent.order_quantity or intent.requested_quantity or (size if known else None)
    if known and swing_risk.well_formed(intent, executions):
        gap = swing_risk.unexplained(executions, amount) if sound else None
        if sound and requested is not None and amount > requested:
            raise swing_risk.Breach("fill exceeds the order")
        # A receipt that contradicts itself proves no state, whether it arrives first or last.
        coherent = (sound and gap >= 0 and not (status in _ZERO_EVIDENCE and amount)
                    and not (status == "filled" and amount != requested)
                    and not (status in {"partially_filled", "canceled"} and amount == requested)
                    and not (raw_status in {"partially_filled", "partially_filled_rest_cancelled"}
                             and not amount))
        closing = coherent and status in _TERMINAL
        if closing and final not in (None, status):
            raise swing_risk.Breach("broker corrected a terminal order")
        limit = intent.final_quantity
        if closing and gap == 0:  # otherwise some execution details are missing, which only blocks
            if limit not in (None, amount):
                raise swing_risk.Breach("broker corrected a terminal order")
            if amount < confirmed:
                raise swing_risk.Breach("final receipt reversed a confirmed partial fill")
            limit = amount
        elif limit is None:
            limit = requested
        # These are real trades even if the fill or state beside them is older or unusable.
        rows, changed = swing_risk.merge(ledger, intent, executions, reference,
                                         amount=amount if sound else None, limit=limit)
        breach = swing_risk.cost_breach(intent, rows, reference)
        accepted = (coherent and not garbled and gap == 0 and amount >= confirmed and final in (None, status))
    disputed = intent.disputed_quantity
    if accepted:
        # A larger disputed amount outlives the state it cannot be reconciled with.
        disputed = disputed if disputed > amount else 0.0
        updated = replace(intent, status=status, filled_quantity=float(amount),
                          filled_notional_usd=swing_risk.stored(swing_risk.dollars(executions), up=True),
                          order_quantity=size, conversion_price_usd=rate,
                          broker_order_id=broker_id, approval_id=approval_id,
                          approval_status=approval_status, broker_status=raw_status,
                          disputed_quantity=disputed,
                          final_quantity=float(amount) if status in _TERMINAL else None)
    else:
        # Keep the accepted columns. Only pin a credible new ID, approval outcome or final
        # state and raise the disputed amount, so later evidence cannot erase them. More shares
        # than the order stay disputed for good: no receipt can explain them.
        most = max(amount if sound else 0.0, swing_risk.claimed(intent, executions))
        if most > minimum:
            disputed = most
        updated = replace(intent, disputed_quantity=disputed)
        if final is None:  # a known final state, even an unaccepted one, already came with its own IDs
            updated = replace(
                updated, broker_order_id=intent.broker_order_id or (broker_id if broker_ok else None),
                approval_id=intent.approval_id or (
                    approval_id if approval_ok and intent.order_quantity is None else None),
                approval_status=approval_status if known and approval_id else intent.approval_status,
                order_quantity=intent.order_quantity or (size if known else None),
                conversion_price_usd=intent.conversion_price_usd or (rate if known else None))
        if coherent and raw_status is not None and status in _TERMINAL:
            # Of two final quantities keep the smaller. The larger stays disputed, so neither settles the order.
            known_final = amount if intent.final_quantity is None else intent.final_quantity
            updated = replace(updated, final_quantity=float(min(amount, known_final)),
                              broker_status=intent.broker_status if terminal else raw_status)
    # An accepted state still blocks the run while more is disputed or its open is missing.
    resolved = accepted and not disputed and not intent.unreadable and breach is not None
    with ledger:
        ledger.executemany(_FILL_UPSERT, changed)
        ledger.execute("""
            UPDATE swing_orders SET status = :status, order_quantity = :order_quantity,
                conversion_price_usd = :conversion_price_usd, filled_quantity = :filled_quantity,
                filled_notional_usd = :filled_notional_usd,
                broker_order_id = :broker_order_id, disputed_quantity = :disputed_quantity,
                final_quantity = :final_quantity,
                approval_id = :approval_id, approval_status = :approval_status,
                broker_status = :broker_status WHERE client_order_id = :client_order_id
        """, asdict(updated))
        if not resolved:
            reason = ("invalid status, cumulative fill or execution evidence" if not accepted
                      else "a larger fill is disputed" if disputed
                      else "an earlier receipt could not be processed" if intent.unreadable
                      else "next open unavailable")
            record(ledger, "swing_order_unresolved", **asdict(updated), reason=reason,
                   **_observed_fields(snapshot))
        elif updated != intent or changed:
            record(ledger, "swing_order_status", **asdict(updated),
                   executions=[asdict(fill) for fill in executions])
        if breach:
            _halt(ledger, breach)
    return updated if resolved else replace(updated, status="unknown")


class Unprocessed(Exception):
    """A receipt for our order arrived, but the ledger holds nothing of what it proves."""


def _check_source(ledger: Ledger, intent: Intent, snapshot: OrderSnapshot) -> None:
    """A receipt from another account or for another order proves nothing about this one."""
    verify_identity(ledger, snapshot.identity)
    if (snapshot.client_order_id != intent.client_order_id
            or snapshot.symbol != intent.symbol or snapshot.side != intent.side
            or not (snapshot.requested_notional_usd is None if intent.requested_quantity is not None
                    else finite_amount(snapshot.requested_notional_usd)
                    # As written: a float can equal an integer that it is not written as.
                    and Fraction(str(snapshot.requested_notional_usd))
                    == Fraction(str(intent.requested_notional_usd)))):
        raise Foreign("broker returned a conflicting order identity")


def _take(ledger: Ledger, intent: Intent, snapshot: OrderSnapshot | None) -> Intent:
    """Store what a receipt proves. If that fails twice the caller must block the order for good."""
    if snapshot is None:
        raise ValueError("broker has no confirmed receipt")
    for last in (False, True):  # a storage error can pass, so try the same receipt once more
        try:
            _check_source(ledger, intent, snapshot)
            try:
                return observe(ledger, intent, snapshot)
            except swing_risk.Breach as exc:
                with ledger:
                    _halt(ledger, str(exc))
                raise
        except (swing_risk.Breach, Foreign):
            raise
        except Exception as exc:
            if last:
                raise Unprocessed(type(exc).__name__) from exc


def _receipt(ledger: Ledger, broker: SwingBroker, journal: Journal, intent: Intent,
             request: Callable[[], OrderSnapshot | None]) -> Intent:
    snapshot = None
    try:
        snapshot = request()
        updated = _take(ledger, intent, snapshot)
        if (updated.status in ("submitted", "partially_filled")
                and updated.broker_order_id is not None
                and isinstance(broker, MockBroker)
                and ledger.execute("SELECT halt FROM swing_owner").fetchone()[0] is not None):
            # Only a known simulated remainder can be canceled. Never infer that a request worked.
            verify_identity(ledger, broker.get_swing_identity())
            key = updated.client_order_id
            with ledger:
                first = ledger.execute("INSERT OR IGNORE INTO swing_cancels VALUES (?)", (key,)).rowcount
                if first:
                    record(ledger, "swing_mock_cancel_requested", client_order_id=key)
            if first:
                intent = updated
                broker.cancel_simulated(key, updated.broker_order_id)
                snapshot = broker.lookup_order(key)
                updated = _take(ledger, updated, snapshot)
    except Exception as exc:
        # Never reinterpret a failed lookup, conflicting ID or lost response as zero fill.
        lost, reason = isinstance(exc, Unprocessed), type(exc).__name__
        intent = replace(intent, unreadable=intent.unreadable or lost)

        def block():
            with ledger:
                if lost:
                    ledger.execute("UPDATE swing_orders SET unreadable = 1 WHERE client_order_id = ?",
                                   (intent.client_order_id,))
                record(ledger, "swing_order_unresolved", **asdict(intent),
                       reason=reason, **_observed_fields(snapshot))
        _twice(block)
        updated = replace(intent, status="unknown")
    flush(ledger, journal)
    return updated


def reconcile(ledger: Ledger, broker: SwingBroker, journal: Journal, *, exclude: str = "") -> bool:
    """Recheck terminal receipts too. Corrections must not release capacity."""
    flush(ledger, journal)
    rows = ledger.execute("""
        SELECT * FROM swing_orders WHERE client_order_id != ?
        ORDER BY decision_date, symbol
    """, (exclude,)).fetchall()
    resolved = True
    for row in rows:
        intent = Intent(**dict(row))
        verify_identity(ledger, broker.get_swing_identity())
        updated = _receipt(ledger, broker, journal, intent,
                           lambda: broker.lookup_order(intent.client_order_id))
        resolved &= updated.status in _TERMINAL
    return resolved


def submit(ledger: Ledger, broker: SwingBroker, journal: Journal,
           intent: Intent, order: PricedOrder, preflight: Callable[[], None]) -> Intent:
    """Nothing is read between the final checks and the call, so none of them can go stale."""
    try:
        if not isinstance(broker, MockBroker):
            raise ValueError("only injected mock brokers may submit")
        flush(ledger, journal)
        check_stop(ledger)
        preflight()
    except Exception:
        # Only this synchronous pre-dispatch failure proves no broker call occurred.
        # A process crash, including one just before the call, stays unknown.
        def drop():
            with ledger:
                if ledger.execute("DELETE FROM swing_orders WHERE client_order_id = ? AND status = 'unknown'",
                                  (intent.client_order_id,)).rowcount:
                    record(ledger, "swing_order_not_sent", **asdict(replace(intent, status="not_sent")))
        _twice(drop)  # no broker could ever answer for an order that stays here unsent
        raise
    return _receipt(ledger, broker, journal, intent,
                    lambda: broker.submit_order(order, intent.client_order_id))


def is_terminal(status: str) -> bool:
    return status in _TERMINAL
