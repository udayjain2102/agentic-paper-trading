"""Account-bound, local simulation ledger. SQLite is the authoritative audit log."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import sqlite3
import stat
import tempfile
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Callable, Iterator
from uuid import uuid4

from . import swing_risk
from .broker import BrokerIdentity, MockBroker, OrderSnapshot, SwingAccount, SwingBroker
from .evidence import parse_json, private_destination
from .guardrails import Account, Order, RunState, finite_amount
from .journal import Journal

_TERMINAL = frozenset({"filled", "rejected", "canceled"})
_STATUSES = _TERMINAL | {"submitted", "partially_filled"}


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
    unbooked_sale: bool


@dataclass(frozen=True)
class Intent:
    client_order_id: str
    decision_date: str
    symbol: str
    side: str
    requested_notional_usd: float
    new_position: bool
    status: str = "unknown"
    filled_notional_usd: float | None = None
    broker_order_id: str | None = None
    disputed_fill_usd: float = 0.0


def _owner(identity: BrokerIdentity) -> str:
    if (not isinstance(identity, BrokerIdentity) or identity.broker != "mock"
            or not isinstance(identity.account_id, str) or not identity.account_id
            or identity.account_id != identity.account_id.strip()):
        raise ValueError("missing or unverified simulation account")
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
    flags = os.O_RDWR | os.O_NOFOLLOW | (os.O_CREAT | os.O_EXCL if new else 0)
    with os.fdopen(os.open(lock_path, flags, 0o600), "r+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("another swing reconciliation or submission is running") from exc
        if new:
            os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
        files = {lock_path: os.fstat(lock.fileno()), path: path.stat()}
        with closing(sqlite3.connect(path.absolute().as_uri() + "?mode=rw", uri=True,
                                     factory=Ledger)) as ledger:
            ledger.files = files
            ledger.check_files()
            ledger.row_factory = sqlite3.Row
            ledger.execute("PRAGMA synchronous = FULL")
            if new:
                binding = uuid4().hex
                ledger.executescript("""
                    CREATE TABLE swing_owner (owner TEXT PRIMARY KEY, binding TEXT NOT NULL, halt TEXT);
                    CREATE TABLE swing_orders (
                        client_order_id TEXT PRIMARY KEY, decision_date TEXT NOT NULL,
                        symbol TEXT NOT NULL, side TEXT NOT NULL,
                        requested_notional_usd REAL NOT NULL, new_position INTEGER NOT NULL,
                        status TEXT NOT NULL, filled_notional_usd REAL,
                        broker_order_id TEXT UNIQUE, disputed_fill_usd REAL NOT NULL,
                        UNIQUE(decision_date, symbol)
                    );
                    CREATE TABLE swing_events (
                        event_id TEXT PRIMARY KEY, payload TEXT NOT NULL, exported INTEGER DEFAULT 0
                    );
                    CREATE TABLE swing_start (day TEXT, record TEXT, cash REAL, shares TEXT);
                    CREATE TABLE swing_bookings (client_order_id TEXT PRIMARY KEY);
                    CREATE TABLE swing_cancels (client_order_id TEXT PRIMARY KEY);
                    CREATE TABLE swing_fills (
                        execution_id TEXT PRIMARY KEY, client_order_id TEXT NOT NULL,
                        session TEXT NOT NULL, quantity TEXT NOT NULL, price TEXT NOT NULL,
                        fee TEXT NOT NULL, reference TEXT NOT NULL
                    );
                    CREATE TABLE swing_days (day TEXT PRIMARY KEY, deployed TEXT, pnl TEXT, net TEXT);
                    PRAGMA user_version = 3;
                """)
                with ledger:
                    ledger.execute("INSERT INTO swing_owner VALUES (?, ?, NULL)", (owner, binding))
                lock.write(binding)
                lock.flush()
                os.fsync(lock.fileno())
            else:
                if ledger.execute("PRAGMA user_version").fetchone()[0] != 3:
                    raise ValueError("unrecognized or missing swing ledger")
                binding = lock.read()
                row = ledger.execute("SELECT owner, binding FROM swing_owner").fetchone()
                if not binding or not row or tuple(row) != (owner, binding):
                    raise ValueError("swing ledger lock or account identity mismatch")
            yield ledger


def verify_identity(ledger: Ledger, identity: BrokerIdentity) -> None:
    ledger.check_files()
    if ledger.execute("SELECT owner FROM swing_owner").fetchone()[0] != _owner(identity):
        raise ValueError("swing account changed during the batch")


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


def budget(ledger: Ledger, snapshot: SwingAccount, decision_date: str, eval_dir: Path,
           *, exclude: str = "") -> Budget:
    """Retain unbooked fills across dates. Count submissions per decision session."""
    verify_identity(ledger, snapshot.identity)
    check_stop(ledger)
    account = snapshot.account
    reserved = fees = Fraction(0)
    state = RunState()
    blocked = set()
    unbooked_sale = False
    if not isinstance(snapshot.booked_order_ids, frozenset):
        raise ValueError("invalid broker booking attestations")
    unmatched = set(snapshot.booked_order_ids)
    latest_booked = {}
    for row in ledger.execute("SELECT * FROM swing_orders WHERE client_order_id != ? ORDER BY rowid",
                              (exclude,)):
        intent = Intent(**dict(row))
        if intent.status not in _TERMINAL:
            raise ValueError("outstanding swing order requires reconciliation")
        filled = intent.filled_notional_usd
        if intent.decision_date == decision_date:
            blocked.add(intent.symbol)
            state.orders_placed += 1
            if intent.new_position and filled > 0:
                state.new_positions += 1
        if intent.client_order_id in unmatched:
            if not filled:
                raise ValueError("broker claims to have booked an unfilled order")
            unmatched.remove(intent.client_order_id)
            latest_booked[intent.symbol] = intent.side
        elif filled > 0:
            blocked.add(intent.symbol)
            if intent.side == "buy":
                reserved += Fraction(str(filled))
                for (fee,) in ledger.execute("SELECT fee FROM swing_fills WHERE client_order_id = ?",
                                            (intent.client_order_id,)):
                    fees += Fraction(fee)
            else:
                # Until the sale reaches this snapshot its realized loss is unknown.
                unbooked_sale = True
    if unmatched or any(side == "buy" and symbol not in account.positions
                        for symbol, side in latest_booked.items()):
        raise ValueError("broker bookings contradict the account or include an unknown order")
    with ledger:
        try:
            swing_risk.review(ledger, snapshot, decision_date, eval_dir)
        except swing_risk.Breach as exc:
            _halt(ledger, str(exc))
    check_stop(ledger)
    cash = Fraction(str(account.buying_power_usd)) - reserved - fees
    available = replace(account, buying_power_usd=max(0, float(cash)),
                        total_position_value_usd=account.total_position_value_usd + float(reserved))
    return Budget(available, state, blocked, unbooked_sale)


def reserve(ledger: Ledger, decision_date: str, order: Order, new_position: bool) -> Intent:
    """Commit before dispatch. The key is stable across sizes, scopes and checkouts."""
    check_stop(ledger)
    owner = ledger.execute("SELECT owner FROM swing_owner").fetchone()[0]
    key = f"swing:{owner}:{decision_date}:{order.symbol}"
    intent = Intent(hashlib.sha256(key.encode()).hexdigest(), decision_date, order.symbol,
                    order.side, order.notional_usd, new_position)
    with ledger:
        ledger.execute("""
            INSERT INTO swing_orders VALUES (
                :client_order_id, :decision_date, :symbol, :side, :requested_notional_usd,
                :new_position, :status, :filled_notional_usd, :broker_order_id, :disputed_fill_usd
            )
        """, asdict(intent))
        record(ledger, "swing_order_intent", **asdict(intent))
    return intent


def observe(ledger: Ledger, intent: Intent, snapshot: OrderSnapshot) -> Intent:
    """Accept a validated cumulative receipt without forgetting verified fills."""
    verify_identity(ledger, snapshot.identity)
    if (snapshot.client_order_id != intent.client_order_id
            or snapshot.symbol != intent.symbol or snapshot.side != intent.side
            or isinstance(snapshot.requested_notional_usd, bool)
            or snapshot.requested_notional_usd != intent.requested_notional_usd
            or not isinstance(snapshot.broker_order_id, str)
            or not snapshot.broker_order_id.strip()
            or (intent.broker_order_id is not None
                and snapshot.broker_order_id != intent.broker_order_id)):
        raise ValueError("broker returned a conflicting order identity")
    status = getattr(snapshot, "status", None)
    amount = getattr(snapshot, "filled_notional_usd", None)
    executions = getattr(snapshot, "executions", None)
    minimum = max(intent.filled_notional_usd or 0, intent.disputed_fill_usd)
    if finite_amount(amount) and (amount > intent.requested_notional_usd
                                  or (amount == 0 and not minimum and executions)):
        raise swing_risk.Breach("execution evidence contradicts the order amount")
    if intent.status in _TERMINAL and (status != intent.status or amount != intent.filled_notional_usd):
        raise swing_risk.Breach("broker corrected a terminal order")
    if (status in _TERMINAL and finite_amount(amount)
            and amount < (intent.filled_notional_usd or 0)):
        raise swing_risk.Breach("final receipt reversed a confirmed partial fill")
    invalid = (not isinstance(status, str) or status not in _STATUSES or not finite_amount(amount)
            or not minimum <= amount <= intent.requested_notional_usd
            or (status in {"submitted", "rejected"} and amount != 0)
            or (status == "partially_filled" and not 0 < amount < intent.requested_notional_usd)
            or (status == "canceled" and amount == intent.requested_notional_usd)
            or (status == "filled" and amount != intent.requested_notional_usd))
    fills, slip = [], False
    if not invalid:
        try:
            fills, slip = swing_risk.check_executions(ledger, intent, executions, amount)
            invalid = slip is None
        except swing_risk.Breach:
            raise
        except ValueError:
            invalid = True
    if invalid:
        if intent.status in _TERMINAL:
            raise ValueError("cannot verify terminal execution evidence")
        # This is our order, but its receipt is internally inconsistent. Pin its
        # identity and any credible positive amount without claiming a verified
        # fill. A different order, or a later zero, cannot clear the ambiguity.
        disputed = intent.disputed_fill_usd
        if finite_amount(amount) and disputed < amount <= intent.requested_notional_usd:
            disputed = float(amount)
        updated = replace(intent, broker_order_id=snapshot.broker_order_id,
                          disputed_fill_usd=disputed)
        with ledger:
            # Do not discard an otherwise valid execution while waiting for the bar.
            ledger.executemany("INSERT INTO swing_fills VALUES (?, ?, ?, ?, ?, ?, ?)", fills)
            ledger.execute("""
                UPDATE swing_orders SET broker_order_id = ?, disputed_fill_usd = ?
                WHERE client_order_id = ?
            """, (updated.broker_order_id, disputed, intent.client_order_id))
            reason = ("next open unavailable" if slip is None
                      else "invalid status, cumulative fill or execution evidence")
            record(ledger, "swing_order_unresolved", **asdict(updated), reason=reason)
        return updated
    updated = replace(intent, status=status, filled_notional_usd=float(amount),
                      broker_order_id=snapshot.broker_order_id, disputed_fill_usd=0.0)
    if updated != intent or fills:
        with ledger:
            ledger.executemany("""
                INSERT INTO swing_fills VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(execution_id) DO UPDATE SET reference = excluded.reference
                WHERE swing_fills.reference = ''
            """, fills)
            ledger.execute("""
                UPDATE swing_orders SET status = ?, filled_notional_usd = ?, broker_order_id = ?,
                    disputed_fill_usd = 0 WHERE client_order_id = ?
            """, (status, amount, snapshot.broker_order_id, intent.client_order_id))
            record(ledger, "swing_order_status", **asdict(updated),
                   executions=[asdict(fill) for fill in snapshot.executions])
            if slip:
                _halt(ledger, "execution more than 0.5% worse than next open")
    return updated


def _receipt(ledger: Ledger, broker: SwingBroker, journal: Journal, intent: Intent,
             request: Callable[[], OrderSnapshot | None]) -> Intent:
    try:
        snapshot = request()
        if snapshot is None:
            raise ValueError("broker has no confirmed receipt")
        updated = observe(ledger, intent, snapshot)
        if (updated.status in ("submitted", "partially_filled") and isinstance(broker, MockBroker)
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
                confirmed = broker.lookup_order(key)
                if confirmed is None:
                    raise ValueError("unconfirmed simulated cancellation")
                updated = observe(ledger, updated, confirmed)
    except Exception as exc:
        # Never reinterpret a failed lookup, conflicting ID or lost response as zero fill.
        with ledger:
            if isinstance(exc, swing_risk.Breach):
                _halt(ledger, str(exc))
            record(ledger, "swing_order_unresolved", **asdict(intent), reason=type(exc).__name__)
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
           intent: Intent, order: Order, preflight: Callable[[], None]) -> Intent:
    try:
        if not isinstance(broker, MockBroker):
            raise ValueError("only injected mock brokers may submit")
        flush(ledger, journal)
        preflight()
        check_stop(ledger)
    except Exception:
        # Only this synchronous pre-dispatch failure proves no broker call occurred.
        # A process crash, including one just before the call, stays unknown.
        with ledger:
            ledger.execute("DELETE FROM swing_orders WHERE client_order_id = ? AND status = 'unknown'",
                           (intent.client_order_id,))
            record(ledger, "swing_order_not_sent", **asdict(replace(intent, status="not_sent")))
        raise
    return _receipt(ledger, broker, journal, intent,
                    lambda: broker.submit_order(order, intent.client_order_id))


def is_terminal(status: str) -> bool:
    return status in _TERMINAL
