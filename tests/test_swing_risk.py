"""End-to-end, no-network drills for a dedicated cash account and an independent paper tape."""
from dataclasses import replace
from datetime import date
import json
from pathlib import Path
import sqlite3

import pytest

from rhagent import swing_trade
from rhagent.broker import Execution, MockBroker
from rhagent.guardrails import Limits


def prices(symbol="AAA", *, open_px=100, close_px=100, second=100):
    path = Path("data") / f"{symbol}.csv"
    path.write_text("date,open,high,low,close,volume\n"
                    "2026-12-09,100,105,95,100,10000\n"
                    f"2026-12-10,{open_px},105,95,{close_px},10000\n"
                    f"2026-12-11,100,105,95,{second},10000\n"
                    "2026-12-14,100,105,95,100,10000\n")


class Statement(MockBroker):
    """Modify one receipt, then return that exact statement on later lookups."""

    def __init__(self, **kwargs):
        super().__init__(buying_power_usd=2500, fill_session="2026-12-10",
                         quotes={"AAA": 100, "BBB": 100}, **kwargs)
        self.report = {}

    def submit_order(self, order, client_order_id):
        result = super().submit_order(order, client_order_id)
        result = replace(result, **self.report)
        self._orders[client_order_id] = result
        return result

    def post(self, value=50, quote=100, cash=2450):
        self.booked_order_ids.update(self._orders)
        self._positions = {"AAA": value} if value else {}
        self._deployed, self._quotes["AAA"], self._buying_power = value, quote, cash


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(swing_trade, "SWING_STATE", tmp_path / "ledger")
    monkeypatch.setattr(swing_trade, "ROOT", tmp_path)
    monkeypatch.setattr(swing_trade, "_confirmed_decision_day", date.fromisoformat)
    Path("data").mkdir()
    prices()
    prices("BBB")
    record = Path("journal/forward/mean_reversion_real")
    record.mkdir(parents=True)
    (record / "returns.csv").write_text("date,net\n2026-12-09,0\n2026-12-10,0\n")

    def attempt(broker, day=9, targets=None, log="orders.jsonl", order_limit=2):
        monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
        return swing_trade._run_swing(
            Path(log), limits=Limits(50, 100, 2, order_limit, 200),
            targets=targets if targets is not None else {"AAA": 1}, eval_dir=record,
            managed={"AAA", "BBB"}, decision_date=f"2026-12-{day:02d}",
            revalidate=lambda: None)
    return attempt


def events():
    return [json.loads(line) for line in Path("orders.jsonl").read_text().splitlines()]


def test_external_open_order_prevents_first_intent(run):
    broker = Statement()
    broker.open_order_ids.add("manual-order")
    assert run(broker) != 0 and not broker.placed


@pytest.mark.parametrize("quantity,halt", [(0.5000000000000001, False), (0.500000001, True)])
def test_fractional_exit_roundoff_is_distinct_from_an_oversell(run, quantity, halt):
    broker = Statement(positions={"AAA": 50}, total_position_value_usd=50)
    broker.report["executions"] = (Execution("exit", "2026-12-10", quantity, 100),)
    assert run(broker, targets={"AAA": 0}) == 0
    broker.post(value=0, cash=2550)
    assert (run(broker, 10, {}) != 0) == halt
    assert any("exceed the holding" in e.get("reason", "") for e in events()) == halt


@pytest.mark.parametrize("limit", [1, 2])
def test_repricing_another_holding_only_invalidates_an_eligible_order(run, limit):
    class Repriced(Statement):
        def submit_order(self, order, client_order_id):
            receipt = super().submit_order(order, client_order_id)
            self._quotes["BBB"] = 110
            self._positions["BBB"] = self._deployed = 11
            return receipt

    broker = Repriced(positions={"BBB": 10}, total_position_value_usd=10)
    assert (run(broker, targets={"AAA": 1, "BBB": 1}, order_limit=limit) != 0) == (limit == 2)
    assert [o.symbol for o in broker.placed] == ["AAA"]


def test_unbooked_purchase_reserves_its_fee_without_inflating_exposure(run):
    broker = Statement()
    broker._buying_power = 100
    broker.report["executions"] = (Execution("entry", "2026-12-10", .5, 100, .01),)
    assert run(broker) == 0
    broker.report = {}
    assert run(broker, targets={"BBB": 1}) == 0
    assert [o.symbol for o in broker.placed] == ["AAA"]
    assert "buying power" in events()[-1]["reason"]


@pytest.mark.parametrize("result", ["never_received", "response_lost", "late_fill"])
def test_cancel_is_attempted_once_and_only_a_lookup_confirms_the_result(run, result):
    class RacingCancel(Statement):
        attempts = 0

        def cancel_simulated(self, key, broker_id):
            self.attempts += 1
            if result == "late_fill":
                old = self._orders[key]
                late = Execution("c", "2026-12-10", .3, 100)
                self._orders[key] = replace(old, status="filled", filled_notional_usd=50,
                                            executions=old.executions + (late,))
                return
            if result == "response_lost":
                super().cancel_simulated(key, broker_id)
            raise TimeoutError("unconfirmed")

    broker = RacingCancel()
    broker.report = dict(status="partially_filled", filled_notional_usd=20, executions=(
        Execution("a", "2026-12-10", .1, 101), Execution("b", "2026-12-10", .1, 99)))
    assert run(broker) != 0
    if result != "late_fill":
        assert events()[-1]["event"] == "swing_order_unresolved"
    for _ in range(2):
        assert run(broker, targets={"BBB": 1}) != 0
    assert broker.attempts == 1 and len(broker.placed) == 1
    final = [e for e in events() if e["event"] == "swing_order_status"][-1]
    assert final["status"] == {"never_received": "partially_filled", "response_lost": "canceled",
                               "late_fill": "filled"}[result]
    assert final["filled_notional_usd"] == (50 if result == "late_fill" else 20)
    assert len(final["executions"]) == (3 if result == "late_fill" else 2)


def test_legacy_ledger_is_preserved_and_cannot_be_reinitialized(run):
    broker = Statement()
    assert run(broker) == 0
    path = "ledger/swing_orders.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA user_version = 2")
    assert run(broker, targets={"BBB": 1}) != 0 and len(broker.placed) == 1
    with sqlite3.connect(path) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 2
        assert db.execute("SELECT count(*) FROM swing_orders").fetchone()[0] == 1


@pytest.mark.parametrize("fault", ["overfill", "lost_partial", "claimed_zero"])
def test_impossible_amount_cannot_clear_on_a_later_zero_receipt(run, fault):
    broker = Statement()
    amount = {"overfill": 51, "lost_partial": 20, "claimed_zero": 0}[fault]
    execution = Execution("a", "2026-12-10", (amount or 20) / 100, 100)
    broker.report = dict(status="partially_filled" if fault == "lost_partial" else "filled",
                         filled_notional_usd=amount, executions=(execution,))
    assert run(broker) != 0
    key, = broker._orders
    broker._orders[key] = replace(broker._orders[key], status="canceled",
                                  filled_notional_usd=0, executions=())
    broker.report = {}
    assert run(broker, targets={"BBB": 1}) != 0
    assert len(broker.placed) == 1
    assert sum(e["event"] == "swing_risk_halted" for e in events()) == 1


@pytest.mark.parametrize("changed", [False, True])
def test_execution_is_pinned_while_waiting_for_the_open(run, changed):
    broker = Statement()
    Path("data/AAA.csv").unlink()
    assert run(broker) != 0
    key, = broker._orders
    with sqlite3.connect("ledger/swing_orders.sqlite3") as db:
        assert db.execute("SELECT execution_id FROM swing_fills").fetchone() == (
            broker._orders[key].executions[0].execution_id,)
    prices()
    if changed:
        old = broker._orders[key]
        broker._orders[key] = replace(old, executions=(replace(old.executions[0], fee_usd=.01),))
    assert (run(broker, targets={"BBB": 1}) != 0) == changed
    assert len(broker.placed) == (1 if changed else 2)
    if not changed:
        with sqlite3.connect("ledger/swing_orders.sqlite3") as db:
            assert db.execute("SELECT DISTINCT reference FROM swing_fills").fetchall() == [("100",)]


def test_return_stop_survives_a_failed_audit_export(run, monkeypatch):
    broker = Statement()
    prices(close_px=98)
    assert run(broker) == 0
    broker.post(value=49, quote=98)
    original = swing_trade.swing_orders.flush

    def broken_export(ledger, journal):
        if ledger.execute("SELECT halt FROM swing_owner").fetchone()[0]:
            raise OSError("export unavailable")
        original(ledger, journal)

    with monkeypatch.context() as env:
        env.setattr(swing_trade.swing_orders, "flush", broken_export)
        assert run(broker, 10, {"BBB": 1}) != 0
    with sqlite3.connect("ledger/swing_orders.sqlite3") as db:
        assert "underperformance" in db.execute("SELECT halt FROM swing_owner").fetchone()[0]
    prices()
    assert run(broker, 10, {"BBB": 1}) != 0
    assert len(broker.placed) == 1
    assert events()[-1]["event"] == "swing_risk_halted"


@pytest.mark.parametrize(("side", "price", "halt"), [
    ("buy", 100.5, False), ("buy", 100.500001, True), ("buy", 98, False),
    ("sell", 99.5, False), ("sell", 99.499999, True), ("sell", 102, False),
])
def test_signed_slippage_and_exact_boundary(run, side, price, halt):
    sell = side == "sell"
    broker = Statement(positions={"AAA": 50} if sell else {}, total_position_value_usd=50 if sell else 0)
    broker._quotes["AAA"] = price
    assert (run(broker, targets={"AAA": 0 if sell else 1}) != 0) == halt
    assert len(broker.placed) == 1
    assert any(e["event"] == "swing_risk_halted" for e in events()) == halt


@pytest.mark.parametrize("status", ["partially_filled", "canceled", "filled"])
def test_one_bad_execution_cannot_hide_in_a_good_average_or_a_restart(run, status):
    broker = Statement()
    fills = (Execution("a", "2026-12-10", .1, 101), Execution("b", "2026-12-10", .1, 99))
    if status == "filled":
        fills += (Execution("c", "2026-12-10", .3, 100),)
    broker.report = dict(executions=fills, status=status,
                         filled_notional_usd=50 if status == "filled" else 20)
    assert run(broker, targets={"AAA": 1, "BBB": 1}) != 0
    assert [o.symbol for o in broker.placed] == ["AAA"]
    assert any(e["event"] == "swing_risk_halted" for e in events())
    receipt = [e for e in events() if e["event"] == "swing_order_status"][-1]
    assert len(receipt["executions"]) == len(fills)
    assert receipt["status"] == ("filled" if status == "filled" else "canceled")
    assert sum(e["event"] == "swing_mock_cancel_requested" for e in events()) == int(status == "partially_filled")
    Path("orders.jsonl").unlink()
    broker.report = {}
    assert run(broker, targets={"BBB": 1}, log="different.jsonl") != 0
    assert len(broker.placed) == 1


@pytest.mark.parametrize("error", ["absent", "duplicate", "quantity", "price", "negative_fee",
                                   "session", "no_price", "zero_volume"])
def test_incomplete_or_contradictory_execution_evidence_blocks_next_ticket(run, error):
    broker = Statement()
    f = Execution("a", "2026-12-10", .5, 100)
    cases = {"absent": (), "duplicate": (replace(f, quantity=.25),) * 2,
             "quantity": (replace(f, quantity=.49),), "price": (replace(f, price_usd=float("nan")),),
             "negative_fee": (replace(f, fee_usd=-.01),),
             "session": (replace(f, session="2026-12-11"),)}
    if error == "no_price":
        Path("data/AAA.csv").unlink()
    elif error == "zero_volume":
        path = Path("data/AAA.csv")
        path.write_text(path.read_text().replace("10000", "0"))
    else:
        broker.report["executions"] = cases[error]
    for _ in range(2):
        assert run(broker, targets={"AAA": 1, "BBB": 1}) != 0
    assert len(broker.placed) == 1
    assert not any(e["event"] == "swing_order_status" for e in events())


def test_canceled_partial_sale_must_reconcile_the_remaining_shares_and_cash(run):
    broker = Statement(positions={"AAA": 50}, total_position_value_usd=50)
    broker.report = dict(status="partially_filled", filled_notional_usd=40,
                         executions=(Execution("sale", "2026-12-10", .4, 100),))
    targets = {"AAA": 0, "BBB": 1}
    assert run(broker, targets=targets) != 0
    key, = broker._orders
    broker._orders[key] = replace(broker._orders[key], status="canceled")
    broker.report = {}
    assert run(broker, targets=targets) == 0
    assert len(broker.placed) == 1
    broker.post(value=0, cash=2540)
    assert run(broker, targets=targets) != 0
    broker.post(value=10, cash=2540)
    assert run(broker, targets=targets) == 0
    assert [o.side for o in broker.placed] == ["sell", "buy"]


@pytest.mark.parametrize(("close", "fee", "halt"), [
    (99, 0, False), (98.99, 0, True), (100, .5, False), (100, .51, True),
])
def test_net_return_uses_deployed_capital_including_fees_not_idle_cash(run, close, fee, halt):
    broker = Statement()
    prices(close_px=close)
    broker.report["executions"] = (Execution("entry", "2026-12-10", .5, 100, fee),)
    assert run(broker) == 0
    broker.post(value=close * .5, quote=close, cash=2450-fee)
    broker.fill_session = "2026-12-11"
    broker.report = {}
    assert (run(broker, 10, {"BBB": 1}) != 0) == halt
    assert len(broker.placed) == (1 if halt else 2)
    assert any("underperformance" in e.get("reason", "") for e in events()) == halt


def test_returns_compound_over_all_paired_sessions_without_double_counting(run):
    broker = Statement()
    path = Path("journal/forward/mean_reversion_real/returns.csv")
    path.write_text("date,net\n2026-12-09,0.005\n2026-12-10,0.005\n")
    assert run(broker) == 0
    broker.post()
    for _ in range(2):
        assert run(broker, 10, {}) == 0
    # Each day and their arithmetic sum are within the limit, the compound gap is not.
    assert run(broker, 11, {"BBB": 1}) != 0
    assert len(broker.placed) == 1
    assert "underperformance" in events()[-1]["reason"]
    path.write_text("date,net\n2026-12-09,0\n2026-12-10,0\n")
    assert run(broker, 11, {"BBB": 1}) != 0
    with sqlite3.connect("ledger/swing_orders.sqlite3") as db:
        assert db.execute("SELECT count(*) FROM swing_days").fetchone()[0] == 2


@pytest.mark.parametrize("fault", ["missing_paper", "missing_close", "missing_booking",
                                  "backdated", "restated", "changed_open", "changed_execution"])
def test_history_cannot_be_shortened_or_rewritten(run, fault):
    broker = Statement()
    assert run(broker) == 0
    broker.post()
    assert run(broker, 10, {}) == 0
    paper = Path("journal/forward/mean_reversion_real/returns.csv")
    if fault == "missing_paper":
        paper.write_text("date,net\n2026-12-10,0\n")
    elif fault == "missing_close":
        Path("data/AAA.csv").unlink()
    elif fault == "missing_booking":
        broker.booked_order_ids.clear()
    elif fault == "restated":
        paper.write_text("date,net\n2026-12-09,0.001\n2026-12-10,0\n")
    elif fault == "changed_open":
        prices(open_px=100.1)
    elif fault == "changed_execution":
        key, = broker._orders
        row = broker._orders[key]
        broker._orders[key] = replace(row, executions=(replace(row.executions[0], fee_usd=.01),))
    broker.fill_session = "2026-12-14"
    assert run(broker, 9 if fault == "backdated" else 11, {"BBB": 1}) != 0
    assert len(broker.placed) == 1
