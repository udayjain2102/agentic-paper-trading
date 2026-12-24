"""End-to-end, no-network drills for a dedicated cash account and an independent paper tape."""
from dataclasses import replace
from datetime import date, datetime, timedelta
from fractions import Fraction
import itertools
import json
from pathlib import Path
import sqlite3

import pytest

from rhagent import swing_risk, swing_trade
from rhagent.broker import Execution, MockBroker
from rhagent.guardrails import Limits


STATEMENTS = itertools.count()


def prices(symbol="AAA", *, open_px=100, close_px=100, second=100):
    swing_risk.OPENS.mkdir(parents=True, exist_ok=True)
    (swing_risk.OPENS / f"{symbol}.csv").write_text(
        f"date,open\n2026-12-09,100\n2026-12-10,{open_px}\n2026-12-11,100\n2026-12-14,100\n")
    path = Path("data") / f"{symbol}.csv"
    path.write_text("date,open,high,low,close,volume\n"
                    "2026-12-09,100,105,95,100,10000\n"
                    f"2026-12-10,{open_px},105,{min(95, open_px, close_px)},{close_px},10000\n"
                    f"2026-12-11,100,105,95,{second},10000\n"
                    "2026-12-14,100,105,95,100,10000\n")


class Statement(MockBroker):
    """Modify one receipt, then return that exact statement on later lookups."""

    def __init__(self, **kwargs):
        super().__init__(buying_power_usd=2500, fill_session="2026-12-10",
                         quotes={"AAA": 100, "BBB": 100}, **kwargs)
        self.report = {}
        self.clock = lambda: (datetime.fromisoformat(f"{self.fill_session}T15:00+00:00")
                              + timedelta(microseconds=next(STATEMENTS)))

    def submit_order(self, order, client_order_id):
        result = super().submit_order(order, client_order_id)
        result = replace(result, **self.report)
        self._orders[client_order_id] = result
        return result

    def post(self, value=50, quote=100, cash=2450):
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
    (record / "returns.csv").write_text("date,net\n2026-12-08,0\n2026-12-09,0\n2026-12-10,0\n")

    def session_after(day):
        candidate = date(2026, 12, day) + timedelta(days=1)
        while candidate.weekday() >= 5:
            candidate += timedelta(days=1)
        return datetime.fromisoformat(f"{candidate.isoformat()}T10:00:00-05:00")

    def attempt(broker, day=9, targets=None, log="orders.jsonl", order_limit=2, size=50, minimum=5.0):
        broker.fill_session = session_after(day).date().isoformat()
        monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
        monkeypatch.setattr(swing_trade, "_now", lambda: session_after(day))
        return swing_trade._run_swing(
            Path(log), limits=Limits(size, 2 * size, 2, order_limit, 200),
            targets=targets if targets is not None else {"AAA": 1}, eval_dir=record,
            managed={"AAA", "BBB", "CCC"}, decision_date=f"2026-12-{day:02d}",
            min_trade_usd=minimum, revalidate=lambda: None)
    return attempt


def events():
    return [json.loads(line) for line in Path("orders.jsonl").read_text().splitlines()]


def test_external_open_order_prevents_first_intent(run):
    broker = Statement()
    broker.open_order_ids.add("manual-order")
    assert run(broker) != 0 and not broker.placed


@pytest.mark.parametrize("quantity,sold", [(0.5, True), (0.5000000000000001, False), (0.500000001, False)])
def test_an_exit_sells_exactly_the_holding(run, quantity, sold):
    broker = Statement(positions={"AAA": 50}, total_position_value_usd=50)
    broker.report["executions"] = (Execution("exit", "2026-12-10", quantity, 100),)
    assert (run(broker, targets={"AAA": 0}) == 0) == sold
    order, = broker.placed
    assert (order.side, order.quantity) == ("sell", 0.5)
    if sold:
        broker.post(value=0, cash=2550)
        assert run(broker, 10, {}) == 0


@pytest.mark.parametrize("limit", [1, 2])
def test_repricing_a_holding_does_not_stop_an_order_for_it(run, limit):
    class Repriced(Statement):
        def submit_order(self, order, client_order_id):
            receipt = super().submit_order(order, client_order_id)
            self._quotes["BBB"] = 90
            self._positions["BBB"] = self._deployed = 9
            return receipt

    prices("BBB", open_px=90)
    broker = Repriced(positions={"BBB": 10}, total_position_value_usd=10)
    assert run(broker, targets={"AAA": 1, "BBB": 1}, order_limit=limit) == 0
    assert [o.symbol for o in broker.placed] == ["AAA", "BBB"][:limit]


@pytest.mark.parametrize("price", [99, 101])
def test_a_sale_is_sized_in_shares_and_revalued_before_dispatch(run, price):
    class Moving(Statement):
        """The mark moves between planning and the last check. The shares do not."""

        def get_swing_account(self):
            result = super().get_swing_account()
            self._quotes["AAA"], self._positions["AAA"], self._deployed = price, price / 2, price / 2
            return result

    prices(open_px=price)
    broker = Moving(positions={"AAA": 50}, total_position_value_usd=50)
    assert run(broker, targets={"AAA": 0}) == 0
    order, = broker.placed
    assert order.quantity == .5 and order.notional_usd == price / 2
    receipt, = broker._orders.values()
    assert (receipt.filled_quantity, receipt.requested_notional_usd) == (.5, None)


class Changing(Statement):
    """Apply a change from the nth account read: 1 plans, 2 starts an order, 3 is the last check."""

    def __init__(self, read, change, **kwargs):
        super().__init__(**kwargs)
        self.reads, self.read, self.change = 0, read, change

    def get_swing_account(self):
        self.reads += 1
        if self.reads >= self.read:
            self.change(self)
        account = super().get_swing_account()
        return replace(account, available_shares=getattr(self, "free", None) or account.available_shares)


@pytest.mark.parametrize("read", [1, 2, 3])
def test_shares_that_cannot_be_sold_stop_the_batch(run, read):
    broker = Changing(read, lambda b: setattr(b, "free", {"AAA": .4}),
                      positions={"AAA": 50}, total_position_value_usd=50)
    assert run(broker, targets={"AAA": 0, "BBB": 1}) != 0 and not broker.placed


def test_the_last_check_uses_fresh_prices(run):
    def reprice(symbol, price):
        def change(broker):
            broker._quotes[symbol] = price
            broker._positions[symbol] = broker._deployed = price / 2
        return change

    # A rise in another holding leaves no room for the purchase.
    broker = Changing(3, reprice("BBB", 120), positions={"BBB": 50}, total_position_value_usd=50)
    assert run(broker, targets={"AAA": 1, "BBB": 1}) != 0 and not broker.placed


def test_a_fall_just_before_dispatch_does_not_stop_an_exit(run):
    def fall(broker):
        broker._quotes["AAA"], broker._positions["AAA"], broker._deployed = 99, 49.5, 49.5

    prices(open_px=99)
    broker = Changing(3, fall, positions={"AAA": 50}, total_position_value_usd=50)
    assert run(broker, targets={"AAA": 0}) == 0
    assert [o.quantity for o in broker.placed] == [.5]


def test_a_sale_above_its_planned_value_is_not_an_overspend(run):
    prices(open_px=101)
    broker = Statement(positions={"AAA": 50}, total_position_value_usd=50)
    broker.report["executions"] = (Execution("exit", "2026-12-10", .5, 101),)
    assert run(broker, targets={"AAA": 0}) == 0


@pytest.mark.parametrize("change", [{"order_quantity": .4}, {"conversion_price_usd": 100}])
def test_a_sale_receipt_must_match_the_shares_asked_for(run, change):
    broker = Statement(positions={"AAA": 50}, total_position_value_usd=50)
    broker.report = change
    assert run(broker, targets={"AAA": 0}) != 0
    assert events()[-1]["reason"].startswith("invalid status")


def test_sale_proceeds_and_fees_cannot_fund_the_next_purchase(run):
    class Settling(Statement):
        def submit_order(self, order, client_order_id):
            fee = .2 if order.side == "buy" else 0.0
            self.report["executions"] = (Execution(order.symbol, "2026-12-10", .5, 100, fee),)
            receipt = super().submit_order(order, client_order_id)
            if order.side == "sell":
                self._positions, self._deployed = {}, 0
                self._buying_power += 50
            return receipt

    prices("CCC")
    broker = Settling(positions={"AAA": 50}, total_position_value_usd=50)
    broker._buying_power, broker._quotes["CCC"] = 55.1, 100  # $4.90 is left after the fee
    assert run(broker, targets={"AAA": 0, "BBB": 1, "CCC": 1}, order_limit=3) == 0
    assert [(o.side, o.symbol) for o in broker.placed] == [("sell", "AAA"), ("buy", "BBB")]
    assert "buying power" in events()[-1]["reason"]


@pytest.mark.parametrize("cash,amounts", [
    (50.24, [49.99]), (50.25, [50]), (5.025, [5]), (5.0249999999999995, []),
])
def test_a_purchase_leaves_cash_for_its_highest_allowed_cost(run, cash, amounts):
    broker = Statement()
    broker._buying_power = cash
    assert run(broker) == 0
    assert [o.notional_usd for o in broker.placed] == amounts


def test_a_second_purchase_shrinks_to_the_cash_that_is_left(run):
    broker = Statement()
    broker._buying_power = 100
    assert run(broker, targets={"AAA": 1, "BBB": 1}) == 0
    assert [o.notional_usd for o in broker.placed] == [50, 49.74]


def test_a_restart_shrinks_a_purchase_next_to_a_pending_one(run):
    broker = Statement()
    broker._buying_power = 100
    assert run(broker) == 0 and run(broker, targets={"BBB": 1}) == 0
    assert [(o.symbol, o.notional_usd) for o in broker.placed] == [("AAA", 50), ("BBB", 49.74)]


@pytest.mark.parametrize("restart", [True, False])
@pytest.mark.parametrize("reported,amount", [(50.25, 49.99), (50.2465, 49.99), (50.2395, 49.98)])
def test_a_rounded_statement_adds_no_cash(run, reported, amount, restart):
    class Rounding(Statement):
        def submit_order(self, order, client_order_id):
            if order.symbol == "BBB":
                self.report = {}
            receipt = super().submit_order(order, client_order_id)
            if order.symbol == "AAA":
                self.post(cash=reported)  # exactly 50.2465 is left
            return receipt

    broker = Rounding()
    broker._buying_power = 100.49
    broker.report["executions"] = (Execution("entry", "2026-12-10", .5, 100, .2435),)
    assert not restart or run(broker) == 0
    assert run(broker, targets={"AAA": 1, "BBB": 1}) == 0
    assert [o.notional_usd for o in broker.placed] == [50, amount]


def test_a_reflected_sale_cannot_replace_the_cash_of_a_pending_purchase(run):
    class Settling(Statement):
        def submit_order(self, order, client_order_id):
            receipt = super().submit_order(order, client_order_id)
            if order.side == "sell":
                self._positions, self._deployed = {}, 0
                self._buying_power += 20
            return receipt

    prices("CCC")
    broker = Settling(positions={"CCC": 20}, total_position_value_usd=20)
    broker._buying_power, broker._quotes["CCC"] = 60, 100
    assert run(broker) == 0
    assert run(broker, targets={"AAA": 1, "BBB": 1, "CCC": 0}, order_limit=3) == 0
    assert [(o.symbol, o.side, o.notional_usd) for o in broker.placed] == [
        ("AAA", "buy", 50), ("CCC", "sell", 20), ("BBB", "buy", 9.94)]


def test_a_sale_is_not_limited_by_cash(run):
    broker = Statement(positions={"AAA": 50}, total_position_value_usd=50)
    broker._buying_power = 10
    assert run(broker, targets={"AAA": 0}) == 0
    assert [(o.quantity, o.notional_usd) for o in broker.placed] == [(.5, 50)]


def test_a_trim_uses_the_exact_share_of_the_portfolio(run):
    # A third of $100 out of a $40 holding of 0.3 shares is exactly 0.05 shares.
    broker = Statement(positions={"AAA": 40}, total_position_value_usd=40)
    broker._buying_power, broker._quotes["AAA"] = 0, 400 / 3
    prices("CCC")
    run(broker, targets={"AAA": 1, "BBB": 1, "CCC": 1})
    assert broker.placed[0].quantity == .05


@pytest.mark.parametrize("fee,halt", [(.25, False), (.26, True)])
def test_the_highest_allowed_cost_includes_fees(run, fee, halt):
    broker = Statement()
    broker.report["executions"] = (Execution("entry", "2026-12-10", .5, 100, fee),)
    assert (run(broker) != 0) == halt
    assert any("purchase cost" in e.get("reason", "") for e in events()) == halt


def test_executions_beyond_the_holding_halt(run):
    db = sqlite3.connect(":memory:")
    with pytest.raises(swing_risk.Breach, match="exceed the holding"):
        swing_risk._performance(db, "2026-12-09", "2026-12-10", Path("journal/forward/mean_reversion_real"), Path("data"),
                                {"AAA": 1}, {"2026-12-10": [("AAA", -2, 100, 0)]})


def test_changed_shares_stop_an_order_that_a_changed_price_does_not(run):
    class Growing(Statement):
        def get_swing_account(self):
            result = super().get_swing_account()
            self._positions["AAA"] = self._deployed = 60
            return result

    broker = Growing(positions={"AAA": 50}, total_position_value_usd=50)
    assert run(broker, targets={"AAA": 0}) != 0 and not broker.placed


def test_a_dollar_order_completes_in_shares_at_its_real_cost(run):
    """$50 converts to 1.50015 shares at $33.33 and fills one cent higher."""
    broker = Statement()
    broker._quotes["AAA"] = 33.33
    prices(open_px=33.33, close_px=33.34)
    broker.report["executions"] = (Execution("entry", "2026-12-10", 1.50015, 33.34),)
    assert run(broker) == 0
    receipt = [e for e in events() if e["event"] == "swing_order_status"][-1]
    assert (receipt["status"], receipt["filled_quantity"], receipt["order_quantity"]) == ("filled", 1.50015, 1.50015)
    assert receipt["filled_notional_usd"] == pytest.approx(50.015001)
    broker.report = {}
    broker.post(value=1.50015 * 33.34, quote=33.34, cash=2500 - 50.02)
    assert run(broker, targets={"BBB": 1}) == 0  # $50.02 is held, so another $50 passes the $100 limit
    assert [o.symbol for o in broker.placed] == ["AAA"] and "100.00" in events()[-1]["reason"]


@pytest.mark.parametrize("change", [
    {"order_quantity": None}, {"conversion_price_usd": None}, {"order_quantity": 0.0},
    {"conversion_price_usd": 0.0}, {"conversion_price_usd": float("nan")}, {"conversion_price_usd": True},
    {"order_quantity": .500001},
])
@pytest.mark.parametrize("late", [False, True])
def test_unproven_or_changed_conversion_blocks_without_halting(run, change, late):
    broker = Statement()
    if not late:
        broker.report = change
    assert (run(broker) != 0) == (not late)
    assert late or events()[-1]["reason"].startswith("invalid status")
    key, = broker._orders
    good = replace(broker._orders[key], order_quantity=.5, conversion_price_usd=100)
    broker.report = {}
    broker._orders[key] = replace(good, **change)
    assert run(broker, targets={"BBB": 1}) != 0 and len(broker.placed) == 1
    broker._orders[key] = good
    assert run(broker, targets={"BBB": 1}) == 0 and len(broker.placed) == 2
    assert not any(e["event"] == "swing_risk_halted" for e in events())


def test_a_pinned_conversion_cannot_be_replaced_by_another_valid_one(run):
    broker = Statement()
    assert run(broker) == 0
    key, = broker._orders
    broker._orders[key] = replace(broker._orders[key], order_quantity=.625, conversion_price_usd=80)
    assert run(broker, targets={"BBB": 1}) != 0 and len(broker.placed) == 1


@pytest.mark.parametrize("rate,halt", [(99.6, False), (99, True)])
def test_a_low_conversion_price_cannot_overspend(run, rate, halt):
    """More shares than the money should buy, each at a fair price."""
    broker = Statement()
    shares = round(50 / rate, 6)
    broker.report = dict(order_quantity=shares, conversion_price_usd=rate, filled_quantity=shares,
                         executions=(Execution("entry", "2026-12-10", shares, 100),))
    assert (run(broker, targets={"AAA": 1, "BBB": 1}) != 0) == halt
    assert any("purchase cost" in e.get("reason", "") for e in events()) == halt
    # Even a tolerated overspend counts in full, so the second $50 no longer fits under $100.
    assert len(broker.placed) == 1


def test_an_exit_sells_a_remainder_below_the_minimum_trade():
    account = MockBroker(positions={"AAA": 1.25}, total_position_value_usd=1.25).get_account()
    assert swing_trade.plan_orders({"AAA": 0}, account, Limits(50, 100, 2, 2, 200)) == [("AAA", "sell", 1.25)]


def test_unbooked_purchase_reserves_its_fee_without_inflating_exposure(run):
    broker = Statement()
    broker._buying_power = 55.03  # the fee leaves a cent too little for the $5 minimum
    broker.report["executions"] = (Execution("entry", "2026-12-10", .5, 100, .01),)
    assert run(broker) == 0
    broker.report = {}
    assert run(broker, targets={"BBB": 1}) == 0
    assert [o.symbol for o in broker.placed] == ["AAA"]


@pytest.mark.parametrize("result", ["never_received", "response_lost", "late_fill"])
def test_cancel_is_attempted_once_and_only_a_lookup_confirms_the_result(run, result):
    class RacingCancel(Statement):
        attempts = 0

        def cancel_simulated(self, key, broker_id):
            self.attempts += 1
            if result == "late_fill":
                old = self._orders[key]
                late = Execution("c", "2026-12-10", .3, 100)
                self._orders[key] = replace(old, status="filled", filled_quantity=0.5,
                                            executions=old.executions + (late,))
                return
            if result == "response_lost":
                super().cancel_simulated(key, broker_id)
            raise TimeoutError("unconfirmed")

    broker = RacingCancel()
    broker.report = dict(status="partially_filled", filled_quantity=0.2, executions=(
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


@pytest.mark.parametrize("version", [3, 4])
def test_older_schema_versions_are_refused_without_rewrite(run, version):
    broker = Statement()
    assert run(broker) == 0
    path = Path("ledger/swing_orders.sqlite3")
    with sqlite3.connect(path) as db:
        db.execute(f"PRAGMA user_version = {version}")
    before = {p.name: p.read_bytes() for p in Path("ledger").iterdir()}
    assert run(broker, targets={"BBB": 1}) != 0 and len(broker.placed) == 1
    assert {p.name: p.read_bytes() for p in Path("ledger").iterdir()} == before
    with sqlite3.connect(path) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == version
        assert db.execute("SELECT count(*) FROM swing_orders").fetchone()[0] == 1
        assert db.execute("SELECT count(*) FROM swing_events").fetchone()[0] > 0
    assert run(broker, targets={"BBB": 1}) != 0  # lock binding still intact


@pytest.mark.parametrize("fault", ["overfill", "lost_partial", "claimed_zero"])
def test_impossible_amount_cannot_clear_on_a_later_zero_receipt(run, fault):
    broker = Statement()
    amount = {"overfill": 51, "lost_partial": 20, "claimed_zero": 0}[fault]
    execution = Execution("a", "2026-12-10", (amount or 20) / 100, 100)
    broker.report = dict(status="partially_filled" if fault == "lost_partial" else "filled",
                         filled_quantity=amount / 100, executions=(execution,))
    assert run(broker) != 0
    key, = broker._orders
    broker._orders[key] = replace(broker._orders[key], status="cancelled",
                                  filled_quantity=0.0, executions=())
    broker.report = {}
    assert run(broker, targets={"BBB": 1}) != 0
    assert len(broker.placed) == 1
    assert sum(e["event"] == "swing_risk_halted" for e in events()) == 1


@pytest.mark.parametrize("changed", [False, True])
def test_execution_is_pinned_while_waiting_for_the_open(run, changed):
    broker = Statement()
    (swing_risk.OPENS / "AAA.csv").unlink()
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
    broker = Statement(positions={"AAA": price / 2} if sell else {}, total_position_value_usd=price / 2 if sell else 0)
    broker._quotes["AAA"] = price if sell else 100
    if not sell:
        broker.report = dict(order_quantity=50 / price, conversion_price_usd=price, filled_quantity=50 / price,
                             executions=(Execution("entry", "2026-12-10", 50 / price, price),))
    assert (run(broker, targets={"AAA": 0 if sell else 1}) != 0) == halt
    assert len(broker.placed) == 1
    assert any(e["event"] == "swing_risk_halted" for e in events()) == halt


@pytest.mark.parametrize("price,sent", [(100.5, ["AAA", "BBB"]), (100.500001, ["BBB"])])
def test_a_purchase_already_past_the_limit_is_not_sent(run, price, sent):
    broker = Statement()
    broker._quotes["AAA"] = price
    assert run(broker, targets={"AAA": 1, "BBB": 1}) == 0
    assert [o.symbol for o in broker.placed] == sent
    assert not any(e["event"] == "swing_risk_halted" for e in events())


def test_an_order_without_a_price_does_not_hold_up_the_others(run):
    broker = Statement()
    broker._quotes["AAA"] = 0
    assert run(broker, targets={"AAA": 1, "BBB": 1}) == 0
    assert [o.symbol for o in broker.placed] == ["BBB"]
    assert next(e for e in events() if e["event"] == "order_rejected")["symbol"] == "AAA"


@pytest.mark.parametrize("during", ["halt", "close", None])
def test_nothing_read_for_the_order_comes_after_the_final_checks(run, monkeypatch, during):
    class Slow(Statement):
        def price(self, order):
            result = super().price(order)
            if during == "halt":
                Path("HALT").touch()
            elif during == "close":
                monkeypatch.setattr(swing_trade, "_now", lambda: datetime.fromisoformat("2026-12-10T16:00:00-05:00"))
            return result

        def submit_order(self, order, client_order_id):
            self._quotes, self.fill_session = {}, None  # a fill may need neither from now on
            return super().submit_order(order, client_order_id)

    broker = Slow()
    run(broker)
    assert len(broker.placed) == (during is None)
    assert [r.executions[0].price_usd for r in broker._orders.values()] == [100] * (during is None)


@pytest.mark.parametrize("time", ["2026-12-09T15:00+00:00", "2026-12-11T15:00+00:00", "2026-12-10T14:29+00:00",
                                  "2026-12-10T21:00+00:00", "2026-12-10T15:00", None, "text"])
def test_a_statement_from_another_session_starts_nothing(run, time):
    as_of = time if time in (None, "text") else datetime.fromisoformat(time)

    class Dated(Statement):
        def get_swing_account(self):
            return replace(super().get_swing_account(), as_of=as_of)

    broker = Dated()
    assert run(broker) != 0 and not broker.placed
    with sqlite3.connect("ledger/swing_orders.sqlite3") as db:
        assert not db.execute("SELECT * FROM swing_start").fetchall()


@pytest.mark.parametrize("stale", [True, False])
def test_an_old_statement_cannot_hide_a_loss_realized_today(run, stale):
    """Codex's sequence: the shares and cash after today's sale equal those before the first purchase."""
    class Remembering(Statement):
        old = None

        def get_swing_account(self):
            return self.old or super().get_swing_account()

    def post(shares, cash, loss=0.0):
        broker._positions = {s: q * broker._quotes[s] for s, q in shares.items()}
        broker._deployed, broker._buying_power, broker._realized_pnl = sum(broker._positions.values()), cash, loss

    broker = Remembering()
    first = replace(broker.get_swing_account(), as_of=datetime.fromisoformat("2026-12-10T15:00+00:00"))
    prices("CCC")
    assert run(broker, 9, {"AAA": 1, "BBB": 1}) == 0
    for symbol, column in (("BBB", 125), ("AAA", 75)):  # BBB rises on the 11th, AAA falls on the 14th
        path = swing_risk.OPENS / f"{symbol}.csv"
        day = "2026-12-11" if symbol == "BBB" else "2026-12-14"
        path.write_text(path.read_text().replace(f"{day},100", f"{day},{column}"))
    broker._quotes.update(BBB=125, CCC=100)
    post({"AAA": .5, "BBB": .5}, 2400)
    assert run(broker, 10, {"BBB": 0}) == 0
    broker._quotes["AAA"] = 75
    post({"AAA": .5}, 2462.5)
    assert run(broker, 11, {"AAA": 0}) == 0
    if stale:
        broker.old = first
    else:
        post({}, 2500, loss=-12.5)
    assert (run(broker, 11, {"CCC": 1}) == 0) != stale
    assert [o.symbol for o in broker.placed] == ["AAA", "BBB", "BBB", "AAA"] + ["CCC"] * (not stale)


@pytest.mark.parametrize("cash,sound", [(2449.94, True), (2449.935, True), (2449.915, False)])
def test_cash_booked_in_whole_cents_still_agrees(run, cash, sound):
    """Ten executions of $5.0025 each cost $50.025. Booked one by one, up to 5 cents can go missing."""
    broker = Statement()
    broker.report["executions"] = tuple(Execution(f"e{i}", "2026-12-10", .05, 100.05) for i in range(10))
    assert run(broker) == 0
    broker.post(cash=cash)
    assert (run(broker, 10, {}) == 0) == sound


@pytest.mark.parametrize("restart", [True, False])
def test_cents_lost_in_booking_a_pending_purchase_are_not_spent_again(run, restart):
    """Codex's sequence: ten lots cost $5.051 but book as $5.10, which leaves $4.98 of $10.08."""
    prices(open_px=50.5)
    broker = Statement()
    broker._buying_power, broker._quotes["AAA"] = 10.08, 50.5
    broker.report["executions"] = tuple(Execution(f"e{i}", "2026-12-10", .01, 50.51) for i in range(10))
    assert not restart or run(broker, size=5.05) == 0
    assert run(broker, targets={"AAA": 1, "BBB": 1}, size=5.05) == 0
    assert [(o.symbol, o.notional_usd) for o in broker.placed] == [("AAA", 5.05)]


@pytest.mark.parametrize("quote,sent", [(580_000, False), (550_000, True)])
def test_a_purchase_whose_shares_cost_too_much_is_refused(run, quote, sent):
    """Codex's case: $5 becomes nine millionths of a share, which cost $5.22 at $580,000."""
    prices(open_px=quote)
    broker = Statement()
    broker._quotes["AAA"] = quote
    assert run(broker, targets={"AAA": 1, "BBB": 1}, size=5) == 0
    assert [o.symbol for o in broker.placed] == ["AAA"] * sent + ["BBB"]
    assert [e["reason"] for e in events() if e["event"] == "order_rejected"] == [
        "The shares this buys cost more than 0.5% above the order."] * (not sent)


@pytest.mark.parametrize("change", [
    {"shares": .6}, {"shares": .4}, {"quantity": .6, "shares": .6}, {"notional_usd": 60}, {"symbol": "BBB"},
    {"side": "buy"}, {"price_usd": 0}, {"price_usd": float("nan")}, {"session": "2026-12-11"}, None])
def test_pricing_cannot_change_an_order(run, change):
    """Codex's case: a sale of .5 shares comes back from pricing as .6 shares."""
    class Wrong(Statement):
        def price(self, order):
            priced = super().price(order)
            return replace(priced, **change) if change else order  # None: a plain order, never priced

    broker = Wrong(positions={"AAA": 50}, total_position_value_usd=50)
    assert run(broker, targets={"AAA": 0}) == 0 and not broker.placed
    assert events()[-1]["reason"] == "the simulated price does not belong to this order"


INEXACT = 999999999999999744  # equals the float that is written as 999999999999999700


def test_a_price_that_no_receipt_could_repeat_is_refused(run):
    class Wrong(Statement):
        def price(self, order):
            return replace(super().price(order), price_usd=INEXACT, shares=50 / INEXACT)

    broker = Wrong()
    assert run(broker, targets={"AAA": 1}) == 0 and not broker.placed
    assert events()[-1]["reason"] == "broker number has no exact float"


@pytest.mark.parametrize("cash,value,shares,opens", [
    (0, 1e9, 1e9, True), (0, 1e9 + 1, 1e9 + 1, False), (0, 50, .5000001, False), (0, 50, .500001, True),
    (1e12 - 50, 50, .5, True), (1e12, 50, .5, False), (10**16 + 1, 50, .5, False)])
def test_a_ledger_opens_only_with_amounts_that_a_statement_can_write(run, cash, value, shares, opens):
    """Codex's cases: opening cash that SQLite would change, and holdings too large to grow by a millionth."""
    class Large(Statement):
        def get_swing_account(self):
            return replace(super().get_swing_account(), position_shares={"AAA": shares},
                           available_shares={"AAA": shares})

    prices(open_px=1, close_px=1)
    broker = Large(positions={"AAA": value}, total_position_value_usd=value)
    broker._buying_power, broker._quotes["AAA"] = cash, 1.0
    assert (run(broker, targets={"AAA": 0}) == 0) == opens
    assert len(broker.placed) == opens


@pytest.mark.parametrize("held,sent", [(999_999_995, True), (999_999_996, False)])
def test_a_purchase_leaves_a_holding_that_a_statement_can_write(run, held, sent):
    """Codex's sequence: a float can write 10 billion shares, but not 3.333333 more."""
    prices(open_px=1, close_px=1)
    broker = Statement(positions={"AAA": held}, total_position_value_usd=held)
    broker._quotes["AAA"] = 1.0
    assert run(broker, targets={"AAA": 1}, size=(held + 5) / 2) == 0
    assert len(broker.placed) == sent
    if not sent:
        assert events()[-1]["reason"] == "Order would leave a holding that a statement may not write exactly."


def test_a_purchase_cannot_be_priced_into_other_shares(run):
    class Wrong(Statement):
        def price(self, order):
            priced = super().price(order)
            return replace(priced, shares=priced.shares + 1e-6) if order.symbol == "AAA" else priced

    broker = Wrong()
    assert run(broker, targets={"AAA": 1, "BBB": 1}) == 0
    assert [o.symbol for o in broker.placed] == ["BBB"]


def test_a_price_with_a_boolean_amount_stops_only_its_own_order(run):
    """Codex's case: True equals a $1 purchase, but it is no amount of money."""
    class Wrong(Statement):
        def price(self, order):
            priced = super().price(order)
            return replace(priced, notional_usd=True) if order.symbol == "AAA" else priced

    broker = Wrong()
    assert run(broker, targets={"AAA": 1, "BBB": 1}, size=1, minimum=1.0) == 0
    assert [o.symbol for o in broker.placed] == ["BBB"]
    assert [e["reason"] for e in events() if e["event"] == "order_rejected"] == [
        "the simulated price does not belong to this order"]


def test_cents_that_take_cash_below_zero_do_not_trap_the_position(run):
    """Codex's sequence: $5.08 less ten lots booked at $0.51 leaves -$0.02."""
    prices(open_px=50.5, close_px=50.5)
    broker = Statement()
    broker._buying_power, broker._quotes["AAA"] = 5.08, 50.5
    broker.report["executions"] = tuple(Execution(f"e{i}", "2026-12-10", .01, 50.51) for i in range(10))
    assert run(broker, size=5.05) == 0
    broker.report = {}
    broker.post(value=5.05, quote=50.5, cash=-.02)
    path = swing_risk.OPENS / "AAA.csv"
    path.write_text(path.read_text().replace("2026-12-11,100", "2026-12-11,50.5"))
    assert run(broker, 10, {"AAA": 1, "BBB": 1}, size=5.05) == 0  # no purchase
    assert run(broker, 10, {"AAA": 0}, size=5.05) == 0
    assert [(o.symbol, o.side) for o in broker.placed] == [("AAA", "buy"), ("AAA", "sell")]


def test_a_ledger_cannot_start_below_zero(run):
    broker = Statement(positions={"AAA": 50}, total_position_value_usd=50)
    broker._buying_power = -.02
    assert run(broker, targets={"AAA": 0}) != 0 and not broker.placed


@pytest.mark.parametrize("quote,sent", [(30, False), (60, True)])
def test_rounded_shares_cannot_pass_the_exposure_cap(run, quote, sent):
    """Codex's case: $50 at $30 is 1.666667 shares, worth $50.00001. At $60 they are worth $49.99998."""
    prices(open_px=quote)
    broker = Statement(positions={"BBB": 50}, total_position_value_usd=50)
    broker._quotes["AAA"] = quote
    assert run(broker, targets={"AAA": 1, "BBB": 1}) == 0
    assert len(broker.placed) == sent


@pytest.mark.parametrize("price,sent", [(100.5, False), (100, True), (98, False)])
def test_a_purchase_price_also_values_the_shares_already_held(run, price, sent):
    """Codex's case: .5 shares marked at $100, then $50 more at $100.50, are worth $100.249956.

    At $98 the new shares count at the account's $100, or $51.0204, so a lower price makes no room.
    """
    class Moved(Statement):
        def price(self, order):
            self._quotes["AAA"], before = price, self._quotes["AAA"]
            try:
                return super().price(order)
            finally:
                self._quotes["AAA"] = before

    broker = Moved(positions={"AAA": 50}, total_position_value_usd=50)
    assert run(broker, targets={"AAA": 1}) == 0
    assert len(broker.placed) == sent


@pytest.mark.parametrize("mark,sent", [(100, False), (98, True)])
def test_a_mark_that_rises_after_pricing_also_values_the_new_shares(run, mark, sent):
    """Codex's case: .510204 shares bought at $98 join .5 shares that are now marked at $100."""
    class Rising(Statement):
        def price(self, order):
            priced = super().price(order)
            self.post(value=mark / 2, quote=mark, cash=self._buying_power)
            return priced

    broker = Rising(positions={"AAA": 49}, total_position_value_usd=49)
    broker._quotes["AAA"] = 98
    assert (run(broker, targets={"AAA": 1}) == 0) == sent
    assert len(broker.placed) == sent


def test_a_new_process_can_retry_a_rejected_price(run):
    """Codex's case: the first process already used a later statement than its opening one."""
    first = Statement()
    first.price = lambda order: replace(MockBroker.price(first, order), shares=1.0)
    assert run(first) == 0 and not first.placed
    second = Statement()
    assert run(second) == 0 and len(second.placed) == 1


@pytest.mark.parametrize("steps,accepted", [(-1, False), (0, True), (1, True), (2, False)])
def test_cash_too_large_for_cents_still_reconciles(run, steps, accepted):
    """Codex's case: no float lies within a cent of the $500,000,000,000,000.02 this exit leaves."""
    rows = [("2026-12-09", 999), ("2026-12-10", 500_000), ("2026-12-11", 500_000)]
    Path("data/AAA.csv").write_text("date,open,high,low,close,volume\n"
                                    + "".join(f"{day},{p},{p},{p},{p},1\n" for day, p in rows))
    (swing_risk.OPENS / "AAA.csv").write_text("date,open\n" + "".join(f"{day},{p}\n" for day, p in rows))
    broker = Statement()
    broker.post(value=999e9, quote=999, cash=.02)
    assert run(broker, 9, {}) == 0
    broker.post(value=5e14, quote=500_000, cash=.02)
    assert run(broker, 10, {"AAA": 0}) == 0 and len(broker.placed) == 1
    broker.post(value=0, cash=5e14 + steps / 16)
    assert (run(broker, 11, {}) == 0) == accepted


def test_an_exposure_too_large_for_a_float_stops_the_run(run, capsys):
    class Absurd(Statement):
        def get_quote(self, symbol):
            return 1.7e308 if self.placed else 25

    prices(open_px=25, close_px=25)
    broker = Absurd()
    assert run(broker, targets={"AAA": 1, "BBB": 1}) == 1 and len(broker.placed) == 1
    assert "Trading blocked" in capsys.readouterr().err


@pytest.mark.parametrize("price,sent", [(100, True), (100.5, False)])
def test_a_price_that_recovers_is_not_counted_twice(run, price, sent):
    """Codex's case: .5 shares opened at $50, fell to $40 and are worth $50 again at the purchase price."""
    class Fallen(Statement):
        reads = 0

        def get_quote(self, symbol):
            return 80 if self.reads > 1 and self.reading else price if self.reads > 1 else 100

        def get_swing_account(self):
            self.reads, self.reading = self.reads + 1, True
            if self.reads > 1:
                self._positions["AAA"] = self._deployed = 40
            try:
                return super().get_swing_account()
            finally:
                self.reading = False

    broker = Fallen(positions={"AAA": 50}, total_position_value_usd=50)
    assert run(broker, targets={"AAA": 1}) == 0
    assert len(broker.placed) == sent


@pytest.mark.parametrize("mark,quote,sent", [(120, 100, 1), (100, 120, 1), (100, 100, 2)])
def test_a_pending_purchase_counts_at_the_higher_of_mark_and_quote(run, mark, quote, sent):
    """.25 shares held and .25 bought are worth $60 at $120, which leaves no room for $50 of BBB."""
    class Moved(Statement):
        reading = False

        def get_quote(self, symbol):
            if symbol == "AAA" and self.placed:
                return mark if self.reading else quote
            return super().get_quote(symbol)

        def get_swing_account(self):
            if self.placed:
                self._positions["AAA"] = self._deployed = mark / 4
            self.reading = True
            try:
                return super().get_swing_account()
            finally:
                self.reading = False

    broker = Moved(positions={"AAA": 25}, total_position_value_usd=25)
    assert run(broker, targets={"AAA": 1, "BBB": 1}) == 0
    assert len(broker.placed) == sent


@pytest.mark.parametrize("side", ["buy", "sell"])
def test_an_open_that_arrives_during_the_last_check_still_refuses_a_purchase(run, side):
    path = swing_risk.OPENS / "AAA.csv"
    text = path.read_text()
    path.unlink()
    held = dict(positions={"AAA": 50.5}, total_position_value_usd=50.5) if side == "sell" else {}
    broker = Changing(3, lambda b: path.write_text(text), **held)
    broker._quotes["AAA"] = 101
    assert (run(broker, targets={"AAA": int(side == "buy")}) == 0) == (side == "sell")
    assert len(broker.placed) == (side == "sell")
    if side == "buy":
        assert events()[-1]["event"] == "swing_order_not_sent"
        assert run(broker, targets={"BBB": 1}) == 0  # nothing halted and nothing is left behind


@pytest.mark.parametrize("status", ["partially_filled", "cancelled", "filled"])
def test_one_bad_execution_cannot_hide_in_a_good_average_or_a_restart(run, status):
    broker = Statement()
    fills = (Execution("a", "2026-12-10", .1, 101), Execution("b", "2026-12-10", .1, 99))
    if status == "filled":
        fills += (Execution("c", "2026-12-10", .3, 100),)
    broker.report = dict(executions=fills, status=status,
                         filled_quantity=.5 if status == "filled" else .2)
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
                                   "session", "no_open", "bad_open"])
def test_incomplete_or_contradictory_execution_evidence_blocks_next_ticket(run, error):
    broker = Statement()
    f = Execution("a", "2026-12-10", .5, 100)
    cases = {"absent": (), "duplicate": (replace(f, quantity=.25),) * 2,
             "quantity": (replace(f, quantity=.49),), "price": (replace(f, price_usd=float("nan")),),
             "negative_fee": (replace(f, fee_usd=-.01),),
             "session": (replace(f, session="2026-12-11"),)}
    if error == "no_open":
        (swing_risk.OPENS / "AAA.csv").unlink()
    elif error == "bad_open":
        path = swing_risk.OPENS / "AAA.csv"
        path.write_text(path.read_text().replace("2026-12-09,100", "2026-12-09,-1"))
    else:
        broker.report["executions"] = cases[error]
    for _ in range(2):
        assert run(broker, targets={"AAA": 1, "BBB": 1}) != 0
    assert len(broker.placed) == 1
    assert not any(e["event"] == "swing_order_status" for e in events())


def test_canceled_partial_sale_must_reconcile_the_remaining_shares_and_cash(run):
    broker = Statement(positions={"AAA": 50}, total_position_value_usd=50)
    broker.report = dict(status="partially_filled", filled_quantity=0.4,
                         executions=(Execution("sale", "2026-12-10", .4, 100),))
    targets = {"AAA": 0, "BBB": 1}
    assert run(broker, targets=targets) != 0
    key, = broker._orders
    broker._orders[key] = replace(broker._orders[key], status="cancelled")
    broker.report = {}
    assert run(broker, targets=targets) == 0
    assert len(broker.placed) == 1
    broker.post(value=0, cash=2540)
    assert run(broker, targets=targets) != 0
    broker.post(value=10, cash=2540)
    assert run(broker, targets=targets) == 0
    assert [o.side for o in broker.placed] == ["sell", "buy"]


@pytest.mark.parametrize(("close", "fee", "halt"), [
    (99, 0, False), (98.99, 0, True), (99.4, .2, False), (99.4, .21, True),
])
def test_net_return_uses_deployed_capital_including_fees_not_idle_cash(run, close, fee, halt):
    broker = Statement()
    prices(close_px=close)
    broker.report["executions"] = (Execution("entry", "2026-12-10", .5, 100, fee),)
    assert run(broker) == 0
    broker.post(value=close * .5, quote=close, cash=2450-fee)
    broker.report = {}
    assert (run(broker, 10, {"BBB": 1}) != 0) == halt
    assert len(broker.placed) == (1 if halt else 2)
    assert any("underperformance" in e.get("reason", "") for e in events()) == halt


def test_returns_compound_over_all_paired_sessions_without_double_counting(run):
    broker = Statement()
    path = Path("journal/forward/mean_reversion_real/returns.csv")
    path.write_text("date,net\n2026-12-08,0\n2026-12-09,0.005\n2026-12-10,0.005\n")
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


@pytest.mark.parametrize("first,corrected,halt", [
    (100, 100.01, False), (100, 99.99, False), (105, 98, True), (98.99, 100, True)])
def test_a_corrected_close_is_measured_again(run, first, corrected, halt):
    """A gain seen only through a wrong close must not outlive its correction. A stop does."""
    broker = Statement()
    prices(close_px=first)
    assert run(broker) == 0
    broker.post()
    assert (run(broker, 10, {}) != 0) == (first == 98.99)
    prices(close_px=corrected, second=corrected)
    assert (run(broker, 11, {}) != 0) == halt
    with sqlite3.connect("ledger/swing_orders.sqlite3") as db:
        rows = [Fraction(r[0]) for r in db.execute("SELECT pnl FROM swing_days ORDER BY day")]
    assert not rows or rows[0] == (Fraction(str(first)) - 100) / 2  # the first measurement stays on file


@pytest.mark.parametrize("fault", ["missing_paper", "missing_close", "vanished_fill",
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
    elif fault == "vanished_fill":
        # The reflected fill disappears from the account: it was already
        # recorded, so it can never be pending again and the run blocks.
        broker.post(value=0, cash=2500)
    elif fault == "restated":
        paper.write_text("date,net\n2026-12-09,0.001\n2026-12-10,0\n")
    elif fault == "changed_open":
        prices(open_px=100.1)
    elif fault == "changed_execution":
        key, = broker._orders
        row = broker._orders[key]
        broker._orders[key] = replace(row, executions=(replace(row.executions[0], fee_usd=.01),))
    assert run(broker, 9 if fault == "backdated" else 11, {"BBB": 1}) != 0
    assert len(broker.placed) == 1


@pytest.mark.parametrize("other", [5, 1e-15])
def test_a_falling_price_frees_no_room_for_the_next_purchase(run, other):
    class Falling(Statement):
        """The first purchase reaches the account at once, and its price drops."""

        def submit_order(self, order, client_order_id):
            receipt = super().submit_order(order, client_order_id)
            self._quotes["AAA"], self._positions["AAA"] = 80, 40
            self._deployed, self._buying_power = 40 + other, 2450
            return receipt

    broker = Falling(positions={"ZZZ": other}, total_position_value_usd=other)
    broker._quotes["ZZZ"] = other
    run(broker, targets={"AAA": 1, "BBB": 1})
    assert [o.symbol for o in broker.placed] == ["AAA"]
    # The other holding and both purchases together exceed the $100 cap, if only just.
    assert f"to ${100 + other:.2f}, over cap $100.00" in events()[-1]["reason"]


def test_a_sale_frees_no_room_for_a_purchase_in_the_same_batch(run):
    class Settling(Statement):
        def submit_order(self, order, client_order_id):
            receipt = super().submit_order(order, client_order_id)
            self._positions, self._deployed = {"ZZZ": 20}, 20
            self._buying_power += 50
            return receipt

    prices("CCC")
    broker = Settling(positions={"CCC": 50, "ZZZ": 20}, total_position_value_usd=70)
    broker._quotes.update(CCC=100, ZZZ=100)
    assert run(broker, targets={"AAA": 1, "CCC": 0}) == 0
    assert [o.side for o in broker.placed] == ["sell"]


@pytest.mark.parametrize("read", [lambda s: swing_risk._prices(s, Path("data")), swing_risk._opens])
def test_a_symbol_cannot_point_outside_its_folder(run, read):
    with pytest.raises(ValueError, match="symbol"):
        read("../data/AAA")


@pytest.mark.parametrize("paper,halt", [(.001, False), (.0101, True), (-.02, False)])
def test_an_idle_day_earns_nothing_and_still_counts(run, paper, halt):
    Path("journal/forward/mean_reversion_real/returns.csv").write_text(
        f"date,net\n2026-12-08,0\n2026-12-09,{paper}\n2026-12-10,0\n")
    broker = Statement()
    assert run(broker, 9, {}) == 0
    assert (run(broker, 10, {"AAA": 1}) != 0) == halt
    assert len(broker.placed) == (0 if halt else 1)


@pytest.mark.parametrize("scored", ["", "2026-12-07,0\n", "2026-12-09,0\n"])
def test_a_ledger_starts_only_after_a_scored_paper_day(run, scored):
    """The paper record never adds days before its first one, nor a day after a failed one."""
    returns = Path("journal/forward/mean_reversion_real/returns.csv")
    returns.write_text("date,net\n" + scored)
    broker = Statement()
    assert run(broker) != 0 and not broker.placed
    with sqlite3.connect("ledger/swing_orders.sqlite3") as db:
        assert not db.execute("SELECT * FROM swing_start").fetchall()
    returns.write_text("date,net\n2026-12-08,0\n")
    assert run(broker) == 0
