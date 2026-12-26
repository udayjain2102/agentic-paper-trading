import copy
import inspect
import itertools
import json
import random
import sqlite3
from dataclasses import replace
from datetime import date, datetime, timedelta
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from rhagent import config, strategies, swing_orders, swing_risk, swing_trade
from rhagent.broker import (BrokerIdentity, Execution, McpBroker,
                            MockBroker as BaseMockBroker, OrderSnapshot, SwingAccount)
from rhagent.guardrails import Account, Limits, Order
from rhagent.journal import Journal
from rhagent.swing_trade import latest_targets, plan_orders

LIMITS = Limits(per_trade_max_usd=250.0, total_deployed_max_usd=2000.0,
                max_new_positions_per_run=2, max_orders_per_run=5,
                daily_loss_limit_usd=200.0)


REAL_OPENS, REAL_PRICES = swing_risk._opens, swing_risk._prices
STATEMENTS = itertools.count()


class MockBroker(BaseMockBroker):
    """The simulated broker and the independent reference both start at $100."""

    def __init__(self, **kwargs):
        kwargs.setdefault("quotes", {"AAA": 100, "BBB": 100, "ZZZ": 100})
        kwargs.setdefault("fill_session", "2026-12-10")
        super().__init__(**kwargs)
        self.clock = lambda: (datetime.fromisoformat(f"{self.fill_session}T15:00+00:00")
                              + timedelta(microseconds=next(STATEMENTS)))


def acct(position_values=None, buying_power=10_000.0, deployed=0.0):
    pv = position_values or {}
    return Account(buying_power_usd=buying_power,
                   total_position_value_usd=deployed or sum(pv.values()),
                   positions=frozenset(pv),
                   realized_pnl_today_usd=0.0,
                   position_values=pv)


def write_pos(tmp_path, sym, rows):
    df = pd.DataFrame(rows, columns=["date", "pos", "status"])
    df.to_csv(tmp_path / f"pos_{sym}.csv", index=False)


def test_latest_targets_rejects_failed_tail_instead_of_falling_back(tmp_path):
    write_pos(tmp_path, "AAPL", [
        ("2026-11-10", 0.0, "ok"),
        ("2026-11-11", 1.0, "ok"),
        ("2026-11-12", 0.0, "failed"),   # failed decision must not leak in
    ])
    write_pos(tmp_path, "MSFT", [("2026-11-11", 1.0, "ok")])
    with pytest.raises(ValueError):
        latest_targets(tmp_path)
    write_pos(tmp_path, "AAPL", [("2026-11-11", 1.0, "ok")])
    targets, newest = latest_targets(tmp_path)
    assert targets == {"AAPL": 1.0, "MSFT": 1.0}
    assert newest == pd.Timestamp("2026-11-11")


def test_plan_orders_buys_equal_weight(tmp_path):
    # 4 names wanted long, $2000 cap -> $500/name but per-trade cap $250 clips.
    targets = {s: 1.0 for s in ("AAA", "BBB", "CCC", "DDD")}
    orders = plan_orders(targets, acct(), LIMITS)
    assert len(orders) == 4
    for sym, side, notional in orders:
        assert side == "buy"
        assert notional == pytest.approx(250.0)  # per-trade cap clips $500


def test_plan_orders_ignores_unmanaged_holding():
    targets = {"AAA": 1.0}
    account = acct({"AAA": 100.0, "ZZZ": 300.0})
    assert plan_orders(targets, account, LIMITS) == [("AAA", "buy", 250.0)]


def test_no_cash_does_not_turn_a_long_target_into_an_exit():
    assert plan_orders({"AAA": 1.0}, acct({"AAA": 300.0}, buying_power=0), LIMITS) == []


def test_plan_orders_skips_small_deltas(tmp_path):
    # 4 names -> per_name = 2000/4 = 500. AAA already held at 496 -> delta 4
    # < min_trade 5 -> no order for AAA; the other three still buy.
    targets = {s: 1.0 for s in ("AAA", "BBB", "CCC", "DDD")}
    account = acct({"AAA": 496.0})
    orders = plan_orders(targets, account, LIMITS)
    assert not any(s == "AAA" for s, _, _ in orders)
    assert len(orders) == 3  # BBB/CCC/DDD buys


def test_plan_orders_never_exceeds_held_on_sell(tmp_path):
    targets = {"AAA": 0.0}
    account = acct({"AAA": 40.0})
    orders = plan_orders(targets, account, LIMITS)
    assert orders == [("AAA", "sell", pytest.approx(40.0))]


def test_plan_orders_short_target_means_flat(tmp_path):
    targets = {"AAA": -1.0}
    account = acct({"AAA": 100.0})
    orders = plan_orders(targets, account, LIMITS)
    assert orders == [("AAA", "sell", pytest.approx(100.0))]
    # and with nothing held, a -1 target produces no buy (no shorting)
    assert plan_orders(targets, acct(), LIMITS) == []


def test_plan_orders_puts_exits_and_trims_before_buys():
    targets = {"AAA": 1.0, "MMM": 1.0, "ZZZ": 0.0}
    orders = plan_orders(targets, acct({"MMM": 1200.0, "ZZZ": 100.0}), LIMITS)
    assert orders == [("ZZZ", "sell", 100.0), ("MMM", "sell", 200.0), ("AAA", "buy", 250.0)]


def write_run(record, symbols, engine="agent"):
    (record / "run.json").write_text(json.dumps({
        "run_id": record.name, "engine": engine, "symbols": symbols,
        "cost_bps": 7.0, "fill_mode": "next_open", "market_context": record.name == "agent_ctx",
    }))


def as_rule(argv, record):
    rule = record.with_name("mean_reversion_real")
    record.rename(rule)
    write_run(rule, ["AAA", "BBB"], engine="mean_reversion")
    argv[argv.index("--eval-id") + 1] = rule.name
    return rule


@pytest.fixture
def swing_cli(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(swing_trade, "SWING_STATE", tmp_path / "private")
    marks = pd.DataFrame({"open": 100, "close": 100},
                         index=pd.bdate_range("2026-12-09", periods=4))
    monkeypatch.setattr(swing_risk, "_prices", lambda *_: marks)
    monkeypatch.setattr(swing_risk, "_opens", lambda _: marks["open"])

    monkeypatch.setattr(swing_trade, "_now",
                        lambda: datetime.fromisoformat("2026-12-10T09:30:00-05:00"))
    cfg = SimpleNamespace(limits=LIMITS, strategy=SimpleNamespace(
        name="mean_reversion", universe=["AAA", "BBB"], params={}, overlay="none",
    ))
    Path("config.yaml").write_text("limits: 1")
    monkeypatch.setattr(swing_trade, "load", lambda *_: cfg)
    day = date(2026, 12, 9)
    record = tmp_path / "records" / "agent"
    record.mkdir(parents=True)
    write_run(record, cfg.strategy.universe)
    (record / "returns.csv").write_text("date,net\n2026-12-08,0\n2026-12-09,0\n")
    journal = tmp_path / "orders.jsonl"
    argv = ["--live", "--eval-id", record.name, "--out-dir", str(record.parent), "--journal", str(journal)]
    for symbol in cfg.strategy.universe:
        write_pos(record, symbol, [(day.isoformat(), 1.0, "ok")])
        argv.extend(["--managed-symbol", symbol])
    argv.extend(["--decision-date", day.isoformat()])
    return argv, record, day, journal


def test_live_and_dry_run_flags_conflict(swing_cli, monkeypatch):
    argv, *_ = swing_cli
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: pytest.fail("opened broker"))
    with pytest.raises(SystemExit) as error:
        swing_trade.main([*argv, "--dry-run"])
    assert error.value.code == 2


def test_halt_file_prevents_broker_construction(swing_cli, monkeypatch):
    argv, record, *_ = swing_cli
    (record.parent.parent / "HALT").touch()
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: pytest.fail("opened broker"))
    assert swing_trade.main(argv) != 0


@pytest.mark.parametrize("started", [False, True])
@pytest.mark.parametrize("check", range(2, 7))
def test_a_record_published_while_prices_are_read_stops_the_order(swing_cli, monkeypatch, check, started):
    """Codex's sequence: a new target arrives while a check, the last one included, still reads the prices."""
    argv, record, day, _ = swing_cli
    Path("data").mkdir()
    Path("data/ZZZ.csv").write_text("prices")
    broker, read, checks = MockBroker(), swing_trade._read, []

    def publish(path):
        if path.name == "ZZZ.csv":
            checks.append(path)
            if len(checks) == check and started:
                (record / ".pending").mkdir()
            elif len(checks) == check:
                write_pos(record, "AAA", [(day.isoformat(), 0.0, "ok")])
        return read(path)

    monkeypatch.setattr(swing_trade, "_read", publish)
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) != 0 and len(checks) == check and not broker.placed


def test_halt_file_created_during_target_selection_prevents_connection(swing_cli, monkeypatch):
    argv, record, *_ = swing_cli
    read_targets = swing_trade._live_record_targets

    def read_and_halt(*args):
        targets = read_targets(*args)
        (record.parent.parent / "HALT").touch()
        return targets

    monkeypatch.setattr(swing_trade, "_live_record_targets", read_and_halt)
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: pytest.fail("opened broker"))
    assert swing_trade.main(argv) != 0


def test_daily_loss_limit_blocks_submission(swing_cli, monkeypatch):
    argv, _, _, journal = swing_cli
    broker = MockBroker(realized_pnl_today_usd=-LIMITS.daily_loss_limit_usd)
    monkeypatch.setattr(swing_trade, "_build_broker", lambda dry_run: broker)
    assert swing_trade.main(argv) != 0
    assert broker.placed == []
    assert "Daily loss limit hit" in journal.read_text()


@pytest.mark.parametrize(("power", "deployed", "reason"), [
    (1000.0, 1700.0, "deployed capital"),
    (255.0, 0.0, "Insufficient buying power"),
])
def test_buys_reserve_opening_account_capacity(swing_cli, monkeypatch, power, deployed, reason):
    argv, _, _, journal = swing_cli
    broker = MockBroker(buying_power_usd=power, total_position_value_usd=deployed,
                        positions={"ZZZ": deployed} if deployed else {})
    monkeypatch.setattr(swing_trade, "_build_broker", lambda dry_run: broker)
    assert swing_trade.main(argv) == 0
    assert [(order.symbol, order.side, order.notional_usd) for order in broker.placed] == [
        ("AAA", "buy", 250.0),
    ]
    assert reason in journal.read_text()


def test_sells_do_not_free_exposure_for_later_buys(swing_cli, monkeypatch):
    argv, record, day, journal = swing_cli
    write_pos(record, "AAA", [(day, 0.0, "ok")])
    broker = MockBroker(positions={"AAA": 2000.0}, total_position_value_usd=2000.0)
    monkeypatch.setattr(swing_trade, "_build_broker", lambda dry_run: broker)
    assert swing_trade.main(argv) == 0
    assert [(order.symbol, order.side) for order in broker.placed] == [("AAA", "sell")]
    assert "deployed capital" in journal.read_text()


def test_halt_file_created_during_batch_stops_later_orders(swing_cli, monkeypatch):
    argv, record, *_ = swing_cli

    class HaltingMockBroker(MockBroker):
        def place_order(self, order):
            fill = super().place_order(order)
            (record.parent.parent / "HALT").touch()
            return fill

    broker = HaltingMockBroker()
    monkeypatch.setattr(swing_trade, "_build_broker", lambda dry_run: broker)
    assert swing_trade.main(argv) != 0
    assert [order.symbol for order in broker.placed] == ["AAA"]


@pytest.mark.parametrize("defect", ["missing", "stale", "failed", "legacy", "newer", "duplicate", "nonfinite"])
def test_invalid_managed_decision_blocks_before_broker(swing_cli, monkeypatch, defect):
    argv, record, day, _ = swing_cli
    target_file = record / "pos_BBB.csv"
    if defect == "missing":
        target_file.unlink()
    elif defect == "legacy":
        target_file.write_text(f"date,pos\n{day},0\n")
    else:
        rows = {
            "stale": [(day - timedelta(days=1), 0.0, "ok")],
            "failed": [(day - timedelta(days=1), 1.0, "ok"), (day, 0.0, "failed")],
            "newer": [(day, 0.0, "ok"), (day + timedelta(days=1), 1.0, "ok")],
            "duplicate": [(day, 0.0, "ok"), (day, 0.0, "ok")],
            "nonfinite": [(day, float("inf"), "ok")],
        }
        write_pos(record, "BBB", rows[defect])
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: pytest.fail("opened broker"))
    assert swing_trade.main(argv) != 0


def test_explicit_flat_managed_holding_exits_and_unmanaged_holding_stays(swing_cli, monkeypatch):
    argv, record, day, _ = swing_cli
    write_pos(record, "AAA", [(day, 0.0, "ok")])

    class ReflectedSale(MockBroker):
        def submit_order(self, order, client_order_id):
            receipt = super().submit_order(order, client_order_id)
            if order.side == "sell":
                self._deployed -= self._positions.pop(order.symbol)
                self._buying_power += order.notional_usd
            return receipt

    broker = ReflectedSale(positions={"AAA": 300.0, "ZZZ": 100.0}, total_position_value_usd=400)
    monkeypatch.setattr(swing_trade, "_build_broker", lambda dry_run: broker)
    assert swing_trade.main(argv) == 0
    assert [(order.symbol, order.side) for order in broker.placed] == [
        ("AAA", "sell"), ("BBB", "buy"),
    ]


def test_live_scope_ignores_unmanaged_symbols_even_with_valid_targets(swing_cli, monkeypatch):
    argv, record, day, _ = swing_cli
    write_pos(record, "AAA", [(day, 0.0, "ok")])
    write_pos(record, "BBB", [(day, 0.0, "ok")])
    broker = MockBroker(positions={"AAA": 100.0, "BBB": 200.0}, total_position_value_usd=300)
    monkeypatch.setattr(swing_trade, "_build_broker", lambda dry_run: broker)
    excluded = argv.index("BBB")
    del argv[excluded - 1:excluded + 1]
    assert swing_trade.main(argv) == 0
    assert [(order.symbol, order.side) for order in broker.placed] == [("AAA", "sell")]


def test_cached_strategy_decides_from_exact_latest_session(swing_cli, monkeypatch):
    argv, record, day, _ = swing_cli
    record = as_rule(argv, record)
    cache = record.parent.parent / "data"
    cache.mkdir()
    for file in record.glob("pos_*.csv"):
        symbol = file.stem[4:]
        file.unlink()
        (cache / f"{symbol}.csv").write_text(f"date,close\n{day},100\n")

    def positions(bars):
        assert bars.index[-1] == pd.Timestamp(day)
        return pd.Series(1.0, index=bars.index)

    monkeypatch.setattr(strategies, "build", lambda *_: SimpleNamespace(
        positions=positions, signal=lambda bars: pd.Series(1.0, index=bars.index),
    ))
    broker = MockBroker()
    monkeypatch.setattr(swing_trade, "_build_broker", lambda dry_run: broker)
    assert swing_trade.main(argv) == 0
    assert [order.symbol for order in broker.placed] == ["AAA", "BBB"]


@pytest.mark.parametrize("newer_bar", [False, True])
def test_cached_strategy_blocks_missing_or_newer_latest_session(swing_cli, monkeypatch, newer_bar):
    argv, record, day, _ = swing_cli
    record = as_rule(argv, record)
    cache = record.parent.parent / "data"
    cache.mkdir()
    for file in record.glob("pos_*.csv"):
        file.unlink()
    (cache / "AAA.csv").write_text(f"date,close\n{day},100\n")
    if newer_bar:
        tomorrow = day + timedelta(days=1)
        (cache / "BBB.csv").write_text(f"date,close\n{day},100\n{tomorrow},101\n")
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: pytest.fail("opened broker"))
    assert swing_trade.main(argv) != 0


def test_unknown_live_record_does_not_fall_back_to_strategy(swing_cli, monkeypatch):
    argv, *_ = swing_cli
    monkeypatch.setattr(swing_trade, "strategy_targets", lambda *_: pytest.fail("recomputed target"))
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: pytest.fail("opened broker"))
    assert swing_trade.main([*argv, "--eval-id", "unknown_record"]) != 0


@pytest.mark.parametrize(("close", "reason"), [
    ("NaN", "cached closes"),
    ("100", "no finite strategy signal"),
])
def test_live_cache_cannot_treat_bad_or_insufficient_data_as_flat(swing_cli, monkeypatch, capsys, close, reason):
    argv, record, day, _ = swing_cli
    record = as_rule(argv, record)
    cache = record.parent.parent / "data"
    cache.mkdir()
    for file in record.glob("pos_*.csv"):
        symbol = file.stem[4:]
        file.unlink()
        (cache / f"{symbol}.csv").write_text(f"date,close\n{day},{close}\n")
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: pytest.fail("opened broker"))
    assert swing_trade.main(argv) != 0
    assert reason in capsys.readouterr().err


def test_scoped_preview_uses_strict_targets_without_submitting(swing_cli, monkeypatch):
    argv, record, day, journal = swing_cli
    argv[0] = "--dry-run"
    broker = MockBroker()
    monkeypatch.setattr(swing_trade, "_build_broker", lambda dry_run: broker if dry_run else pytest.fail("live broker"))
    assert swing_trade.main(argv) == 0
    assert broker.placed == [] and journal.read_text().count("order_intended") == 2
    write_pos(record, "BBB", [(day, 0.0, "failed")])
    assert swing_trade.main(argv) != 0
    assert swing_trade.main(argv[:-2]) != 0
    assert broker.placed == []


@pytest.mark.parametrize(("clock", "orders"), [
    ("2026-12-09T16:01:00-05:00", 0),
    ("2026-12-10T09:29:59-05:00", 0),
    ("2026-12-10T09:30:00-05:00", 2),
])
def test_live_submission_waits_for_the_next_regular_session(swing_cli, monkeypatch, clock, orders):
    argv, _, _, journal = swing_cli
    monkeypatch.setattr(swing_trade, "_now", lambda: datetime.fromisoformat(clock))
    broker = MockBroker()
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) == (0 if orders else 1)
    assert len(broker.placed) == orders
    if orders:
        assert "swing_order_intent" in journal.read_text()
    else:
        assert not journal.exists() or "swing_order_intent" not in journal.read_text()


def test_dry_run_preview_ignores_the_execution_window(swing_cli, monkeypatch):
    argv, _, _, journal = swing_cli
    argv[0] = "--dry-run"
    monkeypatch.setattr(swing_trade, "_now",
                        lambda: datetime.fromisoformat("2026-12-09T16:01:00-05:00"))
    broker = MockBroker()
    monkeypatch.setattr(swing_trade, "_build_broker",
                        lambda dry_run: broker if dry_run else pytest.fail("live broker"))
    assert swing_trade.main(argv) == 0
    assert broker.placed == [] and journal.read_text().count("order_intended") == 2


@pytest.mark.parametrize("date_value", [None, "old", "future", "before_close"])
def test_unconfirmed_or_noncurrent_decision_date_blocks_before_broker(swing_cli, monkeypatch, date_value):
    argv, *_ = swing_cli

    monkeypatch.setattr(swing_trade, "_now",
                        lambda: datetime.fromisoformat("2026-12-09T15:59:00-05:00"))
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: pytest.fail("opened broker"))
    argv = argv[:-2]
    if date_value is not None:
        decision = {"old": "2026-12-03", "future": "2026-12-10", "before_close": "2026-12-09"}
        argv.extend(["--decision-date", decision[date_value]])
    assert swing_trade.main(argv) != 0


@pytest.mark.parametrize("field,value", [
    ("realized_pnl_today_usd", None),
    ("realized_pnl_today_usd", "nan"),
    ("buying_power_usd", True),
    ("total_position_value_usd", -1),
    ("total_position_value_usd", 12.0),
    ("total_position_value_usd", 8.0),
    ("positions", None),
    ("positions", ["AAA"]),
    ("positions", {"AAA": "inf"}),
])
def test_normalized_statement_rejects_incomplete_or_invalid_safety_fields(field, value):
    data = {"buying_power_usd": 100.0, "total_position_value_usd": 10.0,
            "realized_pnl_today_usd": 0.0, "positions": {"AAA": 10.0}}
    if value is None:
        del data[field]
    else:
        data[field] = value
    with pytest.raises(ValueError, match=field):
        McpBroker(data).get_account()


def test_normalized_statement_accepts_valid_amounts_including_signed_pnl():
    data = {"buying_power_usd": "100.00", "total_position_value_usd": 15.0,
            "realized_pnl_today_usd": "-1.25", "positions": {"AAA": "15.00"}}
    assert McpBroker(data).get_account() == Account(100.0, 15.0, frozenset({"AAA"}), -1.25, {"AAA": 15.0})


class LifecycleMockBroker(MockBroker):
    """Simulates approvals, delayed order visibility and evolving raw states."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.receipts = {}
        self.lookups = []
        self.order_ids = {}
        self.status = "partially_filled"
        self.filled_usd = 40.0
        self.timeout = False
        self.lookup_available = True
        self.approval_status = None
        self.order_visible = True
        self.submit_calls = []

    def submit_order(self, order, client_order_id):
        self.submit_calls.append(client_order_id)
        existing = self.receipts.get(client_order_id)
        if existing is not None:
            return self._reported(existing)
        fill = self.place_order(order)
        self.order_ids[client_order_id] = fill.broker_order_id
        visible = self.order_visible
        receipt = SimpleNamespace(
            client_order_id=client_order_id,
            broker_order_id=fill.broker_order_id if visible else None,
            identity=self.get_swing_identity(), symbol=order.symbol, side=order.side,
            requested_notional_usd=order.notional_usd if order.quantity is None else None,
            status=self.status if visible else None,
            filled_quantity=self.filled_usd / 100 if visible else 0.0,
            executions=(),
            approval_id=(f"approval-{client_order_id}" if self.approval_status else None),
            approval_status=self.approval_status,
        )
        self.receipts[client_order_id] = receipt
        if self.timeout:
            raise TimeoutError("submitted before response timed out")
        return self._reported(receipt)

    def _reported(self, receipt):
        price = self.get_quote(receipt.symbol)
        ordered = next(o for o in self.placed if o.symbol == receipt.symbol)
        dollar_order = ordered.quantity is None
        shown = receipt.broker_order_id is not None
        size = round(ordered.notional_usd / price, 6) if dollar_order else ordered.quantity
        receipt.order_quantity = size if shown else None
        receipt.conversion_price_usd = price if shown and dollar_order else None
        delta = round(receipt.filled_quantity - sum(x.quantity for x in receipt.executions), 6)
        if delta > 0:
            receipt.executions += (Execution(f"{receipt.broker_order_id}-{len(receipt.executions)}",
                                             self.fill_session, delta, price),)
        return receipt

    def lookup_order(self, client_order_id):
        self.lookups.append(client_order_id)
        if self.lookup_available and client_order_id in self.receipts:
            return self._reported(self.receipts[client_order_id])
        return None


def swing_order_events(journal):
    return [json.loads(row) for row in journal.read_text().splitlines()]


def test_partial_fill_reconciles_cumulative_amount_without_resubmission(swing_cli, monkeypatch):
    argv, _, _, journal = swing_cli
    broker = LifecycleMockBroker()
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) != 0
    assert [order.symbol for order in broker.placed] == ["AAA"]
    partial = swing_order_events(journal)[-1]
    assert partial["status"] == "partially_filled"
    assert partial["requested_notional_usd"] == 250.0
    assert partial["filled_notional_usd"] == 40.0
    broker.receipts[partial["client_order_id"]].filled_quantity = 0.3
    assert swing_trade.main(argv) != 0
    assert [order.symbol for order in broker.placed] == ["AAA"]
    broker.receipts[partial["client_order_id"]].status = "filled"
    broker.receipts[partial["client_order_id"]].filled_quantity = 2.5
    broker.status, broker.filled_usd = "filled", 250.0
    assert swing_trade.main(argv) == 0
    assert [order.symbol for order in broker.placed] == ["AAA", "BBB"]
    events = [row for row in swing_order_events(journal) if row.get("client_order_id") == partial["client_order_id"]]
    assert any(row.get("status") == "filled" and row["filled_notional_usd"] == 250.0 for row in events)
    assert len(broker.submit_calls) == len(set(broker.submit_calls))


def test_rejected_mock_order_records_zero_fill_and_does_not_repeat(swing_cli, monkeypatch):
    argv, _, _, journal = swing_cli
    broker = LifecycleMockBroker()
    broker.status, broker.filled_usd = "rejected", 0.0
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    swing_trade.main(argv)
    swing_trade.main(argv)
    assert [order.symbol for order in broker.placed] == ["AAA", "BBB"]
    assert len(broker.submit_calls) == len(set(broker.submit_calls)) == 2
    records = [event for event in swing_order_events(journal) if event.get("status") == "rejected"]
    assert len(records) == 2
    assert all(row["filled_notional_usd"] == 0 for row in records)


def test_timeout_retry_blocks_even_with_new_journal_session_scope_and_size(swing_cli, monkeypatch):
    argv, record, day, journal = swing_cli
    broker = LifecycleMockBroker()
    broker.timeout, broker.lookup_available = True, False
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) != 0
    client_id, = broker.receipts
    assert [order.symbol for order in broker.placed] == ["AAA"]
    new_day = day + timedelta(days=1)
    monkeypatch.setattr(swing_trade, "_confirmed_decision_day", lambda _: new_day)
    monkeypatch.setattr(swing_trade, "_now",
                        lambda: datetime.fromisoformat("2026-12-11T10:00:00-05:00"))
    for symbol in ("AAA", "BBB"):
        write_pos(record, symbol, [(new_day, 1.0, "ok")])
    new_argv = [arg if arg != str(journal) else str(journal.with_name("another.jsonl")) for arg in argv]
    new_argv[new_argv.index("AAA") - 1:new_argv.index("AAA") + 1] = []
    broker._buying_power = 100.0
    assert swing_trade.main(new_argv) != 0
    assert broker.lookups == [client_id]
    assert [order.symbol for order in broker.placed] == ["AAA"]
    broker.lookup_available, broker.timeout = True, False
    broker.receipts[client_id].status = "cancelled"
    broker.receipts[client_id].filled_quantity = 0.0
    broker.status, broker.filled_usd = "filled", 100.0
    assert swing_trade.main(new_argv) != 0  # Unexplained drop in cash.
    broker._buying_power = 10_000
    broker.fill_session = "2026-12-11"
    swing_trade.load().limits = replace(LIMITS, per_trade_max_usd=100)
    assert swing_trade.main(new_argv) == 0
    assert [order.symbol for order in broker.placed] == ["AAA", "BBB"]
    assert broker.placed[-1].notional_usd == 100.0
    assert len(broker.submit_calls) == len(set(broker.submit_calls))


def test_unverified_robinhood_adapter_never_opens_session(swing_cli, monkeypatch, capsys):
    from rhagent import mcp_session

    argv, *_ = swing_cli
    monkeypatch.setenv("ROBINHOOD_MCP_URL", "https://example.invalid")
    monkeypatch.setenv("ROBINHOOD_MCP_TOKEN", "fake-test-token")
    monkeypatch.setattr(mcp_session, "mcp_session", lambda *_: pytest.fail("opened session"))
    assert swing_trade.main(argv) != 0
    assert "unverified" in capsys.readouterr().err.lower()


def test_reconcile_only_can_read_status_while_halted_without_targets(swing_cli, monkeypatch):
    argv, record, _, journal = swing_cli
    broker = LifecycleMockBroker()
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) != 0
    client_id, = broker.receipts
    broker.receipts[client_id].status = "cancelled"
    (record.parent.parent / "HALT").touch()
    for target in record.glob("pos_*.csv"):
        target.unlink()
    monkeypatch.setattr(swing_trade, "_now",
                        lambda: datetime.fromisoformat("2026-12-09T16:01:00-05:00"))

    def unexpected_account_read():
        pytest.fail("reconcile-only must not fetch the account or plan orders")

    monkeypatch.setattr(broker, "get_account", unexpected_account_read)
    assert swing_trade.main(["--reconcile-only", "--journal", str(journal)]) == 0
    assert broker.lookups == [client_id]
    assert [order.symbol for order in broker.placed] == ["AAA"]
    latest = swing_order_events(journal)[-1]
    assert latest["status"] == "canceled"
    assert latest["filled_notional_usd"] == 40.0


@pytest.mark.parametrize(("field", "bad_value"), [
    ("client_order_id", "another-client-id"),
    ("broker_order_id", "different-broker-id"),
    ("filled_quantity", float("nan")),
    ("filled_quantity", 2.495),
    ("filled_quantity", 2.51),
])
def test_inconsistent_receipt_remains_unresolved(swing_cli, monkeypatch, field, bad_value):
    argv, _, _, journal = swing_cli
    broker = LifecycleMockBroker()
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) != 0
    client_id, = broker.receipts
    receipt = broker.receipts[client_id]
    receipt.status = "filled"
    receipt.filled_quantity = 2.5
    setattr(receipt, field, bad_value)
    assert swing_trade.main(argv) != 0
    latest = swing_order_events(journal)[-1]
    assert latest["status"] == "partially_filled"
    assert latest["filled_notional_usd"] == 40.0
    assert [order.symbol for order in broker.placed] == ["AAA"]


def test_same_broker_order_id_cannot_resolve_two_distinct_intents(swing_cli, monkeypatch):
    argv, _, _, journal = swing_cli

    class RepeatedIdBroker(LifecycleMockBroker):
        def submit_order(self, order, client_order_id):
            receipt = super().submit_order(order, client_order_id)
            receipt.broker_order_id = "duplicated-id"
            return receipt

    broker = RepeatedIdBroker()
    broker.status, broker.filled_usd = "filled", 250.0
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) != 0
    assert swing_trade.main(argv) != 0
    assert [order.symbol for order in broker.placed] == ["AAA", "BBB"]
    latest = swing_order_events(journal)[-1]
    assert latest["symbol"] == "BBB"
    assert latest["status"] == "unknown"
    assert latest["filled_notional_usd"] is None


def test_ledger_failure_prevents_submission(swing_cli, monkeypatch):
    argv, *_ = swing_cli
    broker = MockBroker()
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)

    def unavailable(*_):
        raise OSError("mock ledger write failure")

    monkeypatch.setattr(swing_trade.swing_orders, "reserve", unavailable)
    assert swing_trade.main(argv) != 0
    assert broker.placed == []


def test_concurrent_swing_run_cannot_submit_with_different_audit_path(swing_cli, monkeypatch):
    argv, _, _, journal = swing_cli
    broker = MockBroker()
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    ledger_path = swing_trade.SWING_STATE / "swing_orders.sqlite3"
    argv[argv.index(str(journal))] = str(journal.with_name("concurrent.jsonl"))
    with swing_trade.swing_orders.locked_ledger(ledger_path, broker.get_swing_identity()):
        assert swing_trade.main(argv) != 0
    assert broker.placed == []


def test_audit_journal_cannot_overwrite_order_ledger(swing_cli, monkeypatch):
    argv, _, _, journal = swing_cli
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: pytest.fail("broker opened"))
    ledger_path = swing_trade.SWING_STATE / "swing_orders.sqlite3"
    argv[argv.index(str(journal))] = str(ledger_path)
    assert swing_trade.main(argv) != 0
    assert not ledger_path.exists()


@pytest.mark.parametrize("defect", [
    "run_id", "engine", "symbols", "cost_bps", "fill_mode", "market_context", "metadata_missing",
    "unrecognized_record", "rule_with_frozen_targets", "stale_session", "bad_target", "pending",
    "fractional_target", "duplicate_header", "mixed_dates", "missing_outside_scope",
])
@pytest.mark.parametrize("mode", ["--live", "--dry-run"])
def test_record_identity_and_decisions_are_strict_in_both_modes(
        swing_cli, monkeypatch, defect, mode):
    argv, record, day, _ = swing_cli
    argv[0] = mode
    meta = record / "run.json"
    if defect == "unrecognized_record":
        record.rename(record.with_name("rogue"))
        argv[argv.index("agent")] = "rogue"
    elif defect == "rule_with_frozen_targets":
        as_rule(argv, record)
    elif defect == "metadata_missing":
        meta.unlink()
    elif defect == "pending":
        (record / ".pending").mkdir()
    elif defect == "stale_session":
        argv[-1] = "2026-12-08"
        for s in ["AAA", "BBB"]:
            write_pos(record, s, [(argv[-1], 1, "ok")])
    elif defect in ("bad_target", "fractional_target"):
        write_pos(record, "AAA", [(day, 99 if defect == "bad_target" else 0.1, "ok")])
    elif defect == "duplicate_header":
        (record / "pos_AAA.csv").write_text(f"date,pos,pos,status\n{day},1,0,ok\n")
    elif defect == "mixed_dates":
        write_pos(record, "BBB", [("2026-12-08", 1, "ok")])
    elif defect == "missing_outside_scope":
        del argv[argv.index("BBB") - 1:argv.index("BBB") + 1]
        (record / "pos_BBB.csv").unlink()
    else:
        data = json.loads(meta.read_text())
        data[defect] = {"run_id": "agent_ctx", "engine": "mean_reversion", "symbols": ["AAA"],
                        "cost_bps": 1, "fill_mode": "close", "market_context": True}[defect]
        meta.write_text(json.dumps(data))
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: pytest.fail("opened broker"))
    assert swing_trade.main(argv) != 0


@pytest.mark.parametrize("unknown", [True, False])
def test_unscoped_preview_fails_closed_on_unknown_or_mixed_record(swing_cli, monkeypatch, unknown):
    _, record, _, _ = swing_cli
    write_pos(record, "BBB", [("2026-12-08", 1, "ok")])
    monkeypatch.setattr(swing_trade, "strategy_targets", lambda *a, **kw: pytest.fail("recomputed"))
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: pytest.fail("opened broker"))
    assert swing_trade.main(["--out-dir", str(record.parent),
                             "--eval-id", "unknown" if unknown else "agent"]) != 0


def test_scoping_never_changes_the_direction_or_size(swing_cli, monkeypatch):
    argv, record, day, _ = swing_cli
    cfg = swing_trade.load()
    cfg.strategy.universe[:] = ["AA" + chr(65 + i) for i in range(15)]
    write_run(record, cfg.strategy.universe)
    (record / "pos_BBB.csv").unlink()
    for symbol in cfg.strategy.universe:
        write_pos(record, symbol, [(day, 1, "ok")])
    del argv[argv.index("BBB") - 1:argv.index("BBB") + 1]
    broker = MockBroker(positions={"AAA": 150}, total_position_value_usd=150)
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) == 0
    order, = broker.placed
    assert (order.symbol, order.side) == ("AAA", "sell")
    assert order.quantity == 0.166666  # $16.67 at $100, cut to six decimals
    assert order.notional_usd == pytest.approx(16.6666)


@pytest.mark.parametrize("budget", ["cash", "exposure", "orders", "new_positions"])
def test_restart_cannot_reset_capacity_or_counters(swing_cli, monkeypatch, budget):
    argv, _, _, journal = swing_cli
    cfg = swing_trade.load()
    if budget == "orders":
        cfg.limits = replace(LIMITS, max_orders_per_run=1)
    if budget == "new_positions":
        cfg.limits = replace(LIMITS, max_new_positions_per_run=1)
    kwargs = {"buying_power_usd": 255 if budget == "cash" else 10_000,
              "total_position_value_usd": 1700 if budget == "exposure" else 0,
              "positions": {"ZZZ": 1700} if budget == "exposure" else {}}
    broker = MockBroker(**kwargs)
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) == 0
    assert [order.symbol for order in broker.placed] == ["AAA"]
    history = broker._orders.copy()
    broker = MockBroker(**kwargs)
    argv[argv.index(str(journal))] = str(journal.with_name("restart.jsonl"))
    assert swing_trade.main(argv) != 0  # Cannot verify the previous receipt.
    assert broker.placed == []
    broker._orders.update(history)
    assert swing_trade.main(argv) == 0
    assert broker.placed == []


def test_order_cap_sells_before_it_buys_and_retry_keeps_the_cap(swing_cli, monkeypatch):
    argv, record, day, journal = swing_cli
    cfg = swing_trade.load()
    cfg.strategy.universe[:] = ["AAA", "ZZZ"]
    write_run(record, cfg.strategy.universe)
    (record / "pos_BBB.csv").unlink()
    write_pos(record, "AAA", [(day, 1.0, "ok")])
    write_pos(record, "ZZZ", [(day, 0.0, "ok")])
    argv = ["--live", "--eval-id", record.name, "--out-dir", str(record.parent),
            "--journal", str(journal), "--managed-symbol", "AAA",
            "--managed-symbol", "ZZZ", "--decision-date", day.isoformat()]
    cfg.limits = replace(LIMITS, max_orders_per_run=1)
    broker = MockBroker(positions={"ZZZ": 100.0}, total_position_value_usd=100.0)
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) == 0
    assert [(order.symbol, order.side) for order in broker.placed] == [("ZZZ", "sell")]
    assert swing_trade.main(argv) == 0
    assert [(order.symbol, order.side) for order in broker.placed] == [("ZZZ", "sell")]
    assert journal.read_text().count("swing_order_intent") == 1


@pytest.mark.parametrize(("power", "second"), [(291.25, 249.99), (291.26, 250.0)])
def test_canceled_partial_buy_reserves_only_its_confirmed_fill(
        swing_cli, monkeypatch, power, second):
    argv, _, _, _ = swing_cli
    broker = LifecycleMockBroker(buying_power_usd=power)
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) != 0
    client_id, = broker.receipts
    broker.receipts[client_id].status = "cancelled"
    broker.status, broker.filled_usd = "partially_filled_rest_cancelled", 100.0
    assert swing_trade.main(argv) == 0
    assert [(o.symbol, o.notional_usd) for o in broker.placed] == [("AAA", 250.0), ("BBB", second)]


def test_only_a_reflected_account_releases_a_reservation(swing_cli, monkeypatch):
    argv, _, _, journal = swing_cli
    broker = MockBroker(buying_power_usd=300)
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(only_aaa(argv)) == 0
    # Shares moved without the matching cash: the fill cannot be reflected.
    broker._positions = {"AAA": 250}
    broker._deployed = 250
    assert swing_trade.main(argv) != 0
    assert [o.symbol for o in broker.placed] == ["AAA"]
    broker._buying_power = 50
    assert swing_trade.main(argv) == 0
    assert [(o.symbol, o.notional_usd) for o in broker.placed] == [("AAA", 250.0), ("BBB", 49.75)]


def test_verified_account_is_pinned_and_client_ids_are_reproducible(swing_cli, monkeypatch):
    argv, record, _, journal = swing_cli
    broker = MockBroker(account_id="first")
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) == 0
    first = [e["client_order_id"] for e in swing_order_events(journal)
             if e["event"] == "swing_order_intent"]
    broker = MockBroker(account_id="second")
    assert swing_trade.main(argv) != 0
    assert broker.placed == []
    # Compare independently initialized simulation stores without touching the first.
    another = record.parent.parent / "other-simulation"
    monkeypatch.setattr(swing_trade, "SWING_STATE", another)
    broker = MockBroker(account_id="first")
    argv[argv.index(str(journal))] = str(journal.with_name("other.jsonl"))
    assert swing_trade.main(argv) == 0
    assert first == [e["client_order_id"] for e in swing_order_events(journal.with_name("other.jsonl"))
                     if e["event"] == "swing_order_intent"]


@pytest.mark.parametrize("fault", ["blank_account", "switched_account", "legacy", "lost_db",
                                   "lost_lock", "symlink", "hardlink", "unbound_database"])
def test_unsafe_state_blocks_before_submission(swing_cli, monkeypatch, fault):
    argv, record, _, journal = swing_cli
    root = record.parent.parent
    ledger = swing_trade.SWING_STATE / "swing_orders.sqlite3"
    ledger.parent.mkdir(mode=0o700)

    class IdentityMock(MockBroker):
        def get_swing_identity(self):
            if fault == "switched_account":
                self.account_id += "X"
            return super().get_swing_identity()

    broker = IdentityMock(account_id="" if fault == "blank_account" else "one")
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    if fault == "legacy":
        (root / "state").mkdir()
        (root / "state" / "swing_orders.sqlite3").touch()
    if fault in {"lost_db", "lost_lock", "unbound_database"}:
        with swing_trade.swing_orders.locked_ledger(ledger, broker.get_swing_identity()):
            pass
        if fault == "unbound_database":
            ledger.write_bytes(b"")
        else:
            (ledger if fault == "lost_db" else ledger.with_suffix(".lock")).unlink()
    if fault in {"symlink", "hardlink"}:
        protected = root / "protected.jsonl"
        protected.write_text("untouched")
        if fault == "symlink":
            journal.symlink_to(protected)
        else:
            journal.hardlink_to(protected)
    assert swing_trade.main(argv) != 0
    assert broker.placed == []
    if fault in {"symlink", "hardlink"}:
        assert protected.read_text() == "untouched"


@pytest.mark.parametrize("when", ["swing_order_intent", "swing_order_status"])
def test_failed_jsonl_export_recovers_exactly_once(swing_cli, monkeypatch, when):
    argv, _, _, journal = swing_cli
    broker = MockBroker(buying_power_usd=255)
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    original = Journal.record

    def fail(self, event, **fields):
        if event == when:
            raise OSError("simulated export outage")
        return original(self, event, **fields)

    monkeypatch.setattr(Journal, "record", fail)
    assert swing_trade.main(argv) != 0
    assert len(broker.placed) == int(when == "swing_order_status")
    db = swing_trade.SWING_STATE / "swing_orders.sqlite3"
    with sqlite3.connect(db) as connection:
        assert connection.execute("SELECT count(*) FROM swing_events").fetchone()[0] > 0
    monkeypatch.setattr(Journal, "record", original)
    assert swing_trade.main(argv) == 0
    assert [order.symbol for order in broker.placed] == ["AAA"]
    events = swing_order_events(journal)
    assert len([e for e in events if e.get("status") == "filled"]) == 1
    assert len({e["event_id"] for e in events}) == len(events)


@pytest.mark.parametrize("fault", ["halt", "loss", "session", "identity"])
def test_dispatch_rechecks_after_durable_intent(swing_cli, monkeypatch, fault):
    argv, _, _, _ = swing_cli
    broker = MockBroker()
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    original = Journal.record

    def intervene(self, event, **fields):
        result = original(self, event, **fields)
        if event == "swing_order_intent":
            if fault == "halt":
                Path("HALT").touch()
            elif fault == "loss":
                broker._realized_pnl = -200
            elif fault == "identity":
                broker.account_id = "other"
            else:
                monkeypatch.setattr(swing_trade, "_confirmed_decision_day",
                                    lambda _: date(2026, 12, 10))
        return result

    monkeypatch.setattr(Journal, "record", intervene)
    assert swing_trade.main(argv) != 0
    assert broker.placed == []


def test_clock_crossing_the_close_before_dispatch_sends_nothing(swing_cli, monkeypatch):
    argv, _, day, journal = swing_cli
    clocks = iter([
        datetime.fromisoformat("2026-12-10T15:59:59-05:00"),
        datetime.fromisoformat("2026-12-10T16:00:00-05:00"),
    ])
    monkeypatch.setattr(swing_trade, "_now", lambda: next(clocks))
    monkeypatch.setattr(swing_trade, "_confirmed_decision_day", lambda _: day)
    broker = MockBroker()
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) != 0
    assert broker.placed == []
    assert "swing_order_not_sent" in journal.read_text()
    db = swing_trade.SWING_STATE / "swing_orders.sqlite3"
    with sqlite3.connect(db) as connection:
        assert connection.execute("SELECT count(*) FROM swing_orders").fetchone()[0] == 0


def test_clock_crossing_the_close_after_a_fill_blocks_the_next_order(swing_cli, monkeypatch):
    argv, _, day, journal = swing_cli
    clock = [datetime.fromisoformat("2026-12-10T15:59:59-05:00")]
    monkeypatch.setattr(swing_trade, "_now", lambda: clock[0])
    monkeypatch.setattr(swing_trade, "_confirmed_decision_day", lambda _: day)
    original_reserve = swing_trade.swing_orders.reserve

    def late_reserve(ledger, decision_date, order, new_position):
        intent = original_reserve(ledger, decision_date, order, new_position)
        if order.symbol == "BBB":
            clock[0] = datetime.fromisoformat("2026-12-10T16:00:00-05:00")
        return intent

    monkeypatch.setattr(swing_trade.swing_orders, "reserve", late_reserve)
    broker = MockBroker()
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) != 0
    assert [order.symbol for order in broker.placed] == ["AAA"]
    assert "swing_order_not_sent" in journal.read_text()
    db = swing_trade.SWING_STATE / "swing_orders.sqlite3"
    with sqlite3.connect(db) as connection:
        assert connection.execute(
            "SELECT symbol, status FROM swing_orders ORDER BY symbol").fetchall() == [("AAA", "filled")]


def test_stop_check_that_crosses_the_close_still_blocks_dispatch(swing_cli, monkeypatch):
    argv, _, day, _ = swing_cli
    clock = [datetime.fromisoformat("2026-12-10T15:59:59-05:00")]
    monkeypatch.setattr(swing_trade, "_now", lambda: clock[0])
    monkeypatch.setattr(swing_trade, "_confirmed_decision_day", lambda _: day)
    original = swing_trade.swing_orders.check_stop

    def late_stop(ledger):
        original(ledger)
        if inspect.currentframe().f_back.f_code.co_name == "submit":
            clock[0] = datetime.fromisoformat("2026-12-10T16:00:00-05:00")

    monkeypatch.setattr(swing_trade.swing_orders, "check_stop", late_stop)
    broker = MockBroker()
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) != 0
    assert broker.placed == []


def test_fresh_realized_loss_after_sale_blocks_buys(swing_cli, monkeypatch):
    argv, record, day, journal = swing_cli
    write_pos(record, "AAA", [(day, 0, "ok")])

    class LosingMock(MockBroker):
        def place_order(self, order):
            fill = super().place_order(order)
            self._realized_pnl = -201
            return fill

    broker = LosingMock(positions={"AAA": 100}, total_position_value_usd=100)
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) != 0
    assert [o.symbol for o in broker.placed] == ["AAA"]
    assert "Daily loss limit hit" in journal.read_text()


def test_interrupted_dispatch_recovers_only_by_verified_receipt(swing_cli, monkeypatch):
    argv, _, _, journal = swing_cli

    class InterruptedMock(LifecycleMockBroker):
        def submit_order(self, order, client_order_id):
            receipt = super().submit_order(order, client_order_id)
            if order.symbol == "AAA":
                raise KeyboardInterrupt()
            return receipt

    broker = InterruptedMock(buying_power_usd=255)
    broker.status, broker.filled_usd = "filled", 250.0
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    with pytest.raises(KeyboardInterrupt):
        swing_trade.main(argv)
    broker.lookup_available = False
    assert swing_trade.main(argv) != 0
    broker.lookup_available = True
    assert swing_trade.main(argv) == 0
    assert [o.symbol for o in broker.placed] == ["AAA"]
    assert len({r["client_order_id"] for r in swing_order_events(journal)
                if r["event"].startswith("swing_order")}) == 1


def test_crash_after_jsonl_write_before_ack_is_idempotent(swing_cli, monkeypatch):
    argv, _, _, journal = swing_cli
    broker = MockBroker(buying_power_usd=255)
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    original = swing_trade.swing_orders.os.replace

    def crash_after_publish(source, destination):
        original(source, destination)
        if swing_order_events(journal)[-1]["event"] == "swing_order_status":
            raise OSError("interrupted before acknowledgment")

    monkeypatch.setattr(swing_trade.swing_orders.os, "replace", crash_after_publish)
    assert swing_trade.main(argv) != 0
    monkeypatch.setattr(swing_trade.swing_orders.os, "replace", original)
    assert swing_trade.main(argv) == 0
    assert [o.symbol for o in broker.placed] == ["AAA"]
    statuses = [r for r in swing_order_events(journal) if r["event"] == "swing_order_status"]
    assert len(statuses) == 1
    assert not list(journal.parent.glob(".swing-audit-*"))


@pytest.mark.parametrize("failed", [0, 1, 2])
def test_failed_event_commit_rolls_back_order_transition(swing_cli, monkeypatch, failed):
    argv, _, _, _ = swing_cli
    broker = MockBroker(buying_power_usd=255)
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    original = swing_trade.swing_orders.record
    failures = iter([True] * failed)

    def fail(ledger, event, **fields):
        if event == "swing_order_status" and next(failures, False):
            raise sqlite3.OperationalError("simulated failure after state update")
        original(ledger, event, **fields)

    monkeypatch.setattr(swing_trade.swing_orders, "record", fail)
    assert (swing_trade.main(argv) == 0) == (failed < 2)
    row, = _swing_rows()
    assert (row["status"], row["unreadable"]) == (("filled", 0) if failed < 2 else ("unknown", 1))
    assert (swing_trade.main(argv) == 0) == (failed < 2)
    assert [o.symbol for o in broker.placed] == ["AAA"]


def test_unbooked_sale_blocks_buy_across_restart(swing_cli, monkeypatch):
    argv, record, day, journal = swing_cli
    write_pos(record, "AAA", [(day, 0, "ok")])
    broker = MockBroker(positions={"AAA": 100}, total_position_value_usd=100)
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) == 0
    assert [o.symbol for o in broker.placed] == ["AAA"]
    broker._positions = {}
    broker._deployed = 0
    assert swing_trade.main(argv) != 0
    assert [o.symbol for o in broker.placed] == ["AAA"]
    broker._buying_power += 100
    assert swing_trade.main(argv) == 0
    assert [o.symbol for o in broker.placed] == ["AAA", "BBB"]


def test_moved_holding_invalidates_plan_before_dispatch(swing_cli, monkeypatch):
    argv, *_ = swing_cli

    class ChangingMock(MockBroker):
        def get_account(self):
            opening = super().get_account()
            self._positions = {"AAA": 1200.0}
            self._deployed = 1200.0
            return opening

    broker = ChangingMock()
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) != 0
    assert broker.placed == []


@pytest.mark.parametrize("file", ["swing_orders.lock", "swing_orders.sqlite3"])
def test_replaced_state_file_interrupts_submission(swing_cli, monkeypatch, file):
    argv, *_ = swing_cli
    broker = MockBroker()
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    original = Journal.record

    def replace_file(self, event, **fields):
        result = original(self, event, **fields)
        if event == "swing_order_intent":
            path = swing_trade.SWING_STATE / file
            path.rename(path.with_suffix(".original"))
            path.touch(mode=0o600)
        return result

    monkeypatch.setattr(Journal, "record", replace_file)
    assert swing_trade.main(argv) != 0
    assert broker.placed == []


@pytest.mark.parametrize("field", ["symbol", "side", "requested_notional_usd", "identity"])
def test_receipt_must_match_account_and_order(swing_cli, monkeypatch, field):
    from rhagent.broker import BrokerIdentity

    argv, *_ = swing_cli
    broker = LifecycleMockBroker()
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) != 0
    receipt, = broker.receipts.values()
    receipt.status, receipt.filled_quantity = "filled", 2.5
    setattr(receipt, field, {"symbol": "XYZ", "side": "sell", "requested_notional_usd": 100,
                             "identity": BrokerIdentity("mock", "other")}[field])
    assert swing_trade.main(argv) != 0
    assert [o.symbol for o in broker.placed] == ["AAA"]


@pytest.mark.parametrize("bad_target", ["1e-999", "1.00000000000000001"])
def test_rounded_input_cannot_become_an_exit_or_entry(swing_cli, monkeypatch, bad_target):
    argv, record, day, _ = swing_cli
    write_pos(record, "AAA", [(day, bad_target, "ok")])
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: pytest.fail("broker opened"))
    assert swing_trade.main(argv) != 0


def test_preview_never_opens_ledger_and_defaults_to_local_state(swing_cli, monkeypatch):
    argv, record, _, journal = swing_cli
    root = record.parent.parent
    monkeypatch.setattr(swing_trade, "ROOT", root)
    argv[0] = "--dry-run"
    del argv[argv.index(str(journal)) - 1:argv.index(str(journal)) + 1]
    assert swing_trade.main(argv) == 0
    preview = root / "state" / "swing_preview.jsonl"
    assert preview.is_file() and preview.stat().st_mode & 0o077 == 0
    assert not swing_trade.SWING_STATE.exists()


@pytest.mark.parametrize("path", [
    "journal/paper_orders.jsonl", "data/leak.jsonl", "records/agent/decisions.jsonl",
    "JOURNAL/paper_orders.jsonl", "RECORDS/agent/decisions.jsonl", "site/tickets.jsonl",
    "records/agent_ctx/decisions.jsonl", "private/swing_orders.sqlite3-journal",
    "private/swing_orders.sqlite3-wal", "private/swing_orders.lock",
])
def test_journal_cannot_write_into_state_or_evidence(swing_cli, monkeypatch, path):
    argv, _, _, journal = swing_cli
    argv[0] = "--dry-run"
    argv[argv.index(str(journal))] = path
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: pytest.fail("broker opened"))
    assert swing_trade.main(argv) != 0
    assert not Path(path).exists()


def test_second_checkout_cannot_recreate_session_budget(swing_cli, monkeypatch):
    argv, record, _, _ = swing_cli
    original = record.parent.parent
    second = original / "second"
    second.mkdir()
    (second / "config.yaml").write_text(Path("config.yaml").read_text())
    monkeypatch.setattr(swing_trade, "ROOT", original)
    broker = MockBroker(buying_power_usd=255)
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) == 0
    monkeypatch.chdir(second)
    monkeypatch.setattr(swing_trade, "ROOT", second)
    assert swing_trade.main(argv) == 0
    assert [o.symbol for o in broker.placed] == ["AAA"]


@pytest.mark.parametrize("fault", ["total", "power", "integer", "holdings", "pnl"])
def test_invalid_snapshot_fails_closed(swing_cli, monkeypatch, fault):
    argv, *_ = swing_cli
    kwargs = {"total": {"total_position_value_usd": 10},
              "power": {"buying_power_usd": True},
              "integer": {"buying_power_usd": 10**19},  # too large for SQLite
              "holdings": {"positions": {"AAA": float("nan")}},
              "pnl": {"realized_pnl_today_usd": float("inf")}}[fault]
    broker = MockBroker(**kwargs)
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) != 0
    assert broker.placed == []


@pytest.mark.parametrize("status,amount", [
    ("filled", 249), ("cancelled", 250), ("missing", 50), ("submitted", 50),
])
def test_malformed_first_receipt_keeps_order_identity_and_conflicting_fill_blocked(
        swing_cli, monkeypatch, status, amount):
    argv, _, _, journal = swing_cli
    broker = LifecycleMockBroker(buying_power_usd=255)
    broker.status, broker.filled_usd = status, amount
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) != 0
    receipt, = broker.receipts.values()
    first_id = receipt.broker_order_id
    event = swing_order_events(journal)[-1]
    assert event["broker_order_id"] == first_id and event["status"] == "unknown"
    assert event["filled_notional_usd"] is None
    receipt.broker_order_id, receipt.status, receipt.filled_quantity = "other", "rejected", 0
    assert swing_trade.main(argv) != 0
    receipt.broker_order_id, receipt.status = first_id, "new"
    assert swing_trade.main(argv) != 0
    receipt.status, receipt.filled_quantity = "filled", 2.5
    assert swing_trade.main(argv) == 0
    assert [order.symbol for order in broker.placed] == ["AAA"]


@pytest.mark.parametrize("fault", ["cash", "shares"])
def test_a_contradictory_account_cannot_release_pending_capacity(swing_cli, monkeypatch, fault):
    argv, _, _, _ = swing_cli
    broker = LifecycleMockBroker(buying_power_usd=255)
    broker.status, broker.filled_usd = "filled", 250
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(only_aaa(argv)) == 0
    # The fill is still pending: it reserves its cost, so the second symbol is not funded.
    assert swing_trade.main(argv) == 0
    assert [o.symbol for o in broker.placed] == ["AAA"]
    # Shares without the matching cash, or cash without the matching shares, blocks.
    broker._positions = {"AAA": 250 if fault == "cash" else 200}
    broker._deployed = broker._positions["AAA"]
    broker._buying_power = 255 if fault == "cash" else 5
    assert swing_trade.main(argv) != 0
    assert [o.symbol for o in broker.placed] == ["AAA"]


@pytest.mark.parametrize("changed", ["failed", "direction", "other_target", "run", "late_second"])
def test_evidence_changed_after_intent_stops_this_dispatch(swing_cli, monkeypatch, changed):
    argv, record, day, _ = swing_cli
    broker = MockBroker()
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    original = Journal.record

    def edit(self, event, **fields):
        result = original(self, event, **fields)
        ticket = "BBB" if changed == "late_second" else "AAA"
        if event == "swing_order_intent" and fields["symbol"] == ticket:
            if changed == "run":
                write_run(record, ["AAA"], engine="mean_reversion")
            else:
                symbol = "BBB" if changed == "other_target" else "AAA"
                write_pos(record, symbol, [(day, 0, "failed" if changed == "failed" else "ok")])
        return result

    monkeypatch.setattr(Journal, "record", edit)
    assert swing_trade.main(argv) != 0
    assert [o.symbol for o in broker.placed] == (["AAA"] if changed == "late_second" else [])


def _write_rule_bars(argv, record, day):
    import exchange_calendars as xcals

    rule = as_rule(argv, record)
    cache = rule.parent.parent / "data"
    cache.mkdir()
    dates = xcals.get_calendar("XNYS").sessions
    sessions = [ts.date().isoformat() for ts in dates if ts.date() <= day][-30:]
    for file in rule.glob("pos_*.csv"):
        symbol = file.stem[4:]
        file.unlink()
        (cache / f"{symbol}.csv").write_text(
            "date,close\n" + "".join(f"{dt},{110 if i < 29 else 100}\n" for i, dt in enumerate(sessions)))
    return rule, cache


@pytest.mark.parametrize("defect", [
    "duplicate_close", "duplicate_date", "ragged", "gap", "weekend", "duplicate_json", "valid",
])
def test_real_rule_requires_unambiguous_fields_and_a_contiguous_session_history(
        swing_cli, monkeypatch, defect):
    argv, record, day, _ = swing_cli
    rule, cache = _write_rule_bars(argv, record, day)
    file = cache / "AAA.csv"
    rows = file.read_text().splitlines()
    if defect == "duplicate_close":
        rows = ["date,close,close", *(line + ",125" for line in rows[1:])]
    elif defect == "duplicate_date":
        rows = ["date,close,date", *(line + ",2025-01-02" for line in rows[1:])]
    elif defect == "ragged":
        rows[-1] += ",125"
    elif defect == "gap":
        del rows[-2]
    elif defect == "weekend":
        rows.insert(-3, "2026-12-06,110")
    elif defect == "duplicate_json":
        meta = rule / "run.json"
        meta.write_text('{"run_id":"other",' + meta.read_text()[1:])
    file.write_text("\n".join(rows) + "\n")
    broker = MockBroker()
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker if defect == "valid"
                        else pytest.fail("opened broker"))
    assert swing_trade.main(argv) == (0 if defect == "valid" else 1)
    assert [o.symbol for o in broker.placed] == (["AAA", "BBB"] if defect == "valid" else [])


def test_change_to_rule_bars_after_intent_cancels_dispatch(swing_cli, monkeypatch):
    argv, record, day, _ = swing_cli
    _, cache = _write_rule_bars(argv, record, day)
    broker = MockBroker()
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    original = Journal.record

    def edit(self, event, **fields):
        result = original(self, event, **fields)
        if event == "swing_order_intent":
            path = cache / "BBB.csv"
            path.write_text(path.read_text().replace(",100", ",99"))
        return result

    monkeypatch.setattr(Journal, "record", edit)
    assert swing_trade.main(argv) != 0
    assert broker.placed == []


def test_non_session_decision_blocks_frozen_record(swing_cli, monkeypatch):
    argv, record, day, _ = swing_cli
    write_pos(record, "AAA", [("2026-12-06", 1, "ok"), (day, 1, "ok")])
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: pytest.fail("opened broker"))
    assert swing_trade.main(argv) != 0


@pytest.mark.parametrize("line", ['{"event_id":"one","event_id":"two"}',
                                  '{"event_id":[]}', '{"amount":NaN}'])
def test_ambiguous_journal_stops_before_dispatch(swing_cli, monkeypatch, line):
    argv, _, _, journal = swing_cli
    broker = MockBroker()
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    journal.write_text(line + "\n")
    assert swing_trade.main(argv) != 0
    assert broker.placed == []
    assert journal.read_text() == line + "\n"


def test_a_later_reflected_sale_can_close_a_reflected_position(swing_cli, monkeypatch):
    argv, record, day, _ = swing_cli
    del argv[argv.index("BBB") - 1:argv.index("BBB") + 1]

    class PostingMock(MockBroker):
        def submit_order(self, order, client_order_id):
            receipt = super().submit_order(order, client_order_id)
            if order.side == "buy":
                self._positions[order.symbol] = order.notional_usd
            else:
                self._positions.pop(order.symbol)
            self._deployed = sum(self._positions.values())
            self._buying_power = 300 - self._deployed
            return receipt

    broker = PostingMock(buying_power_usd=300)
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) == 0
    next_day = day + timedelta(days=1)
    broker.fill_session = "2026-12-11"
    monkeypatch.setattr(swing_trade, "_confirmed_decision_day", lambda _: next_day)
    monkeypatch.setattr(swing_trade, "_now",
                        lambda: datetime.fromisoformat("2026-12-11T10:00:00-05:00"))
    for symbol in ("AAA", "BBB"):
        write_pos(record, symbol, [(next_day, 0, "ok")])
    assert swing_trade.main(argv) == 0
    assert broker.get_account().positions == frozenset()
    assert [o.side for o in broker.placed] == ["buy", "sell"]


def only_aaa(argv):
    i = argv.index("BBB")
    return argv[:i-1] + argv[i+1:]


def test_terminal_order_correction_blocks_the_next_symbol(swing_cli, monkeypatch):
    argv, _, _, journal = swing_cli
    broker = MockBroker()
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(only_aaa(argv)) == 0
    client, = broker._orders
    original = broker._orders[client]
    broker._orders[client] = replace(original, status="cancelled", filled_quantity=1.5, executions=())
    assert swing_trade.main(argv) != 0
    broker._orders[client] = original
    assert swing_trade.main(argv) != 0
    assert [o.symbol for o in broker.placed] == ["AAA"]
    assert "swing_risk_halted" in journal.read_text()


@pytest.mark.parametrize("change", ["open_order", "cash", "shares"])
def test_new_order_requires_the_account_to_balance(swing_cli, monkeypatch, change):
    argv, _, _, _ = swing_cli
    broker = MockBroker(buying_power_usd=1000)
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(only_aaa(argv)) == 0
    broker._positions = {"AAA": 250 if change == "cash" else 40}
    broker._deployed = broker._positions["AAA"]
    broker._buying_power = 1000 if change == "cash" else 750
    if change == "open_order":
        broker._positions = {"AAA": 250}
        broker._deployed = 250
        broker._buying_power = 750
        broker.open_order_ids = {"outside"}
    assert swing_trade.main(argv) != 0
    assert [o.symbol for o in broker.placed] == ["AAA"]


def test_halt_during_the_last_buy_is_reported_and_fill_retained(swing_cli, monkeypatch):
    argv, _, _, journal = swing_cli
    del argv[argv.index("BBB") - 1:argv.index("BBB") + 1]

    class HaltOnFill(MockBroker):
        def place_order(self, order):
            fill = super().place_order(order)
            Path("HALT").touch()
            return fill

    broker = HaltOnFill()
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) != 0
    events = swing_order_events(journal)
    assert events[-1]["event"] == "swing_halted"
    assert any(e.get("status") == "filled" for e in events)
    assert [o.symbol for o in broker.placed] == ["AAA"]


def _swing_rows():
    db = swing_trade.SWING_STATE / "swing_orders.sqlite3"
    with sqlite3.connect(db) as connection:
        connection.row_factory = sqlite3.Row
        return [dict(row) for row in connection.execute("SELECT * FROM swing_orders")]


def _swing_row(client_id):
    return next(row for row in _swing_rows() if row["client_order_id"] == client_id)


def observe_evidence(tmp_path, monkeypatch, *, approval_status=None, order_status=None,
                     filled=0.0, executions=()):
    """Reserve one intent and observe fabricated evidence; return (intent, row, events)."""
    identity = BrokerIdentity("mock", "acct")
    marks = pd.DataFrame({"open": 100, "close": 100},
                         index=pd.bdate_range("2026-12-09", periods=4))
    monkeypatch.setattr(swing_risk, "_prices", lambda *_: marks)
    monkeypatch.setattr(swing_risk, "_opens", lambda _: marks["open"])
    with swing_orders.locked_ledger(tmp_path / "ledger.sqlite3", identity) as ledger:
        intent = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True)
        snapshot = _receipt_snapshot(
            intent, identity, broker="broker-1" if order_status is not None else None,
            status=order_status, filled=filled, executions=executions,
            approval_id="apr-1" if approval_status is not None else None,
            approval_status=approval_status)
        updated = swing_orders.observe(ledger, intent, snapshot)
        row = dict(ledger.execute("SELECT * FROM swing_orders").fetchone())
        events = [json.loads(r["payload"]) for r in
                  ledger.execute("SELECT payload FROM swing_events ORDER BY rowid")]
    return updated, row, events


EXEC_100 = (Execution("exec-100", "2026-12-10", 1.0, 100.0),)
EXEC_250 = (Execution("exec-250", "2026-12-10", 2.5, 100.0),)
EXEC_40 = (Execution("exec-40", "2026-12-10", 0.4, 100.0),)
EXEC_41 = (Execution("exec-41", "2026-12-10", 0.4, 100.0),)


def _marks():
    return pd.DataFrame({"open": 100, "close": 100},
                        index=pd.bdate_range("2026-12-09", periods=4))


def _evidence_ledger(tmp_path, monkeypatch):
    identity = BrokerIdentity("mock", "acct")
    monkeypatch.setattr(swing_risk, "_prices", lambda *_: _marks())
    monkeypatch.setattr(swing_risk, "_opens", lambda _: _marks()["open"])
    return identity, tmp_path / "ledger.sqlite3", Journal(tmp_path / "audit.jsonl")


def _receipt_snapshot(intent, identity, *, broker="broker-1", status="partially_filled",
                      filled=40.0, executions=(), approval_id=None, approval_status=None):
    """A receipt at $100 per share, so ``filled`` can be given in dollars."""
    dollar_order = intent.requested_quantity is None
    return OrderSnapshot(intent.client_order_id, broker, status, round(filled / 100, 8), identity,
                         intent.symbol, intent.side,
                         intent.requested_notional_usd if dollar_order else None,
                         None if broker is None else
                         intent.requested_notional_usd / 100 if dollar_order else intent.requested_quantity,
                         100.0 if broker is not None and dollar_order else None,
                         executions, approval_id=approval_id, approval_status=approval_status)


def _feed(ledger, journal, intent, snapshot):
    return swing_orders._receipt(ledger, SimpleNamespace(), journal, intent,
                                 lambda: snapshot)


def _stored(ledger, client_id):
    return dict(ledger.execute("SELECT * FROM swing_orders WHERE client_order_id = ?",
                               (client_id,)).fetchone())


def _intent(ledger, client_id):
    return swing_orders.Intent(**_stored(ledger, client_id))


def _halt(ledger):
    return ledger.execute("SELECT halt FROM swing_owner").fetchone()[0]


def _fills(ledger, client_id):
    return [row[0] for row in ledger.execute(
        "SELECT execution_id FROM swing_fills WHERE client_order_id = ? ORDER BY rowid",
        (client_id,))]


@pytest.mark.parametrize(("approval_status", "order_status", "filled", "executions",
                          "expected", "terminal"), [
    (None, None, 0.0, (), "unknown", False),
    ("pending", None, 0.0, (), "approval_pending", False),
    ("approved", None, 0.0, (), "awaiting_order", False),
    ("auto-approved", None, 0.0, (), "awaiting_order", False),
    ("declined", None, 0.0, (), "declined", True),
    ("expired", None, 0.0, (), "expired", True),
    (None, "new", 0.0, (), "submitted", False),
    (None, "locate_completed", 0.0, (), "submitted", False),
    (None, "queued", 0.0, (), "submitted", False),
    (None, "unconfirmed", 0.0, (), "submitted", False),
    (None, "confirmed", 0.0, (), "submitted", False),
    (None, "inactive", 0.0, (), "inactive", False),
    (None, "partially_filled", 100.0, EXEC_100, "partially_filled", False),
    (None, "pending_cancelled", 100.0, EXEC_100, "cancel_pending", False),
    (None, "pending_cancelled", 0.0, (), "cancel_pending", False),
    (None, "filled", 250.0, EXEC_250, "filled", True),
    (None, "rejected", 0.0, (), "rejected", True),
    (None, "failed", 0.0, (), "failed", True),
    (None, "voided", 0.0, (), "voided", True),
    (None, "cancelled", 100.0, EXEC_100, "canceled", True),
    (None, "cancelled", 0.0, (), "canceled", True),
    (None, "partially_filled_rest_cancelled", 100.0, EXEC_100, "canceled", True),
    (None, "unsupported_state", 0.0, (), "unknown", False),
    ("approved", "new", 0.0, (), "submitted", False),
    ("pending", "new", 0.0, (), "unknown", False),
    ("declined", "new", 0.0, (), "unknown", False),
])
def test_published_broker_evidence_maps_to_one_lifecycle(
        tmp_path, monkeypatch, approval_status, order_status, filled, executions,
        expected, terminal):
    updated, row, events = observe_evidence(
        tmp_path, monkeypatch, approval_status=approval_status, order_status=order_status,
        filled=filled, executions=executions)
    assert updated.status == expected and row["status"] == expected
    assert swing_orders.is_terminal(expected) == terminal
    if expected in {"declined", "expired", "rejected", "failed", "voided"}:
        assert row["filled_notional_usd"] == 0.0
    if expected == "unknown":
        # Verified columns stay empty; the unresolved event carries the raw evidence
        # and any credible identifiers are pinned without a status claim.
        assert events[-1]["event"] == "swing_order_unresolved"
        assert row["broker_status"] is None and row["approval_status"] is None
        assert events[-1]["observed_order_status"] == order_status
        assert events[-1]["observed_approval_status"] == approval_status
        assert events[-1]["observed_filled_quantity"] == filled / 100
        assert row["broker_order_id"] == ("broker-1" if order_status is not None else None)
        assert row["approval_id"] == ("apr-1" if approval_status is not None else None)
        assert events[-1]["observed_broker_order_id"] == row["broker_order_id"]
        assert events[-1]["observed_approval_id"] == row["approval_id"]
    else:
        if order_status is not None:
            assert row["broker_status"] == order_status and row["broker_order_id"] == "broker-1"
        if approval_status is not None:
            assert row["approval_status"] == approval_status and row["approval_id"] == "apr-1"


def test_pending_approval_is_durable_and_never_resubmits(swing_cli, monkeypatch):
    argv, _, _, journal = swing_cli
    broker = LifecycleMockBroker()
    broker.approval_status = "pending"
    broker.order_visible = False
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) != 0
    assert swing_trade.main(argv) != 0  # restart sees the same pending approval
    assert [o.symbol for o in broker.placed] == ["AAA"]
    client_id, = broker.receipts
    assert broker.submit_calls == [client_id]
    row = _swing_row(client_id)
    assert row["status"] == "approval_pending"
    assert row["approval_id"] and row["approval_id"] != client_id
    assert row["broker_order_id"] is None and row["broker_status"] is None
    assert row["filled_notional_usd"] == 0.0
    events = [e for e in swing_order_events(journal)
              if e.get("client_order_id") == client_id and e["event"] == "swing_order_status"]
    assert [e["status"] for e in events] == ["approval_pending"]  # repeat was a no-op


def test_approval_precedes_delayed_order_visibility(swing_cli, monkeypatch):
    argv, _, _, journal = swing_cli
    broker = LifecycleMockBroker()
    broker.approval_status = "approved"
    broker.order_visible = False
    broker.status, broker.filled_usd = "filled", 250.0
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) != 0
    client_id, = broker.receipts
    row = _swing_row(client_id)
    assert row["status"] == "awaiting_order" and row["approval_status"] == "approved"
    assert row["broker_order_id"] is None
    receipt = broker.receipts[client_id]
    receipt.broker_order_id = broker.order_ids[client_id]
    receipt.status, receipt.filled_quantity = "new", 0.0
    assert swing_trade.main(argv) != 0
    row = _swing_row(client_id)
    assert row["status"] == "submitted" and row["broker_status"] == "new"
    assert row["broker_order_id"] == broker.order_ids[client_id]
    receipt.status, receipt.filled_quantity = "filled", 2.5
    broker.order_visible = True
    assert swing_trade.main(argv) == 0
    assert [o.symbol for o in broker.placed] == ["AAA", "BBB"]
    statuses = [e["status"] for e in swing_order_events(journal)
                if e.get("client_order_id") == client_id and e["event"] == "swing_order_status"]
    assert statuses == ["awaiting_order", "submitted", "filled"]


def test_distinct_ids_are_kept_and_approval_reuse_is_rejected(swing_cli, monkeypatch):
    argv, _, _, _ = swing_cli
    broker = LifecycleMockBroker()
    broker.approval_status = "approved"
    broker.status, broker.filled_usd = "filled", 250.0
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) == 0
    assert [o.symbol for o in broker.placed] == ["AAA", "BBB"]
    rows = _swing_rows()
    assert len(rows) == 2
    for row in rows:
        assert len({row["client_order_id"], row["approval_id"], row["broker_order_id"]}) == 3
    aaa, bbb = sorted(rows, key=lambda r: r["symbol"])
    broker.receipts[bbb["client_order_id"]].approval_id = aaa["approval_id"]
    assert swing_trade.main(argv) != 0
    assert [o.symbol for o in broker.placed] == ["AAA", "BBB"]


@pytest.mark.parametrize("outcome", ["declined", "expired"])
def test_declined_and_expired_approvals_close_with_zero_fill(swing_cli, monkeypatch, outcome):
    argv, _, _, _ = swing_cli
    broker = LifecycleMockBroker()
    broker.approval_status = outcome
    broker.order_visible = False
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) == 0
    assert [o.symbol for o in broker.placed] == ["AAA", "BBB"]
    for row in _swing_rows():
        assert row["status"] == outcome and row["filled_notional_usd"] == 0.0
    assert swing_trade.main(argv) == 0
    assert [o.symbol for o in broker.placed] == ["AAA", "BBB"]


@pytest.mark.parametrize(("ending", "final_status", "final_filled"), [
    ("cancelled", "canceled", 40.0),
    ("filled", "filled", 250.0),
])
def test_pending_cancel_keeps_partial_until_confirmed(swing_cli, monkeypatch, ending,
                                                     final_status, final_filled):
    argv, _, _, _ = swing_cli
    broker = LifecycleMockBroker()
    broker.status = "pending_cancelled"
    broker.filled_usd = 40.0
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) != 0
    assert [o.symbol for o in broker.placed] == ["AAA"]
    client_id, = broker.receipts
    row = _swing_row(client_id)
    assert row["status"] == "cancel_pending" and row["filled_notional_usd"] == 40.0
    assert row["broker_status"] == "pending_cancelled"
    receipt = broker.receipts[client_id]
    receipt.status, receipt.filled_quantity = ending, final_filled / 100
    broker.status, broker.filled_usd = "filled", 250.0
    assert swing_trade.main(argv) == 0
    assert [o.symbol for o in broker.placed] == ["AAA", "BBB"]
    row = _swing_row(client_id)
    assert row["status"] == final_status and row["filled_notional_usd"] == final_filled
    db = swing_trade.SWING_STATE / "swing_orders.sqlite3"
    with sqlite3.connect(db) as connection:
        fills = connection.execute(
            "SELECT COUNT(*) FROM swing_fills WHERE client_order_id = ?",
            (client_id,)).fetchone()[0]
    assert fills == (2 if ending == "filled" else 1)


@pytest.mark.parametrize(("power", "second"), [(351.25, 249.99), (351.26, 250.0)])
def test_partial_rest_cancelled_releases_only_the_unexecuted_remainder(
        swing_cli, monkeypatch, power, second):
    argv, _, _, _ = swing_cli
    broker = LifecycleMockBroker(buying_power_usd=power)
    broker.status = "partially_filled_rest_cancelled"
    broker.filled_usd = 100.0
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) == 0
    assert [(o.symbol, o.notional_usd) for o in broker.placed] == [("AAA", 250.0), ("BBB", second)]
    row = _swing_row(next(iter(broker.receipts)))
    assert row["status"] == "canceled" and row["filled_notional_usd"] == 100.0


def test_unknown_state_preserves_the_verified_partial(swing_cli, monkeypatch):
    argv, _, _, journal = swing_cli
    broker = LifecycleMockBroker()
    broker.status = "partially_filled"
    broker.filled_usd = 40.0
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) != 0
    client_id, = broker.receipts
    broker.receipts[client_id].status = "mystery_state"
    assert swing_trade.main(argv) != 0
    assert [o.symbol for o in broker.placed] == ["AAA"]
    row = _swing_row(client_id)
    assert row["status"] == "partially_filled" and row["filled_notional_usd"] == 40.0
    assert row["broker_status"] == "partially_filled"
    db = swing_trade.SWING_STATE / "swing_orders.sqlite3"
    with sqlite3.connect(db) as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM swing_fills WHERE client_order_id = ?",
            (client_id,)).fetchone()[0] == 1
    assert any(e["event"] == "swing_order_unresolved" for e in swing_order_events(journal))


@pytest.mark.parametrize("fault", ["conflicting_outcome", "missing_approval"])
def test_conflicting_or_missing_approval_blocks_without_overwrite(swing_cli, monkeypatch, fault):
    argv, _, _, _ = swing_cli
    broker = LifecycleMockBroker()
    broker.approval_status = "approved"
    broker.order_visible = False
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) != 0
    client_id, = broker.receipts
    receipt = broker.receipts[client_id]
    if fault == "conflicting_outcome":
        receipt.approval_status = "declined"
    else:
        receipt.approval_id = receipt.approval_status = None
    assert swing_trade.main(argv) != 0
    assert [o.symbol for o in broker.placed] == ["AAA"]
    row = _swing_row(client_id)
    assert row["status"] == "awaiting_order" and row["approval_status"] == "approved"


def test_timeout_after_approval_creation_recovers_without_resubmission(swing_cli, monkeypatch):
    argv, _, _, journal = swing_cli
    broker = LifecycleMockBroker()
    broker.approval_status = "pending"
    broker.order_visible = False
    broker.timeout = True
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) != 0
    assert [o.symbol for o in broker.placed] == ["AAA"]
    client_id, = broker.receipts
    approval_id = broker.receipts[client_id].approval_id
    # A changed journal, managed scope and a fresh run all recover by lookup.
    broker.timeout = False
    new_journal = journal.with_name("recovered.jsonl")
    new_argv = [str(new_journal) if arg == str(journal) else arg for arg in argv]
    i = new_argv.index("AAA")
    del new_argv[i - 1:i + 1]
    assert swing_trade.main(new_argv) != 0
    assert client_id in broker.lookups and [o.symbol for o in broker.placed] == ["AAA"]
    receipt = broker.receipts[client_id]
    receipt.approval_status = "approved"
    receipt.broker_order_id = broker.order_ids[client_id]
    receipt.status, receipt.filled_quantity = "filled", 2.5
    broker.order_visible = True
    broker.approval_status = "approved"
    broker.status, broker.filled_usd = "filled", 250.0
    assert swing_trade.main(new_argv) == 0
    assert [o.symbol for o in broker.placed] == ["AAA", "BBB"]
    assert _swing_row(client_id)["approval_id"] == approval_id
    assert len(broker.submit_calls) == len(set(broker.submit_calls)) == 2


def test_failed_audit_during_approval_transition_rolls_back(swing_cli, monkeypatch):
    argv, _, _, _ = swing_cli
    broker = LifecycleMockBroker()
    broker.approval_status = "pending"
    broker.order_visible = False
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) != 0
    client_id, = broker.receipts
    broker.receipts[client_id].approval_status = "approved"
    original = swing_orders.record

    def fail(ledger, event, **fields):
        if event == "swing_order_status":
            raise sqlite3.OperationalError("simulated audit failure")
        original(ledger, event, **fields)

    monkeypatch.setattr(swing_orders, "record", fail)
    assert swing_trade.main(argv) != 0
    row = _swing_row(client_id)
    assert row["status"] == "approval_pending" and row["approval_status"] == "pending"
    monkeypatch.setattr(swing_orders, "record", original)
    assert swing_trade.main(argv) != 0
    row = _swing_row(client_id)
    assert row["status"] == "awaiting_order" and row["approval_status"] == "approved"
    assert [o.symbol for o in broker.placed] == ["AAA"]


def test_conflicting_approval_evidence_cannot_erase_a_disputed_fill(swing_cli, monkeypatch):
    argv, _, _, _ = swing_cli
    broker = LifecycleMockBroker()
    broker.approval_status = "pending"
    broker.order_visible = False
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) != 0
    client_id, = broker.receipts
    receipt = broker.receipts[client_id]
    # Order evidence arrives without the pending approval: pin it, dispute the fill.
    receipt.approval_id = receipt.approval_status = None
    receipt.broker_order_id = broker.order_ids[client_id]
    receipt.status, receipt.filled_quantity = "partially_filled", 0.4
    broker.order_visible = True
    assert swing_trade.main(argv) != 0
    row = _swing_row(client_id)
    assert row["status"] == "approval_pending" and row["approval_status"] == "pending"
    assert row["broker_order_id"] == broker.order_ids[client_id]
    assert row["disputed_quantity"] == 0.4
    # Across another restart a clean decline still cannot close the intent.
    receipt.approval_id = f"approval-{client_id}"
    receipt.approval_status = "declined"
    receipt.broker_order_id = receipt.status = None
    receipt.filled_quantity = 0.0
    receipt.executions = ()
    assert swing_trade.main(argv) != 0
    row = _swing_row(client_id)
    assert row["status"] == "approval_pending" and row["filled_notional_usd"] == 0.0
    assert row["broker_order_id"] == broker.order_ids[client_id]
    assert row["disputed_quantity"] == 0.4
    assert [o.symbol for o in broker.placed] == ["AAA"]


@pytest.mark.parametrize("namespace", ["approval", "order"])
def test_identifier_collision_keeps_the_independent_evidence(swing_cli, monkeypatch, namespace):
    argv, _, _, journal = swing_cli

    class Colliding(LifecycleMockBroker):
        def submit_order(self, order, client_order_id):
            receipt = super().submit_order(order, client_order_id)
            if order.symbol == "BBB":
                other = next(key for key in self.receipts if key != client_order_id)
                stolen = self.receipts[other]
                if namespace == "approval":
                    receipt.approval_id = stolen.approval_id
                else:
                    receipt.broker_order_id = stolen.broker_order_id
            return receipt

    broker = Colliding()
    broker.approval_status = "approved"
    broker.status, broker.filled_usd = "filled", 250.0
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) != 0
    assert [o.symbol for o in broker.placed] == ["AAA", "BBB"]
    _, bbb_id = list(broker.receipts)
    bbb = _swing_row(bbb_id)
    assert bbb["status"] == "unknown" and bbb["filled_notional_usd"] is None
    assert bbb["disputed_quantity"] == 2.5
    assert bbb["approval_status"] is None and bbb["broker_status"] is None
    if namespace == "approval":
        assert bbb["approval_id"] is None
        assert bbb["broker_order_id"] == broker.order_ids[bbb_id]
    else:
        assert bbb["approval_id"] == f"approval-{bbb_id}"
        assert bbb["broker_order_id"] is None
    last = [e for e in swing_order_events(journal)
            if e.get("client_order_id") == bbb_id][-1]
    assert last["event"] == "swing_order_unresolved"
    # A clean zero-fill decline cannot close the disputed intent either, but the
    # nonconflicting approval id is now pinned.
    receipt = broker.receipts[bbb_id]
    receipt.approval_id = f"approval-{bbb_id}"
    receipt.approval_status = "declined"
    receipt.broker_order_id = receipt.status = None
    receipt.filled_quantity = 0.0
    receipt.executions = ()
    assert swing_trade.main(argv) != 0
    bbb = _swing_row(bbb_id)
    assert bbb["disputed_quantity"] == 2.5 and bbb["broker_status"] is None
    assert bbb["approval_id"] == f"approval-{bbb_id}"
    # With an order already pinned, an approval outcome alone is not evidence about it.
    assert (bbb["status"], bbb["approval_status"]) == (
        ("unknown", None) if namespace == "approval" else ("declined", "declined"))
    if namespace == "approval":
        assert bbb["broker_order_id"] == broker.order_ids[bbb_id]
    assert [o.symbol for o in broker.placed] == ["AAA", "BBB"]
    assert broker.submit_calls.count(bbb_id) == 1


@pytest.mark.parametrize(("verified", "observed"), [
    ("approved", "auto-approved"), ("auto-approved", "approved")])
@pytest.mark.parametrize("visible", [False, True])
def test_verified_approval_outcome_cannot_swap(swing_cli, monkeypatch, verified,
                                               observed, visible):
    argv, _, _, _ = swing_cli
    broker = LifecycleMockBroker()
    broker.approval_status = verified
    broker.order_visible = visible
    broker.status, broker.filled_usd = "filled", 250.0
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(only_aaa(argv) if visible else argv) == (0 if visible else 1)
    client_id, = broker.receipts
    assert _swing_row(client_id)["approval_status"] == verified
    broker.receipts[client_id].approval_status = observed
    assert swing_trade.main(argv) != 0
    row = _swing_row(client_id)
    assert row["approval_status"] == verified
    assert row["status"] == ("filled" if visible else "awaiting_order")
    with sqlite3.connect(swing_trade.SWING_STATE / "swing_orders.sqlite3") as db:
        assert db.execute("SELECT halt FROM swing_owner").fetchone()[0] is None
    assert [o.symbol for o in broker.placed] == ["AAA"]


@pytest.mark.parametrize(("first", "second"), [
    ("cancelled", "partially_filled_rest_cancelled"),
    ("partially_filled_rest_cancelled", "cancelled"),
])
def test_a_final_state_may_change_its_spelling(swing_cli, monkeypatch, first, second):
    argv, _, _, journal = swing_cli
    broker = LifecycleMockBroker()
    broker.status, broker.filled_usd = first, 100.0
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(only_aaa(argv)) == 0
    client_id, = broker.receipts
    before = _swing_row(client_id)
    assert before["status"] == "canceled" and before["broker_status"] == first
    receipt = broker.receipts[client_id]
    receipt.status = second
    assert swing_trade.main(only_aaa(argv)) == 0
    assert _swing_row(client_id) == {**before, "broker_status": second}
    with sqlite3.connect(swing_trade.SWING_STATE / "swing_orders.sqlite3") as db:
        assert db.execute("SELECT halt FROM swing_owner").fetchone()[0] is None
    statuses = [e for e in swing_order_events(journal)
                if e.get("client_order_id") == client_id and e["event"] == "swing_order_status"]
    assert [e["broker_status"] for e in statuses] == [first, second]


def test_a_final_state_without_its_details_rewrites_nothing(tmp_path, monkeypatch):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    with swing_orders.locked_ledger(path, identity) as ledger:
        key = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), False).client_order_id
        done = _receipt_snapshot(_intent(ledger, key), identity, status="cancelled",
                                 executions=(Execution("a", "2026-12-10", 0.4, 100.0),))
        assert _feed(ledger, journal, _intent(ledger, key), done).status == "canceled"
        before = _stored(ledger, key)
        bare = replace(done, status="partially_filled_rest_cancelled", executions=())
        assert _feed(ledger, journal, _intent(ledger, key), bare).status == "unknown"
        assert _stored(ledger, key) == before and _halt(ledger) is None


def test_late_approval_evidence_cannot_rewrite_a_terminal_fill(swing_cli, monkeypatch):
    argv, _, _, _ = swing_cli
    broker = LifecycleMockBroker()
    broker.status, broker.filled_usd = "filled", 250.0
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(only_aaa(argv)) == 0
    client_id, = broker.receipts
    before = _swing_row(client_id)
    assert before["approval_id"] is None and before["broker_status"] == "filled"
    receipt = broker.receipts[client_id]
    receipt.approval_id, receipt.approval_status = "late-approval", "approved"
    assert swing_trade.main(argv) != 0
    assert _swing_row(client_id) == before
    with sqlite3.connect(swing_trade.SWING_STATE / "swing_orders.sqlite3") as db:
        assert db.execute("SELECT halt FROM swing_owner").fetchone()[0] is None
    receipt.approval_id = receipt.approval_status = None
    assert swing_trade.main(only_aaa(argv)) == 0


@pytest.mark.parametrize("fault", ["unknown_state", "none_amount", "nan_amount"])
def test_unknown_terminal_evidence_blocks_without_a_permanent_halt(swing_cli, monkeypatch,
                                                                 fault):
    argv, _, _, _ = swing_cli
    broker = LifecycleMockBroker()
    broker.status, broker.filled_usd = "filled", 250.0
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(only_aaa(argv)) == 0
    client_id, = broker.receipts
    receipt = broker.receipts[client_id]
    if fault == "unknown_state":
        receipt.status = "mystery_state"
    elif fault == "none_amount":
        receipt.filled_quantity = None
    else:
        receipt.filled_quantity = float("nan")
    assert swing_trade.main(argv) != 0
    row = _swing_row(client_id)
    assert row["status"] == "filled" and row["filled_notional_usd"] == 250.0
    with sqlite3.connect(swing_trade.SWING_STATE / "swing_orders.sqlite3") as db:
        assert db.execute("SELECT halt FROM swing_owner").fetchone()[0] is None
    receipt.status, receipt.filled_quantity = "filled", 2.5
    assert swing_trade.main(only_aaa(argv)) == 0


def test_unresolved_receipt_cannot_trigger_a_simulated_cancel(swing_cli, monkeypatch):
    argv, _, _, journal = swing_cli

    class CountingBroker(LifecycleMockBroker):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.cancels = 0

        def cancel_simulated(self, key, broker_id):
            self.cancels += 1
            return super().cancel_simulated(key, broker_id)

    broker = CountingBroker()
    broker.status, broker.filled_usd = "partially_filled", 40.0
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) != 0
    client_id, = broker.receipts
    # A persistent stop makes the cancel path eligible for this order.
    with swing_orders.locked_ledger(
            swing_trade.SWING_STATE / "swing_orders.sqlite3",
            broker.get_swing_identity()) as ledger:
        with ledger:
            ledger.execute("UPDATE swing_owner SET halt = 'test stop'")
    receipt = broker.receipts[client_id]
    receipt.status = "pending_cancelled"
    receipt.filled_quantity = 0.0
    receipt.executions = ()
    assert swing_trade.main(argv) != 0
    assert broker.cancels == 0
    with sqlite3.connect(swing_trade.SWING_STATE / "swing_orders.sqlite3") as db:
        assert db.execute("SELECT COUNT(*) FROM swing_cancels").fetchone()[0] == 0
    assert "swing_mock_cancel_requested" not in journal.read_text()


@pytest.mark.parametrize("namespace", ["approval", "order", "missing_approval"])
def test_untrusted_receipt_never_persists_executions(tmp_path, monkeypatch, namespace):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    with swing_orders.locked_ledger(path, identity) as ledger:
        owner = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True)
        victim = swing_orders.reserve(ledger, "2026-12-09", Order("BBB", "buy", 250.0), True)
        _feed(ledger, journal, owner, _receipt_snapshot(
            owner, identity, broker="B1", status="new", filled=0.0,
            approval_id="A", approval_status="approved"))
        evidence = {"broker": "B2", "status": "partially_filled", "filled": 40.0,
                    "executions": EXEC_40}
        if namespace == "approval":
            evidence.update(approval_id="A", approval_status="approved")
        elif namespace == "order":
            evidence.update(broker="B1", approval_id="apr-v", approval_status="approved")
        else:
            _feed(ledger, journal, victim, _receipt_snapshot(
                victim, identity, broker=None, status=None, filled=0.0,
                approval_id="apr-v", approval_status="pending"))
        # Reconciliation always starts from the stored row, never a stale intent.
        victim_id = victim.client_order_id
        victim = _intent(ledger, victim_id)
        _feed(ledger, journal, victim, _receipt_snapshot(victim, identity, **evidence))
        row = _stored(ledger, victim_id)
        assert _fills(ledger, victim_id) == [] and _halt(ledger) is None
        assert row["disputed_quantity"] == 0.4
        assert (row["status"], row["broker_order_id"], row["approval_id"]) == {
            "approval": ("unknown", "B2", None),
            "order": ("unknown", None, "apr-v"),
            "missing_approval": ("approval_pending", "B2", "apr-v"),
        }[namespace]
    # Across a restart a genuine receipt with different execution ids verifies.
    with swing_orders.locked_ledger(path, identity) as ledger:
        victim = _intent(ledger, victim_id)
        _feed(ledger, journal, victim, _receipt_snapshot(
            victim, identity, broker="B2", status="partially_filled", filled=40.0,
            executions=EXEC_41, approval_id="apr-v", approval_status="approved"))
        row = _stored(ledger, victim_id)
        assert row["status"] == "partially_filled" and row["filled_notional_usd"] == 40.0
        assert row["disputed_quantity"] == 0.0
        assert _fills(ledger, victim_id) == ["exec-41"]
        assert _halt(ledger) is None


def test_reference_backfill_cannot_roll_back_a_growing_dispute(tmp_path, monkeypatch):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    exec_x = Execution("exec-x", "2026-12-10", 0.4, 100.0)
    exec_y = Execution("exec-y", "2026-12-10", 0.2, 100.0)

    def no_opens(_):
        raise ValueError("no opens")

    with swing_orders.locked_ledger(path, identity) as ledger:
        intent = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True)
        other = swing_orders.reserve(ledger, "2026-12-09", Order("BBB", "buy", 250.0), True)
        _feed(ledger, journal, other, _receipt_snapshot(
            other, identity, broker="B9", status="new", filled=0.0,
            approval_id="A", approval_status="approved"))
        monkeypatch.setattr(swing_risk, "_opens", no_opens)
        _feed(ledger, journal, intent, _receipt_snapshot(
            intent, identity, broker="B", status="partially_filled", filled=40.0,
            executions=(exec_x,)))
        intent_id = intent.client_order_id
        row = _stored(ledger, intent_id)
        assert row["status"] == "partially_filled" and row["filled_notional_usd"] == 40.0
        assert _fills(ledger, intent_id) == ["exec-x"]
        assert ledger.execute("SELECT reference FROM swing_fills").fetchone()[0] == ""
    monkeypatch.setattr(swing_risk, "_opens", lambda _: _marks()["open"])
    with swing_orders.locked_ledger(path, identity) as ledger:
        intent = _intent(ledger, intent_id)
        _feed(ledger, journal, intent, _receipt_snapshot(
            intent, identity, broker="B", status="partially_filled", filled=60.0,
            executions=(exec_x, exec_y), approval_id="A", approval_status="approved"))
        row = _stored(ledger, intent_id)
        assert row["disputed_quantity"] == 0.6
        assert _fills(ledger, intent_id) == ["exec-x"]
        assert ledger.execute("SELECT reference FROM swing_fills").fetchone()[0] == ""
        assert _halt(ledger) is None
    with swing_orders.locked_ledger(path, identity) as ledger:
        assert _stored(ledger, intent_id)["disputed_quantity"] == 0.6
        assert _fills(ledger, intent_id) == ["exec-x"]
        assert _halt(ledger) is None


@pytest.mark.parametrize("conflict", [False, True])
@pytest.mark.parametrize("fault", ["overfill", "zero_cancel", "changed_exec",
                                   "terminal_correction"])
def test_only_trusted_contradictions_halt(tmp_path, monkeypatch, fault, conflict):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    with swing_orders.locked_ledger(path, identity) as ledger:
        intent = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True)
        if fault == "terminal_correction":
            _feed(ledger, journal, intent, _receipt_snapshot(
                intent, identity, broker="B", status="filled", filled=250.0,
                executions=EXEC_250))
        else:
            _feed(ledger, journal, intent, _receipt_snapshot(
                intent, identity, broker="B", status="partially_filled", filled=40.0,
                executions=EXEC_40))
        intent_id = intent.client_order_id
    with swing_orders.locked_ledger(path, identity) as ledger:
        intent = _intent(ledger, intent_id)
        terminal = fault == "terminal_correction"
        evidence = {"broker": "C" if conflict else "B"}
        if fault == "overfill":
            evidence.update(status="partially_filled", filled=300.0, executions=EXEC_40)
        elif fault == "zero_cancel":
            evidence.update(status="cancelled", filled=0.0, executions=())
        elif fault == "changed_exec":
            evidence.update(status="partially_filled", filled=40.0, executions=EXEC_41)
        else:
            evidence.update(status="cancelled", filled=200.0, executions=())
        _feed(ledger, journal, intent, _receipt_snapshot(intent, identity, **evidence))
        row = _stored(ledger, intent_id)
        assert row["status"] == ("filled" if terminal else "partially_filled")
        assert row["filled_notional_usd"] == (250.0 if terminal else 40.0)
        assert _fills(ledger, intent_id) == (["exec-250"] if terminal else ["exec-40"])
        if conflict:
            assert _halt(ledger) is None
            # Only more than the confirmed fill is disputed, even if it is more than the order.
            assert row["disputed_quantity"] == (3.0 if fault == "overfill" else 0.0)
        else:
            assert _halt(ledger) is not None


@pytest.mark.parametrize("namespace", ["approval", "order"])
@pytest.mark.parametrize("bad", [[], {}])
def test_malformed_identifier_cannot_reach_the_ownership_query(
        tmp_path, monkeypatch, namespace, bad):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    with swing_orders.locked_ledger(path, identity) as ledger:
        intent = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True)
        _feed(ledger, journal, intent, _receipt_snapshot(
            intent, identity, broker=bad if namespace == "order" else "B",
            status="partially_filled", filled=40.0,
            executions=EXEC_40,
            approval_id=bad if namespace == "approval" else "apr-1",
            approval_status="approved"))
        intent_id = intent.client_order_id
        row = _stored(ledger, intent_id)
        assert _fills(ledger, intent_id) == [] and _halt(ledger) is None
        assert row["status"] == "unknown" and row["disputed_quantity"] == 0.4
        if namespace == "approval":
            assert row["broker_order_id"] == "B" and row["approval_id"] is None
        else:
            assert row["broker_order_id"] is None and row["approval_id"] == "apr-1"
    with swing_orders.locked_ledger(path, identity) as ledger:
        intent = _intent(ledger, intent_id)
        _feed(ledger, journal, intent, _receipt_snapshot(
            intent, identity, broker=None, status=None, filled=0.0, executions=(),
            approval_id="apr-d", approval_status="declined"))
        row = _stored(ledger, intent_id)
        assert row["status"] == "unknown" and row["disputed_quantity"] == 0.4
        assert _halt(ledger) is None


@pytest.mark.parametrize("evidence", [
    {"broker": "B", "status": None, "approval_id": "A", "approval_status": "approved"},
    {"broker": None, "status": "new"},
    {"broker": "B", "status": "new", "approval_id": "A"},
    {"broker": "B", "status": "new", "approval_status": "approved"},
    {"broker": "B", "status": "new", "filled": 40.0, "executions": True},
    {"broker": "B", "status": "rejected", "filled": 40.0, "executions": True},
    {"broker": None, "status": None, "filled": 40.0, "executions": True,
     "approval_id": "A", "approval_status": "declined"},
])
def test_incomplete_or_contradictory_evidence_stays_unresolved(tmp_path, monkeypatch, evidence):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    evidence = {"filled": 0.0, **evidence}
    evidence["executions"] = EXEC_40 if evidence.get("executions") else ()
    with swing_orders.locked_ledger(path, identity) as ledger:
        intent = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True)
        _feed(ledger, journal, intent, _receipt_snapshot(intent, identity, **evidence))
        row = _stored(ledger, intent.client_order_id)
        assert row["status"] == "unknown" and not row["filled_notional_usd"]
        assert row["disputed_quantity"] == evidence["filled"] / 100
        # The state is doubtful, but a trade listed under a broker order is remembered.
        assert _fills(ledger, intent.client_order_id) == [
            e.execution_id for e in evidence["executions"] if evidence["broker"]]
        assert _halt(ledger) is None


@pytest.mark.parametrize("evidence", [
    {"status": "mystery", "filled": 300.0}, {"status": [], "filled": 300.0},
    {"status": "cancelled", "filled": 0.0, "executions": True},
    {"status": "cancelled", "filled": 0.0, "executions": ({},)},
    {"status": "new", "filled": 0.0, "broker": 10**5000},
    {"status": "new", "filled": 0.0, "broker": [10**5000]},
])
def test_malformed_or_unknown_evidence_never_halts(tmp_path, monkeypatch, evidence):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    with swing_orders.locked_ledger(path, identity) as ledger:
        intent = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True)
        _feed(ledger, journal, intent, _receipt_snapshot(intent, identity, **evidence))
        assert _halt(ledger) is None
        assert _stored(ledger, intent.client_order_id)["status"] == "unknown"


@pytest.mark.parametrize("spelling", ["cancelled", "partially_filled_rest_cancelled"])
def test_terminal_order_cannot_gain_an_execution(tmp_path, monkeypatch, spelling):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    extra = Execution("exec-extra", "2026-12-10", 1e-9, 100.0, 9.0)
    with swing_orders.locked_ledger(path, identity) as ledger:
        intent = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True)
        _feed(ledger, journal, intent, _receipt_snapshot(
            intent, identity, status="cancelled", executions=EXEC_40))
        key = intent.client_order_id
        assert _stored(ledger, key)["status"] == "canceled"
    with swing_orders.locked_ledger(path, identity) as ledger:
        _feed(ledger, journal, _intent(ledger, key), _receipt_snapshot(
            intent, identity, status=spelling, executions=(*EXEC_40, extra)))
        assert _fills(ledger, key) == ["exec-40"]
        assert "executions exceed" in _halt(ledger)


def test_unstorable_identifier_keeps_the_dispute(tmp_path, monkeypatch):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    with swing_orders.locked_ledger(path, identity) as ledger:
        intent = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True)
        _feed(ledger, journal, intent, _receipt_snapshot(
            intent, identity, broker="\ud800", executions=EXEC_40,
            approval_id="A", approval_status="approved"))
        row = _stored(ledger, intent.client_order_id)
        assert (row["disputed_quantity"], row["broker_order_id"], row["approval_id"]) == (0.4, None, "A")


@pytest.mark.parametrize("malformed_first", [True, False])
def test_execution_order_cannot_decide_a_halt(tmp_path, monkeypatch, malformed_first):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    changed = replace(EXEC_40[0], fee_usd=1.0)
    with swing_orders.locked_ledger(path, identity) as ledger:
        intent = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True)
        _feed(ledger, journal, intent, _receipt_snapshot(intent, identity, executions=EXEC_40))
        _feed(ledger, journal, _intent(ledger, intent.client_order_id), _receipt_snapshot(
            intent, identity, executions=({}, changed) if malformed_first else (changed, {})))
        assert _halt(ledger) is None
        assert _stored(ledger, intent.client_order_id)["status"] == "partially_filled"


@pytest.mark.parametrize("status,filled,executions,halts", [
    ("filled", 250.0, (), True), ("cancelled", 0.0, (), True),
    ("filled", float("nan"), EXEC_40, False), ("cancelled", 30.0, EXEC_40, False),  # contradict themselves
])
def test_only_a_coherent_terminal_correction_halts(tmp_path, monkeypatch, status, filled, executions, halts):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    with swing_orders.locked_ledger(path, identity) as ledger:
        intent = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True)
        _feed(ledger, journal, intent, _receipt_snapshot(
            intent, identity, status="cancelled", executions=EXEC_40))
        _feed(ledger, journal, _intent(ledger, intent.client_order_id), _receipt_snapshot(
            intent, identity, status=status, filled=filled, executions=executions))
        assert ("corrected a terminal order" in (_halt(ledger) or "")) == halts


def test_failed_cancellation_records_the_contradicting_receipt(swing_cli, monkeypatch):
    argv, _, _, journal = swing_cli

    class ErasingBroker(LifecycleMockBroker):
        def cancel_simulated(self, key, broker_id):
            receipt = self.receipts[key] = copy.copy(self.receipts[key])
            receipt.status, receipt.filled_quantity, receipt.executions = "cancelled", 0.0, ()

    broker = ErasingBroker()
    broker.status, broker.filled_usd = "partially_filled", 40.0
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) != 0
    with swing_orders.locked_ledger(swing_trade.SWING_STATE / "swing_orders.sqlite3",
                                    broker.get_swing_identity()) as ledger:
        with ledger:
            ledger.execute("UPDATE swing_owner SET halt = 'test stop'")
    assert swing_trade.main(argv) != 0
    events = [json.loads(line) for line in journal.read_text().splitlines()]
    last = [e for e in events if "observed_order_status" in e][-1]
    assert (last["observed_order_status"], last["observed_filled_quantity"]) == ("cancelled", 0.0)


def _confirmed(ledger, journal, identity, status, **kw):
    """An order whose first $40 execution is verified."""
    intent = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True)
    _feed(ledger, journal, intent, _receipt_snapshot(intent, identity, status=status, executions=EXEC_40, **kw))
    assert _fills(ledger, intent.client_order_id) == ["exec-40"]
    return intent.client_order_id


def test_terminal_order_remembers_a_larger_disputed_fill(tmp_path, monkeypatch):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    with swing_orders.locked_ledger(path, identity) as ledger:
        key = _confirmed(ledger, journal, identity, "cancelled")
        for status, filled in (("mystery", 60.0), ("cancelled", 40.0)):
            intent = _intent(ledger, key)
            seen = _feed(ledger, journal, intent, _receipt_snapshot(
                intent, identity, status=status, filled=filled, executions=EXEC_40))
            row = _stored(ledger, key)
            assert seen.status == "unknown" and _halt(ledger) is None
            assert (row["status"], row["filled_notional_usd"], row["disputed_quantity"]) == ("canceled", 40.0, 0.6)


def test_mismatched_total_cannot_hide_a_terminal_execution(tmp_path, monkeypatch):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    with swing_orders.locked_ledger(path, identity) as ledger:
        intent = _intent(ledger, _confirmed(ledger, journal, identity, "cancelled"))
        extra = Execution("exec-20", "2026-12-10", 0.2, 100.0)
        _feed(ledger, journal, intent, _receipt_snapshot(
            intent, identity, status="partially_filled_rest_cancelled", executions=(*EXEC_40, extra)))
        assert "executions exceed" in _halt(ledger)


def test_dispute_cannot_hide_a_changed_execution(tmp_path, monkeypatch):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    with swing_orders.locked_ledger(path, identity) as ledger:
        key = _confirmed(ledger, journal, identity, "partially_filled")
        for status, filled, fee in (("mystery", 60.0, 0), ("cancelled", 40.0, 1.0)):
            assert _halt(ledger) is None
            intent = _intent(ledger, key)
            _feed(ledger, journal, intent, _receipt_snapshot(
                intent, identity, status=status, filled=filled, executions=(replace(EXEC_40[0], fee_usd=fee),)))
        assert "changed" in _halt(ledger)


def test_approval_outcome_is_kept_while_the_open_is_missing(tmp_path, monkeypatch):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    opens = swing_risk._opens

    def no_opens(_):
        raise ValueError("no opens")

    with swing_orders.locked_ledger(path, identity) as ledger:
        monkeypatch.setattr(swing_risk, "_opens", no_opens)
        key = _confirmed(ledger, journal, identity, "partially_filled",
                         approval_id="A", approval_status="approved")
        assert _stored(ledger, key)["approval_status"] == "approved"
        monkeypatch.setattr(swing_risk, "_opens", opens)
        intent = _intent(ledger, key)
        seen = _feed(ledger, journal, intent, _receipt_snapshot(
            intent, identity, status="cancelled", executions=EXEC_40,
            approval_id="A", approval_status="auto-approved"))
        assert seen.status == "unknown" and _stored(ledger, key)["approval_status"] == "approved"


@pytest.mark.parametrize("fault", ["disappeared", "reference"])
def test_dispute_cannot_hide_a_lost_execution_or_changed_open(tmp_path, monkeypatch, fault):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    with swing_orders.locked_ledger(path, identity) as ledger:
        key = _confirmed(ledger, journal, identity, "partially_filled")
        intent = _intent(ledger, key)
        _feed(ledger, journal, intent, _receipt_snapshot(
            intent, identity, status="mystery", filled=60.0, executions=EXEC_40))
        assert _halt(ledger) is None
        if fault == "reference":
            changed = swing_risk._opens("AAA") * 0.999
            monkeypatch.setattr(swing_risk, "_opens", lambda _: changed)
        intent = _intent(ledger, key)
        _feed(ledger, journal, intent, _receipt_snapshot(
            intent, identity, status="cancelled", executions=EXEC_41 if fault == "disappeared" else EXEC_40))
        assert ("executions exceed" if fault == "disappeared" else fault) in _halt(ledger)


@pytest.mark.parametrize("fault", ["lock", "pragma", "tables", "owner", "binding"])
@pytest.mark.parametrize("known", [False, True])
def test_a_failed_first_setup_can_be_repeated(tmp_path, monkeypatch, fault, known):
    """Codex's sequence: storage fails once while a new ledger is set up. One that exists must never be removed."""
    identity, path = MockBroker().get_swing_identity(), tmp_path / "state" / "ledger.sqlite3"
    if known:
        with swing_orders.locked_ledger(path, identity) as ledger:
            swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True)
    failed = []

    def failing(name, original, matches=lambda *_: True):
        def call(*args):
            if matches(*args):
                failed.append(name)
                raise BlockingIOError if name == "lock" else sqlite3.OperationalError("simulated failure")
            return original(*args)
        return call

    connection = sqlite3.Connection
    with monkeypatch.context() as env:
        if fault == "lock":
            env.setattr(swing_orders.fcntl, "flock", failing("lock", None))
        elif fault == "binding":
            env.setattr(swing_orders.os, "fsync", failing("binding", None))
        elif fault == "tables":
            env.setattr(swing_orders.Ledger, "executescript", failing("tables", None), raising=False)
        else:
            text = "PRAGMA synchronous" if fault == "pragma" else "swing_owner"
            env.setattr(swing_orders.Ledger, "execute", failing(
                fault, connection.execute, lambda self, sql, *_: text in sql), raising=False)
        try:
            with swing_orders.locked_ledger(path, identity):
                pass
        except (ValueError, sqlite3.Error):
            assert failed
        else:
            assert known and not failed  # an existing ledger needs neither its tables nor its binding again
    assert known or not list(path.parent.iterdir())
    with swing_orders.locked_ledger(path, identity) as ledger:
        assert ledger.execute("SELECT count(*) FROM swing_orders").fetchone()[0] == known


def test_a_failed_first_setup_removes_only_its_own_files(tmp_path, monkeypatch):
    identity, path = MockBroker().get_swing_identity(), tmp_path / "state" / "ledger.sqlite3"

    def swap(*_):
        path.with_suffix(".lock").rename(tmp_path / "old")
        path.with_suffix(".lock").write_text("someone else's")
        raise sqlite3.OperationalError("simulated failure")

    monkeypatch.setattr(swing_orders.Ledger, "executescript", swap, raising=False)
    with pytest.raises(sqlite3.Error), swing_orders.locked_ledger(path, identity):
        pass
    assert [file.read_text() for file in path.parent.iterdir()] == ["someone else's"]


def test_a_failure_while_a_new_ledger_is_used_keeps_it(tmp_path):
    identity, path = MockBroker().get_swing_identity(), tmp_path / "state" / "ledger.sqlite3"
    with pytest.raises(RuntimeError), swing_orders.locked_ledger(path, identity) as ledger:
        swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True)
        raise RuntimeError
    with swing_orders.locked_ledger(path, identity) as ledger:
        assert ledger.execute("SELECT count(*) FROM swing_orders").fetchone()[0] == 1


@pytest.mark.parametrize("call", range(4))
def test_one_storage_failure_cannot_strand_an_unsent_order(tmp_path, monkeypatch, call):
    """Codex's sequence: the order is refused before dispatch, and removing it from the ledger fails once."""
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    order, broker, left = Order("AAA", "buy", 250.0), MockBroker(), []

    def execute(self, *args):
        if left and left[0] == 0:
            left.clear()
            raise sqlite3.OperationalError("simulated storage failure")
        left[:] = [n - 1 for n in left]
        return sqlite3.Connection.execute(self, *args)

    def refuse():
        left.append(call)
        raise ValueError("session closed")

    monkeypatch.setattr(swing_orders.Ledger, "execute", execute, raising=False)
    with swing_orders.locked_ledger(path, identity) as ledger:
        intent = swing_orders.reserve(ledger, "2026-12-09", order, True)
        with pytest.raises(ValueError, match="session closed"):
            swing_orders.submit(ledger, broker, journal, intent, broker.price(order), refuse)
        assert call > 1 or not left  # the failure did happen
        left.clear()
        assert not broker.placed and ledger.execute("SELECT count(*) FROM swing_orders").fetchone()[0] == 0
        assert sum("swing_order_not_sent" in row[0] for row in ledger.execute(
            "SELECT payload FROM swing_events")) == 1


def test_the_mark_of_an_unreadable_receipt_survives_one_storage_failure(tmp_path, monkeypatch):
    """Codex's sequence: a fill of 9007199254740993 cannot be processed, and storing that fails once."""
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    original, failures = swing_orders.record, iter([True])

    def fail(ledger, event, **fields):
        if event == "swing_order_unresolved" and next(failures, False):
            raise sqlite3.OperationalError("simulated storage failure")
        original(ledger, event, **fields)

    with swing_orders.locked_ledger(path, identity) as ledger:
        key = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True).client_order_id
        monkeypatch.setattr(swing_orders, "record", fail)
        for status, filled in (("partially_filled", 9007199254740993), ("cancelled", 0.0)):
            intent = _intent(ledger, key)
            receipt = replace(_receipt_snapshot(intent, identity, status=status), filled_quantity=filled)
            assert _feed(ledger, journal, intent, receipt).status == "unknown"
            assert _stored(ledger, key)["unreadable"]
        assert not next(failures, False)


@pytest.mark.parametrize("call", range(3))
def test_one_storage_failure_cannot_lose_the_first_open(tmp_path, monkeypatch, call):
    identity, path, _ = _evidence_ledger(tmp_path, monkeypatch)
    calls = iter(range(99))

    def execute(self, *args):
        if next(calls) == call:
            raise sqlite3.OperationalError("simulated storage failure")
        return sqlite3.Connection.execute(self, *args)

    with swing_orders.locked_ledger(path, identity) as ledger:
        with monkeypatch.context() as env:
            env.setattr(swing_orders.Ledger, "execute", execute, raising=False)
            assert swing_orders.next_open(ledger, "AAA", "2026-12-09") == 100
        monkeypatch.setattr(swing_risk, "_opens", lambda _: _marks()["open"] * .99)
        assert swing_orders.next_open(ledger, "AAA", "2026-12-09") == 100
        assert _halt(ledger) == "reference price changed"


def test_missing_open_cannot_hide_a_reversed_execution(tmp_path, monkeypatch):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)

    def no_opens(_):
        raise ValueError("no opens")

    monkeypatch.setattr(swing_risk, "_opens", no_opens)
    with swing_orders.locked_ledger(path, identity) as ledger:
        intent = _intent(ledger, _confirmed(ledger, journal, identity, "partially_filled"))
        _feed(ledger, journal, intent, _receipt_snapshot(intent, identity, status="cancelled", filled=0.0))
        assert "reversed" in _halt(ledger)


@pytest.mark.parametrize("status,filled,executions,halt", [
    ("pending_cancelled", 0.0, (), None),        # a stale view of an open order only blocks
    ("cancelled", 40.0, (), None),               # so does a final receipt missing its details
    ("cancelled", 30.0, (), None),
    ("cancelled", 30.0, EXEC_40, None),          # or one that contradicts itself
    ("cancelled", 0.0, (), "reversed"),
])
def test_smaller_or_incomplete_receipt_after_a_confirmed_fill(
        tmp_path, monkeypatch, status, filled, executions, halt):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    with swing_orders.locked_ledger(path, identity) as ledger:
        key = _confirmed(ledger, journal, identity, "partially_filled")
        intent = _intent(ledger, key)
        seen = _feed(ledger, journal, intent, _receipt_snapshot(
            intent, identity, status=status, filled=filled, executions=executions))
        assert seen.status == "unknown" and _fills(ledger, key) == ["exec-40"]
        assert _halt(ledger) is None if halt is None else halt in _halt(ledger)


@pytest.mark.parametrize("status,filled,executions,halt", [
    ("cancelled", 60.0, (), None),
    ("cancelled", 60.0, EXEC_40, None),
    ("pending_cancelled", 0.0, (), None),
    ("partially_filled", 40.0, EXEC_40, None),
    ("cancelled", 30.0, EXEC_40, None),
    ("cancelled", 0.0, (), "corrected"),
    ("filled", 250.0, (), "corrected"),
])
def test_terminal_order_blocks_on_late_news_and_halts_on_contradiction(
        tmp_path, monkeypatch, status, filled, executions, halt):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    with swing_orders.locked_ledger(path, identity) as ledger:
        key = _confirmed(ledger, journal, identity, "cancelled")
        intent = _intent(ledger, key)
        seen = _feed(ledger, journal, intent, _receipt_snapshot(
            intent, identity, status=status, filled=filled, executions=executions))
        assert seen.status == "unknown" and _stored(ledger, key)["status"] == "canceled"
        assert _halt(ledger) is None if halt is None else halt in _halt(ledger)


def test_one_receipt_uses_one_reference_price(tmp_path, monkeypatch):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    opens, reads = swing_risk._opens, []

    def refreshed(symbol):
        reads.append(symbol)
        return opens(symbol) * (1 + .01 * (len(reads) - 1))

    with swing_orders.locked_ledger(path, identity) as ledger:
        monkeypatch.setattr(swing_risk, "_opens", refreshed)
        _confirmed(ledger, journal, identity, "partially_filled")
        assert len(reads) == 1


def test_honest_but_late_broker_never_halts(tmp_path, monkeypatch):
    """Stale, repeated, out-of-order or detail-free news about one real order only ever blocks."""
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    opens, rng = swing_risk._opens, random.Random(0)
    first, second, last = (Execution(f"e{i}", "2026-12-10", q, 100.0) for i, q in enumerate((.4, .2, 1.9)))

    def flaky(symbol):
        if rng.random() < .3:
            raise ValueError("no opens")
        return opens(symbol)

    for trial in range(40):
        final = rng.choice([("filled", 250.0, (first, second, last)),
                            ("cancelled", 60.0, (first, second)),
                            ("partially_filled_rest_cancelled", 60.0, (first, second))])
        approved = {"approval_id": "A", "approval_status": "approved"}
        news = [{"broker": None, "status": None, "filled": 0.0, "approval_id": "A", "approval_status": "pending"},
                {"broker": None, "status": None, "filled": 0.0, **approved}]
        news += [{"status": status, "filled": filled, "executions": executions, **approved}
                 for status, filled, executions in (
                     ("new", 0.0, ()), ("partially_filled", 40.0, (first,)),
                     ("partially_filled", 60.0, (first, second)), ("pending_cancelled", 60.0, (first, second)), final)]
        news += [{**item, "executions": item["executions"][n:]} for item in news
                 for n in range(1, len(item.get("executions", ())) + 1)]
        with swing_orders.locked_ledger(path.with_name(f"{trial}.sqlite3"), identity) as ledger:
            monkeypatch.setattr(swing_risk, "_opens", flaky)
            key = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True).client_order_id
            told = []
            for item in rng.choices(news, k=rng.randrange(1, 9)):
                before = _fills(ledger, key)
                told.append((item["status"], item["filled"], len(item.get("executions", ()))))
                _feed(ledger, journal, _intent(ledger, key), _receipt_snapshot(
                    _intent(ledger, key), identity, **item))
                assert _halt(ledger) is None, (final[0], told)
                assert set(before) <= set(_fills(ledger, key))
            monkeypatch.setattr(swing_risk, "_opens", opens)
            _feed(ledger, journal, _intent(ledger, key), _receipt_snapshot(
                _intent(ledger, key), identity, status=final[0], filled=final[1], executions=final[2], **approved))
            row = _stored(ledger, key)
            assert row["filled_notional_usd"] == final[1] and row["status"] in ("filled", "canceled"), (final[0], told)


def test_contradicting_broker_never_resolves_quietly(tmp_path, monkeypatch):
    """Once a trusted trade or final state was seen, a different story halts or keeps blocking."""
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    opens, rng = swing_risk._opens, random.Random(0)
    first, second, other, last = (Execution(f"e{i}", "2026-12-10", q, 100.0)
                                  for i, q in enumerate((.4, .2, .4, 1.9)))

    def flaky(symbol):
        if rng.random() < .3:
            raise ValueError("no opens")
        return opens(symbol)

    for trial in range(40):
        told = [("partially_filled", 40.0, (first,)), ("partially_filled", 60.0, (first, second)),
                ("pending_cancelled", 60.0, (first, second)), ("cancelled", 60.0, (first, second)),
                ("partially_filled", 60.0, ()), ("cancelled", 60.0, ()), ("mystery", 60.0, (first, second))]
        lie = rng.choice([("cancelled", 0.0, ()), ("cancelled", 60.0, (second, other)),
                          ("filled", 250.0, (second, other, last)),
                          ("cancelled", 60.0, (replace(first, price_usd=100.1, quantity=.4 / 1.001), second)),
                          ("filled", 250.0, (first, second, last))])
        proof = [t for t in told if t[0] != "mystery" and (
            t[0] == "cancelled" if lie[2][:1] == (first,) else t[2])]
        story = rng.choices(told, k=rng.randrange(5))
        story.insert(rng.randrange(len(story) + 1), rng.choice(proof))
        with swing_orders.locked_ledger(path.with_name(f"{trial}.sqlite3"), identity) as ledger:
            monkeypatch.setattr(swing_risk, "_opens", flaky)
            key = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True).client_order_id
            for status, filled, executions in story:
                _feed(ledger, journal, _intent(ledger, key), _receipt_snapshot(
                    _intent(ledger, key), identity, status=status, filled=filled, executions=executions))
                assert _halt(ledger) is None, story
            monkeypatch.setattr(swing_risk, "_opens", opens)
            for _ in range(2):
                seen = _feed(ledger, journal, _intent(ledger, key), _receipt_snapshot(
                    _intent(ledger, key), identity, status=lie[0], filled=lie[1], executions=lie[2]))
                assert _halt(ledger) or not swing_orders.is_terminal(seen.status), (lie, story)


def test_resolution_agrees_with_all_earlier_trusted_evidence(tmp_path, monkeypatch):
    """Random receipts, honest or not. Whatever resolves without a halt contradicts nothing trusted before it."""
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    rng = random.Random(0)
    trades = [Execution(f"e{i}", "2026-12-10", q, 100.0) for i, q in enumerate((.4, .2, 1.9, .4, .2))]
    canceled = {"cancelled": "canceled", "partially_filled_rest_cancelled": "canceled", "filled": "filled"}
    resolved = 0
    for trial in range(60):
        def receipt():
            listed = tuple(sorted(rng.sample(trades[:3] if rng.random() < .7 else trades, rng.randrange(4)),
                                  key=lambda t: t.execution_id))
            total = round(sum(t.quantity for t in listed) * 100, 6)
            amount = total if rng.random() < .7 else rng.choice([0.0, 40.0, 60.0, 250.0])
            status = "filled" if amount == 250 else rng.choice(
                ["new", "mystery"] if not amount else ["partially_filled", "pending_cancelled", "mystery", *canceled][:5])
            return status, amount, listed, rng.choice(["approved", "approved", "approved", "auto-approved", "pending"])

        story, approval = [], None
        pool = [receipt() for _ in range(3)]
        with swing_orders.locked_ledger(path.with_name(f"{trial}.sqlite3"), identity) as ledger:
            key = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True).client_order_id
            for status, amount, listed, outcome in rng.choices(pool, k=5):
                seen = _feed(ledger, journal, _intent(ledger, key), _receipt_snapshot(
                    _intent(ledger, key), identity, status=status, filled=amount, executions=listed,
                    approval_id="A", approval_status=outcome))
                if _halt(ledger):
                    break
                total = sum(t.quantity for t in listed) * 100
                if status == "mystery" or outcome == "pending" or approval not in (None, outcome):
                    assert not swing_orders.is_terminal(seen.status)
                    continue  # not evidence: unrecognized, premature or against the approval on file
                approval = outcome
                final = canceled.get(status)
                coherent = total <= amount + 1e-6 and not (final == "canceled" and amount in (0, 250))
                if swing_orders.is_terminal(seen.status):
                    resolved += 1
                    for old_final, old_amount, old, complete in story:
                        assert set(old) <= set(listed) and old_amount <= amount, (story, status, amount)
                        assert old_final is None or (old_final, old_amount) == (final, amount), (story, status, amount)
                        assert not (old_final and complete) or old == listed, (story, status, amount)
                if coherent:
                    story.append((final, amount, listed, abs(total - amount) < 1e-6))
    assert resolved >= 5


A, B, C, D, Z = (Execution(name, "2026-12-10", shares, 100.0)
                 for name, shares in (("a", .4), ("b", .2), ("c", 1.9), ("d", .6), ("z", .4)))


@pytest.mark.parametrize("story,outcome", [
    # A final receipt fixes the final quantity, even before its executions arrive.
    ([("partially_filled", 60, ()), ("cancelled", 40, (A,)), ("cancelled", 60, (A, B))], "halt"),
    ([("partially_filled", 40, ()), ("cancelled", 0, ()), ("cancelled", 40, (A,))], "halt"),
    ([("cancelled", 40, ()), ("cancelled", 60, (A, B))], "halt"),
    ([("cancelled", 40, ()), ("cancelled", 60, ()), ("cancelled", 60, (A, B))], "halt"),
    ([("partially_filled", 40, (A,)), ("cancelled", 40, ()), ("cancelled", 60, (A, B))], "halt"),
    ([("cancelled", 60, ()), ("cancelled", 40, (A,))], "halt"),
    # Two final quantities never settle an order, in any order of arrival.
    ([("cancelled", 60, ()), ("cancelled", 40, ()), ("cancelled", 60, (A, B))], "halt"),
    ([("cancelled", 60, ()), ("cancelled", 40, ()), ("cancelled", 40, (A,))], "blocked"),
    ([("cancelled", 40, ()), ("cancelled", 60, ()), ("cancelled", 40, (A,))], "blocked"),
    ([("cancelled", 60, (A, B)), ("cancelled", 40, ()), ("cancelled", 60, (A, B))], "halt"),
    ([("cancelled", 60, ()), ("cancelled", 60, (B,)), ("cancelled", 60, (A, B))], "resolved"),
    # Every execution ever listed must be in the final list, unchanged.
    ([("partially_filled", 60, (A,)), ("filled", 250, (Z, B, C))], "halt"),
    ([("partially_filled", 60, (A,)), ("partially_filled", 60, (Z, B))], "blocked"),
    ([("partially_filled", 60, (A,)), ("partially_filled", 60, (Z, B)), ("cancelled", 60, (Z, B))], "halt"),
    ([("partially_filled", 60, (A,)), ("partially_filled", 60, (Z, B)), ("cancelled", 100, (A, Z, B))], "resolved"),
    ([("partially_filled", 60, (A,)), ("filled", 250, (replace(A, quantity=.3), B, C))], "halt"),
    # Of two complete lists, the smaller is contained in the larger.
    ([("partially_filled", 40, (A,)), ("partially_filled", 100, ()), ("partially_filled", 60, (D,)),
      ("cancelled", 100, (A, D))], "halt"),
    ([("partially_filled", 60, (A, B)), ("partially_filled", 40, (A,)), ("partially_filled", 20, (B,))], "halt"),
    ([("partially_filled", 40, (A,)), ("partially_filled", 60, (A, B)), ("partially_filled", 20, (B,))], "halt"),
    # Together, all lists fit in the order, even when cheap fills keep the cost within it.
    ([("partially_filled", 100, (replace(D, price_usd=80.0),)),
      ("partially_filled", 200, (replace(C, price_usd=80.0),)),
      ("partially_filled", 60, (replace(A, price_usd=80.0),))], "halt"),
    ([("cancelled", 100, (A, B, Z)), ("partially_filled", 60, (A, B)), ("partially_filled", 40, (Z,))], "halt"),
    ([("partially_filled", 60, (A, B)), ("partially_filled", 40, (Z,))], "halt"),
    ([("partially_filled", 40, (A,)), ("mystery", 60, ()), ("partially_filled", 40, (Z,))], "halt"),
    # Honest but late: an older complete list arrives after a newer incomplete one.
    ([("partially_filled", 60, (B,)), ("partially_filled", 40, (A,)), ("cancelled", 60, (A, B))], "resolved"),
    ([("partially_filled", 60, (A, B)), ("partially_filled", 40, (A,)), ("cancelled", 60, (A, B))], "resolved"),
    # The list is ahead of the cumulative quantity.
    ([("partially_filled", 40, (A,)), ("partially_filled", 40, (A, B)), ("cancelled", 60, (A, B))], "resolved"),
    ([("partially_filled", 40, (A,)), ("partially_filled", 40, (A, B)), ("cancelled", 40, (A,))], "halt"),
    ([("partially_filled", 40, (A,)), ("partially_filled", 40, (D,)), ("cancelled", 100, (A, D))], "resolved"),
    ([("new", 40, (A,)), ("new", 0, (B,)), ("cancelled", 60, (A, B))], "resolved"),
    # A final receipt that contradicts itself proves no state, whether it comes first or last.
    ([("cancelled", 20, (A,)), ("filled", 250, (A, B, C))], "resolved"),
    ([("filled", 250, (A, B, C)), ("cancelled", 20, (A,))], "blocked"),
    ([("filled", 250, (A, B, C)), ("cancelled", 20, (A,)), ("filled", 250, (A, B, C))], "resolved"),
])
def test_receipts_must_fit_one_history(tmp_path, monkeypatch, story, outcome):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    with swing_orders.locked_ledger(path, identity) as ledger:
        key = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True).client_order_id
        for status, amount, listed in story:
            seen = _feed(ledger, journal, _intent(ledger, key), _receipt_snapshot(
                _intent(ledger, key), identity, status=status, filled=amount, executions=listed))
            if _halt(ledger):
                break
        assert (_halt(ledger) is not None) == (outcome == "halt")
        assert outcome == "halt" or swing_orders.is_terminal(seen.status) == (outcome == "resolved")


@pytest.mark.parametrize("news", [
    [("mystery", 60.0, ()), ("cancelled", 40.0, EXEC_40), ("cancelled", 60.0, EXEC_40 + EXEC_41)],
    [("half", 40.0, ()), ("declined", 0.0, ()), ("filled", 250.0, EXEC_250)],
    [("partially_filled", 60.0, ()), ("partially_filled", 40.0, EXEC_40), ("swapped", 60.0, EXEC_40 + EXEC_41)],
    [("partially_filled", 60.0, ()), ("swapped", 60.0, EXEC_40 + EXEC_41)],
])
def test_a_dispute_cannot_hide_a_final_receipt_or_an_approval_outcome(tmp_path, monkeypatch, news):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    with swing_orders.locked_ledger(path, identity) as ledger:
        key = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True).client_order_id
        for status, amount, executions in news:
            executions = tuple(replace(e, quantity=.2) if e.execution_id == "exec-41" else e for e in executions)
            kind = {"approval_id": "A", "approval_status": "approved"}
            if status == "half":
                kind = {"broker": None}
            elif status == "declined":
                kind = {"broker": None, "approval_id": "A", "approval_status": "declined"}
            elif status == "swapped":
                kind["approval_status"] = "auto-approved"
            seen = _feed(ledger, journal, _intent(ledger, key), _receipt_snapshot(
                _intent(ledger, key), identity, filled=amount, executions=executions,
                status={"half": None, "declined": None, "swapped": "cancelled"}.get(status, status), **kind))
            assert not swing_orders.is_terminal(seen.status)


@pytest.mark.parametrize("before,after,halt", [
    ([("partially_filled", 60.0, 2), ("cancelled", 60.0, 1)], ("cancelled", 60.0, 2), None),
    ([("no bar", 40.0, 1)], ("filled", 250.0, 3), "corrected"),
    ([("partially_filled", 60.0, 0), ("partially_filled", 40.0, 1)], ("cancelled", 60.0, -1), "executions exceed"),
    ([("cancelled", 60.0, 0), ("partially_filled", 60.0, 2)], ("filled", 250.0, 3), "corrected"),
    ([("mystery", 60.0, 0), ("rejected", 0.0, 0)], ("filled", 250.0, 3), "corrected"),
    ([("cancelled", 30.0, 1)], ("filled", 250.0, 3), None),  # trades above the amount prove nothing
])
def test_trusted_facts_survive_an_unresolved_receipt(tmp_path, monkeypatch, before, after, halt):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    opens = swing_risk._opens
    trades = tuple(Execution(f"e{i}", "2026-12-10", q, 100.0) for i, q in enumerate((.4, .2, 1.9)))

    def no_opens(_):
        raise ValueError("no opens")

    with swing_orders.locked_ledger(path, identity) as ledger:
        key = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True).client_order_id
        for status, filled, count in (*before, after):
            monkeypatch.setattr(swing_risk, "_opens", no_opens if status == "no bar" else opens)
            seen = _feed(ledger, journal, _intent(ledger, key), _receipt_snapshot(
                _intent(ledger, key), identity, status="cancelled" if status == "no bar" else status, filled=filled,
                executions=trades[:count] if count >= 0 else (Execution("swap", "2026-12-10", .6, 100.0),)))
            if (status, filled, count) != after:
                assert not swing_orders.is_terminal(seen.status) and _halt(ledger) is None
        assert swing_orders.is_terminal(seen.status) if halt is None else halt in _halt(ledger)


def test_budget_refuses_an_execution_without_its_open(tmp_path, monkeypatch):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)

    def no_opens(_):
        raise ValueError("no opens")

    monkeypatch.setattr(swing_risk, "_opens", no_opens)
    with swing_orders.locked_ledger(path, identity) as ledger:
        key = _confirmed(ledger, journal, identity, "cancelled")
        assert _stored(ledger, key)["status"] == "canceled"
        with pytest.raises(ValueError, match="waiting for its next open"):
            swing_orders.budget(ledger, SimpleNamespace(identity=identity, account=None), "2026-12-10", tmp_path, QUOTE)


def test_execution_cannot_belong_to_two_orders(tmp_path, monkeypatch):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    with swing_orders.locked_ledger(path, identity) as ledger:
        _confirmed(ledger, journal, identity, "partially_filled")
        other = swing_orders.reserve(ledger, "2026-12-09", Order("BBB", "buy", 250.0), True)
        _feed(ledger, journal, other, _receipt_snapshot(other, identity, broker="B2", executions=EXEC_40))
        assert "reused" in _halt(ledger)


def test_unstorable_execution_id_keeps_the_dispute(tmp_path, monkeypatch):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    with swing_orders.locked_ledger(path, identity) as ledger:
        intent = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True)
        _feed(ledger, journal, intent, _receipt_snapshot(
            intent, identity, executions=(replace(EXEC_40[0], execution_id="\ud800"),)))
        assert _stored(ledger, intent.client_order_id)["disputed_quantity"] == 0.4


@pytest.mark.parametrize("amount", [float("nan"), -0.01, None])
def test_an_unusable_fill_proves_nothing_but_cannot_hide_its_trades(tmp_path, monkeypatch, amount):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    with swing_orders.locked_ledger(path, identity) as ledger:
        def feed(key, status, filled, executions):
            return _feed(ledger, journal, _intent(ledger, key), replace(_receipt_snapshot(
                _intent(ledger, key), identity, broker=key[:4], status=status, executions=executions),
                filled_quantity=filled))

        first, second = (swing_orders.reserve(ledger, "2026-12-09", Order(symbol, "buy", 250.0), True).client_order_id
                         for symbol in ("AAA", "BBB"))
        # A malformed neighbor discards the list, but its good entry still has to be explained.
        assert feed(first, "filled", amount, (*EXEC_40, {})).status == "unknown"
        assert _fills(ledger, first) == [] and _stored(ledger, first)["disputed_quantity"] == .4
        assert feed(first, "cancelled", 0.0, ()).status == "unknown"
        assert feed(second, "filled", amount, EXEC_41).status == "unknown" and _halt(ledger) is None
        assert _fills(ledger, second) == ["exec-41"]
        feed(second, "cancelled", 0.0, ())
        assert "executions exceed" in _halt(ledger)


def test_a_final_state_without_a_usable_fill_is_not_final(tmp_path, monkeypatch):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    with swing_orders.locked_ledger(path, identity) as ledger:
        key = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True).client_order_id
        for status, amount, listed in (("cancelled", float("nan"), (A,)), ("filled", 250, (A, B, C))):
            seen = _feed(ledger, journal, _intent(ledger, key), _receipt_snapshot(
                _intent(ledger, key), identity, status=status, filled=amount, executions=listed))
            assert "a" in _fills(ledger, key)
        assert seen.status == "filled" and _halt(ledger) is None


@pytest.mark.parametrize("neighbor", [
    replace(EXEC_41[0], quantity=float("nan")), replace(EXEC_41[0], session="2026-12-11"), EXEC_40[0]])
def test_only_good_entries_of_a_malformed_list_count_once(tmp_path, monkeypatch, neighbor):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    with swing_orders.locked_ledger(path, identity) as ledger:
        key = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True).client_order_id
        _feed(ledger, journal, _intent(ledger, key), _receipt_snapshot(
            _intent(ledger, key), identity, filled=0.0, executions=(*EXEC_40, neighbor)))
        assert _stored(ledger, key)["disputed_quantity"] == .4


@pytest.mark.parametrize("story,resolved", [
    # The first trusted order receipt settles whether there was an approval.
    ([("cancelled", 0, (), None), ("filled", 250, 3, "A"), ("filled", 250, 3, "A")], False),
    ([("filled", 250, 3, "A"), ("cancelled", 0, (), None), ("filled", 250, 3, "A")], True),
    ([("partially_filled", 60, 1, None), ("cancelled", 40, 1, "A"), ("cancelled", 60, 2, None)], True),
    ([("partially_filled", 60, 1, "A"), ("cancelled", 40, 1, None), ("cancelled", 60, 2, "A")], True),
    # An approval without a broker order has no trades to list.
    ([(None, 0, "changed", "A"), ("filled", 250, 3, "A")], True),
    ([("filled", 250, 3, "A"), (None, 0, "changed", "A"), ("filled", 250, 3, "A")], True),
])
def test_a_different_approval_history_only_blocks(tmp_path, monkeypatch, story, resolved):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    with swing_orders.locked_ledger(path, identity) as ledger:
        key = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True).client_order_id
        for status, amount, listed, approval in story:
            executions = ((replace(A, price_usd=100.1),) if listed == "changed" else (A, B, C)[:listed or 0])
            seen = _feed(ledger, journal, _intent(ledger, key), _receipt_snapshot(
                _intent(ledger, key), identity, broker=status and "broker-1", status=status, filled=amount,
                executions=executions, approval_id=approval, approval_status=approval and "approved"))
            assert _halt(ledger) is None
        assert swing_orders.is_terminal(seen.status) == resolved


def test_zero_fill_rest_cancelled_stays_unresolved(tmp_path, monkeypatch):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    with swing_orders.locked_ledger(path, identity) as ledger:
        intent = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True)
        for _ in range(2):
            updated = _feed(ledger, journal, intent, _receipt_snapshot(
                intent, identity, broker="B",
                status="partially_filled_rest_cancelled", filled=0.0, executions=()))
            assert updated.status == "unknown"
            intent = _intent(ledger, intent.client_order_id)
        row = _stored(ledger, intent.client_order_id)
        assert row["status"] == "unknown" and not swing_orders.is_terminal(row["status"])
        assert _fills(ledger, intent.client_order_id) == []
        assert _halt(ledger) is None


@pytest.mark.parametrize("setup", ["disputed", "pinned"])
def test_zero_fill_decline_cannot_release_a_disputed_or_pinned_intent(
        tmp_path, monkeypatch, setup):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    with swing_orders.locked_ledger(path, identity) as ledger:
        intent = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True)
        if setup == "disputed":
            _feed(ledger, journal, intent, _receipt_snapshot(
                intent, identity, broker=None, status=None, filled=40.0, executions=()))
        else:
            _feed(ledger, journal, intent, _receipt_snapshot(
                intent, identity, broker="B", status="new", filled=0.0, executions=()))
        intent = _intent(ledger, intent.client_order_id)
        seen = _feed(ledger, journal, intent, _receipt_snapshot(
            intent, identity, broker=None, status=None, filled=0.0, executions=(),
            approval_id="apr-d", approval_status="declined"))
        assert seen.status == "unknown"
        row = _stored(ledger, intent.client_order_id)
        assert row["status"] == ("declined" if setup == "disputed" else "submitted")
        with pytest.raises(ValueError, match="requires reconciliation"):
            swing_orders.budget(ledger, SimpleNamespace(identity=identity, account=None), "2026-12-09", tmp_path, QUOTE)
        assert row["disputed_quantity"] == (0.4 if setup == "disputed" else 0.0)
        assert _halt(ledger) is None


def QUOTE(symbol):
    return 100.0


_reads = itertools.count()


def _during(session):
    """A moment inside a session, later than every one before it."""
    return datetime.fromisoformat(f"{session}T15:00+00:00") + timedelta(microseconds=next(_reads))


def _snapshot(identity, cash, shares, session="2026-12-10"):
    """A swing account snapshot whose positions are marked at $100 per share."""
    values = {symbol: qty * 100.0 for symbol, qty in shares.items()}
    account = Account(cash, sum(values.values()), frozenset(shares), 0.0, values)
    return SwingAccount(identity, account, frozenset(), shares, dict(shares), _during(session))


def _opened_ledger(tmp_path, monkeypatch, *, shares=None, cash=10_000.0):
    """A ledger whose opening account snapshot is already recorded."""
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    Path("rec").mkdir()
    Path("rec/returns.csv").write_text("date,net\n2026-12-08,0\n")
    with swing_orders.locked_ledger(path, identity) as ledger:
        with ledger:
            swing_risk.review(ledger, _snapshot(identity, cash, shares or {}),
                              "2026-12-09", Path("rec"))
    return identity, path, journal


def _review(ledger, identity, cash, shares):
    with ledger:
        return swing_risk.review(ledger, _snapshot(identity, cash, shares),
                                 "2026-12-09", Path("rec"))


def _filled_order(ledger, journal, identity, *, symbol="AAA", side="buy", amount=250.0,
                  decision="2026-12-09", status="filled", filled=None, executions=EXEC_250,
                  broker="broker-1"):
    intent = swing_orders.reserve(ledger, decision, Order(symbol, side, amount),
                                  side == "buy")
    _feed(ledger, journal, intent, _receipt_snapshot(
        intent, identity, broker=broker, status=status,
        filled=amount if filled is None else filled, executions=executions))
    return intent.client_order_id


def _bookings(ledger):
    return sorted(r[0] for r in ledger.execute("SELECT execution_id FROM swing_bookings"))


def test_reflected_fill_needs_no_attestation_and_stays_recorded(tmp_path, monkeypatch):
    identity, path, journal = _opened_ledger(tmp_path, monkeypatch)
    with swing_orders.locked_ledger(path, identity) as ledger:
        _filled_order(ledger, journal, identity)
    # Still pending: the account has not moved, so the buy reserves cost and exposure.
    with swing_orders.locked_ledger(path, identity) as ledger:
        budget = swing_orders.budget(ledger, _snapshot(identity, 10_000.0, {}),
                                     "2026-12-09", Path("rec"), QUOTE)
        assert budget.available.buying_power_usd == pytest.approx(9_750)
        assert budget.available.total_position_value_usd == pytest.approx(250)
        assert "AAA" in budget.blocked
    # Reflected: shares and cash moved together. The reservation is released
    # and the inference records the execution as reflected evidence.
    with swing_orders.locked_ledger(path, identity) as ledger:
        budget = swing_orders.budget(ledger, _snapshot(identity, 9_750.0, {"AAA": 2.5}),
                                     "2026-12-09", Path("rec"), QUOTE)
        assert budget.available.buying_power_usd == pytest.approx(9_750)
        assert budget.available.total_position_value_usd == pytest.approx(250)
    with swing_orders.locked_ledger(path, identity) as ledger:
        assert _bookings(ledger) == ["exec-250"]


def test_pending_buy_reserves_cost_and_fee_across_restart(tmp_path, monkeypatch):
    identity, path, journal = _opened_ledger(tmp_path, monkeypatch)
    execution = Execution("exec-fee", "2026-12-10", 2.5, 100.0, 0.5)
    with swing_orders.locked_ledger(path, identity) as ledger:
        _filled_order(ledger, journal, identity, executions=(execution,))
    for _ in range(2):  # each reopen re-derives the same reservation
        with swing_orders.locked_ledger(path, identity) as ledger:
            budget = swing_orders.budget(ledger, _snapshot(identity, 10_000.0, {}),
                                         "2026-12-09", Path("rec"), QUOTE)
            assert budget.available.buying_power_usd == pytest.approx(9_749.5)
            assert budget.available.total_position_value_usd == pytest.approx(250)


@pytest.mark.parametrize("cash,shares", [(10_000.0, {"AAA": 2.5}), (9_750.0, {})])
def test_moved_shares_or_cash_without_the_other_blocks(tmp_path, monkeypatch, cash, shares):
    identity, path, journal = _opened_ledger(tmp_path, monkeypatch)
    with swing_orders.locked_ledger(path, identity) as ledger:
        _filled_order(ledger, journal, identity)
    with swing_orders.locked_ledger(path, identity) as ledger:
        with pytest.raises(ValueError, match="disagree"):
            swing_orders.budget(ledger, _snapshot(identity, cash, shares),
                                "2026-12-09", Path("rec"), QUOTE)


def test_a_reflected_fill_that_vanishes_blocks_across_restart(tmp_path, monkeypatch):
    identity, path, journal = _opened_ledger(tmp_path, monkeypatch)
    with swing_orders.locked_ledger(path, identity) as ledger:
        _filled_order(ledger, journal, identity)
        swing_orders.budget(ledger, _snapshot(identity, 9_750.0, {"AAA": 2.5}),
                            "2026-12-09", Path("rec"), QUOTE)  # records the reflection
    with swing_orders.locked_ledger(path, identity) as ledger:
        with pytest.raises(ValueError, match="disagree"):
            swing_orders.budget(ledger, _snapshot(identity, 10_000.0, {}),
                                "2026-12-09", Path("rec"), QUOTE)


@pytest.mark.parametrize("again", ["older", "same time", "newer"])
def test_a_statement_from_before_a_sale_cannot_stand_for_one_after_it(tmp_path, monkeypatch, again):
    """Codex's sequence: yesterday's purchase reaches the account late, then one share is sold.

    One share and $500 describe the account both before the purchase arrived and after the sale.
    """
    identity, path, journal = _opened_ledger(tmp_path, monkeypatch, shares={"AAA": 1.0}, cash=500.0)
    Path("rec/returns.csv").write_text("date,net\n2026-12-08,0\n2026-12-09,0\n")
    monkeypatch.setattr(swing_risk, "_performance", lambda *args: None)
    early = _snapshot(identity, 500.0, {"AAA": 1.0}, "2026-12-11")

    def budget(snapshot):
        return swing_orders.budget(ledger, snapshot, "2026-12-10", Path("rec"), QUOTE)

    with swing_orders.locked_ledger(path, identity) as ledger:
        _filled_order(ledger, journal, identity, amount=100.0, executions=(Execution("buy", "2026-12-10", 1.0, 100.0),))
        with pytest.raises(ValueError, match="share quantities disagree"):
            budget(early)
        before = _snapshot(identity, 400.0, {"AAA": 2.0}, "2026-12-11")
        budget(before)
        _filled_order(ledger, journal, identity, side="sell", amount=100.0, decision="2026-12-10",
                      broker="broker-2", executions=(Execution("sale", "2026-12-11", 1.0, 100.0),))
        assert budget(before).pending_sale  # the same statement may be read again
    with swing_orders.locked_ledger(path, identity) as ledger:
        if again == "newer":
            assert not budget(_snapshot(identity, 500.0, {"AAA": 1.0}, "2026-12-11")).pending_sale
        else:
            with pytest.raises(ValueError, match="not newer"):
                budget(early if again == "older" else replace(early, as_of=before.as_of))


def test_partial_fill_evidence_is_per_execution(tmp_path, monkeypatch):
    # A partially filled order never reaches budget's terminal check, so the
    # inference is exercised through review directly.
    identity, path, journal = _opened_ledger(tmp_path, monkeypatch)
    exec_a = Execution("exec-a", "2026-12-10", 0.4, 100.0)
    exec_b = Execution("exec-b", "2026-12-10", 0.4, 100.0)
    with swing_orders.locked_ledger(path, identity) as ledger:
        key = _filled_order(ledger, journal, identity, status="partially_filled",
                            filled=40.0, executions=(exec_a,))
        # exec-a is reflected: 0.4 shares and $40 are already in the account.
        assert _review(ledger, identity, 9_960.0, {"AAA": 0.4})[0] == {}
        assert _bookings(ledger) == ["exec-a"]
    # A second execution arrives. Only it may be pending; exec-a stays reflected.
    with swing_orders.locked_ledger(path, identity) as ledger:
        intent = _intent(ledger, key)
        _feed(ledger, journal, intent, _receipt_snapshot(
            intent, identity, status="partially_filled", filled=80.0,
            executions=(exec_a, exec_b)))
        pending, _ = _review(ledger, identity, 9_960.0, {"AAA": 0.4})
        assert pending == {key: (Fraction("0.4"), Fraction("40.005"))}
        assert _bookings(ledger) == ["exec-a"]
    # Once the account reflects the second execution too, nothing stays pending.
    with swing_orders.locked_ledger(path, identity) as ledger:
        assert _review(ledger, identity, 9_920.0, {"AAA": 0.8})[0] == {}
        assert _bookings(ledger) == ["exec-a", "exec-b"]


def test_pending_sale_blocks_buys(tmp_path, monkeypatch):
    identity, path, journal = _opened_ledger(tmp_path, monkeypatch,
                                             shares={"AAA": 1.0}, cash=9_900.0)
    sale = Execution("exec-sale", "2026-12-10", 1.0, 100.0)
    with swing_orders.locked_ledger(path, identity) as ledger:
        _filled_order(ledger, journal, identity, symbol="AAA", side="sell", amount=100.0,
                      status="filled", filled=100.0, executions=(sale,))
        # The sale is not in the account yet: realized loss is not trustworthy.
        budget = swing_orders.budget(ledger, _snapshot(identity, 9_900.0, {"AAA": 1.0}),
                                     "2026-12-09", Path("rec"), QUOTE)
        assert budget.pending_sale
    with swing_orders.locked_ledger(path, identity) as ledger:
        budget = swing_orders.budget(ledger, _snapshot(identity, 10_000.0, {}),
                                     "2026-12-09", Path("rec"), QUOTE)
        assert not budget.pending_sale


def test_an_earlier_session_fill_still_missing_blocks(tmp_path, monkeypatch):
    identity, path, journal = _opened_ledger(tmp_path, monkeypatch)
    with swing_orders.locked_ledger(path, identity) as ledger:
        _filled_order(ledger, journal, identity)
        untouched = _snapshot(identity, 10_000.0, {})
        assert swing_orders.budget(ledger, untouched, "2026-12-09", Path("rec"), QUOTE).blocked == {"AAA"}
        # The fill's own session has ended, so the account must show it by now.
        with pytest.raises(ValueError, match="share quantities disagree"):
            swing_orders.budget(ledger, replace(untouched, as_of=_during("2026-12-11")), "2026-12-10", Path("rec"), QUOTE)


def test_an_unexplained_share_change_blocks(tmp_path, monkeypatch):
    identity, path, journal = _opened_ledger(tmp_path, monkeypatch)
    with swing_orders.locked_ledger(path, identity) as ledger:
        _filled_order(ledger, journal, identity)
        with pytest.raises(ValueError, match="disagree"):
            swing_orders.budget(ledger, _snapshot(identity, 9_750.0, {"AAA": 3.0}),
                                "2026-12-09", Path("rec"), QUOTE)
        with pytest.raises(ValueError, match="disagree"):
            swing_orders.budget(ledger, _snapshot(identity, 10_000.0, {"BBB": 1.0}),
                                "2026-12-09", Path("rec"), QUOTE)


@pytest.mark.parametrize("mark", [151.0, 80.0, 0.0, float("nan")])
def test_a_pending_purchase_counts_at_its_current_price(tmp_path, monkeypatch, mark):
    identity, path, journal = _opened_ledger(tmp_path, monkeypatch)
    with swing_orders.locked_ledger(path, identity) as ledger:
        _filled_order(ledger, journal, identity)

        def budget():
            return swing_orders.budget(ledger, _snapshot(identity, 10_000.0, {}), "2026-12-09",
                                       Path("rec"), lambda _: mark).available
        if mark > 0:
            assert budget().total_position_value_usd == pytest.approx(2.5 * mark)
            assert budget().buying_power_usd == pytest.approx(9_750)
        else:
            with pytest.raises(ValueError, match="no current price"):
                budget()


def test_shares_that_match_no_pending_set_block_even_when_cash_agrees(tmp_path, monkeypatch):
    identity, path, journal = _opened_ledger(tmp_path, monkeypatch)
    with swing_orders.locked_ledger(path, identity) as ledger:
        _filled_order(ledger, journal, identity)
        with pytest.raises(ValueError, match="share quantities"):
            _review(ledger, identity, 10_000.0, {"AAA": 1.0})
        with pytest.raises(ValueError, match="share quantities"):
            _review(ledger, identity, 9_750.0, {"AAA": 2.5, "BBB": 1.0})


@pytest.mark.parametrize("record,day", [("other", "2026-12-09"), ("rec", "2026-12-08")])
def test_the_opening_record_and_day_cannot_change(tmp_path, monkeypatch, record, day):
    identity, path, _ = _opened_ledger(tmp_path, monkeypatch)
    with swing_orders.locked_ledger(path, identity) as ledger:
        with pytest.raises(ValueError, match="changed swing record or earlier session"):
            swing_risk.review(ledger, _snapshot(identity, 10_000.0, {}, swing_risk.session(day)), day, Path(record))


@pytest.mark.parametrize("free", [{}, {"AAA": 1.5}, {"AAA": -1.0}, {"AAA": float("nan")}, {"AAA": 1.0, "BBB": 0.0}])
def test_impossible_sellable_quantities_block(tmp_path, monkeypatch, free):
    identity, path, _ = _opened_ledger(tmp_path, monkeypatch, shares={"AAA": 1.0})
    with swing_orders.locked_ledger(path, identity) as ledger:
        with pytest.raises(ValueError, match="sellable"):
            swing_risk.review(ledger, replace(_snapshot(identity, 10_000.0, {"AAA": 1.0}), available_shares=free),
                              "2026-12-09", Path("rec"))


# Each change still satisfies shares = dollars / price, so only the pinned value exposes it.
@pytest.mark.parametrize("change", [{"order_quantity": 2.5000005}, {"conversion_price_usd": 100.00001}])
def test_the_first_conversion_seen_is_kept(tmp_path, monkeypatch, change):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    with swing_orders.locked_ledger(path, identity) as ledger:
        key = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True).client_order_id

        def feed(executions, **changed):
            return _feed(ledger, journal, _intent(ledger, key), replace(_receipt_snapshot(
                _intent(ledger, key), identity, status="partially_filled", executions=executions), **changed))
        feed(())  # details missing: nothing is accepted, but the conversion is remembered
        assert feed(EXEC_40, **change).status == "unknown"
        assert feed(EXEC_40).status == "partially_filled"
        assert feed(EXEC_40, **change).status == "unknown"
        assert _halt(ledger) is None


def test_an_unrecognized_state_cannot_fix_the_conversion(tmp_path, monkeypatch):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    with swing_orders.locked_ledger(path, identity) as ledger:
        key = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True).client_order_id
        odd = _receipt_snapshot(_intent(ledger, key), identity, status="mystery", filled=200.0)
        _feed(ledger, journal, _intent(ledger, key), replace(odd, order_quantity=2.0, conversion_price_usd=125.0))
        assert _feed(ledger, journal, _intent(ledger, key), _receipt_snapshot(
            _intent(ledger, key), identity, status="filled", filled=250.0, executions=EXEC_250)).status == "filled"


def test_an_approval_that_claims_shares_is_not_trusted(tmp_path, monkeypatch):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    with swing_orders.locked_ledger(path, identity) as ledger:
        intent = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True)
        declined = _receipt_snapshot(intent, identity, broker=None, status=None, filled=0.0,
                                     approval_id="A", approval_status="declined")
        for sign in ({"order_quantity": 2.5}, {"conversion_price_usd": 100.0}, {"status": "new"},
                     {"broker_order_id": " B"}, {"broker_order_id": "B\n"}):
            assert _feed(ledger, journal, intent, replace(declined, **sign)).status == "unknown"
            row = _intent(ledger, intent.client_order_id)
            assert (row.approval_status, row.order_quantity, row.conversion_price_usd) == (None,) * 3, sign
        assert _feed(ledger, journal, _intent(ledger, intent.client_order_id), declined).status == "declined"


@pytest.mark.parametrize("missing", [{"executions": None}, {"filled_quantity": None},
                                     {"filled_quantity": float("nan"), "executions": None}])
@pytest.mark.parametrize("outcome", ["declined", "expired"])
@pytest.mark.parametrize("late", [("broker-1", "new"), ("broker-1", None)])
def test_an_incomplete_decline_is_as_final_as_a_complete_one(tmp_path, monkeypatch, missing, outcome, late):
    """Codex's sequence: a contradictory broker order must not be pinned after a decline whose details are late."""
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    with swing_orders.locked_ledger(path, identity) as ledger:
        key = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True).client_order_id
        ended = _receipt_snapshot(_intent(ledger, key), identity, broker=None, status=None, filled=0.0,
                                  approval_id="A", approval_status=outcome)
        late = replace(ended, broker_order_id=late[0], status=late[1])
        for receipt in (replace(ended, **missing), late):
            assert _feed(ledger, journal, _intent(ledger, key), receipt).status == "unknown"
        assert _intent(ledger, key).broker_order_id is None
        assert _feed(ledger, journal, _intent(ledger, key), ended).status == outcome


_ENTRY = Execution("e", "2026-12-10", 2.5, 100.0)
_JUNK = [True, "unavailable", "", object(), {}, float("nan"), float("inf"), -1.0]
_GARBLED = [(field, junk) for field in ("executions", "filled_quantity", "order_quantity", "conversion_price_usd",
                                        "status", "broker_order_id") for junk in _JUNK
            if (field, junk) != ("broker_order_id", "unavailable")]  # that is a readable ID
_GARBLED += [("executions", junk) for junk in (None, [], (None,), (replace(_ENTRY, quantity=float("nan")),))]


@pytest.mark.parametrize("outcome", ["declined", "expired"])
def test_a_decline_that_lists_a_trade_is_not_remembered(tmp_path, monkeypatch, outcome):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    for number, sign in enumerate(({"filled_quantity": 2.5}, {"executions": (_ENTRY,)}, {"executions": [None, _ENTRY]})):
        with swing_orders.locked_ledger(path.with_name(f"{number}.sqlite3"), identity) as ledger:
            key = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True).client_order_id
            ended = _receipt_snapshot(_intent(ledger, key), identity, broker=None, status=None, filled=0.0,
                                      approval_id="A", approval_status=outcome)
            _feed(ledger, journal, _intent(ledger, key), replace(ended, **sign))
            row = _intent(ledger, key)
            assert (row.approval_status, row.disputed_quantity) == (None, 2.5), sign


@pytest.mark.parametrize("outcome", ["declined", "expired"])
def test_no_unreadable_detail_erases_or_settles_a_decline(tmp_path, monkeypatch, outcome):
    """Codex's sequence for every detail: an approved order that filled must not replace the decline."""
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    for number, (field, junk) in enumerate(_GARBLED):
        with swing_orders.locked_ledger(path.with_name(f"{number}.sqlite3"), identity) as ledger:
            key = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True).client_order_id
            ended = _receipt_snapshot(_intent(ledger, key), identity, broker=None, status=None, filled=0.0,
                                      approval_id="A", approval_status=outcome)
            filled = _receipt_snapshot(_intent(ledger, key), identity, broker="B", status="filled", filled=250.0,
                                       approval_id="A", approval_status="approved", executions=(_ENTRY,))
            garbled = replace(ended, **{field: junk})
            assert _feed(ledger, journal, _intent(ledger, key), garbled).status == "unknown", (field, junk)
            late = replace(filled, status="new", filled_quantity=0.0, executions=())
            assert _feed(ledger, journal, _intent(ledger, key), late).status == "unknown"
            row = _intent(ledger, key)
            assert (row.approval_status, row.broker_order_id, row.order_quantity) == (outcome, None, None)
            assert _feed(ledger, journal, row, ended).status == outcome, (field, junk)
            assert _halt(ledger) is None
        with swing_orders.locked_ledger(path.with_name(f"{number}-filled.sqlite3"), identity) as ledger:
            key = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True).client_order_id
            for receipt in (garbled, filled):
                seen = _feed(ledger, journal, _intent(ledger, key), replace(receipt, client_order_id=key))
                assert seen.status == "unknown", (field, junk)


def test_a_proven_overspend_halts_before_the_open_is_known(tmp_path, monkeypatch):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)

    def no_opens(_):
        raise ValueError("no opens")

    monkeypatch.setattr(swing_risk, "_opens", no_opens)
    with swing_orders.locked_ledger(path, identity) as ledger:
        intent = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True)
        receipt = _receipt_snapshot(intent, identity, status="filled", filled=260.0,
                                    executions=(Execution("e", "2026-12-10", 2.6, 100.0),))
        _feed(ledger, journal, intent, replace(receipt, order_quantity=2.6, conversion_price_usd=250 / 2.6))
        assert "purchase cost" in _halt(ledger)


def test_separate_receipts_together_prove_an_overspend(tmp_path, monkeypatch):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)

    def no_opens(_):
        raise ValueError("no opens")

    monkeypatch.setattr(swing_risk, "_opens", no_opens)
    with swing_orders.locked_ledger(path, identity) as ledger:
        key = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True).client_order_id
        for name, halted in (("a", False), ("b", True)):
            _feed(ledger, journal, _intent(ledger, key), _receipt_snapshot(
                _intent(ledger, key), identity, status="filled", filled=250.0,
                executions=(Execution(name, "2026-12-10", 1.25, 101.0),)))
            assert ("purchase cost" in (_halt(ledger) or "")) == halted


def test_a_missing_open_changes_nothing_already_known(tmp_path, monkeypatch):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    opens = swing_risk._opens

    def no_opens(_):
        raise ValueError("no opens")

    with swing_orders.locked_ledger(path, identity) as ledger:
        key = _confirmed(ledger, journal, identity, "partially_filled")
        monkeypatch.setattr(swing_risk, "_opens", no_opens)
        _feed(ledger, journal, _intent(ledger, key), _receipt_snapshot(
            _intent(ledger, key), identity, status="partially_filled", executions=EXEC_40))
        assert ledger.execute("SELECT reference FROM swing_fills").fetchone()[0] == "100"
        # Nothing was bought, so there is no price to compare with the open.
        other = swing_orders.reserve(ledger, "2026-12-09", Order("BBB", "buy", 250.0), True)
        seen = _feed(ledger, journal, other, _receipt_snapshot(
            other, identity, broker="B2", status="cancelled", filled=0.0, executions=()))
        assert seen.status == "canceled" and _halt(ledger) is None
    monkeypatch.setattr(swing_risk, "_opens", opens)


def test_a_pending_purchase_and_its_holding_share_one_price(tmp_path, monkeypatch):
    identity, path, journal = _opened_ledger(tmp_path, monkeypatch, shares={"AAA": 1.0})
    with swing_orders.locked_ledger(path, identity) as ledger:
        _filled_order(ledger, journal, identity)
        budget = swing_orders.budget(ledger, _snapshot(identity, 10_000.0, {"AAA": 1.0}), "2026-12-09",
                                     Path("rec"), lambda _: 110.0)
        assert budget.available.total_position_value_usd == pytest.approx(3.5 * 110)  # the account still says $100
        assert budget.available.position_values == {"AAA": 110}
        # An account total below its own positions never lowers the exposure.
        snapshot = _snapshot(identity, 10_000.0, {"AAA": 1.0})
        snapshot = replace(snapshot, account=replace(snapshot.account, total_position_value_usd=99.991))
        budget = swing_orders.budget(ledger, snapshot, "2026-12-09", Path("rec"), QUOTE)
        assert budget.available.total_position_value_usd == pytest.approx(350)


def test_an_accepted_partial_reports_only_its_own_dollars(tmp_path, monkeypatch):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    with swing_orders.locked_ledger(path, identity) as ledger:
        key = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True).client_order_id
        for status, amount, listed in (("new", 0, (D,)), ("partially_filled", 40, (A,))):
            _feed(ledger, journal, _intent(ledger, key), _receipt_snapshot(
                _intent(ledger, key), identity, status=status, filled=amount, executions=listed))
        row = _stored(ledger, key)
        assert (row["filled_quantity"], row["filled_notional_usd"]) == (.4, 40.0)


REAL_CONFIG = """
limits: {per_trade_max_usd: 250, total_deployed_max_usd: 2000, max_new_positions_per_run: 2,
         max_orders_per_run: 1, daily_loss_limit_usd: 200}
agent: {model: none, max_tokens: 1}
strategy: {name: mean_reversion, params: {}, universe: [AAA, BBB], fill_mode: next_open}
"""


@pytest.mark.parametrize("change", ["none", "typed", "typed after parsing", "limit after parsing",
                                    "limit while parsing", "limit before dispatch", "missing", "link"])
def test_only_the_verified_configuration_sets_limits(swing_cli, monkeypatch, change):
    argv, *_ = swing_cli
    file = Path("config.yaml")
    file.write_text(REAL_CONFIG)
    # True equals 1 in Python, but it is not a valid order limit.
    changed = REAL_CONFIG.replace("max_orders_per_run: 1", "max_orders_per_run: " + ("true" if "typed" in change else "2"))
    if change == "typed":
        file.write_text(changed)
    elif change == "missing":
        file.unlink()
    elif change == "link":
        file.rename("elsewhere.yaml")
        file.symlink_to("elsewhere.yaml")

    def then_change(function):
        def wrapped(*args):
            file.write_text(changed)
            return function(*args)
        return wrapped

    if "after parsing" in change:
        monkeypatch.setattr(swing_trade, "_inputs", then_change(swing_trade._inputs))
    def while_changed(path):
        file.write_text(changed)
        try:
            return config.load(path)
        finally:
            file.write_text(REAL_CONFIG)

    broker = MockBroker()
    monkeypatch.setattr(swing_trade, "load", while_changed if "while" in change else config.load)
    monkeypatch.setattr(swing_trade, "_build_broker",
                        then_change(lambda _: broker) if "dispatch" in change else lambda _: broker)
    untouched = change in ("none", "limit while parsing")  # the copy is what counts
    assert (swing_trade.main(argv) == 0) == untouched
    assert len(broker.placed) == (1 if untouched else 0)


def test_a_trim_is_not_cut_short_by_float_subtraction():
    account = Account(buying_power_usd=0, total_position_value_usd=33.3, positions=frozenset({"AAA"}),
                      realized_pnl_today_usd=0, position_values={"AAA": 33.3})
    (_, _, amount), = swing_trade.plan_orders({"AAA": 1}, account, replace(LIMITS, total_deployed_max_usd=11.1))
    assert swing_trade._shares_to_sell(.3, amount, 33.3, 1) == .2


def test_an_exit_keeps_decimals_that_a_trim_drops():
    assert swing_trade._shares_to_sell(0.12345678, 10.0, 10.0, 0.0) == 0.12345678
    assert swing_trade._shares_to_sell(0.12345678, 5.0, 10.0, 1.0) == 0.061728


def test_a_file_swapped_while_it_is_read_cannot_change_the_targets(swing_cli, monkeypatch):
    argv, record, day, _ = swing_cli
    for symbol in ("AAA", "BBB"):
        write_pos(record, symbol, [(day, 0, "ok")])
    select = swing_trade._select_targets

    def swapped(*args):
        write_pos(record, "AAA", [(day, 1, "ok")])
        try:
            return select(*args)
        finally:
            write_pos(record, "AAA", [(day, 0, "ok")])

    broker = MockBroker()
    monkeypatch.setattr(swing_trade, "_select_targets", swapped)
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) == 0 and not broker.placed


@pytest.mark.parametrize("name,true,swapped,halts", [
    ("data/AAA.csv", "98", "100", True), ("data/AAA.csv", "100", "98", False),
    ("returns.csv", "0", "-0.02", True), ("returns.csv", "-0.02", "0", False)])
def test_performance_is_measured_with_the_verified_files(swing_cli, monkeypatch, capsys, name, true, swapped, halts):
    """Codex's case: a file that differs only while performance is measured neither hides nor invents a loss."""
    argv, record, _, _ = swing_cli
    monkeypatch.setattr(swing_risk, "_prices", REAL_PRICES)
    swing_trade.load().limits = replace(LIMITS, total_deployed_max_usd=100)
    Path("data").mkdir()

    def write(value):
        if name == "returns.csv":
            (record / name).write_text(f"date,net\n2026-12-08,0\n2026-12-09,{value}\n")
        else:
            Path(name).write_text("date,open,high,low,close,volume\n2026-12-09,100,100,100,100,1\n"
                                  f"2026-12-10,100,100,98,{value},1\n")

    measure = swing_risk._performance

    def measured(*args):
        write(swapped)
        try:
            return measure(*args)
        finally:
            write(true)

    Path("data/AAA.csv").write_text("date,open,high,low,close,volume\n2026-12-09,100,100,100,100,1\n"
                                    "2026-12-10,100,100,98,98,1\n")
    write(true)
    write_pos(record, "BBB", [("2026-12-09", 0, "ok")])
    broker = MockBroker(positions={"AAA": 100}, total_position_value_usd=100)
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) == 0 and not broker.placed
    monkeypatch.setattr(swing_risk, "_performance", measured)
    monkeypatch.setattr(swing_trade, "_now", lambda: datetime.fromisoformat("2026-12-11T10:00:00-05:00"))
    argv[argv.index("2026-12-09")] = "2026-12-10"
    for symbol in ("AAA", "BBB"):
        write_pos(record, symbol, [("2026-12-10", 0, "ok")])
    broker.fill_session = "2026-12-11"
    assert (swing_trade.main(argv) != 0) == halts
    assert len(broker.placed) == (not halts)
    assert ("underperformance" in capsys.readouterr().err) == halts


def test_a_price_file_outside_the_strategy_is_verified_too(swing_cli, monkeypatch, capsys):
    argv, *_ = swing_cli
    Path("data").mkdir()
    held = Path("data/ZZZ.csv")
    held.write_text("first")

    class Changing(MockBroker):
        def price(self, order):
            held.write_text("second")
            return super().price(order)

    broker = Changing()
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) != 0 and not broker.placed
    assert "inputs changed" in capsys.readouterr().err


@pytest.mark.parametrize("size,off,accepted", [(1e15, .125, True), (1e15, 5.0, False), (1000, .02, False)])
def test_marks_add_up_as_closely_as_floats_can(tmp_path, size, off, accepted):
    account = replace(acct({"AAA": size, "BBB": size}), total_position_value_usd=2 * size + (off if size < 1e9 else 2 * off))
    if accepted:
        swing_trade._check_account(account, LIMITS, None, Journal(tmp_path / "a.jsonl"))
    else:
        with pytest.raises(ValueError, match="inconsistent"):
            swing_trade._check_account(account, LIMITS, None, Journal(tmp_path / "a.jsonl"))


def test_sizes_are_exact_until_the_final_rounding():
    targets = {"AAA": 1, "BBB": 1, "CCC": 1}
    limits = replace(LIMITS, total_deployed_max_usd=30.12)  # 10.04 each; as floats 10.040000000000001
    (_, side, amount), *_ = swing_trade.plan_orders(targets, acct({"AAA": 15.04}), limits)
    assert (side, amount) == ("sell", 5)
    (_, _, amount), *_ = swing_trade.plan_orders(targets, acct({"AAA": 16.04}), limits)
    assert swing_trade._shares_to_sell(.1604, amount, 16.04, 1) == .06
    (_, _, amount), *_ = swing_trade.plan_orders(targets, acct({"AAA": 400}), replace(LIMITS, total_deployed_max_usd=1000))
    assert swing_trade._shares_to_sell(.3, amount, 400, 1) == .05  # a third has no exact float
    assert swing_trade.plan_orders(targets, acct(), replace(LIMITS, total_deployed_max_usd=100))[0] == ("AAA", "buy", 33.33)


def test_rule_targets_come_from_the_verified_bars(swing_cli, monkeypatch):
    argv, record, day, _ = swing_cli
    record = as_rule(argv, record)
    for path in record.glob("pos_*.csv"):
        path.unlink()
    Path("data").mkdir()
    for symbol in ("AAA", "BBB"):
        Path(f"data/{symbol}.csv").write_text("verified")
    select = swing_trade._select_targets

    def swapped(*args):
        Path("data/AAA.csv").write_text("swapped")
        try:
            return select(*args)
        finally:
            Path("data/AAA.csv").write_text("verified")

    def rule(cfg, bars, *, decision_day):
        return {"AAA": float((bars / "AAA.csv").read_text() == "swapped"), "BBB": 0.0}, pd.Timestamp(day)

    broker = MockBroker()
    monkeypatch.setattr(swing_trade, "_select_targets", swapped)
    monkeypatch.setattr(swing_trade, "strategy_targets", rule)
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) == 0 and not broker.placed


def test_a_preview_shrinks_and_reserves_like_a_simulation(swing_cli, monkeypatch, capsys):
    argv, *_ = swing_cli
    argv[0] = "--dry-run"
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: MockBroker(buying_power_usd=400))
    assert swing_trade.main(argv) == 0
    shown = capsys.readouterr().out
    assert "INTENDED buy AAA $250.00" in shown and "INTENDED buy BBB $149.25" in shown


@pytest.mark.parametrize("mode", ["--dry-run", "--live"])
@pytest.mark.parametrize("held,positions,orders,sent", [
    (0, 3, 3, "AAA BBB CCC"), (.01, 3, 3, "AAA BBB"), (0, 2, 3, "AAA BBB"), (0, 3, 2, "AAA BBB")])
def test_a_preview_and_a_simulation_accept_the_same_purchases(
        swing_cli, monkeypatch, capsys, mode, held, positions, orders, sent):
    """Codex's case: three times $5.04 is exactly the limit, but as floats it is above $15.12."""
    argv, record, day, journal = swing_cli
    cfg = swing_trade.load()
    cfg.strategy.universe = ["AAA", "BBB", "CCC"]
    cfg.limits = replace(LIMITS, total_deployed_max_usd=15.12, max_new_positions_per_run=positions,
                         max_orders_per_run=orders)
    write_run(record, cfg.strategy.universe)
    write_pos(record, "CCC", [(day, 1.0, "ok")])
    argv = [mode, *argv[1:], "--managed-symbol", "CCC"]
    broker = MockBroker(quotes=dict.fromkeys(("AAA", "BBB", "CCC", "ZZZ"), 100),
                        positions={"ZZZ": held} if held else {}, total_position_value_usd=held)
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) == 0
    rows = [json.loads(line) for line in journal.read_text().splitlines()]
    event = "order_intended" if mode == "--dry-run" else "swing_order_intent"
    assert " ".join(r["symbol"] for r in rows if r["event"] == event) == sent
    assert len(broker.placed) == (len(sent.split()) if mode == "--live" else 0)
    shown = capsys.readouterr().out
    assert ("over cap $15.12" in shown) == bool(held)


BAD = Execution("bad", "2026-12-10", float("nan"), 100.0)


@pytest.mark.parametrize("listed", [
    (A, D, C, BAD), [A], [A, BAD],
    (replace(A, quantity=1e308), replace(D, quantity=1e308), BAD),
])
@pytest.mark.parametrize("amount", [float("nan"), 0.0])
def test_a_list_that_cannot_be_stored_still_blocks(tmp_path, monkeypatch, listed, amount):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    with swing_orders.locked_ledger(path, identity) as ledger:
        key = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True).client_order_id
        for status, filled, executions in (("partially_filled", amount, listed), ("cancelled", 0.0, ())):
            seen = _feed(ledger, journal, _intent(ledger, key), _receipt_snapshot(
                _intent(ledger, key), identity, status=status, filled=filled, executions=executions))
            assert seen.status == "unknown" and _halt(ledger) is None
        row = _stored(ledger, key)
        assert row["disputed_quantity"] >= .4 or row["unreadable"]


def test_a_fill_above_the_order_blocks_even_without_a_usable_list(tmp_path, monkeypatch):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    with swing_orders.locked_ledger(path, identity) as ledger:
        key = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True).client_order_id
        for status, filled, executions in (("partially_filled", 260.0, None), ("filled", 250.0, (A, B, C))):
            seen = _feed(ledger, journal, _intent(ledger, key), _receipt_snapshot(
                _intent(ledger, key), identity, status=status, filled=filled, executions=executions))
            assert seen.status == "unknown" and _halt(ledger) is None


def test_a_claim_is_never_rounded_down(tmp_path, monkeypatch):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    crumb = Execution("crumb", "2026-12-10", 1e-18, 100.0)
    with swing_orders.locked_ledger(path, identity) as ledger:
        key = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True).client_order_id
        for status, filled, executions in (("partially_filled", 0.0, (A, crumb, BAD)), ("cancelled", 40.0, (A,))):
            seen = _feed(ledger, journal, _intent(ledger, key), _receipt_snapshot(
                _intent(ledger, key), identity, status=status, filled=filled, executions=executions))
        assert seen.status == "unknown"


@pytest.mark.parametrize("opens", ["known", "late"])
def test_a_rule_batch_checks_its_fills_against_a_separate_opens_file(swing_cli, monkeypatch, opens):
    argv, record, day, _ = swing_cli
    record = as_rule(argv, record)
    Path("data").mkdir()
    swing_risk.OPENS.mkdir(parents=True)
    for file in record.glob("pos_*.csv"):
        file.unlink()
        # The price cache ends on the decision day, as the rule requires.
        Path(f"data/{file.stem[4:]}.csv").write_text(f"date,close\n{day},100\n")

    def publish():
        for symbol in ("AAA", "BBB"):
            (swing_risk.OPENS / f"{symbol}.csv").write_text("date,open\n2026-12-10,100\n")

    monkeypatch.setattr(swing_risk, "_opens", REAL_OPENS)
    monkeypatch.setattr(strategies, "build", lambda *_: SimpleNamespace(
        positions=lambda bars: pd.Series(1.0, index=bars.index),
        signal=lambda bars: pd.Series(1.0, index=bars.index)))
    broker = MockBroker()
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    if opens == "late":
        assert swing_trade.main(argv) != 0
        assert [order.symbol for order in broker.placed] == ["AAA"]
    publish()
    assert swing_trade.main(argv) == 0
    assert [order.symbol for order in broker.placed] == ["AAA", "BBB"]


@pytest.mark.parametrize("content", ["2026-12-09,100", "2026-12-10,0", "2026-12-10,inf", "2026-12-10,abc",
                                     "2026-12-10,", "2026-12-10,100\n2026-12-10,100"])
def test_an_unusable_opens_file_is_a_missing_open(tmp_path, monkeypatch, content):
    monkeypatch.chdir(tmp_path)
    swing_risk.OPENS.mkdir(parents=True)
    file = swing_risk.OPENS / "AAA.csv"
    assert swing_risk.reference_open("AAA", "2026-12-09") is None
    file.write_text(f"date,open\n{content}\n")
    assert swing_risk.reference_open("AAA", "2026-12-09") is None
    file.write_text("date,open\n2026-12-10,100.25\n")
    assert swing_risk.reference_open("AAA", "2026-12-09") == Fraction("100.25")


@pytest.mark.parametrize("extra,total,placed", [(0, 1750.0, 1), (1e-13, 1750.0, 0), (0, 1750.005, 0)])
def test_the_exposure_cap_is_exact(swing_cli, monkeypatch, extra, total, placed):
    argv, *_ = swing_cli
    # As floats, 1000 + 750.0000000000001 + 250 is exactly the $2,000 cap.
    broker = MockBroker(positions={"AAA": 1000.0, "ZZZ": 750 + extra}, total_position_value_usd=total)
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) == 0
    assert len(broker.placed) == placed


@pytest.mark.parametrize("extra,ok", [(0, True), (1e-13, False)])
def test_the_exposure_cap_is_exact_just_before_dispatch(swing_cli, monkeypatch, extra, ok):
    argv, *_ = swing_cli

    class Moving(MockBroker):
        """The mark of another holding rises after the first validation."""

        def lookup_order(self, client_order_id):
            self._positions["ZZZ"] = 750 + extra
            return super().lookup_order(client_order_id)

        def get_swing_account(self):
            if swing_trade.swing_orders.reserve.calls:
                self._positions["ZZZ"] = 750 + extra
            return super().get_swing_account()

    reserve = swing_orders.reserve

    def counted(*args):
        counted.calls += 1
        return reserve(*args)

    counted.calls = 0
    monkeypatch.setattr(swing_orders, "reserve", counted)
    broker = Moving(positions={"AAA": 1000.0, "ZZZ": 750.0}, total_position_value_usd=1750.0)
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert (swing_trade.main(argv) == 0) == ok
    assert counted.calls == 1 and len(broker.placed) == ok


def test_exposure_keeps_every_decimal(tmp_path, monkeypatch):
    identity, path, journal = _opened_ledger(tmp_path, monkeypatch, shares={"AAA": 1.1})
    with swing_orders.locked_ledger(path, identity) as ledger:
        _filled_order(ledger, journal, identity)
        budget = swing_orders.budget(ledger, _snapshot(identity, 10_000.0, {"AAA": 1.1}), "2026-12-09",
                                     Path("rec"), lambda _: 110.7)
        assert budget.exposure == Fraction("3.6") * Fraction("110.7")


@pytest.mark.parametrize("first,later", [
    # The dollars of an extreme price do not fit in a float, but the overspend is proven.
    ({"status": "filled", "filled": 250.0, "executions": (replace(EXEC_250[0], price_usd=1e308),)}, "halted"),
    # Neither do these integers fit in SQLite. The first is exact as a float, so it stays the conversion.
    ({"status": "new", "filled": 0.0, "order_quantity": 2.5e-17, "conversion_price_usd": 10**19}, "pinned"),
    ({"status": "new", "filled": 0.0, "order_quantity": 250 / 2**53, "conversion_price_usd": 2**53 + 1}, "blocked"),
    ({"status": "new", "filled": 0.0, "order_quantity": 2.5e-17, "conversion_price_usd": 10**19 + 1}, "blocked"),
    # The float of this one is equal, but it is written, and would be counted, as 999999999999999700.
    ({"status": "new", "filled": 0.0, "order_quantity": 250 / 999999999999999744,
      "conversion_price_usd": 999999999999999744}, "blocked"),
    ({"status": "new", "filled": 0.0, "order_quantity": 10**400}, "blocked"),
    ({"status": "new", "filled": 0.0, "filled_quantity": 2**53 + 1}, "blocked"),
    ({"status": "new", "filled": 0.0, "filled_quantity": 0, "conversion_price_usd": 100}, "resolved"),
])
def test_an_extreme_number_is_never_forgotten(tmp_path, monkeypatch, first, later):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    numbers = {name: first[name] for name in ("order_quantity", "conversion_price_usd", "filled_quantity")
               if name in first}
    with swing_orders.locked_ledger(path, identity) as ledger:
        key = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True).client_order_id
        _feed(ledger, journal, _intent(ledger, key), replace(_receipt_snapshot(
            _intent(ledger, key), identity, status=first["status"], filled=first["filled"],
            executions=first.get("executions", ())), **numbers))
        assert (_halt(ledger) is not None) == (later == "halted")
        assert (_stored(ledger, key)["conversion_price_usd"] == 1e19) == (later == "pinned")
        assert _stored(ledger, key)["unreadable"] == (later == "blocked")
        seen = _feed(ledger, journal, _intent(ledger, key), _receipt_snapshot(
            _intent(ledger, key), identity, status="cancelled", filled=0.0, executions=()))
        assert (seen.status == "canceled" and _halt(ledger) is None) == (later == "resolved")


@pytest.mark.parametrize("dollars", [999999999999999744, True, None, float("nan"), "1"])
def test_a_receipt_must_repeat_the_dollars_as_written(tmp_path, monkeypatch, dollars):
    """Codex's case: the integer equals the ordered float, which is written as 44 dollars less."""
    identity, path, _ = _evidence_ledger(tmp_path, monkeypatch)
    ordered = 1.0 if dollars in (True, "1") else 9.999999999999997e17
    with swing_orders.locked_ledger(path, identity) as ledger:
        intent = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", ordered), True)
        receipt = _receipt_snapshot(intent, identity, status="cancelled", filled=0.0)
        swing_orders._check_source(ledger, intent, receipt)
        with pytest.raises(swing_orders.Foreign):
            swing_orders._check_source(ledger, intent, replace(receipt, requested_notional_usd=dollars))


@pytest.mark.parametrize("side", ["buy", "sell"])
@pytest.mark.parametrize("shares", [.5, 2.0, 300.0])
def test_an_approval_without_an_order_cannot_prove_a_fill(tmp_path, monkeypatch, side, shares):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    order = Order("AAA", side, 100.0, 1.0 if side == "sell" else None)
    with swing_orders.locked_ledger(path, identity) as ledger:
        key = swing_orders.reserve(ledger, "2026-12-09", order, False).client_order_id
        for status, filled in (("approved", shares), ("declined", 0.0)):
            receipt = replace(_receipt_snapshot(
                _intent(ledger, key), identity, broker=None, status=None,
                approval_id="A", approval_status=status), filled_quantity=filled)
            seen = _feed(ledger, journal, _intent(ledger, key), receipt)
            assert seen.status == "unknown" and _halt(ledger) is None
        row = _stored(ledger, key)
        assert row["disputed_quantity"] == shares


@pytest.mark.parametrize("error", [OSError, sqlite3.OperationalError, ValueError, KeyError])
@pytest.mark.parametrize("step", ["merge", "_halt", "verify_identity"])
@pytest.mark.parametrize("failed", [1, 2])
def test_a_received_fill_survives_a_failure_to_process_it(tmp_path, monkeypatch, error, step, failed):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    module = swing_risk if step == "merge" else swing_orders
    original, failures = getattr(module, step), iter([True] * failed)

    def flaky(*args, **kwargs):
        if next(failures, False):
            raise error("busy")
        return original(*args, **kwargs)

    monkeypatch.setattr(module, step, flaky)
    with swing_orders.locked_ledger(path, identity) as ledger:
        key = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True).client_order_id
        filled = 260.0 if step == "_halt" else 250.0  # more than the order, which halts
        seen = _feed(ledger, journal, _intent(ledger, key), _receipt_snapshot(
            _intent(ledger, key), identity, status="filled", filled=filled, executions=EXEC_250))
        assert (seen.status == "filled") == (step != "_halt" and failed == 1)
        # The broker now claims that nothing was ever filled.
        seen = _feed(ledger, journal, _intent(ledger, key), _receipt_snapshot(
            _intent(ledger, key), identity, status="cancelled", filled=0.0, executions=()))
        assert _halt(ledger) is not None if failed == 1 else seen.status == "unknown"
        assert _stored(ledger, key)["unreadable"] == (failed == 2)


@pytest.mark.parametrize("change", [dict(identity=BrokerIdentity("mock", "other")), dict(identity=None),
                                    dict(client_order_id="other"), dict(symbol="BBB")])
def test_a_receipt_for_something_else_leaves_no_mark(tmp_path, monkeypatch, change):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    with swing_orders.locked_ledger(path, identity) as ledger:
        key = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True).client_order_id
        receipt = _receipt_snapshot(_intent(ledger, key), identity, status="filled", filled=250.0, executions=EXEC_250)
        assert _feed(ledger, journal, _intent(ledger, key), replace(receipt, **change)).status == "unknown"
        assert not _stored(ledger, key)["unreadable"]
        assert _feed(ledger, journal, _intent(ledger, key), receipt).status == "filled"


def test_a_fill_that_meets_unsafe_file_permissions_is_not_forgotten(tmp_path, monkeypatch):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    with swing_orders.locked_ledger(path, identity) as ledger:
        key = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "buy", 250.0), True).client_order_id
        path.chmod(0o644)
        _feed(ledger, journal, _intent(ledger, key), _receipt_snapshot(
            _intent(ledger, key), identity, status="filled", filled=250.0, executions=EXEC_250))
        path.chmod(0o600)
        seen = _feed(ledger, journal, _intent(ledger, key), _receipt_snapshot(
            _intent(ledger, key), identity, status="cancelled", filled=0.0, executions=()))
        assert seen.status == "unknown" and _stored(ledger, key)["unreadable"]


@pytest.mark.parametrize("amount,executions", [
    (2**53 + 1, ()), (0.0, [Execution(name, "2026-12-10", 1e308, 100.0) for name in "xy"]),
])
def test_no_fill_can_explain_an_unreadable_receipt(tmp_path, monkeypatch, amount, executions):
    identity, path, journal = _evidence_ledger(tmp_path, monkeypatch)
    largest = 1.7976931348623157e308
    with swing_orders.locked_ledger(path, identity) as ledger:
        key = swing_orders.reserve(ledger, "2026-12-09", Order("AAA", "sell", 100.0, largest), False).client_order_id
        everything = (Execution("all", "2026-12-10", largest, 100.0),)
        for status, filled, listed in (("partially_filled", amount, executions), ("filled", largest, everything)):
            receipt = _receipt_snapshot(_intent(ledger, key), identity, status=status, executions=listed)
            seen = _feed(ledger, journal, _intent(ledger, key), replace(receipt, filled_quantity=filled))
            assert seen.status == "unknown" and _halt(ledger) is None
        with pytest.raises(ValueError, match="outstanding swing order"):
            swing_orders.budget(ledger, SimpleNamespace(identity=identity, account=None), "2026-12-10", tmp_path, QUOTE)


@pytest.mark.parametrize("price,amount", [(0.0, 250.0), (float("nan"), 250.0), (1e9, 250.0)])
def test_a_purchase_the_simulator_cannot_fill_is_never_sent(swing_cli, monkeypatch, price, amount):
    argv, *_ = swing_cli
    broker = MockBroker()
    broker.get_quote = lambda _: price
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(only_aaa(argv)) == 0
    assert not broker.placed and not _swing_rows()
    broker.get_quote = lambda _: 100.0  # the attempt was never sent, so a rerun may try again
    assert swing_trade.main(only_aaa(argv)) == 0
    assert [o.symbol for o in broker.placed] == ["AAA"]


def test_an_order_that_exactly_reaches_the_cap_is_allowed(swing_cli, monkeypatch):
    argv, *_ = swing_cli
    cfg = swing_trade.load()
    # As floats, 10 + 5.03 is 15.030000000000001.
    monkeypatch.setattr(swing_trade, "load", lambda *_: SimpleNamespace(
        strategy=cfg.strategy, limits=replace(LIMITS, total_deployed_max_usd=15.03, per_trade_max_usd=5.03)))
    broker = MockBroker(positions={"ZZZ": 10.0}, total_position_value_usd=10.0)
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) == 0
    assert [o.notional_usd for o in broker.placed] == [5.03]


@pytest.mark.parametrize("cash", ["100000000000000.1", "99.99", "12345678901234567.89", "0.004"])
def test_rounding_down_never_ends_above_the_exact_amount(cash):
    order = Fraction(str(swing_risk.affordable(Fraction(cash))))
    assert order * (1 + swing_risk.MAX_SLIPPAGE) <= Fraction(cash)
    assert Fraction(cash) / (1 + swing_risk.MAX_SLIPPAGE) - order < max(Fraction(1, 100), Fraction(cash) / 10**14)
