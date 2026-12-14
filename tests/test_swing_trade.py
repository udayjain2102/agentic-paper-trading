import json
import sqlite3
from dataclasses import replace
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from rhagent import strategies, swing_risk, swing_trade
from rhagent.broker import Execution, McpBroker, MockBroker as BaseMockBroker
from rhagent.guardrails import Account, Limits
from rhagent.journal import Journal
from rhagent.swing_trade import latest_targets, plan_orders

LIMITS = Limits(per_trade_max_usd=250.0, total_deployed_max_usd=2000.0,
                max_new_positions_per_run=2, max_orders_per_run=5,
                daily_loss_limit_usd=200.0)


class MockBroker(BaseMockBroker):
    """The simulated broker and the independent reference both start at $100."""

    def __init__(self, **kwargs):
        kwargs.setdefault("quotes", {"AAA": 100, "BBB": 100, "ZZZ": 100})
        kwargs.setdefault("fill_session", "2026-12-10")
        super().__init__(**kwargs)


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
    monkeypatch.setattr(swing_risk, "_prices", lambda _: marks)

    class AfterClose(datetime):
        @classmethod
        def now(cls, tz):
            return cls(2026, 12, 9, 16, 1, tzinfo=tz)

    monkeypatch.setattr(swing_trade, "datetime", AfterClose)
    cfg = SimpleNamespace(limits=LIMITS, strategy=SimpleNamespace(
        name="mean_reversion", universe=["AAA", "BBB"], params={}, overlay="none",
    ))
    monkeypatch.setattr(swing_trade, "load", lambda: cfg)
    day = date(2026, 12, 9)
    record = tmp_path / "records" / "agent"
    record.mkdir(parents=True)
    write_run(record, cfg.strategy.universe)
    (record / "returns.csv").write_text("date,net\n2026-12-09,0\n")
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
    (300.0, 0.0, "Insufficient buying power"),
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

    class BookedSale(MockBroker):
        def submit_order(self, order, client_order_id):
            receipt = super().submit_order(order, client_order_id)
            if order.side == "sell":
                self._deployed -= self._positions.pop(order.symbol)
                self._buying_power += order.notional_usd
                self.booked_order_ids.add(client_order_id)
            return receipt

    broker = BookedSale(positions={"AAA": 300.0, "ZZZ": 100.0}, total_position_value_usd=400)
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


@pytest.mark.parametrize("date_value", [None, "old", "future", "before_close"])
def test_unconfirmed_or_noncurrent_decision_date_blocks_before_broker(swing_cli, monkeypatch, date_value):
    argv, *_ = swing_cli

    class WednesdayBeforeClose(datetime):
        @classmethod
        def now(cls, tz):
            return cls(2026, 12, 9, 15, 59, tzinfo=tz)

    monkeypatch.setattr(swing_trade, "datetime", WednesdayBeforeClose)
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
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.receipts = {}
        self.lookups = []
        self.status = "partially_filled"
        self.filled_usd = 40.0
        self.timeout = False
        self.lookup_available = True

    def submit_order(self, order, client_order_id):
        fill = self.place_order(order)
        receipt = SimpleNamespace(
            client_order_id=client_order_id, broker_order_id=fill.broker_order_id,
            identity=self.get_swing_identity(), symbol=order.symbol, side=order.side,
            requested_notional_usd=order.notional_usd, status=self.status,
            filled_notional_usd=self.filled_usd, executions=(),
        )
        self.receipts[client_order_id] = receipt
        if self.timeout:
            raise TimeoutError("submitted before response timed out")
        return self._reported(receipt)

    def _reported(self, receipt):
        delta = receipt.filled_notional_usd - sum(x.quantity * x.price_usd for x in receipt.executions)
        if delta > 0:
            price = self.get_quote(receipt.symbol)
            receipt.executions += (Execution(f"{receipt.broker_order_id}-{len(receipt.executions)}",
                                             self.fill_session, delta / price, price),)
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
    broker.receipts[partial["client_order_id"]].filled_notional_usd = 30.0
    assert swing_trade.main(argv) != 0
    assert [order.symbol for order in broker.placed] == ["AAA"]
    broker.receipts[partial["client_order_id"]].status = "filled"
    broker.receipts[partial["client_order_id"]].filled_notional_usd = 250.0
    broker.status, broker.filled_usd = "filled", 250.0
    assert swing_trade.main(argv) == 0
    assert [order.symbol for order in broker.placed] == ["AAA", "BBB"]
    events = [row for row in swing_order_events(journal) if row.get("client_order_id") == partial["client_order_id"]]
    assert any(row.get("status") == "filled" and row["filled_notional_usd"] == 250.0 for row in events)


def test_rejected_mock_order_records_zero_fill_and_does_not_repeat(swing_cli, monkeypatch):
    argv, _, _, journal = swing_cli
    broker = LifecycleMockBroker()
    broker.status, broker.filled_usd = "rejected", 0.0
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    swing_trade.main(argv)
    swing_trade.main(argv)
    assert [order.symbol for order in broker.placed] == ["AAA", "BBB"]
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
    for symbol in ("AAA", "BBB"):
        write_pos(record, symbol, [(new_day, 1.0, "ok")])
    new_argv = [arg if arg != str(journal) else str(journal.with_name("another.jsonl")) for arg in argv]
    new_argv[new_argv.index("AAA") - 1:new_argv.index("AAA") + 1] = []
    broker._buying_power = 100.0
    assert swing_trade.main(new_argv) != 0
    assert broker.lookups == [client_id]
    assert [order.symbol for order in broker.placed] == ["AAA"]
    broker.lookup_available, broker.timeout = True, False
    broker.receipts[client_id].status = "canceled"
    broker.receipts[client_id].filled_notional_usd = 0.0
    broker.status, broker.filled_usd = "filled", 100.0
    assert swing_trade.main(new_argv) != 0  # Unexplained drop in cash.
    broker._buying_power = 10_000
    broker.fill_session = "2026-12-11"
    swing_trade.load().limits = replace(LIMITS, per_trade_max_usd=100)
    assert swing_trade.main(new_argv) == 0
    assert [order.symbol for order in broker.placed] == ["AAA", "BBB"]
    assert broker.placed[-1].notional_usd == 100.0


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
    broker.receipts[client_id].status = "canceled"
    (record.parent.parent / "HALT").touch()
    for target in record.glob("pos_*.csv"):
        target.unlink()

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
    ("filled_notional_usd", float("nan")),
    ("filled_notional_usd", 249.5),
    ("filled_notional_usd", 251.0),
])
def test_inconsistent_receipt_remains_unresolved(swing_cli, monkeypatch, field, bad_value):
    argv, _, _, journal = swing_cli
    broker = LifecycleMockBroker()
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) != 0
    client_id, = broker.receipts
    receipt = broker.receipts[client_id]
    receipt.status = "filled"
    receipt.filled_notional_usd = 250.0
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
    assert order.notional_usd == pytest.approx(150 - 2000 / 15)


@pytest.mark.parametrize("budget", ["cash", "exposure", "orders", "new_positions"])
def test_restart_cannot_reset_capacity_or_counters(swing_cli, monkeypatch, budget):
    argv, _, _, journal = swing_cli
    cfg = swing_trade.load()
    if budget == "orders":
        cfg.limits = replace(LIMITS, max_orders_per_run=1)
    if budget == "new_positions":
        cfg.limits = replace(LIMITS, max_new_positions_per_run=1)
    kwargs = {"buying_power_usd": 300 if budget == "cash" else 10_000,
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


@pytest.mark.parametrize(("power", "allowed"), [(289, False), (290, True)])
def test_canceled_partial_buy_reserves_only_its_confirmed_fill(
        swing_cli, monkeypatch, power, allowed):
    argv, _, _, _ = swing_cli
    broker = LifecycleMockBroker(buying_power_usd=power)
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) != 0
    client_id, = broker.receipts
    broker.receipts[client_id].status = "canceled"
    broker.status, broker.filled_usd = "filled", 250.0
    assert swing_trade.main(argv) == 0
    assert [o.symbol for o in broker.placed] == (["AAA", "BBB"] if allowed else ["AAA"])


def test_only_a_broker_confirmed_booking_releases_a_reservation(swing_cli, monkeypatch):
    argv, _, _, journal = swing_cli
    broker = MockBroker(buying_power_usd=300)
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) == 0
    event = next(e for e in swing_order_events(journal) if e.get("status") == "filled")
    broker._positions = {"AAA": 250}
    broker._deployed = 250
    assert swing_trade.main(argv) != 0
    assert [o.symbol for o in broker.placed] == ["AAA"]
    broker.booked_order_ids.add(event["client_order_id"])
    broker._buying_power = 50
    assert swing_trade.main(argv) == 0
    assert [o.symbol for o in broker.placed] == ["AAA", "BBB"]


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
    broker = MockBroker(buying_power_usd=300)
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

    broker = InterruptedMock(buying_power_usd=300)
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
    broker = MockBroker(buying_power_usd=300)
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


def test_failed_event_commit_rolls_back_order_transition(swing_cli, monkeypatch):
    argv, _, _, _ = swing_cli
    broker = MockBroker(buying_power_usd=300)
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    original = swing_trade.swing_orders.record

    def fail(ledger, event, **fields):
        if event == "swing_order_status":
            raise sqlite3.OperationalError("simulated failure after state update")
        original(ledger, event, **fields)

    monkeypatch.setattr(swing_trade.swing_orders, "record", fail)
    assert swing_trade.main(argv) != 0
    db = swing_trade.SWING_STATE / "swing_orders.sqlite3"
    with sqlite3.connect(db) as connection:
        assert connection.execute("SELECT status FROM swing_orders").fetchone()[0] == "unknown"
    monkeypatch.setattr(swing_trade.swing_orders, "record", original)
    assert swing_trade.main(argv) == 0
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
    event = next(r for r in swing_order_events(journal) if r.get("status") == "filled")
    broker.booked_order_ids.add(event["client_order_id"])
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
    receipt.status, receipt.filled_notional_usd = "filled", 250.0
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
    monkeypatch.setattr(swing_trade, "ROOT", original)
    broker = MockBroker(buying_power_usd=300)
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) == 0
    monkeypatch.chdir(second)
    monkeypatch.setattr(swing_trade, "ROOT", second)
    assert swing_trade.main(argv) == 0
    assert [o.symbol for o in broker.placed] == ["AAA"]


@pytest.mark.parametrize("fault", ["total", "power", "holdings", "pnl"])
def test_invalid_snapshot_fails_closed(swing_cli, monkeypatch, fault):
    argv, *_ = swing_cli
    kwargs = {"total": {"total_position_value_usd": 10},
              "power": {"buying_power_usd": True},
              "holdings": {"positions": {"AAA": float("nan")}},
              "pnl": {"realized_pnl_today_usd": float("inf")}}[fault]
    broker = MockBroker(**kwargs)
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) != 0
    assert broker.placed == []


@pytest.mark.parametrize("status,amount", [
    ("filled", 249), ("canceled", 250), ("missing", 50), ("submitted", 50),
])
def test_malformed_first_receipt_keeps_order_identity_and_conflicting_fill_blocked(
        swing_cli, monkeypatch, status, amount):
    argv, _, _, journal = swing_cli
    broker = LifecycleMockBroker(buying_power_usd=300)
    broker.status, broker.filled_usd = status, amount
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(argv) != 0
    receipt, = broker.receipts.values()
    first_id = receipt.broker_order_id
    event = swing_order_events(journal)[-1]
    assert event["broker_order_id"] == first_id and event["status"] == "unknown"
    assert event["filled_notional_usd"] is None
    receipt.broker_order_id, receipt.status, receipt.filled_notional_usd = "other", "rejected", 0
    assert swing_trade.main(argv) != 0
    receipt.broker_order_id = first_id
    assert swing_trade.main(argv) != 0
    receipt.status, receipt.filled_notional_usd = "filled", 250
    assert swing_trade.main(argv) == 0
    assert [order.symbol for order in broker.placed] == ["AAA"]


@pytest.mark.parametrize("fault", ["missing_position", "unknown_id", "unfilled_order"])
def test_contradictory_booking_cannot_release_capacity(swing_cli, monkeypatch, fault):
    argv, _, _, journal = swing_cli
    broker = LifecycleMockBroker(buying_power_usd=300)
    broker.status, broker.filled_usd = ("rejected", 0) if fault == "unfilled_order" else ("filled", 250)
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    first = argv.copy()
    del first[first.index("BBB") - 1:first.index("BBB") + 1]
    assert swing_trade.main(first) == 0
    client_id = swing_order_events(journal)[-1]["client_order_id"]
    broker.booked_order_ids.add("not-in-ledger" if fault == "unknown_id" else client_id)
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


def test_a_later_booked_sale_can_close_a_booked_position(swing_cli, monkeypatch):
    argv, record, day, _ = swing_cli
    del argv[argv.index("BBB") - 1:argv.index("BBB") + 1]

    class PostingMock(MockBroker):
        def submit_order(self, order, client_order_id):
            receipt = super().submit_order(order, client_order_id)
            self.booked_order_ids.add(client_order_id)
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
    broker._orders[client] = replace(original, status="canceled", filled_notional_usd=150)
    assert swing_trade.main(argv) != 0
    broker._orders[client] = original
    assert swing_trade.main(argv) != 0
    assert [o.symbol for o in broker.placed] == ["AAA"]
    assert "swing_risk_halted" in journal.read_text()


@pytest.mark.parametrize("change", ["open_order", "cash", "shares"])
def test_new_order_requires_the_booked_account_to_balance(swing_cli, monkeypatch, change):
    argv, _, _, _ = swing_cli
    broker = MockBroker(buying_power_usd=1000)
    monkeypatch.setattr(swing_trade, "_build_broker", lambda _: broker)
    assert swing_trade.main(only_aaa(argv)) == 0
    broker.booked_order_ids.update(broker._orders)
    broker._buying_power = 1000 if change == "cash" else 750
    broker._deployed = 40 if change == "shares" else 250
    broker._positions = {"AAA": broker._deployed}
    if change == "open_order":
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
