"""End-to-end tests for the daily paper-trading tick (rhagent.paper_run).

These exercise the whole funnel together: persisted account -> guardrails ->
executor -> (mock) broker -> journal -> persisted account again. The single
most important property under test is the one in the safety brief: zero real
orders, ever, from this module.
"""

import json
import os
from dataclasses import replace
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from rhagent import paper_run
from rhagent.broker import MockBroker
from rhagent.guardrails import Limits
from rhagent.paper_account import AccountState, Position
from rhagent.strategies import REGISTRY
from rhagent.strategies.base import Strategy


class _Trend(Strategy):
    """Test-only trend rule: long when the trailing `lookback`-bar return is positive."""

    name = "trend"

    def __init__(self, lookback=40):
        self.lookback = lookback

    def positions(self, bars: pd.DataFrame) -> pd.Series:
        trailing = bars["close"].astype(float).pct_change(self.lookback)
        return pd.Series(np.sign(trailing), index=bars.index).fillna(0).clip(lower=0)


@pytest.fixture(autouse=True)
def _trend_registered(monkeypatch):
    monkeypatch.setitem(REGISTRY, _Trend.name, _Trend)


def _trending_frame(n=60, start=100.0, step=1.0):
    idx = pd.date_range("2026-01-01", periods=n, freq="B")
    close = start + step * np.arange(n)
    return pd.DataFrame(
        {"open": close, "high": close, "low": close, "close": close, "volume": 1e6}, index=idx
    )


def _cfg(*, per_trade_max_usd=250.0, total_deployed_max_usd=2_000.0, universe=("AAPL",)):
    return SimpleNamespace(
        strategy=SimpleNamespace(
            name="trend", params={"lookback": 5}, universe=list(universe), overlay="none",
        ),
        limits=Limits(
            per_trade_max_usd=per_trade_max_usd,
            total_deployed_max_usd=total_deployed_max_usd,
            max_new_positions_per_run=2,
            max_orders_per_run=5,
            daily_loss_limit_usd=200.0,
        ),
    )


def _fake_fetch(cache_dir):
    """No network: seed the on-disk cache directly, fetch() is never called."""
    cache_dir.mkdir(parents=True, exist_ok=True)

    def fetch(symbols, start, end):
        raise AssertionError("fetch() called -- cache should have covered every symbol")

    return fetch


def test_end_to_end_dry_run_places_zero_real_orders(tmp_path):
    cache_dir = tmp_path / "data"
    cache_dir.mkdir()
    _trending_frame().to_csv(cache_dir / "AAPL.csv", index_label="date")

    cfg = _cfg()
    state_path = tmp_path / "account.json"
    journal_path = tmp_path / "journal" / "orders.jsonl"

    result = paper_run.run(
        cfg,
        today=date(2026, 4, 1),
        cache_dir=cache_dir,
        state_path=state_path,
        journal_path=journal_path,
        halt_file=tmp_path / "HALT",  # does not exist
        fetch=_fake_fetch(cache_dir),
    )

    assert result["halted"] is False
    assert result["orders"] >= 1  # uptrend -> a buy is proposed
    assert result["accepted"] >= 1

    # The only broker this module can construct is MockBroker -- there is no
    # code path here that can reach a real account.
    import inspect
    source = inspect.getsource(paper_run)
    assert "McpBroker" not in source
    assert "LIVE" not in source

    state = AccountState.load(state_path)
    assert state.positions  # the accepted buy was booked into persisted state


def test_rejected_order_is_logged_with_reason_and_never_reaches_broker(tmp_path):
    cache_dir = tmp_path / "data"
    cache_dir.mkdir()
    _trending_frame().to_csv(cache_dir / "AAPL.csv", index_label="date")

    # Zero deployed-capital headroom -> any buy pushes past the cap and is rejected.
    cfg = _cfg(total_deployed_max_usd=0.0)
    state_path = tmp_path / "account.json"
    journal_path = tmp_path / "journal" / "orders.jsonl"

    result = paper_run.run(
        cfg,
        today=date(2026, 4, 1),
        cache_dir=cache_dir,
        state_path=state_path,
        journal_path=journal_path,
        halt_file=tmp_path / "HALT",
        fetch=_fake_fetch(cache_dir),
    )

    assert result["orders"] >= 1
    assert result["accepted"] == 0

    lines = journal_path.read_text().splitlines()
    rejected = [l for l in lines if '"order_rejected"' in l]
    assert rejected, "expected an order_rejected journal entry"
    assert "deployed" in rejected[0].lower()

    state = AccountState.load(state_path)
    assert state.positions == {}  # nothing booked


def test_halt_file_stops_execution(tmp_path):
    cache_dir = tmp_path / "data"
    cache_dir.mkdir()
    _trending_frame().to_csv(cache_dir / "AAPL.csv", index_label="date")

    halt_file = tmp_path / "HALT"
    halt_file.touch()

    cfg = _cfg()
    state_path = tmp_path / "account.json"
    journal_path = tmp_path / "journal" / "orders.jsonl"

    result = paper_run.run(
        cfg,
        today=date(2026, 4, 1),
        cache_dir=cache_dir,
        state_path=state_path,
        journal_path=journal_path,
        halt_file=halt_file,
        fetch=_fake_fetch(cache_dir),
    )

    assert result["halted"] is True
    assert result["orders"] == 0
    assert result["accepted"] == 0
    assert "halt" in result["reason"].lower()


def test_daily_loss_kill_switch_blocks_the_whole_run(tmp_path):
    cache_dir = tmp_path / "data"
    cache_dir.mkdir()
    _trending_frame().to_csv(cache_dir / "AAPL.csv", index_label="date")

    state_path = tmp_path / "account.json"
    state = AccountState.load(state_path)
    state.date = "2026-04-01"
    state.realized_pnl_today_usd = -250.0  # breaches the $200 limit in _cfg()
    state.save(state_path)

    cfg = _cfg()
    journal_path = tmp_path / "journal" / "orders.jsonl"

    result = paper_run.run(
        cfg,
        today=date(2026, 4, 1),
        cache_dir=cache_dir,
        state_path=state_path,
        journal_path=journal_path,
        halt_file=tmp_path / "HALT",
        fetch=_fake_fetch(cache_dir),
    )

    assert result["halted"] is True
    assert "loss" in result["reason"].lower()


def test_position_bought_on_day_1_persists_and_is_marked_to_market_on_day_2(tmp_path):
    """Proves state carries over: day 2 sees AAPL already held (no re-buy) and
    its value marked to the day-2 close, not reconstructed empty."""
    cache_dir = tmp_path / "data"
    cache_dir.mkdir()
    _trending_frame(n=70).to_csv(cache_dir / "AAPL.csv", index_label="date")

    cfg = _cfg()
    state_path = tmp_path / "account.json"
    journal_path = tmp_path / "journal" / "orders.jsonl"

    r1 = paper_run.run(
        cfg, today=date(2026, 4, 1), cache_dir=cache_dir, state_path=state_path,
        journal_path=journal_path, halt_file=tmp_path / "HALT", fetch=_fake_fetch(cache_dir),
    )
    assert r1["accepted"] >= 1
    shares_after_day1 = AccountState.load(state_path).positions["AAPL"].shares

    r2 = paper_run.run(
        cfg, today=date(2026, 4, 2), cache_dir=cache_dir, state_path=state_path,
        journal_path=journal_path, halt_file=tmp_path / "HALT", fetch=_fake_fetch(cache_dir),
    )
    # Already held -> trend staying long proposes no new buy for AAPL.
    assert r2["orders"] == 0
    state2 = AccountState.load(state_path)
    assert state2.positions["AAPL"].shares == shares_after_day1


@pytest.fixture
def tick(tmp_path, monkeypatch):
    """Exercise the configured rule and overlay using only local cache files."""
    today = date(2026, 4, 1)
    cache = tmp_path / "data"
    state_path = tmp_path / "account.json"
    journal_path = tmp_path / "orders.jsonl"
    calls = []
    original = MockBroker.place_order

    def spy(broker, order):
        calls.append((order.symbol, order.side, order.notional_usd))
        return original(broker, order)

    monkeypatch.setattr(MockBroker, "place_order", spy)

    def run(*, entries=(), exits=(), holdings=None, cash=5000, prices=None, missing=(), **limits):
        cfg = _cfg(universe=(*exits, *entries))
        cfg.strategy = SimpleNamespace(name="mean_reversion", params={},
                                       universe=cfg.strategy.universe, overlay="conviction")
        cfg.limits = replace(cfg.limits, **limits)
        state = AccountState.initial(today=today, starting_cash_usd=cash)
        state.positions.update(holdings or {})
        state.save(state_path)
        fetch = _fake_fetch(cache)
        if missing:
            def fetch(symbols, start, end):
                assert tuple(symbols) == missing
                return {}
        for symbol in cfg.strategy.universe:
            if symbol in missing:
                continue
            close = [110.0 if symbol in entries else 100.0] * 29
            close.append((prices or {}).get(symbol, 100.0))
            pd.DataFrame({"close": close}, index=pd.bdate_range(end=today, periods=30)).to_csv(
                cache / f"{symbol}.csv", index_label="date")
        result = paper_run.run(cfg, today=today, cache_dir=cache, state_path=state_path,
                               journal_path=journal_path, halt_file=tmp_path / "HALT", fetch=fetch)
        events = [json.loads(line) for line in journal_path.read_text().splitlines()]
        return result, AccountState.load(state_path), events, calls

    return run


@pytest.mark.parametrize("existing,cash,reason", [(1700, 5000, "deployed"), (0, 300, "buying power")])
def test_each_buy_consumes_capacity_for_the_next(tick, existing, cash, reason):
    holdings = {"AAA": Position(existing / 100, existing)} if existing else {}
    entries = ("AAA", "BBB", "CCC") if existing else ("BBB", "CCC")
    result, state, events, calls = tick(entries=entries, holdings=holdings, cash=cash)
    assert result == {"halted": False, "orders": 2, "accepted": 1}
    assert calls == [("BBB", "buy", 250)]
    assert state.cash_usd == cash - 250
    assert sum(state.position_values(dict.fromkeys(entries, 100)).values()) == existing + 250
    assert [e["event"] for e in events] == ["order_placed", "order_rejected", "paper_run_end"]
    assert reason in events[1]["reason"].lower()
    assert events[-1]["n_orders"] == 2 and events[-1]["n_accepted"] == 1


def test_exact_cash_and_deployed_limits_allow_a_buy_after_a_booked_sale(tick):
    result, state, events, calls = tick(
        entries=("BBB", "CCC"), exits=("AAA",), cash=150,
        holdings={"AAA": Position(1, 299.99), "BBB": Position(17.5, 1750)})
    assert result == {"halted": False, "orders": 2, "accepted": 2}
    assert calls == [("AAA", "sell", 100), ("CCC", "buy", 250)]
    assert state.cash_usd == 0 and state.realized_pnl_today_usd == pytest.approx(-199.99)
    assert sum(state.position_values({"BBB": 100, "CCC": 100}).values()) == 2000


@pytest.mark.parametrize("basis,entries", [(301, ("BBB", "CCC")), (300, ())])
def test_loss_triggers_halt_even_on_final_sale(tick, basis, entries, tmp_path):
    result, state, events, calls = tick(entries=entries, exits=("AAA",),
                                        holdings={"AAA": Position(1, basis)})
    assert result["halted"] and "loss" in result["reason"].lower()
    assert result["orders"] == 1 + len(entries) and result["accepted"] == 1
    assert calls == [("AAA", "sell", 100)]
    assert state.cash_usd == 5100 and state.realized_pnl_today_usd == 100 - basis
    assert state.positions == {}
    assert [e["event"] for e in events] == ["order_placed", "paper_run_halted"]
    assert events[-1]["reason"] == result["reason"]
    # A restart on the same date must halt before even trying to load prices.
    retry = paper_run.run(_cfg(), today=date(2026, 4, 1), cache_dir=tmp_path / "empty",
                          fetch=_fake_fetch(tmp_path / "empty"), state_path=tmp_path / "account.json",
                          journal_path=tmp_path / "orders.jsonl", halt_file=tmp_path / "HALT")
    assert retry == {"halted": True, "reason": result["reason"], "orders": 0, "accepted": 0}
    assert AccountState.load(tmp_path / "account.json") == state


def test_operator_halt_mid_batch_persists_earlier_fills(tick, monkeypatch, tmp_path):
    place = MockBroker.place_order

    def halt_after_first(broker, order):
        fill = place(broker, order)
        (tmp_path / "HALT").touch()
        return fill

    monkeypatch.setattr(MockBroker, "place_order", halt_after_first)
    result, state, events, calls = tick(entries=("AAA", "BBB"))
    assert result["halted"] and "HALT" in result["reason"]
    assert result["orders"] == 2 and result["accepted"] == 1
    assert calls == [("AAA", "buy", 250)] and state.cash_usd == 4750
    assert events[-1]["event"] == "paper_run_halted"


@pytest.mark.parametrize("mark", [None, float("inf"), float("nan")])
def test_unpriced_holding_blocks_entries_but_priced_exits_can_proceed(tick, mark):
    exits = ("BBB",) if mark is None else ("AAA", "BBB")
    result, state, events, calls = tick(
        entries=("CCC",), exits=exits, prices={"AAA": mark},
        holdings={"AAA": Position(1, 800), "BBB": Position(2, 150)})
    assert result == {"halted": False, "orders": len(exits) + 1, "accepted": 1}
    assert calls == [("BBB", "sell", 200)]
    assert state.positions == {"AAA": Position(1, 800)}
    assert state.cash_usd == 5200 and state.realized_pnl_today_usd == 50
    assert [e["symbol"] for e in events if e["event"] == "order_rejected"] == (
        ["CCC"] if mark is None else ["AAA", "CCC"])


def test_missing_bars_for_an_in_universe_holding_do_not_hide_exposure(tick):
    result, state, events, calls = tick(
        entries=("CCC",), exits=("AAA", "BBB"), missing=("AAA",),
        holdings={"AAA": Position(1, 800), "BBB": Position(2, 150)})
    assert result == {"halted": False, "orders": 2, "accepted": 1}
    assert calls == [("BBB", "sell", 200)]
    assert state.positions == {"AAA": Position(1, 800)}
    assert events[1]["event"] == "order_rejected"


@pytest.mark.parametrize("price", [0, -1, 1e-320])
def test_invalid_entry_price_does_not_reach_broker_or_consume_capacity(tick, price):
    result, state, events, calls = tick(entries=("AAA", "BBB"), prices={"AAA": price},
                                        max_orders_per_run=1, max_new_positions_per_run=1)
    assert result == {"halted": False, "orders": 2, "accepted": 1}
    assert calls == [("BBB", "buy", 250)]
    assert set(state.positions) == {"BBB"}
    assert events[0]["event"] == "order_rejected" and "price" in events[0]["reason"].lower()


@pytest.mark.parametrize("limits,reason", [({}, "new positions"), ({"max_orders_per_run": 2}, "orders")])
def test_fresh_accounts_keep_shared_counters(tick, limits, reason):
    result, state, events, calls = tick(entries=("AAA", "BBB", "CCC"), **limits)
    assert result == {"halted": False, "orders": 3, "accepted": 2}
    assert len(calls) == 2 and state.cash_usd == 4500
    assert events[-2]["event"] == "order_rejected" and reason in events[-2]["reason"].lower()


def test_unconfirmed_sale_never_releases_cash(tick, monkeypatch):
    place = MockBroker.place_order

    def partial(broker, order):
        return replace(place(broker, order), status="partially_filled", notional_usd=50)

    monkeypatch.setattr(MockBroker, "place_order", partial)
    result, state, events, calls = tick(entries=("BBB",), exits=("AAA",), cash=150,
                                        holdings={"AAA": Position(1, 250)})
    assert result["accepted"] == 0 and calls == [("AAA", "sell", 100)]
    assert state.positions == {"AAA": Position(1, 250)}
    assert state.cash_usd == 150 and state.realized_pnl_today_usd == 0
    assert events[0]["event"] == "order_rejected"


def test_prior_fill_survives_interrupted_batch(tick, monkeypatch, tmp_path):
    place = MockBroker.place_order

    def interrupt(broker, order):
        if order.symbol == "BBB":
            raise RuntimeError("interrupted")
        return place(broker, order)

    monkeypatch.setattr(MockBroker, "place_order", interrupt)
    with pytest.raises(RuntimeError, match="interrupted"):
        tick(entries=("AAA", "BBB"))
    state = AccountState.load(tmp_path / "account.json")
    assert state.cash_usd == 4750 and set(state.positions) == {"AAA"}


def test_invalid_limits_halt_before_planning(tick):
    result, state, events, calls = tick(entries=("AAA",), per_trade_max_usd=float("nan"))
    assert result["halted"] and result["orders"] == result["accepted"] == 0
    assert calls == [] and state.positions == {}
    assert [e["event"] for e in events] == ["paper_run_halted"]


def test_a_paper_sale_must_be_a_full_exit_before_it_reaches_the_mock(tick, monkeypatch):
    monkeypatch.setattr(paper_run, "orders_from_positions", lambda *args, **kw: [("AAA", "sell", 5)])
    result, state, events, calls = tick(exits=("AAA",), holdings={"AAA": Position(1, 100)})
    assert result == {"halted": False, "orders": 1, "accepted": 0}
    assert calls == [] and state.positions == {"AAA": Position(1, 100)}
    assert events[0]["event"] == "order_rejected"


@pytest.fixture
def replay(tmp_path):
    """A second invocation reads the same on-disk account, orders and cache."""
    cfg = _cfg(universe=("AAA", "BBB", "CCC"))
    cache = tmp_path / "data"
    fetch = _fake_fetch(cache)
    for symbol in cfg.strategy.universe:
        _trending_frame().to_csv(cache / f"{symbol}.csv", index_label="date")
    account = tmp_path / "journal" / "paper_account.json"
    orders = account.with_name("paper_orders.jsonl")

    def run(day=date(2026, 4, 1)):
        return paper_run.run(cfg, today=day, cache_dir=cache, state_path=account,
                             journal_path=orders, halt_file=tmp_path / "HALT", fetch=fetch)

    return run, cfg, account, orders


@pytest.mark.parametrize("limit", ["max_orders_per_run", "max_new_positions_per_run"])
def test_retries_share_session_counters_and_roll_forward_only(replay, limit):
    run, cfg, account, orders = replay
    cfg.limits = replace(cfg.limits, **{limit: 1})
    assert run()["accepted"] == 1
    assert run()["accepted"] == 0
    assert run(date(2026, 4, 2))["accepted"] == 1
    with pytest.raises(ValueError, match="earlier"):
        run()
    assert AccountState.load(account).cash_usd == 4500
    assert orders.read_text().count("order_placed") == 2


def test_changed_same_session_signal_cannot_reverse_a_booking(replay, tmp_path):
    run, cfg, account, _ = replay
    cfg.strategy.universe = ["AAA"]
    assert run()["accepted"] == 1
    _trending_frame(step=-0.1).to_csv(tmp_path / "data" / "AAA.csv", index_label="date")
    assert run()["accepted"] == 0
    assert set(AccountState.load(account).positions) == {"AAA"}
    assert run(date(2026, 4, 2))["accepted"] == 1
    assert AccountState.load(account).positions == {}


def test_overlapping_runs_cannot_share_an_opening_snapshot(replay, monkeypatch):
    run, cfg, account, orders = replay
    cfg.strategy.universe = ["AAA"]
    place = MockBroker.place_order

    def overlap(broker, order):
        with pytest.raises(RuntimeError, match="already running"):
            run()
        return place(broker, order)

    monkeypatch.setattr(MockBroker, "place_order", overlap)
    assert run()["accepted"] == 1
    assert run()["accepted"] == 0
    assert AccountState.load(account).cash_usd == 4750
    assert orders.read_text().count("order_placed") == 1


@pytest.mark.parametrize("destination,after", [
    ("account", False), ("account", True), ("orders", False), ("orders", True),
])
def test_recover_interrupted_booking_exactly_once(replay, monkeypatch, destination, after):
    run, cfg, account, orders = replay
    cfg.limits = replace(cfg.limits, max_orders_per_run=1)
    place = MockBroker.place_order
    calls = []

    def spy(broker, order):
        calls.append(order.symbol)
        return place(broker, order)

    monkeypatch.setattr(MockBroker, "place_order", spy)
    original = os.replace
    fail_path = account if destination == "account" else orders

    def fail_replace(src, dest):
        if Path(dest) == fail_path:
            if after:
                original(src, dest)
            raise OSError("interrupted write")
        return original(src, dest)

    with monkeypatch.context() as fault:
        fault.setattr(os, "replace", fail_replace)
        with pytest.raises(OSError, match="interrupted write"):
            run()
    committed = destination == "orders" or after
    assert account.exists() == committed
    if not committed:
        assert not orders.exists() or "order_placed" not in orders.read_text()
    assert run()["accepted"] == int(not committed)
    assert run()["accepted"] == 0
    assert calls == (["AAA"] if committed else ["AAA", "AAA"])
    state = AccountState.load(account)
    assert state.cash_usd == 4750 and set(state.positions) == {"AAA"}
    rows = [json.loads(line) for line in orders.read_text().splitlines()]
    tickets = [e for e in rows if e["event"] == "order_placed"]
    assert len(tickets) == 1 and tickets[0]["session"] == "2026-04-01"
    assert tickets[0]["event_id"] and tickets[0]["status"] == "filled"
    assert set(account.parent.iterdir()) == {account, orders}


@pytest.mark.parametrize("corrupt", ["account", "ticket", "session", "event", "duplicate", "truncated"])
def test_inconsistent_journal_prevents_new_paper_fills(replay, monkeypatch, corrupt):
    run, cfg, account, orders = replay
    cfg.strategy.universe = ["AAA"]
    run()
    cfg.strategy.universe.append("BBB")
    if corrupt == "account":
        account.rename(account.with_suffix(".saved"))
    elif corrupt == "ticket":
        orders.write_text(orders.read_text().replace('"symbol": "AAA"', '"symbol": "ZZZ"'))
    elif corrupt == "session":
        orders.write_text(orders.read_text().replace('"session": "2026-04-01"', '"session": "2026-03-31"'))
    elif corrupt == "event":
        orders.write_text(orders.read_text().replace('"order_placed"', '"order_rejected"'))
    elif corrupt == "duplicate":
        orders.write_text(orders.read_text() * 2)
    else:
        orders.write_text(orders.read_text() + '{"event":')
    monkeypatch.setattr(MockBroker, "place_order", lambda *_: pytest.fail("unexpected order"))
    with pytest.raises(ValueError):
        run()


def test_recover_sale_before_applying_halt_on_retry(replay, monkeypatch, tmp_path):
    run, cfg, account, orders = replay
    state = AccountState.initial(today=date(2026, 4, 1))
    state.positions["AAA"] = Position(1, 301)
    state.save(account)
    _trending_frame(step=0).to_csv(tmp_path / "data" / "AAA.csv", index_label="date")
    original = paper_run.Journal.record

    def fail_after_write(journal, event, **fields):
        original(journal, event, **fields)
        if event == "order_placed":
            raise OSError("interrupted export")

    with monkeypatch.context() as fault:
        fault.setattr(paper_run.Journal, "record", fail_after_write)
        with pytest.raises(OSError, match="interrupted export"):
            run()
    assert not orders.exists()
    assert AccountState.load(account).realized_pnl_today_usd == -201
    retry = run()
    assert retry["halted"] and "loss" in retry["reason"].lower()
    assert retry["accepted"] == retry["orders"] == 0
    events = [json.loads(line)["event"] for line in orders.read_text().splitlines()]
    assert events == ["order_placed", "paper_run_halted"]


def test_missing_ticket_requires_consistent_booked_price_and_shares(replay):
    run, cfg, account, orders = replay
    cfg.strategy.universe = ["AAA"]
    run()
    state = json.loads(account.read_text())
    state["session_fills"][0]["price"] *= 2
    account.write_text(json.dumps(state))
    orders.rename(orders.with_suffix(".saved"))
    with pytest.raises(ValueError, match="receipt"):
        run()
    assert not orders.exists()


def test_legacy_paper_state_and_tickets_survive_first_new_session(replay):
    run, cfg, account, orders = replay
    account.parent.mkdir()
    account.write_text(json.dumps({
        "date": "2026-03-31", "cash_usd": 300, "realized_pnl_today_usd": 0,
        "positions": {"AAA": {"shares": 1, "cost_basis_usd": 150}},
    }))
    old = json.dumps(dict(event="order_placed", symbol="AAA", side="buy",
                          notional_usd=150, status="filled", broker_order_id="mock-1")) + "\n"
    orders.write_text(old)
    assert run()["accepted"] == 1
    assert orders.read_text().startswith(old)
    state = AccountState.load(account)
    assert state.cash_usd == 50 and set(state.positions) == {"AAA", "BBB"}


@pytest.mark.parametrize("run_date,session,expected", [
    ("2026-12-12", "2026-12-11", "covered"),  # Saturday job, Friday close
    ("2026-12-12", "2026-12-10", "earlier"),
    ("2026-12-11", "2026-12-11", "new"),      # Friday job, Thursday close
    ("2026-12-12", "2026-12-14", "new"),
    ("2026-12-12", "2026-12-11", "unfinished"),
])
def test_legacy_account_uses_last_completed_run_for_first_settled_tick(
        tmp_path, run_date, session, expected):
    import exchange_calendars as xcals

    account, journal = tmp_path / "account.json", tmp_path / "orders.jsonl"
    account.write_text(json.dumps({"date": run_date, "cash_usd": 300,
                                   "realized_pnl_today_usd": -200, "positions": {}}))
    ts = run_date + "T04:17:57+00:00"
    journal.write_text(json.dumps(dict(event="order_placed", ts=ts, symbol="AAA", side="sell",
                                       notional_usd=50, status="filled", broker_order_id="old")) + "\n")
    if expected != "unfinished":
        with journal.open("a") as log:
            log.write(json.dumps(dict(event="paper_run_end", ts=ts, n_orders=1, n_accepted=1)) + "\n")
    bars = _trending_frame(n=12)
    bars.index = xcals.get_calendar("XNYS").sessions_in_range("2026-11-01", session)[-len(bars):]
    bars.to_csv(tmp_path / "AAPL.csv", index_label="date")
    before = account.read_bytes(), journal.read_bytes()

    def run():
        return paper_run.run(_cfg(), today=date.fromisoformat(session), cache_dir=tmp_path,
                             state_path=account, journal_path=journal, halt_file=tmp_path / "HALT")

    if expected == "new":
        assert run()["accepted"] == 1
        assert run()["accepted"] == 0
        assert AccountState.load(account).date == session
        return
    if expected == "covered":
        for _ in range(2):
            result = run()
            assert result["halted"] and result["accepted"] == 0 and "legacy" in result["reason"]
    else:
        with pytest.raises(ValueError, match="earlier|legacy"):
            run()
    assert (account.read_bytes(), journal.read_bytes()) == before


def test_account_and_journal_cannot_alias(replay, tmp_path):
    _, cfg, account, _ = replay
    with pytest.raises(ValueError, match="separate"):
        paper_run.run(cfg, state_path=account, journal_path=account, today=date(2026, 4, 1),
                      cache_dir=tmp_path / "data", fetch=_fake_fetch(tmp_path / "data"))
    assert not account.exists()


@pytest.mark.parametrize("session", ["2026-12-10", "2026-12-11", None])
def test_cli_uses_only_verified_local_bars_ending_at_the_settled_session(
        tmp_path, monkeypatch, session):
    class FridayAfterClose(datetime):
        @classmethod
        def now(cls, tz):
            return cls(2026, 12, 11, 22, tzinfo=tz)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(paper_run, "datetime", FridayAfterClose)
    monkeypatch.setattr(paper_run, "load", lambda: _cfg())
    monkeypatch.setattr(paper_run, "get_bars", lambda *_a, **_kw: pytest.fail("cache fallback"))
    args = [] if session is None else ["--session", session]
    cache = tmp_path / "data"
    cache.mkdir()
    bars = _trending_frame()
    path = cache / "AAPL.csv"
    bars.to_csv(path, index_label="date")
    assert paper_run.main(args) == 1
    import exchange_calendars as xcals
    bars.index = xcals.get_calendar("XNYS").sessions_in_range("2026-08-01", "2026-12-10")[-len(bars):]
    bars.to_csv(path, index_label="date")
    if session == "2026-12-11":
        assert paper_run.main(args) == 1
        assert not paper_run.STATE_PATH.exists()
    else:
        assert paper_run.main(args) == 0
        assert AccountState.load(paper_run.STATE_PATH).date == "2026-12-10"


@pytest.mark.parametrize("defect", ["stale", "missing", "excluded"])
def test_strict_account_requires_a_current_decision_for_every_holding(tmp_path, monkeypatch, defect):
    day = date(2026, 4, 1)
    state = AccountState.initial(today=day)
    state.positions = {"AAPL": Position(2.5, 250)}
    state.save(tmp_path / "account.json")
    frame = _trending_frame(n=8)
    frame.index = pd.bdate_range(end=day, periods=len(frame))
    frame.to_csv(tmp_path / "AAPL.csv", index_label="date")
    targets = {"AAPL": pd.Series(0., index=frame.index)}
    excluded = set()
    if defect == "missing":
        targets.clear()
    elif defect == "stale":
        targets["AAPL"] = targets["AAPL"].iloc[:-1]
    else:
        excluded.add(pd.Timestamp(day))
    monkeypatch.setattr(paper_run, "_positions", lambda *args: (targets, excluded))
    with pytest.raises(ValueError, match="decision"):
        paper_run.run(_cfg(), today=day, cache_dir=tmp_path, state_path=tmp_path / "account.json",
                      journal_path=tmp_path / "orders.jsonl", halt_file=tmp_path / "HALT")
    assert not (tmp_path / "orders.jsonl").exists()
    assert AccountState.load(tmp_path / "account.json").positions == state.positions


def test_fractional_share_roundoff_cannot_evade_daily_loss_limit(tmp_path):
    cfg = _cfg(universe=("AAA", "BBB", "CCC"))
    cfg.strategy = SimpleNamespace(name="mean_reversion", params={}, universe=cfg.strategy.universe,
                                   overlay="conviction")
    day = date(2026, 4, 1)
    state = AccountState.initial(today=day, starting_cash_usd=0)
    state.positions = {sym: Position(250 / 10.70, 250) for sym in ("AAA", "BBB")}
    state.save(tmp_path / "account.json")
    for sym, closes in [("AAA", [5] * 29 + [5.35]), ("BBB", [7] * 29 + [7.49]),
                        ("CCC", [110] * 29 + [100])]:
        pd.DataFrame({"close": closes}, index=pd.bdate_range(end=day, periods=30)).to_csv(
            tmp_path / f"{sym}.csv", index_label="date")
    result = paper_run.run(cfg, today=day, strict_cache=True, cache_dir=tmp_path,
                           state_path=tmp_path / "account.json", journal_path=tmp_path / "orders.jsonl",
                           halt_file=tmp_path / "HALT")
    assert result["halted"] and result["accepted"] == 2
    state = AccountState.load(tmp_path / "account.json")
    assert state.realized_pnl_today_usd == pytest.approx(-200)
    assert not state.positions


@pytest.mark.parametrize("field,value", [("cash_usd", 300), ("realized_pnl_today_usd", 19)])
def test_restarted_account_requires_balances_matching_receipts(replay, field, value):
    run, cfg, account, orders = replay
    state = AccountState.initial(today=date(2026, 4, 1), starting_cash_usd=300)
    state.save(account)
    assert run()["accepted"] == 1
    saved = json.loads(account.read_text())
    saved[field] = value
    account.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="receipt"):
        run()
    assert orders.read_text().count("order_placed") == 1


@pytest.mark.parametrize("days,reason", [(1, "history"), (30, "signal")])
def test_missing_signal_is_not_an_exit_instruction(tmp_path, days, reason):
    cfg = _cfg(universe=("AAA",))
    cfg.strategy = SimpleNamespace(name="mean_reversion", params={}, universe=cfg.strategy.universe,
                                   overlay="conviction")
    day = date(2026, 4, 1)
    state = AccountState.initial(today=day)
    state.positions = {"AAA": Position(2.5, 250)}
    state.save(tmp_path / "account.json")
    pd.DataFrame({"close": 100.0}, index=pd.bdate_range(end=day, periods=days)).to_csv(
        tmp_path / "AAA.csv", index_label="date")
    with pytest.raises(ValueError, match=reason):
        paper_run.run(cfg, today=day, strict_cache=True, cache_dir=tmp_path,
                      state_path=tmp_path / "account.json", journal_path=tmp_path / "orders.jsonl",
                      halt_file=tmp_path / "HALT")
    assert AccountState.load(tmp_path / "account.json") == state


def test_legacy_shape_cannot_hide_a_duplicate_current_receipt(replay):
    run, cfg, _, orders = replay
    cfg.strategy.universe = ["AAA"]
    run()
    rows = [json.loads(line) for line in orders.read_text().splitlines()]
    placed = next(row for row in rows if row["event"] == "order_placed")
    del placed["event_id"], placed["session"]
    orders.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError):
        run()
    assert orders.read_text().count("order_placed") == 1


def test_duplicate_broker_confirmation_never_books_a_second_fill(replay, monkeypatch):
    run, _, account, orders = replay
    original = MockBroker.place_order
    monkeypatch.setattr(MockBroker, "place_order", lambda broker, order:
                        replace(original(broker, order), broker_order_id="mock-reused"))
    with pytest.raises(ValueError, match="duplicate"):
        run()
    assert AccountState.load(account).cash_usd == 4750
    assert orders.read_text().count("order_placed") == 1


def test_lost_journal_after_a_rollover_blocks_new_orders(replay):
    run, cfg, account, orders = replay
    cfg.strategy.universe = ["AAA"]
    assert run()["accepted"] == 1
    assert run(date(2026, 4, 2))["accepted"] == 0
    orders.rename(orders.with_suffix(".saved"))
    cfg.strategy.universe += ["BBB"]
    with pytest.raises(ValueError, match="journal"):
        run(date(2026, 4, 3))
    assert not orders.exists() and AccountState.load(account).cash_usd == 4750


def test_operator_halt_during_final_buy_is_reported(replay, tmp_path, monkeypatch):
    run, cfg, _, orders = replay
    cfg.strategy.universe = ["AAA"]
    original = MockBroker.place_order

    def halt_then_fill(broker, order):
        (tmp_path / "HALT").touch()
        return original(broker, order)

    monkeypatch.setattr(MockBroker, "place_order", halt_then_fill)
    result = run()
    assert result["halted"] and result["accepted"] == 1
    assert "paper_run_halted" in orders.read_text()


def test_legacy_same_day_fills_do_not_reset_order_limits(replay):
    run, cfg, account, orders = replay
    cfg.limits = replace(cfg.limits, max_new_positions_per_run=1)
    account.parent.mkdir()
    account.write_text(json.dumps({"date": "2026-04-01", "cash_usd": 500, "realized_pnl_today_usd": 0,
                                   "positions": {"AAA": {"shares": 1, "cost_basis_usd": 150}}}))
    orders.write_text(json.dumps({"event": "order_placed", "ts": "2026-04-01T10:00:00+00:00",
                                  "broker_order_id": "mock-1", "symbol": "AAA", "side": "buy",
                                  "status": "filled", "notional_usd": 150}) + "\n")
    with pytest.raises(ValueError, match="legacy"):
        run()
    assert orders.read_text().count("order_placed") == 1


@pytest.mark.parametrize("interrupt", [False, True])
def test_a_later_sale_cannot_finance_a_previously_rejected_candidate(
        replay, tmp_path, monkeypatch, interrupt):
    run, cfg, account, orders = replay
    cfg.strategy.universe = ["AAA", "BBB", "CCC"] if interrupt else ["AAA", "BBB"]
    state = AccountState.initial(today=date(2026, 4, 1), starting_cash_usd=0)
    state.positions = {"BBB": Position(2.5, 250)}
    state.save(account)
    _trending_frame(step=0).to_csv(tmp_path / "data" / "BBB.csv", index_label="date")
    if interrupt:
        original = MockBroker.place_order

        def fail_last(broker, order):
            if order.symbol == "CCC":
                raise OSError("last order interrupted")
            return original(broker, order)

        with monkeypatch.context() as fault:
            fault.setattr(MockBroker, "place_order", fail_last)
            with pytest.raises(OSError):
                run()
    else:
        assert run()["accepted"] == 1
    assert run()["accepted"] == int(interrupt)
    assert set(AccountState.load(account).positions) == ({"CCC"} if interrupt else set())
    assert orders.read_text().count("order_placed") == 1 + int(interrupt)


def test_saved_cash_must_match_last_receipt_even_after_session_rollover(replay):
    run, cfg, account, _ = replay
    cfg.strategy.universe = ["AAA"]
    assert run()["accepted"] == 1
    run(date(2026, 4, 2))
    raw = json.loads(account.read_text())
    raw["cash_usd"] = 5000
    account.write_text(json.dumps(raw))
    cfg.strategy.universe += ["BBB"]
    with pytest.raises(ValueError, match="cash"):
        run(date(2026, 4, 6))


def test_strict_cache_never_uses_old_bars_with_a_fetch_hook(replay, tmp_path):
    _, cfg, account, orders = replay
    with pytest.raises(ValueError, match="valid closes"):
        paper_run.run(cfg, state_path=account, journal_path=orders, today=date(2026, 4, 1),
                      strict_cache=True, cache_dir=tmp_path / "data",
                      fetch=_fake_fetch(tmp_path / "data"))
    assert not account.exists() and not orders.exists()
