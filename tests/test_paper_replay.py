"""Compare repeated paper ticks with one pass through an exact, independent ledger."""

import json
import random
from fractions import Fraction
from types import SimpleNamespace

import exchange_calendars as xcals
import pandas as pd
import pytest

from rhagent import paper_run
from rhagent.config import StrategyConfig
from rhagent.guardrails import Limits
from rhagent.paper_account import AccountState


def _reference_day(cash, shares, targets, prices):
    """Process each symbol once in universe order. Every entry costs exactly $250."""
    pnl = Fraction(0)
    buys = 0
    fills = []
    for symbol, long in targets.items():
        if pnl <= -200 or len(fills) == 5:
            break
        if long and symbol not in shares:
            deployed = sum(qty * prices[s] for s, qty in shares.items())
            if cash < 250 or deployed + 250 > 1000 or buys == 2:
                continue
            shares[symbol] = Fraction(250, prices[symbol])
            cash -= 250
            buys += 1
            fills.append((symbol, "buy"))
        elif not long and symbol in shares:
            proceeds = shares.pop(symbol) * prices[symbol]
            cash += proceeds
            pnl += proceeds - 250
            fills.append((symbol, "sell"))
    return cash, pnl, fills


def test_unchanged_retries_follow_one_pass_over_95_sessions(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(paper_run, "get_bars", lambda *a, **kw: pytest.fail("unexpected fetch"))
    symbols = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
    cfg = SimpleNamespace(
        strategy=StrategyConfig(name="mean_reversion", params={}, universe=symbols,
                                overlay="conviction"),
        limits=Limits(per_trade_max_usd=250, total_deployed_max_usd=1000,
                      max_new_positions_per_run=2, max_orders_per_run=5, daily_loss_limit_usd=200),
    )
    dates = xcals.get_calendar("XNYS").sessions_in_range("2026-02-19", "2026-08-17")
    assert len(dates[29:]) == 95
    account = tmp_path / "account.json"
    journal = tmp_path / "orders.jsonl"
    AccountState.initial(today=dates[29].date(), starting_cash_usd=750).save(account)
    rng = random.Random(11084)
    cash, shares = Fraction(750), {}
    receipts = []
    halts = 0

    for i, day in enumerate(dates[29:], start=29):
        targets, prices = {}, {}
        for symbol in symbols:
            targets[symbol] = rng.choice((0, 1, 1))
            price = prices[symbol] = rng.choice((20, 25, 40, 50, 80, 100, 125, 150, 200))
            # Each window independently forces a dip or a flat target through the real rule.
            prior = price * (1.1 if targets[symbol] else 0.9)
            pd.DataFrame({"close": [prior] * 29 + [price]}, index=dates[i - 29:i + 1]).to_csv(
                tmp_path / f"{symbol}.csv", index_label="date")

        cash, pnl, fills = _reference_day(cash, shares, targets, prices)
        args = dict(today=day.date(), strict_cache=True, cache_dir=tmp_path,
                    state_path=account, journal_path=journal)
        result = paper_run.run(cfg, **args)
        state = AccountState.load(account)
        assert result["halted"] == (pnl <= -200), day
        assert result["accepted"] == len(fills), day
        assert [(r["symbol"], r["side"]) for r in state.session_fills] == fills, day
        assert state.cash_usd == pytest.approx(float(cash), abs=1e-8), day
        assert state.realized_pnl_today_usd == pytest.approx(float(pnl), abs=1e-8), day
        assert {s: p.shares for s, p in state.positions.items()} == pytest.approx(
            {s: float(qty) for s, qty in shares.items()}), day
        receipts.extend(state.session_fills)
        halts += result["halted"]

        retry = paper_run.run(cfg, **args)
        assert retry["accepted"] == 0, day
        assert retry["halted"] == result["halted"], day
        assert AccountState.load(account) == state, day

    assert (len(receipts), halts) == (149, 8)
    events = map(json.loads, journal.read_text().splitlines())
    assert [row for row in events if row["event"] == "order_placed"] == receipts
    assert len({r["broker_order_id"] for r in receipts}) == len(receipts)
    ids = [r["event_id"] for r in receipts]
    assert len(set(ids)) == len(ids)
    assert [r["previous_event_id"] for r in receipts] == [None, *ids[:-1]]
