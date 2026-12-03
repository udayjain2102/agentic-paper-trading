"""Anchor gate + bounded catch-up in forward._agent_positions.

The price cache reaches ~10 years back while pos_<sym>.csv only covers the
forward record. Bar dates at or before the pos file's last date that the file
doesn't cover are seeded legacy (pos 0.0, never sent to the model); dates
after it are the real backlog, decided oldest-first at most
MAX_NEW_DATES_PER_TICK per tick. Dates beyond the cap stay undecided: absent
from pos_<sym>.csv, absent from returns.csv, and picked up by a later tick.
"""

from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from rhagent import forward


def _bars(idx, seed=1):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx))))
    df = pd.DataFrame({"open": close, "high": close, "low": close,
                       "close": close, "volume": 1e6}, index=idx)
    df.index.name = "date"
    return df


class _StubAgent:
    """decide_all stand-in: records (bar date, symbols) per invocation and
    returns ok decisions."""

    def __init__(self, target=1.0):
        self.calls = []
        self.target = target

    def decide_all(self, symbols, histories, current_pos, context_histories=None):
        ts = histories[symbols[0]].index[-1]
        self.calls.append((ts, tuple(symbols)))
        return {s: SimpleNamespace(target=self.target, reason="stub",
                                   status="ok") for s in symbols}

    def dates(self):
        return sorted({ts for ts, _ in self.calls})


def _write_pos(eval_dir, sym, dates, pos=1.0, status="ok", fail=()):
    df = pd.DataFrame({
        "date": list(dates),
        "pos": [pos] * len(dates),
        "status": ["failed" if d in fail else status for d in dates],
    })
    df.to_csv(eval_dir / f"pos_{sym}.csv", index=False)


def _pos_frame(eval_dir, sym):
    return pd.read_csv(eval_dir / f"pos_{sym}.csv", parse_dates=["date"]
                       ).set_index("date")


def _cfg(universe):
    return SimpleNamespace(strategy=SimpleNamespace(
        name="agent", params={}, universe=universe, overlay="none",
        cost_bps=1.0, fill_mode="close"),
        agent=SimpleNamespace(use_lessons=False, allow_short=True))


def _no_fetch(symbols, start, end):
    raise RuntimeError("test is cache-only")


def test_gate_seeds_pre_anchor_history_as_legacy_never_decided(tmp_path):
    """Pos file covers a short recent range; bars reach years earlier. Only
    dates AFTER the file's last date may reach the model -- everything older
    is seeded legacy, exactly like the missing-file anchor."""
    idx = pd.bdate_range("2019-01-01", periods=800)  # ~3 years of bars
    file_dates = idx[-30:-5]                          # 25 covered dates
    file_last = file_dates[-1]
    new_dates = [ts for ts in idx if ts > file_last]  # the real backlog: 5
    assert len(new_dates) == forward.MAX_NEW_DATES_PER_TICK

    eval_dir = tmp_path / "rec"
    eval_dir.mkdir()
    _write_pos(eval_dir, "AAA", file_dates)
    bars = {"AAA": _bars(idx)}
    agent = _StubAgent()

    forward._agent_positions(eval_dir, bars, agent)

    assert agent.dates() == sorted(new_dates)
    assert all(ts > file_last for ts, _ in agent.calls)

    pos = _pos_frame(eval_dir, "AAA")
    early = pos.loc[idx[0]:file_dates[0] - pd.Timedelta(days=1)]
    assert len(early) > 500  # the deep-history gap really was seeded
    assert (early["status"] == "legacy").all()
    assert (early["pos"] == 0.0).all()
    # dates the file already covered keep their recorded verdicts
    assert (pos.loc[file_dates, "status"] == "ok").all()
    assert (pos.loc[new_dates, "status"] == "ok").all()


def test_bounded_catch_up_drains_oldest_first_over_ticks(tmp_path):
    """12 undecided new dates vs MAX_NEW_DATES_PER_TICK=5: each tick decides
    exactly the oldest remaining 5, skipped dates stay out of pos_*.csv and
    returns.csv, and a fourth tick makes zero calls."""
    idx = pd.bdate_range("2026-01-01", periods=17)
    file_dates = idx[:5]
    new_dates = list(idx[5:])          # 12 > cap
    assert len(new_dates) == 12

    eval_dir = tmp_path / "rec"
    eval_dir.mkdir()
    _write_pos(eval_dir, "AAA", file_dates)

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    _bars(idx).to_csv(cache_dir / "AAA.csv")
    cfg = _cfg(["AAA"])
    # Anchor the forward record just before the backlog so every decided new
    # date is recordable (tick() only appends days newer than the max seen).
    pd.DataFrame({"date": [file_dates[0]], "net": [0.0]}
                 ).to_csv(eval_dir / "returns.csv", index=False)

    agent = _StubAgent()
    tick_kw = dict(engine="agent", fetch=_no_fetch, cache_dir=str(cache_dir),
                   agent=agent, today=idx[-1].date())

    expected = [new_dates[i:i + forward.MAX_NEW_DATES_PER_TICK]
                for i in range(0, 12, forward.MAX_NEW_DATES_PER_TICK)]
    # 5 + 5 + 2
    decided_so_far = []
    for want_dates in expected:
        agent.calls.clear()
        forward.tick(cfg, eval_dir, **tick_kw)
        assert agent.dates() == sorted(want_dates), agent.dates()
        decided_so_far += want_dates
        pos = _pos_frame(eval_dir, "AAA")
        ret = pd.read_csv(eval_dir / "returns.csv", parse_dates=["date"])
        still_skipped = [ts for ts in new_dates if ts not in decided_so_far]
        assert not pos.index.isin(still_skipped).any(), "skipped date was frozen"
        assert not ret["date"].isin(still_skipped).any(), "skipped date was scored"
        assert pos.loc[want_dates, "status"].eq("ok").all()

    agent.calls.clear()
    forward.tick(cfg, eval_dir, **tick_kw)
    assert agent.calls == [], "caught-up tick must make zero decide_all calls"


def test_failed_date_inside_range_still_retried_alongside_capped_new(tmp_path):
    """A status=='failed' row at/before the pos file's last date is deleted
    back into 'undecided' by the RETRY RULE and decided THIS tick even when
    the new-date cap is also in force -- the cap bounds new dates only."""
    idx = pd.bdate_range("2026-01-01", periods=20)
    file_dates = idx[:12]
    failed_ts = idx[5]                       # interior failed date
    new_dates = list(idx[12:])               # 8 new > cap of 5

    eval_dir = tmp_path / "rec"
    eval_dir.mkdir()
    _write_pos(eval_dir, "AAA", file_dates, fail={failed_ts})
    bars = {"AAA": _bars(idx)}
    agent = _StubAgent()   # stub heals: the retry returns ok

    forward._agent_positions(eval_dir, bars, agent)

    want = sorted([failed_ts] + new_dates[:forward.MAX_NEW_DATES_PER_TICK])
    assert agent.dates() == want
    # the failed date was retried and healed; the capped-off tail was not
    pos = _pos_frame(eval_dir, "AAA")
    assert pos.loc[failed_ts, "status"] == "ok"
    assert not pos.index.isin(new_dates[forward.MAX_NEW_DATES_PER_TICK:]).any()


def _unsettled_dates(bars, eval_dir):
    """Per symbol: bar dates with no usable position -- absent from pos_*.csv
    (cap-skipped) or still status=='failed'. Their own-calendar successors must
    be absent from returns.csv (the SUCCESSOR RULE)."""
    out = {}
    for s, b in bars.items():
        pos = _pos_frame(eval_dir, s)
        bad = set(pos.index[pos["status"] == "failed"])
        bad |= set(b.index.difference(pos.index))
        out[s] = bad
    return out


def _assert_holdouts(bars, eval_dir, ret_dates):
    for s, b in bars.items():
        idx = b.index
        for d in _unsettled_dates(bars, eval_dir)[s]:
            assert d not in ret_dates, f"{s} {d.date()} unsettled but recorded"
            loc = idx.get_indexer([d])[0]
            if loc + 1 < len(idx):
                succ = idx[loc + 1]
                assert succ not in ret_dates, (
                    f"{s}: successor of unsettled {d.date()} ({succ.date()}) "
                    f"was recorded")


def test_staggered_calendars_retry_cap_and_successor_rule(tmp_path):
    """AAA and BBB trade different calendars (BBB has no c12 bar) and their pos
    files end at different dates, so a retry date for BBB is a NEW date for
    AAA. The retry must decide only the unfrozen (symbol, date) pair -- AAA
    waits for the cap -- and the successor hold-out must use each symbol's own
    bar index, not the union calendar."""
    C = pd.bdate_range("2026-01-05", periods=18)   # c0..c17
    c = lambda i: C[i]
    bars = {"AAA": _bars(C, 1),
            "BBB": _bars(C.delete(12), 2)}          # BBB never trades c12

    eval_dir = tmp_path / "rec"
    eval_dir.mkdir()
    # AAA: covered through c5. BBB: covered through c9 with c7 failed -- so c7
    # is BBB's retry date AND one of AAA's undecided new dates.
    _write_pos(eval_dir, "AAA", list(C[:6]))
    _write_pos(eval_dir, "BBB", list(C[:10]), fail={c(7)})

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    bars["AAA"].to_csv(cache_dir / "AAA.csv")
    bars["BBB"].to_csv(cache_dir / "BBB.csv")
    cfg = _cfg(["AAA", "BBB"])
    pd.DataFrame({"date": [c(0)], "net": [0.0]}
                 ).to_csv(eval_dir / "returns.csv", index=False)

    agent = _StubAgent()
    tick_kw = dict(engine="agent", fetch=_no_fetch, cache_dir=str(cache_dir),
                   agent=agent, today=C[-1].date())

    def ret_dates():
        return set(pd.read_csv(eval_dir / "returns.csv",
                               parse_dates=["date"])["date"])

    # -- tick 1 -----------------------------------------------------------
    # undecided_new (retry c7 excluded) = {c6,c8,c9,c10,c11,c12,c13..c17};
    # oldest 5 = c6,c8,c9,c10,c11. c7 is retry-only: todo must be [BBB], NOT
    # [AAA,BBB] -- AAA's c7 is a cap-frozen new date riding BBB's retry.
    forward.tick(cfg, eval_dir, **tick_kw)
    assert agent.calls == [
        (c(6), ("AAA",)), (c(7), ("BBB",)), (c(8), ("AAA",)), (c(9), ("AAA",)),
        (c(10), ("AAA", "BBB")), (c(11), ("AAA", "BBB")),
    ], agent.calls
    for s in ("AAA", "BBB"):
        pos = _pos_frame(eval_dir, s)
        assert not (pos["status"] == "legacy").any(), f"{s}: seeded legacy row"
    pa, pb = _pos_frame(eval_dir, "AAA"), _pos_frame(eval_dir, "BBB")
    assert c(7) not in pa.index, "AAA's cap-frozen c7 was decided via BBB's retry"
    assert c(7) in pb.index and pb.loc[c(7), "status"] == "ok"
    assert not pa.index.isin(list(C[12:])).any()          # AAA tail cap-skipped
    assert not pb.index.isin(list(C[13:])).any()          # BBB tail cap-skipped
    assert not pb.index.isin([c(12)]).any()               # BBB has no c12 bar
    _assert_holdouts(bars, eval_dir, ret_dates())

    # -- tick 2 -----------------------------------------------------------
    # undecided_new = {c7,c12,c13..c17} -> oldest 5 = c7,c12,c13,c14,c15.
    agent.calls.clear()
    forward.tick(cfg, eval_dir, **tick_kw)
    assert agent.calls == [
        (c(7), ("AAA",)), (c(12), ("AAA",)),
        (c(13), ("AAA", "BBB")), (c(14), ("AAA", "BBB")), (c(15), ("AAA", "BBB")),
    ], agent.calls
    pa = _pos_frame(eval_dir, "AAA")
    assert pa.loc[c(7), "status"] == "ok", "interior hole must be decided, not frozen"
    assert not (pa["status"] == "legacy").any()
    _assert_holdouts(bars, eval_dir, ret_dates())

    # -- tick 3 -----------------------------------------------------------
    agent.calls.clear()
    forward.tick(cfg, eval_dir, **tick_kw)
    assert agent.calls == [(c(16), ("AAA", "BBB")), (c(17), ("AAA", "BBB"))]
    _assert_holdouts(bars, eval_dir, ret_dates())

    # -- tick 4: fully caught up ------------------------------------------
    agent.calls.clear()
    forward.tick(cfg, eval_dir, **tick_kw)
    assert agent.calls == []


def test_interior_hole_inside_pos_range_is_decided_not_seeded(tmp_path):
    """A bar date inside the pos file's [first, last] range that the file
    doesn't cover (a late-arriving bar) must stay undecided and be decided --
    the gate only seeds dates STRICTLY BEFORE the file's first date."""
    idx = pd.bdate_range("2025-06-02", periods=40)
    file_dates = [d for d in idx[10:20] if d != idx[15]]  # 9 rows, hole at 15
    assert file_dates[0] == idx[10] and file_dates[-1] == idx[19]

    eval_dir = tmp_path / "rec"
    eval_dir.mkdir()
    _write_pos(eval_dir, "AAA", file_dates)
    bars = {"AAA": _bars(idx)}
    agent = _StubAgent()

    forward._agent_positions(eval_dir, bars, agent)

    # oldest 5 undecided: the interior hole idx[15] first, then idx[20..23]
    want = sorted([idx[15]] + list(idx[20:24]))
    assert agent.dates() == want, agent.dates()

    pos = _pos_frame(eval_dir, "AAA")
    assert pos.loc[idx[15], "status"] == "ok", "interior hole was seeded legacy"
    assert (pos.loc[idx[:10], "status"] == "legacy").all(), "pre-first not seeded"
    assert not pos.index.isin(list(idx[24:])).any(), "capped tail was frozen"
