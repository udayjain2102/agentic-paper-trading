"""Forward paper-trading tick: one call per trading day, P&L that accumulates.

The forward record tracks the strategy independently of the simulated account.
Each tick appends newly realized days to journal/forward/<eval_id>/, in the
same format evaluate.py and the dashboard read.

Anchored at first run so the curve reflects the go-forward period, not backfilled
history. Reuses backtest.net_returns (the exact math
compare.py ranks with), so forward numbers match the backtest path.

Usage (cache must already be refreshed for today -- see rhagent.refresh):
    PYTHONPATH=src python -m rhagent.forward            # tick + report
    PYTHONPATH=src python -m rhagent.forward --report   # report only
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
import os
import re
import shutil
import sys
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from .backtest import net_returns
from .bar_lock import dated_frame
from .config import load
from .data import get_bars
from .evidence import atomic_output, csv_source, directory_writer, parse_json, read_json

_LEGACY = "legacy"

# ponytail: bound on how many distinct failed bars get retried in one tick,
# newest-first. Each retried bar is a fresh agent.decide_all call for every
# symbol still failed on it -- an unbounded catch-up after a week-long outage
# would blow the GitHub Actions job budget. 5 bars (~a trading week) drains a
# normal-length outage in a few ticks; raise if outages start regularly
# exceeding it.
#
# Per-bar cost: one bar is 65 per-symbol calls (engine.py's decide_all), run
# MAX_WORKERS-wide and paced at RATE_LIMIT_PER_MIN=18/min at the client seam.
# The rate limit sets a hard floor of ~65/18 ~= 3.6min per bar, but the
# binding constraint measured 2026-07-31 was worker concurrency, not the
# pacer: a live 13-symbol decide_all took 79s, i.e. ~9.9 calls/min effective
# at MAX_WORKERS=8 against ~48s median latency. That extrapolates to ~6.6min
# per 65-symbol bar and ~40min for a full RETRY_BOUND=5 catch-up (well inside
# the 6h GitHub Actions job budget, and against the 64min the 2026-07-30 run
# burned to record ONE day). If catch-up runtime becomes the problem, raise
# MAX_WORKERS toward the pacer's ceiling (~14 in flight saturates 18/min at
# that latency) before touching RETRY_BOUND -- the pacer, not the pool size,
# is what protects the rate limit.
#
# No per-date attempt cap, deliberately. Newest-first ordering already retires
# an unhealable date structurally, and a cap is measurably WORSE at the rate
# actually observed (it retires transient failures that would have healed).
# Trigger to revisit: one (date, symbol) pair in decisions.jsonl with 3+
# attempts still failing. That log is append-only, so the evidence accrues
# without new code -- it's a grep, not a judgement call.
RETRY_BOUND = 5

# ponytail: ceiling on NEW (post-anchor) dates decided per tick, oldest-first.
# After a price-cache refresh the undecided tail is ~2 weeks of sessions x 65
# symbols, which at the measured ~4-7min per 65-symbol date would sit against
# the 6h Actions cap; 5 dates/tick drains it in ~3 ticks. Dates beyond the cap
# stay undecided (not frozen) and are picked up oldest-first next tick. The
# RETRY_BOUND failed-date set is separate and unaffected. Raise toward the job
# budget if a refresh ever produces more than ~5*days-of-outage backlog.
MAX_NEW_DATES_PER_TICK = 5

# A recorded day recomputed from unchanged positions and unchanged prices is
# bit-identical, so any nonzero difference is a real input change, not roundoff
# -- this is a "not exactly equal" guard with slack for float replay, not a
# materiality threshold. One constant, because the warning prints the tolerance
# it used: two literals would eventually disagree and the report would lie.
_DRIFT_TOL = 1e-9


def finish_pending(record: Path, directory: int) -> None:
    """Finish a committed batch, including after interruption between renames."""
    pending = record / ".pending"
    if pending.is_symlink() or (pending.exists() and not pending.is_dir()):
        raise ValueError("unsafe pending forward update")
    if not pending.exists():
        return
    files = sorted(pending.iterdir(), key=lambda p: (p.name == "run.json", p.name))
    if ((files and files[-1].name != "run.json")
            or any(p.is_symlink() or not p.is_file() or not re.fullmatch(
                r"run\.json|returns\.csv|decisions\.jsonl|pos_[A-Z][A-Z0-9.-]{0,14}\.csv", p.name)
                   for p in files)):
        raise ValueError("invalid pending forward update")
    for path in files:
        os.replace(path, record / path.name)
    os.fsync(directory)
    pending.rmdir()
    os.fsync(directory)


@contextmanager
def _record_update(record: Path):
    with directory_writer(record) as directory:
        finish_pending(record, directory)
        with TemporaryDirectory(dir=record, prefix=".stage-") as stage:
            yield Path(stage)
            os.replace(stage, record / ".pending")
            os.fsync(directory)
            finish_pending(record, directory)


def _frozen_positions(path: Path, calendar: pd.DatetimeIndex, established: bool) -> pd.DataFrame:
    # On legacy records the status column can be absent, or blank on the
    # seeded prefix. A modern file losing the column must not become legacy.
    fields = ["pos", "status"]
    if not established and "status" not in pd.read_csv(csv_source(path), nrows=0).columns:
        fields = ["pos"]
    prev = dated_frame(path, fields)
    if not established:
        prev["status"] = prev["status"].fillna(_LEGACY) if "status" in prev else _LEGACY
    if prev.empty or not prev["status"].isin(["ok", "failed", _LEGACY]).all():
        raise ValueError(f"{path.name}: invalid frozen positions")
    if not prev.index.isin(calendar).all():
        raise ValueError(f"{path.name}: prices no longer cover frozen positions")
    return prev


def _agent_positions(eval_dir: Path, bars: dict[str, pd.DataFrame],
                     agent, *, writes: Path | None = None) -> tuple[dict[str, pd.Series], set]:
    """Target-position series per symbol, plus the dates to exclude from returns.

    One model call per symbol per uncached bar (agent.decide_all), run
    concurrently through decide_all's worker pool and paced under the
    endpoint's ~18/min bucket. The original 65-call design was slow because it
    was strictly SERIAL and unpaced, not because it was per-symbol.

    Agent decisions are non-deterministic and cost an API call, so past verdicts
    are frozen to disk (eval_dir/pos_<sym>.csv, columns date,pos,status) and only
    new bars are decided -- a second tick the same day makes zero calls.

    RETRY RULE: a cached status=="ok" row is frozen forever -- a genuine verdict
    is never re-decided. A cached status=="failed" row (timeout/parse/API error)
    is NOT frozen: it is dropped back into "not yet decided" so the next tick
    retries it, bounded to the newest RETRY_BOUND failed dates per tick so one
    long outage can't trigger an unbounded catch-up burst. Newest-first so an
    unhealable date can't hold a slot forever -- see the ordering comment below.
    Rows with no status
    at all (pos_*.csv written before the column existed, and the seeded anchor
    bars) are legacy -- excluded from returns like a failure, but never
    retried, or the first tick after this change would try to back-decide a
    year of seeded history at real API cost.

    EXCLUSION RULE: a date is dropped from the net-return series if ANY symbol's
    decision for it is not status "ok". A failed call holds the prior position,
    so its P&L is the P&L of an outage, not of a decision; and the net series is
    the equal-weight basket mean, so a basket with one leg's verdict missing
    isn't a basket decision at all. Rows with no status (pos_*.csv written before
    the column existed, and the seeded anchor bars) are unknown/legacy, NOT "ok",
    so they are excluded too -- the forward record starts at the first day the
    agent actually answered for every name.
    """
    syms = list(bars)
    decided: dict[str, dict] = {}
    stat: dict[str, dict] = {}
    established = (eval_dir / "run.json").exists()
    for s in syms:
        cache = eval_dir / f"pos_{s}.csv"
        if established or cache.exists() or cache.is_symlink():
            prev = _frozen_positions(cache, bars[s].index, established)
            decided[s] = dict(prev["pos"])
            stat[s] = dict(prev["status"])
            # GATE: the price cache reaches far deeper than the pos file does.
            # Bar dates STRICTLY BEFORE the file's first date predate the
            # forward record -- seed them legacy (pos 0.0, never retried),
            # exactly like the missing-file anchor. Dates inside the file's
            # range that it doesn't cover (a late-arriving bar) are NOT seeded:
            # they stay undecided and are decided normally, oldest-first under
            # the catch-up cap below. Done BEFORE the failed-date un-freeze so
            # status=="failed" retries are untouched: a failed row IS in the
            # file, so the gate never seeds over it.
            first = prev.index.min()
            for ts in bars[s].index:
                if ts < first and ts not in decided[s]:
                    decided[s][ts] = 0.0
                    stat[s][ts] = _LEGACY
        else:
            # Anchor: don't back-decide a year of history (that's ~N API calls
            # and isn't "forward"). Seed all but the latest bar flat; decide only
            # new. Seeded bars are legacy, not "ok" -- nobody decided them.
            decided[s] = {ts: 0.0 for ts in bars[s].index[:-1]}
            stat[s] = {ts: _LEGACY for ts in bars[s].index[:-1]}

    if established:
        # A truncated position file looks like undecided backlog. Never
        # re-decide a row that the append-only history says was frozen.
        latest = _latest_decisions(eval_dir)
        for (day, s), row in latest.items():
            ts = pd.Timestamp(day)
            if (s not in decided or decided[s].get(ts) != row["target"]
                    or stat[s].get(ts) != row.get("status", _LEGACY)):
                raise ValueError("decisions.jsonl disagrees with frozen positions")
        # Custom records can start with manually seeded positions. The two
        # published records have a log entry for every non-legacy decision.
        if eval_dir.name in {"agent", "agent_ctx"} and (
            sum(v != _LEGACY for statuses in stat.values() for v in statuses.values())
            != sum("status" in row for row in latest.values())
        ):
            raise ValueError("decisions.jsonl missing frozen decisions")

    # Un-freeze the newest RETRY_BOUND failed dates (across the whole
    # universe) so this tick's todo-selection below picks them back up.
    # status=="failed" only -- legacy (no status) is left alone.
    # Newest-first. NOT because old dates are unrecordable -- tick()'s
    # interior-gap filter makes any interior date recordable again -- but
    # because oldest-first head-of-line blocks: a date no retry can fix (a
    # prompt that always overflows, a dead symbol) sits at the queue head
    # forever holding a slot, and five of them starve every later failure
    # permanently. That is an absorbing state, reached at any nonzero rate of
    # unhealable failures -- modelled, oldest-first collapses from 5.0 to 0.5
    # recorded days/week once ~5% of failures are unhealable, and past that
    # point the rate stops mattering at all. Newest-first evicts an unhealable
    # date automatically once five newer failures exist, and its own risk (a
    # transient old failure starved during a burst) is self-limiting: the retry
    # set is recomputed from scratch every tick, so a skipped date returns as
    # soon as the backlog drains. That needs arrival to exceed service --
    # ~0.67 failed dates/day against ~4/day of capacity -- and only bites above
    # a ~70% per-chunk failure rate, 3.5x anything observed.
    failed_dates = sorted({ts for s in syms for ts, st in stat[s].items()
                           if st == "failed"}, reverse=True)
    retry = set(failed_dates[:RETRY_BOUND])
    unfrozen: set[tuple[str, object]] = set()
    for s in syms:
        for ts in retry:
            if stat[s].get(ts) == "failed":
                del decided[s][ts]
                del stat[s][ts]
                unfrozen.add((s, ts))

    # Bounded catch-up: after the gate above, the undecided dates that aren't
    # retries are interior holes inside a pos file's range plus bar dates newer
    # than its last date -- the real backlog. Decide at most the OLDEST
    # MAX_NEW_DATES_PER_TICK of them this tick; the rest stay undecided (NOT
    # frozen -- they aren't written to pos_*.csv, aren't scored, and the next
    # tick picks them up oldest-first). Retry dates are decided regardless of
    # the cap, but ONLY for the (symbol, date) pairs the un-freeze above
    # actually dropped: on a retry date, every other undecided symbol is
    # riding another symbol's retry, which would let its pos file jump a
    # cap-skipped date and freeze it under the next tick's gate.
    undecided_new = sorted({ts for s in syms for ts in bars[s].index
                            if ts not in decided[s] and ts not in retry})
    allowed_new = set(undecided_new[:MAX_NEW_DATES_PER_TICK])

    cur = {s: 0.0 for s in syms}
    new_rows = []
    for ts in sorted(set().union(*(b.index for b in bars.values()))):
        if ts in allowed_new:
            todo = [s for s in syms if ts in bars[s].index and ts not in decided[s]]
        elif ts in retry:
            todo = [s for s in syms if ts in bars[s].index
                    and (s, ts) in unfrozen]
        else:
            todo = []
        if todo:
            ds = agent.decide_all(todo, {s: bars[s].loc[:ts] for s in todo},
                                  {s: cur[s] for s in todo},
                                  context_histories={s: bars[s].loc[:ts] for s in syms
                                                     if ts in bars[s].index})
            for s in todo:
                d = ds[s]
                decided[s][ts] = d.target
                stat[s][ts] = getattr(d, "status", "ok")
                if (type(d.target) not in (int, float) or d.target not in (-1, 0, 1)
                        or stat[s][ts] not in ("ok", "failed")):
                    raise ValueError("Invalid agent decision")
                new_rows.append({"date": str(ts.date()), "symbol": s,
                                 "target": d.target, "reason": d.reason,
                                 "status": stat[s][ts]})
        for s in syms:
            if ts in decided[s]:
                cur[s] = decided[s][ts]

    out, excluded = {}, set()
    pending: dict[str, set] = {}
    for s in syms:
        pos = pd.Series(decided[s]).reindex(bars[s].index).astype(float)
        st = pd.Series(stat[s], dtype=object).reindex(bars[s].index).fillna(_LEGACY)
        # Dates skipped by the catch-up cap have no decision: don't write them
        # (a legacy row here would freeze them forever via `ts in decided[s]`),
        # don't score them, and hold their successor out like a failed date's --
        # net_returns fillna(0)s the missing position, so the day after a skip
        # would otherwise bake in a turnover the eventual decision invalidates.
        pending[s] = set(pos.index[pos.isna()]) | set(st.index[st == "failed"])
        with atomic_output((writes or eval_dir) / f"pos_{s}.csv") as tmp:
            pd.DataFrame({"pos": pos, "status": st}).rename_axis("date") \
                .dropna(subset=["pos"]).to_csv(tmp)
        out[s] = pos
        excluded |= set(st.index[st != "ok"])
    # SUCCESSOR RULE: net[T] is a function of pos[T-1] as well as pos[T] --
    # net_returns takes turnover from pos.diff(), and in next_open mode that
    # turnover also selects close-to-close vs open-to-close fills. So scoring
    # the day AFTER a failed day against the held-over position bakes in a
    # number the retry will later invalidate: measured 106bp of drift at
    # next_open (7bp at close, which is only the cost term). Hold the successor
    # out until its predecessor settles -- a hole, not a contaminated value,
    # same principle as the exclusion rule itself. From "failed" and cap-skipped
    # dates only: on-disk legacy rows are never retried (see the un-freeze
    # above), so their positions cannot change and their successors cannot go
    # stale -- but a skipped date WILL be decided by a later tick, exactly like
    # a failed one. The successor is the next bar ON THAT SYMBOL'S OWN index --
    # symbols' calendars differ, and net_returns diffs positions per symbol, so
    # a union-calendar successor can name a date the unsettled symbol doesn't
    # even trade (or miss the one it does).
    for s in syms:
        p = sorted(pending[s])
        if not p:
            continue
        idx = bars[s].index
        loc = idx.get_indexer(p)
        loc = loc[loc >= 0]
        nxt = loc + 1
        excluded |= set(idx[nxt[nxt < len(idx)]])
    # Append-only decisions log. `status` ("ok" vs "failed") makes a genuine
    # verdict distinguishable from a parse-fail/timeout/API-error fallback
    # without sniffing the reason string; agent performance metrics should
    # filter to status == "ok" rather than counting a failed tick as a real
    # flat decision. Rows written before this field existed have no "status"
    # key -- readers should treat a missing key as unknown/legacy, not "ok".
    _append_decisions(eval_dir, new_rows, writes=writes)
    return out, excluded


def _append_decisions(eval_dir: Path, rows: list[dict], *, writes: Path | None = None) -> None:
    if not rows:
        return
    ok_rows = [r for r in rows if r.get("status", "ok") == "ok"]
    if ok_rows and all(r["target"] == 0.0 for r in ok_rows):
        # This is exactly the failure mode that wasted ~260 calls: a config
        # artifact (e.g. allow_short=False silently disabling half the
        # decision space) can zero out every verdict without ever raising.
        print(f"!! all {len(ok_rows)} genuine decisions this tick are flat "
              f"(target=0.0) -- check for a config artifact (e.g. allow_short) "
              f"suppressing non-flat decisions", file=sys.stderr)
    log = eval_dir / "decisions.jsonl"
    with atomic_output((writes or eval_dir) / log.name) as tmp:
        if log.exists():
            shutil.copyfile(log, tmp)
        with tmp.open("a") as f:
            for row in rows:
                f.write(json.dumps(row, allow_nan=False) + "\n")


def _build_agent(cfg, *, market_context: bool = False, memory_text: str | None = None):
    """The one place forward.py constructs a production AgentEngine, so every knob in
    config.yaml reaches every call site. `memory_text` is the already-read
    agent memory (tick_and_reflect reads it once); None means read it here."""
    from .engine import AgentEngine
    from .memory import read_memory

    # One source: the current block in journal/agent_memory.md. The backtest
    # loss-bucket sentence (the retired learn.lessons_from_runs) is no longer mixed in --
    # it is frozen at 2026-07-15 and is what drove the agent flat.
    if cfg.agent.use_lessons:
        lessons = read_memory() if memory_text is None else memory_text
    else:
        lessons = ""
    return AgentEngine(lessons=lessons, allow_short=cfg.agent.allow_short,
                       market_context=market_context)


def _positions(cfg, engine: str, bars: dict[str, pd.DataFrame],
               eval_dir: Path, agent=None, *, writes: Path | None = None
               ) -> tuple[dict[str, pd.Series], set]:
    """Per-symbol target-position series for the chosen engine, plus the dates
    to exclude from the return series (agent-only; rule-based engines never
    fail to decide, so their exclusion set is empty)."""
    if engine == "agent":
        if agent is None:
            agent = _build_agent(cfg)
        return _agent_positions(eval_dir, {s: bars[s] for s in cfg.strategy.universe},
                                agent, writes=writes)
    from .strategies import build

    strat = build(engine, cfg.strategy.params)
    pos = {s: strat.positions(bars[s]) for s in cfg.strategy.universe}
    # Apply the configured decision overlay. Only the conviction gate is wired
    # into the forward path (it is a pure function of the signal, so it has an
    # exact vectorized twin).
    overlay = getattr(cfg.strategy, "overlay", "none")
    if overlay == "conviction":
        from .overlay import apply_conviction

        pos = {s: apply_conviction(pos[s], strat.signal(bars[s])) for s in pos}
    elif overlay not in ("none", ""):
        raise SystemExit(
            f"overlay {overlay!r} is not wired into the forward path "
            "(only 'conviction' is)"
        )
    return pos, set()


def _net_series(cfg, engine: str, bars: dict[str, pd.DataFrame], cost_bps: float,
                eval_dir: Path, agent=None, fill: str = "close", *,
                writes: Path | None = None) -> pd.Series:
    """Fully-realized daily net-return series for the chosen engine.

    net_returns records a day's return at its *entry* date, so a day is only
    trustworthy once the next trading bar exists for every leg. Keep only days
    with full coverage: ticking mid-update otherwise appends a thin partial-day
    mean (e.g. 3 of 66 names realized), which misrepresents the basket.

    Days whose decisions weren't real decisions are dropped too -- see
    _agent_positions for the exclusion rule.

    ponytail: strict full coverage means one chronically-missing name (a symbol
    the feed stops updating) freezes the whole record; upgrade by dropping dead
    names from the universe or switching to a coverage threshold.
    """
    pos, excluded = _positions(cfg, engine, bars, eval_dir, agent, writes=writes)
    legs = {s: net_returns(bars[s], pos[s], cost_bps, fill) for s in pos}
    df = pd.concat(legs, axis=1)
    full = df.notna().sum(axis=1) == len(df.columns)
    return df[full & ~df.index.isin(excluded)].mean(axis=1)


def _report_drift(prev: pd.DataFrame, net: pd.Series) -> int:
    """Warn when an already-recorded day no longer reproduces. Returns the count.

    Two ways a recorded day can stop matching: its value moved (positions healed
    after a retry, or the price cache was revised under it), or it fell out of
    the recomputed series entirely (newly excluded, or newly failing the
    full-coverage filter because a refresh dropped a symbol's bar). The second
    is the likelier one and a value comparison alone cannot see it.
    """
    if not len(prev):
        return 0
    recorded = prev.set_index("date")["net"]
    recorded = recorded[~recorded.index.duplicated()]
    n = 0
    both = recorded.reindex(net.index).dropna()
    diff = (net.reindex(both.index) - both).abs()
    for d in diff[diff > _DRIFT_TOL].index:
        print(f"!! recorded {d.date()} = {both[d]:+.9f} but recomputes to "
              f"{net[d]:+.9f} (diff {diff[d]:.2e} > tol {_DRIFT_TOL:.0e}) -- "
              f"record kept, investigate", file=sys.stderr)
        n += 1
    for d in sorted(set(recorded.index) - set(net.index)):
        print(f"!! recorded {d.date()} is no longer in the recomputed series "
              f"-- record kept, investigate", file=sys.stderr)
        n += 1
    return n


def _prior_returns(eval_dir: Path, identity: dict) -> pd.DataFrame:
    """Validate the previous record before calling a model or rewriting any input."""
    metadata = eval_dir / "run.json"
    returns = eval_dir / "returns.csv"
    if not metadata.exists():
        # Permit manual seeds pre-dating run.json only in custom directories.
        # A missing identity on a published record is never a fresh anchor.
        if (metadata.is_symlink() or (eval_dir / "trades.jsonl").exists()
                or (eval_dir / "decisions.jsonl").exists()
                or (eval_dir.name in {"mean_reversion", "mean_reversion_real", "agent", "agent_ctx"}
                    and (returns.exists() or any(eval_dir.glob("pos_*.csv"))))):
            raise ValueError("run.json: missing record identity")
        if not returns.exists():
            return pd.DataFrame(columns=["date", "net"])
        return dated_frame(returns, ["net"]).reset_index()
    run = read_json(metadata)
    if not isinstance(run, dict):
        raise ValueError("run.json: invalid record identity")
    for key, value in identity.items():
        if (run.get(key) != value or (key == "market_context" and run[key] is not value)
                or (key == "cost_bps" and type(run[key]) not in (int, float))):
            raise ValueError(f"run.json: mismatched {key}")
    prev = dated_frame(returns, ["net"])
    for key, idx in (("start", 0), ("end", -1)):
        raw = run.get(key)
        if not prev.empty and isinstance(raw, str):
            if (raw[:10] == prev.index[idx].date().isoformat()
                    and pd.to_datetime(raw, format="ISO8601", errors="coerce") == prev.index[idx]):
                continue
        elif prev.empty and raw == "":
            continue
        raise ValueError(f"run.json: inconsistent {key} of returns.csv")
    return prev.reset_index()


def _extend_returns(prev: pd.DataFrame, net: pd.Series) -> pd.DataFrame:
    if len(prev):
        # Newer than everything recorded, PLUS interior gaps -- dates inside the
        # recorded range that aren't in prev. A date excluded for a failed
        # decision heals on a later tick (see _agent_positions' RETRY RULE), and
        # a plain `> max()` filter would silently drop it the moment any later
        # date recorded first: the retry window would be one tick, not
        # RETRY_BOUND. Interior-only is what keeps that safe for the rule-based
        # engines, whose net has no exclusions and carries a full year of
        # history -- backfilling before prev's first date would turn a year of
        # backtest into "forward record" on the second tick.
        seen = set(prev["date"])
        new = net[(net.index > prev["date"].max())
                  | ((net.index > prev["date"].min()) & ~net.index.isin(seen))]
    else:
        # Anchor: first tick records only the latest realized day, so the curve
        # starts now rather than backfilling a year of history as "forward".
        # `len(prev)` not `exists()`: an agent run whose every candidate day was
        # excluded writes an empty returns.csv, and max() of nothing is NaT --
        # comparing against which drops every future day forever.
        new = net.tail(1)

    rows = pd.DataFrame({"date": new.index, "net": new.values})
    combined = pd.concat([prev, rows], ignore_index=True)
    combined = combined.sort_values("date")
    return combined


def tick(cfg, eval_dir: Path, cost_bps: float | None = None, *, engine: str | None = None,
         fill: str | None = None, fetch=None, today=None, cache_dir="data",
         agent=None) -> dict:
    """Append newly-realized days to eval_dir/returns.csv. Returns the meta dict.

    cost_bps/fill default to cfg.strategy's fields (an explicit argument, e.g.
    from --cost-bps/--fill-mode, wins). getattr fallbacks (1.0/"close") keep
    lightweight test configs -- a bare SimpleNamespace with no cost_bps/fill_mode
    -- working unchanged.
    """
    eval_dir.mkdir(parents=True, exist_ok=True)
    engine = engine or cfg.strategy.name
    if cost_bps is None:
        cost_bps = getattr(cfg.strategy, "cost_bps", 1.0)
    if fill is None:
        fill = getattr(cfg.strategy, "fill_mode", "close")
    symbols = list(cfg.strategy.universe)
    if (not symbols or not all(isinstance(s, str) and re.fullmatch(r"[A-Z][A-Z0-9.-]{0,14}", s)
                               for s in symbols) or len(symbols) != len(set(symbols))):
        raise ValueError("Invalid forward universe")
    if (type(cost_bps) not in (int, float) or not math.isfinite(cost_bps) or cost_bps < 0
            or fill not in ("close", "next_open")):
        raise ValueError("Invalid forward cost or fill mode")
    identity = {"run_id": eval_dir.name, "engine": engine, "symbols": symbols,
                "cost_bps": cost_bps, "fill_mode": fill}
    if engine == "agent":
        identity["market_context"] = bool(getattr(agent, "market_context", False))
    with _record_update(eval_dir) as writes:
        prev = _prior_returns(eval_dir, identity)
        today = today or date.today()
        start = (today - timedelta(days=400)).isoformat()
        bars = get_bars(symbols, start, today.isoformat(), fetch=fetch, cache_dir=cache_dir)
        for symbol in symbols:
            frame = bars[symbol]
            if (frame.empty or not frame.index.is_monotonic_increasing or not frame.index.is_unique
                    or not prev["date"].isin(frame.index[:-1]).all()):
                raise ValueError(f"{symbol}: invalid or contracted price calendar")
            for column in (("open", "close") if fill == "next_open" else ("close",)):
                if column not in frame or not frame[column].map(lambda x: math.isfinite(x) and x > 0).all():
                    raise ValueError(f"{symbol}: missing or invalid {column} prices")

        net = _net_series(cfg, engine, bars, cost_bps, eval_dir, agent, fill, writes=writes)
        if not net.map(math.isfinite).all():
            raise ValueError("non-finite forward returns")
        combined = _extend_returns(prev, net)
        with atomic_output(writes / "returns.csv") as returns:
            combined.to_csv(returns, index=False)
        meta = {**identity, "notional": 10_000.0,
                "start": str(combined["date"].iloc[0]) if len(combined) else "",
                "end": str(combined["date"].iloc[-1]) if len(combined) else ""}
        with atomic_output(writes / "run.json") as metadata:
            metadata.write_text(json.dumps(meta, indent=2, sort_keys=True, allow_nan=False))

    # AFTER the write, and swallowed: a recorded day should stay reproducible
    # from the positions and prices it came from, but this is a report line and
    # a report line must never cost a day of the forward record (see the
    # paper_cron persist-last ordering). Report drift, never rewrite it --
    # cost_bps/fill are CLI-overridable, so a --cost-bps debugging tick that
    # silently re-priced the overlap would be a worse integrity hole than the
    # one being caught.
    try:
        _report_drift(prev, net)
    except Exception as e:  # noqa: BLE001 -- reporting must not break the tick
        print(f"!! drift check failed (non-fatal): {e}", file=sys.stderr)

    (eval_dir / "trades.jsonl").touch()  # evaluate.load_run expects the file
    return {"meta": meta, "appended": len(combined) - len(prev), "total_days": len(combined)}


def tick_and_reflect(cfg, eval_dir: Path, cost_bps: float | None = None, *,
                     engine: str | None = None, fill: str | None = None,
                     fetch=None, today=None, cache_dir="data", agent=None,
                     reflect_complete=None,
                     memory_path: str = "journal/agent_memory.md") -> dict:
    """Agent-only wrapper around tick(): feeds prior memory into the day's
    decisions, then -- if the tick actually appended a new day -- writes a
    self-reflection over recent outcomes. Non-agent engines just tick().

    Records `memory_chars`/`reflected` into run.json so each run's meta is an
    audit trail of what education it got. Reflection is best-effort: any
    failure (model, data) is swallowed so it never breaks the tick.
    """
    engine = engine or cfg.strategy.name
    if engine != "agent":
        return tick(cfg, eval_dir, cost_bps, engine=engine, fill=fill, fetch=fetch,
                    today=today, cache_dir=cache_dir, agent=agent)

    from .engine import nvidia_complete
    from .memory import read_memory, recent_outcomes, reflect

    memory_text = read_memory(memory_path)
    if agent is None:
        agent = _build_agent(cfg, memory_text=memory_text)
    ctx = bool(getattr(agent, "market_context", False))

    res = tick(cfg, eval_dir, cost_bps, engine=engine, fill=fill, fetch=fetch,
              today=today, cache_dir=cache_dir, agent=agent)

    reflected = False
    # The ctx record shares nothing with the control: it never writes the
    # control's memory file (lessons are off for both, so it loses nothing).
    if res["appended"] >= 1 and not ctx:
        try:
            today_d = today or date.today()
            start = (today_d - timedelta(days=400)).isoformat()
            bars = get_bars(cfg.strategy.universe, start, today_d.isoformat(),
                            fetch=fetch, cache_dir=cache_dir)
            outcomes = recent_outcomes(eval_dir, bars)
            # Reasoning is switched off outright: with it on, nemotron-3.5-super-vl
            # spent 5649-8033 tokens (99% reasoning, ~40-token answer) on this
            # prompt (measured 2026-11-13), so no sane max_tokens cap held --
            # 4000 truncated the production reflection. Off, the same prompt
            # finishes in 137 tokens; 4000 is just headroom.
            complete = reflect_complete or nvidia_complete(max_tokens=4000, thinking=False)
            reflected = bool(reflect(complete, memory_path, outcomes, today_d.isoformat()))
        except Exception as e:
            print(f"!! reflection failed (non-fatal): {e}", file=sys.stderr)

    meta = dict(res["meta"])
    # What the engine actually held, not what was merely read off disk. With
    # use_lessons false (config.yaml explains why) the lessons string is empty,
    # and an injected agent never saw memory_path at all -- reporting the file's
    # length either way credits the agent with an education it did not get.
    meta["memory_chars"] = len(getattr(agent, "lessons", ""))
    meta["reflected"] = reflected
    meta["market_context"] = ctx
    with directory_writer(eval_dir):
        path = eval_dir / "run.json"
        if (eval_dir / ".pending").exists() or read_json(path) != res["meta"]:
            raise ValueError("forward record changed during reflection")
        with atomic_output(path) as tmp:
            tmp.write_text(json.dumps(meta, indent=2, sort_keys=True, allow_nan=False))
        res["meta"] = meta
    return res


def _report(eval_dir: Path) -> None:
    from .evaluate import MIN_RETURN_DAYS_FOR_SHARPE, aggregate, load_run

    meta, trades, net = load_run(eval_dir)
    a = aggregate(trades, net)
    print(f"forward record: {meta['engine']} {','.join(meta['symbols'])}  "
          f"{meta['start'][:10]} -> {meta['end'][:10]}  ({a['n_trades'] or len(net)} days)")
    # sharpe is None until the sample supports it (evaluate.MIN_RETURN_DAYS_FOR_SHARPE);
    # print why rather than a number the sample can't carry -- and never crash the
    # tick over a report line.
    sharpe = (f"{a['sharpe']:.2f}" if a["sharpe"] is not None
              else f"n/a (needs {MIN_RETURN_DAYS_FOR_SHARPE} return-days, have {a['n_return_days']})")
    print(f"  total_return   {a['total_return']:+.2%}")
    print(f"  sharpe         {sharpe}")
    print(f"  max_drawdown   {a['max_drawdown']:.2%}")
    _report_decision_quality(eval_dir)
    _report_record_consistency(eval_dir)


def _report_decision_quality(eval_dir: Path) -> None:
    """Print the share of ticks that were API/parse failures, not verdicts.

    A failed tick is a forced hold, not a decision, so its date is excluded from
    returns.csv entirely (see _agent_positions). This number is therefore the
    cost of the outage in *coverage*, not in P&L: a high failure rate means the
    forward record has holes, not that it is contaminated. Rows predating the
    `status` field are counted as unknown.

    decisions.jsonl is append-only, and a failed (date, symbol) is now
    retryable (see _agent_positions), so a later tick can append a second,
    resolved row for the same (date, symbol). Tally only the latest row per
    (date, symbol) -- otherwise a since-resolved failure keeps inflating the
    failure count forever.
    """
    latest = _latest_decisions(eval_dir)
    if not latest:
        return
    ok = failed = unknown = 0
    for row in latest.values():
        status = row.get("status")
        if status == "ok":
            ok += 1
        elif status is None:
            unknown += 1
        else:
            failed += 1
    total = ok + failed + unknown
    print(f"  decisions      {ok}/{total} genuine verdicts"
          f"  ({failed} failed, {unknown} legacy/unknown)")
    if ok < total:
        print(f"  !! {(total - ok) / total:.0%} of ticks were not real decisions -- "
              f"those days are excluded from the returns above (gaps, not P&L)")


def _latest_decisions(eval_dir: Path) -> dict[tuple[str, str], dict]:
    """Latest decisions.jsonl row per (date, symbol) -- see the append-only /
    retry note on _report_decision_quality. Empty dict if there's no log yet."""
    log = eval_dir / "decisions.jsonl"
    if log.is_symlink() or (log.exists() and not log.is_file()):
        raise ValueError("unsafe decisions.jsonl")
    if not log.exists():
        return {}
    latest: dict[tuple[str, str], dict] = {}
    text = log.read_text()
    if text and not text.endswith("\n"):
        raise ValueError("truncated decisions.jsonl")
    for line in text.splitlines():
        r = parse_json(line, parse_float=Decimal)
        if (not isinstance(r, dict) or not isinstance(r.get("date"), str)
                or date.fromisoformat(r["date"]).isoformat() != r["date"]
                or not isinstance(r.get("symbol"), str)
                or type(r.get("target")) not in (int, Decimal) or r["target"] not in (-1, 0, 1)
                or ("status" in r and r["status"] not in ("ok", "failed"))):
            raise ValueError("invalid decisions.jsonl row")
        key = r["date"], r["symbol"]
        if key in latest and latest[key].get("status") != "failed":
            raise ValueError("decisions.jsonl replaces a frozen decision")
        r["target"] = float(r["target"])
        latest[key] = r
    return latest


def _agent_outage(eval_dir: Path) -> bool:
    """True when not one decision on the newest decided bar is a real verdict.

    A dead model (2026-10-19: every call 404'd for 18 trading days) fails every
    symbol, the tick appends nothing, and nothing raises -- so the run stayed
    green and the alert issue never opened. A partial failure is a normal
    transient the retry rule heals; only a total one is an outage.
    """
    latest = _latest_decisions(eval_dir)
    if not latest:
        return False
    newest = max(d for d, _ in latest)
    return not any(r.get("status") == "ok"
                   for (d, _), r in latest.items() if d == newest)


def _report_record_consistency(eval_dir: Path) -> None:
    """Compare decisions.jsonl (the append-only log) against pos_<SYM>.csv
    (the cache the code actually reads) and print any (date, symbol) where
    they disagree. This is the check that would have caught #41: the two
    silently diverged for weeks because nothing ever cross-checked them.

    Seeded/legacy bars (no decisions.jsonl row at all) are expected and NOT a
    divergence -- nobody decided them. Only rows that both sides claim to
    know about, but describe differently, are reported.
    """
    latest = _latest_decisions(eval_dir)
    problems = []
    for cache in sorted(eval_dir.glob("pos_*.csv")):
        sym = cache.name[len("pos_"):-len(".csv")]
        df = pd.read_csv(cache, dtype={"date": str})
        for _, row in df.iterrows():
            key = (row["date"], sym)
            dec = latest.pop(key, None)
            csv_status = row["status"] if pd.notna(row.get("status")) else _LEGACY
            if dec is None:
                if csv_status != _LEGACY:
                    problems.append(f"{key}: pos_{sym}.csv has status={csv_status} "
                                     f"but decisions.jsonl has no row")
                continue
            if dec.get("status", _LEGACY) != csv_status:
                problems.append(f"{key}: status differs -- decisions.jsonl="
                                 f"{dec.get('status', _LEGACY)} pos_{sym}.csv={csv_status}")
            elif dec["target"] != row["pos"]:
                problems.append(f"{key}: target/pos differ -- decisions.jsonl="
                                 f"{dec['target']} pos_{sym}.csv={row['pos']}")
    # anything left in `latest` is a decision with no matching pos_<SYM>.csv row
    problems += [f"{key}: decisions.jsonl has a row but pos_{key[1]}.csv has none"
                 for key in latest]
    if problems:
        print(f"  !! decisions.jsonl / pos_*.csv disagree on {len(problems)} row(s):")
        for p in problems[:20]:
            print(f"     {p}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="rhagent.forward")
    p.add_argument("--out-dir", default="journal/forward")
    p.add_argument("--eval-id", help="record dir name (default: engine name)")
    p.add_argument("--engine", help="mean_reversion|agent "
                                    "(default: config strategy)")
    p.add_argument("--cost-bps", type=float, default=None,
                   help="per-side cost in bps (default: config.yaml strategy.cost_bps)")
    p.add_argument("--fill-mode", default=None, choices=["close", "next_open"],
                   help="'close' fills at the same bar's close the signal was decided "
                        "from (not really tradable); 'next_open' fills at the following "
                        "bar's open instead (default: config.yaml strategy.fill_mode)")
    p.add_argument("--report", action="store_true", help="report only, no tick")
    p.add_argument("--market-context", action="store_true",
                   help="agent only: prepend the cross-sectional market block "
                        "(SPY 1d/5d, breadth, momentum rank) to every prompt. "
                        "Use with its own --eval-id (agent_ctx); never on the "
                        "control agent record.")
    args = p.parse_args(sys.argv[1:] if argv is None else argv)

    cfg = load()
    if cfg.strategy is None:
        raise SystemExit("no `strategy:` block in config.yaml")
    engine = args.engine or cfg.strategy.name
    if args.market_context and engine != "agent":
        p.error("--market-context requires --engine agent")
    eval_dir = Path(args.out_dir) / (args.eval_id or engine)
    if args.report and (eval_dir / ".pending").exists():
        print("Forward update pending. Complete the interrupted tick first.", file=sys.stderr)
        return 1
    if not args.report:
        agent = (_build_agent(cfg, market_context=True)
                 if engine == "agent" and args.market_context else None)
        res = tick_and_reflect(cfg, eval_dir, args.cost_bps, engine=engine,
                               fill=args.fill_mode, agent=agent)
        print(f"tick: appended {res['appended']} day(s), {res['total_days']} total")
    # A formatting failure must not invalidate an already persisted tick.
    try:
        _report(eval_dir)
    except Exception as e:
        print(f"!! report failed (non-fatal, tick already persisted): {e}", file=sys.stderr)
    # The collector preserves the failed decisions for bounded retries.
    if engine == "agent" and not args.report and _agent_outage(eval_dir):
        print(f"!! agent outage: every decision on the newest bar failed "
              f"({eval_dir.name}) -- check the model/key", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
