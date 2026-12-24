"""Refresh the daily-bar CSV cache with fresh MCP historicals.

`get_bars` is cache-first and never refetches an existing CSV, so a live loop
must update the cache itself. This takes the raw `get_equity_historicals`
payload (the dict the Robinhood MCP returns), merges the new bars into each
`data/<SYM>.csv`, dedupes by date, and drops degenerate snapshot rows
(volume==0, the "current price" placeholder the last populate left behind).

Two ways in:
  * Interactive: an MCP client session fetches and pipes the raw payload
    here on stdin (the Mon-Fri hands-on loop).
  * Headless: ``--fetch`` pulls the whole config universe itself, for an
    unattended cron on an always-on box. Source is the MCP when
    ROBINHOOD_MCP_URL/TOKEN are set, otherwise Yahoo (keyless) — the MCP
    only ever authenticates inside an interactive MCP client session, so Yahoo is
    what makes a truly unattended run possible.

Usage:
    ... | PYTHONPATH=src python -m rhagent.refresh --cache-dir data   # stdin
    PYTHONPATH=src python -m rhagent.refresh --fetch --cache-dir data # headless
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .evidence import atomic_output, parse_json
from .data import _normalize, _read_csv, rows_to_df
from .sessions import latest_completed_session, valid_sessions


# Yahoo overlap showed 0.0 noise; HON's 1907:2000 basis change was about 4.7%.
BASIS_TOL = 0.005
SYMBOL = re.compile(r"[A-Z][A-Z0-9.-]{0,14}")


def _results(payload):
    return payload.get("data", payload).get("results", []) or []


def _valid_prices(df: pd.DataFrame) -> bool:
    values = df[["open", "high", "low", "close", "volume"]].to_numpy(dtype=float)
    return bool(np.isfinite(values).all() and (values > 0).all()
                and (df["low"] <= df[["open", "close"]].min(axis=1)).all()
                and (df["high"] >= df[["open", "close"]].max(axis=1)).all())


def update_cache(payload: dict, cache_dir: str | Path = "data", today=None, *,
                 replace=False, refetch=None, received=None) -> dict[str, int]:
    """Merge MCP historicals `payload` into the CSV cache. Returns {symbol: n_rows}.

    If the basis changes, `refetch(symbol, start, end)` supplies full history.
    `replace=True` validates and writes that history without merging old bars.

    A bar with volume==0 is treated as a placeholder snapshot and dropped, so an
    intraday snapshot never overwrites a real settled bar for the same date.

    A bar dated `today` is dropped too, for a costlier reason than volume==0:
    the 2026-07-27 incident. A cron run landed mid-session (14:20 UTC, three
    hours late) and cached AAPL's still-open 07-27 bar (volume 4.4M) as if
    closed; the *next* run's settled 07-27 bar (volume 49.6M, an 11x gap) then
    silently overwrote it, but by then forward.py had already scored 07-24
    against the half-finished price and baked a wrong return into the
    permanent record. `--days 10` means the cache itself self-heals on the
    very next run once the session closes -- the damage isn't a bad cache
    entry, it's whatever day already got SCORED against one. So don't
    conclude from a healthy-looking cache that this guard is redundant.
    `today` defaults to a UTC clock, not local: comparing a US-session bar's
    date against UTC is safe (at 01:00 UTC on the 30th, New York is still the
    29th evening, so the settled 07-29 bar, dated < 07-30, survives), and
    GitHub Actions runners are UTC anyway -- but an explicit UTC default
    keeps this correct even if this is ever invoked from a non-UTC box (e.g.
    a laptop cron), rather than relying on the caller's local clock. On the
    normal pre-open run today's bar doesn't exist in the payload yet, so this
    is a no-op.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    if today is None:
        today = datetime.now(timezone.utc).date()
    today_str = today.isoformat() if hasattr(today, "isoformat") else str(today)

    grouped = {}
    for entry in _results(payload):
        symbol = entry.get("symbol") if isinstance(entry, dict) else None
        if isinstance(symbol, str) and SYMBOL.fullmatch(symbol):
            grouped.setdefault(symbol, []).append(entry)
    out: dict[str, int] = {}
    for sym, entries in grouped.items():
        try:
            rows = _normalize({"results": entries}, [sym])[sym]
        except (KeyError, ValueError, TypeError, OverflowError, AttributeError):
            action = "refetch failed" if replace else "rejected bars"
            print(f"!! refresh: {sym} {action} (malformed data)", file=sys.stderr)
            out[sym] = 0
            continue
        settled = []
        for r in rows:
            if r.get("volume", 0) == 0:
                continue
            if r["date"] >= today_str:
                print(
                    f"!! refresh: dropping unsettled {sym} bar dated {r['date']} "
                    f"(today={today_str} UTC) -- mid-session fetch, not a closed bar",
                    file=sys.stderr,
                )
                continue
            settled.append(r)
        if not settled:
            # Every row filtered out (all volume==0, or a payload whose only bar
            # is today's -- a mid-session run on a newly-added symbol). Leave the
            # existing cache alone. Coverage will block the scheduled ticks.
            if replace:
                print(f"!! refresh: {sym} refetch returned no settled bars", file=sys.stderr)
            out[sym] = 0
            continue
        new = rows_to_df(settled)
        if not _valid_prices(new) or (received is not None and (
                not new.index.is_unique or not valid_sessions(new.index))):
            print(f"!! refresh: {sym} invalid close, price, volume or duplicate date", file=sys.stderr)
            out[sym] = 0
            continue
        path = cache_dir / f"{sym}.csv"
        merged = new
        cached = None
        try:
            # An explicit import may seed an empty file. A scheduled run
            # cannot know how much prior history was lost.
            if path.is_symlink() or (path.exists() and (received is not None or path.stat().st_size)):
                cached = _read_csv(path)
                if ((received is not None and cached.empty)
                        or not {"open", "high", "low", "close", "volume"} <= set(cached)):
                    raise ValueError("incomplete cached bars")
        except (ValueError, OSError):
            print(f"!! refresh: {sym} invalid existing cache, left untouched", file=sys.stderr)
            out[sym] = 0
            continue
        old = cached[cached["volume"] != 0] if cached is not None else None
        merge_without_refetch = refetch is None and not replace
        if old is not None and (merge_without_refetch or (old.index < today_str).any()):
            first = cached.index.min()
            if replace:
                settled_dates = old.index[old.index < today_str]
                last = settled_dates.max()
                cached_count = len(settled_dates)
                replacement_count = new.index.nunique()
                start, end = new.index.min(), new.index.max()
                reason = None
                if received is not None and not settled_dates.isin(new.index).all():
                    reason = "omits previously settled sessions"
                elif start > first + timedelta(days=5):
                    reason = f"starts {start.date()}, after cached start {first.date()}"
                elif end < last:
                    reason = f"ends {end.date()}, before cached end {last.date()}"
                elif replacement_count < cached_count - max(5, 0.005 * cached_count):
                    reason = f"has too few rows ({replacement_count} vs {cached_count} cached)"
                if reason:
                    print(f"!! refresh: {sym} refetch {reason}", file=sys.stderr)
                    out[sym] = 0
                    continue
            else:
                overlap = new.index.intersection(old.index)
                fresh_close = new["close"][~new.index.duplicated(keep="last")]
                cached_close = old["close"][~old.index.duplicated(keep="last")]
                median = (fresh_close.loc[overlap] / cached_close.loc[overlap] - 1).abs().median()
                if median > BASIS_TOL or (overlap.empty and refetch is not None):
                    out[sym] = 0
                    if refetch is None or pd.isna(first):
                        reason = "no refetcher available" if refetch is None else "cache has no first date"
                        print(f"!! refresh: {sym} basis changed ({reason}), cache left untouched",
                              file=sys.stderr)
                        continue
                    start = first.date().isoformat()
                    try:
                        results = [r for r in _results(refetch(sym, start, today_str))
                                   if r.get("symbol") == sym]
                        if not results:
                            print(f"!! refresh: {sym} refetch returned no settled bars", file=sys.stderr)
                            continue
                        out[sym] = update_cache({"results": results}, cache_dir, today=today,
                                                replace=True, received=received)[sym]
                    except Exception as exc:  # a refetch failure must leave this cache alone
                        print(f"!! refresh: {sym} refetch failed ({exc})", file=sys.stderr)
                        continue
                    if out[sym]:
                        diff = "unavailable: no overlap" if overlap.empty else f"{median:.3%}"
                        print(f"refresh: {sym} basis changed (median diff {diff}), "
                              f"refetched full history from {start}, {out[sym]} rows",
                              file=sys.stderr)
                    continue
                merged = pd.concat([old, new])
        # keep the last row for each date (fresh wins), sorted
        merged = merged[~merged.index.duplicated(keep="last")].sort_index()
        if received is not None:
            received[sym] = new.index.max().date().isoformat()
            if not _valid_prices(merged) or not valid_sessions(merged.index, consecutive=True):
                print(f"!! refresh: {sym} invalid cached bars", file=sys.stderr)
                out[sym] = 0
                continue
        with atomic_output(path) as temp:
            merged.to_csv(temp)
        out[sym] = len(merged)
    return out


def _fetch_yahoo(symbols, start, end, urlopen=None) -> dict:
    """Keyless daily bars from Yahoo's v8 chart API, in the MCP payload shape.

    Split-adjusted OHLCV (same adjustment the MCP path requests). One request
    per symbol; a symbol Yahoo can't serve is skipped with a warning. `urlopen`
    is injectable so the payload mapping can be tested offline.
    """
    import urllib.request
    from datetime import datetime, timezone

    def _default_urlopen(url):
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        return urllib.request.urlopen(req, timeout=30).read()

    urlopen = urlopen or _default_urlopen
    p1 = int(datetime.fromisoformat(start).replace(tzinfo=timezone.utc).timestamp())
    p2 = int(datetime.fromisoformat(end).replace(tzinfo=timezone.utc).timestamp()) + 86400
    results = []
    for sym in symbols:
        url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
               f"?period1={p1}&period2={p2}&interval=1d&events=split")
        try:
            res, = parse_json(urlopen(url))["chart"]["result"]
            if res.get("meta", {}).get("symbol", sym) != sym:
                raise ValueError("symbol mismatch")
            ts = res["timestamp"]
            q, = res["indicators"]["quote"]
            if any(len(q[k]) != len(ts) for k in ("open", "high", "low", "close", "volume")):
                raise ValueError("incomplete quote arrays")
            bars = []
            for i, t in enumerate(ts):
                if q["close"][i] is None:  # yahoo pads holidays/halts with nulls
                    continue
                day = datetime.fromtimestamp(t, tz=timezone.utc).date().isoformat()
                bars.append({"begins_at": f"{day}T00:00:00Z",
                             "open_price": q["open"][i], "high_price": q["high"][i],
                             "low_price": q["low"][i], "close_price": q["close"][i],
                             "volume": q["volume"][i] or 0})
        except Exception as e:  # feed is a trust boundary: skip, don't crash the tick
            print(f"yahoo: no data for {sym} ({e}), skipped", file=sys.stderr)
            continue
        results.append({"symbol": sym, "bars": bars})
    return {"data": {"results": results}}


def fetch_and_update(cache_dir="data", symbols=None, days=10, today=None,
                     fetch_raw=None, source="auto", received=None) -> dict[str, int]:
    """Headless refresh: fetch recent bars for the universe and merge into the
    cache. Batches by 10 (the MCP per-call symbol cap). Returns {symbol: n_rows}.

    `source`: "mcp" (needs ROBINHOOD_MCP_URL/TOKEN), "yahoo" (keyless), or
    "auto" — mcp when a token is configured, yahoo otherwise. This is what lets
    the daily tick run on a box with no interactive MCP session.

    `fetch_raw(batch, start, end) -> raw payload` is injectable so the batching
    and merge can be exercised without a live MCP (the network call is the only
    part that can't run offline).

    `today` defaults to UTC (see update_cache's docstring for why) and is
    reused as the update_cache unsettled-bar cutoff below, so injecting it
    here also drives the guard in tests without touching the real clock.
    """
    import contextlib
    from datetime import datetime, timezone

    from .config import load

    cfg = load()
    symbols = list(symbols or cfg.strategy.universe)
    if not symbols or any(not isinstance(s, str) or not SYMBOL.fullmatch(s) for s in symbols):
        raise ValueError("invalid refresh universe")
    today = today or datetime.now(timezone.utc).date()
    start = (today - timedelta(days=days)).isoformat()
    end = today.isoformat()

    if fetch_raw is None and source == "auto":
        source = "mcp" if cfg.mcp_token else "yahoo"
    if fetch_raw is None and source == "yahoo":
        fetch_raw = _fetch_yahoo
    if fetch_raw is None:
        from .mcp_session import mcp_session
        session_cm = mcp_session(cfg.mcp_url, cfg.mcp_token)
    else:
        session_cm = contextlib.nullcontext(None)

    counts: dict[str, int] = {}
    with session_cm as session:
        get = fetch_raw or session.historicals

        def refetch(sym, start, end):
            return get([sym], start, end)

        for i in range(0, len(symbols), 10):
            batch = symbols[i:i + 10]
            rows = [r for r in _results(get(batch, start, end))
                    if isinstance(r, dict) and r.get("symbol") in batch]
            counts.update(update_cache({"results": rows}, cache_dir, today=today,
                                       refetch=refetch, received=received))
    return counts


def coverage(cache_dir, symbols, today: date, counts: dict, received: dict) -> tuple[dict, bool]:
    """Check both what the provider sent and what actually reached the cache."""
    from .checkpoints import versions

    expected = latest_completed_session(datetime.combine(today, time.min, timezone.utc)).isoformat()
    latest = {}
    ok = bool(symbols) and len(set(symbols)) == len(symbols)
    for sym in symbols:
        path = Path(cache_dir) / f"{sym}.csv"
        if counts.get(sym, 0) > 0 and path.is_file() and not path.is_symlink():
            dates = pd.read_csv(path, usecols=["date"], dtype=str)["date"]
            if len(dates):
                latest[sym] = dates.iloc[-1]
            if counts.get(sym) != len(dates):
                ok = False
        if counts.get(sym, 0) <= 0 or latest.get(sym) != expected or received.get(sym) != expected:
            print(f"!! refresh: {sym} missing, rejected or stale (expected {expected})", file=sys.stderr)
            ok = False
    return {"date": today.isoformat(), "expected": expected, "counts": counts,
            "latest": latest, "received": received, "versions": versions()}, ok


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="rhagent.refresh")
    p.add_argument("--cache-dir", default="data")
    p.add_argument("--payload", help="JSON file; omit to read stdin")
    p.add_argument("--fetch", action="store_true",
                   help="fetch the config universe headlessly over the MCP "
                        "(needs ROBINHOOD_MCP_URL/TOKEN) instead of reading a payload")
    p.add_argument("--days", type=int, default=10, help="--fetch lookback window")
    p.add_argument("--source", choices=["auto", "mcp", "yahoo"], default="auto",
                   help="--fetch data source (auto: mcp if a token is set, else yahoo)")
    p.add_argument("--coverage-out", type=Path,
                   help="require fresh data for every configured symbol and save a JSON receipt")
    args = p.parse_args(sys.argv[1:] if argv is None else argv)

    ok = True
    if args.coverage_out:
        from .config import load

        if not args.fetch:
            p.error("--coverage-out requires --fetch")
        today = datetime.now(timezone.utc).date()
        symbols = list(load().strategy.universe)
        received = {}
        counts = fetch_and_update(args.cache_dir, symbols=symbols, days=args.days, today=today,
                                  source=args.source, received=received)
        report, ok = coverage(args.cache_dir, symbols, today, counts, received)
        # The collector can kill a slow refresh. Never leave it half a receipt.
        with atomic_output(args.coverage_out) as temp:
            temp.write_text(json.dumps(report, sort_keys=True, separators=(",", ":"),
                                       allow_nan=False) + "\n")
    elif args.fetch:
        counts = fetch_and_update(args.cache_dir, days=args.days, source=args.source)
    else:
        raw = Path(args.payload).read_text() if args.payload else sys.stdin.read()
        counts = update_cache(json.loads(raw), args.cache_dir)
    for sym, n in sorted(counts.items()):
        print(f"{sym}: {n} bars")
    return 0 if ok else 1


def _selfcheck() -> None:
    import tempfile

    payload = {"data": {"results": [{"symbol": "TEST", "bars": [
        {"begins_at": "2026-07-06T00:00:00Z", "open_price": "10", "high_price": "11",
         "low_price": "9", "close_price": "10.5", "volume": 1000},
        # degenerate snapshot for the same day, later -> must be dropped
        {"begins_at": "2026-07-07T00:00:00Z", "open_price": "10.5", "high_price": "10.5",
         "low_price": "10.5", "close_price": "10.5", "volume": 0},
    ]}]}}
    with tempfile.TemporaryDirectory() as d:
        n1 = update_cache(payload, d)
        assert n1 == {"TEST": 1}, n1  # volume-0 row dropped
        # a later fetch adds a real 07-07 bar; must merge, not duplicate
        payload2 = {"data": {"results": [{"symbol": "TEST", "bars": [
            {"begins_at": "2026-07-07T00:00:00Z", "open_price": "10.5", "high_price": "12",
             "low_price": "10", "close_price": "11.8", "volume": 2000}]}]}}
        n2 = update_cache(payload2, d)
        assert n2 == {"TEST": 2}, n2
        df = _read_csv(Path(d) / "TEST.csv")
        assert list(df["close"]) == [10.5, 11.8], list(df["close"])
    print("refresh selfcheck ok")


if __name__ == "__main__":
    if sys.argv[1:2] == ["selfcheck"]:
        _selfcheck()
    else:
        sys.exit(main())
