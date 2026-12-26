from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

DEV_END = "2024-12-31"
FIRST = "2003-01-01"
SHA256 = "1987b6ff8b6ce8d6d2047ee5fcd68b89ccc2be2a6ddb552fc6f7608b078d7cbd"

ROOT = Path(__file__).resolve().parent
BARS_PATH = ROOT / "data" / "stock_prices.parquet"
PANEL_PATH = ROOT / "data" / "panel.npz"
PANEL_SHA256 = "1fe9350524bfa2d5226accbe2e15cf0f0f8d7466d35c16dd6a1389e7b136a5df"

LOOKBACK = 60
HORIZON = 5
MIN_HISTORY = 253
MIN_DOLLAR_VOLUME = 1e7


def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def load_bars(path: str | Path, end: str = DEV_END) -> dict[str, np.ndarray]:
    if end > DEV_END:
        raise ValueError(f"end {end!r} is past the sealed exam boundary {DEV_END}")
    path = Path(path)
    path_lit = str(path).replace("'", "''")
    clean = f"""
    WITH clean AS (
        SELECT symbol,
               CAST(report_date AS DATE) AS d,
               CAST(open AS DOUBLE) AS o,
               CAST(high AS DOUBLE) AS h,
               CAST(low AS DOUBLE) AS l,
               CAST(close AS DOUBLE) AS c,
               CAST(volume AS DOUBLE) AS v
        FROM read_parquet('{path_lit}')
        WHERE report_date >= ? AND report_date <= ?
          AND open > 0 AND high > 0 AND low > 0 AND close > 0 AND volume > 0
    )
    """
    # Loose on purpose: a 20-day median can only reach the minimum with 10 such days, so
    # build() alone decides eligibility, from sessions it can see.
    sql = clean + """,
    qual AS (
        SELECT symbol FROM clean WHERE c * v >= 0.99 * ? GROUP BY symbol HAVING COUNT(*) >= 10
    )
    SELECT c.symbol, c.d, c.o, c.h, c.l, c.c, c.v
    FROM clean c JOIN qual USING (symbol)
    ORDER BY c.d, c.symbol
    """
    con = duckdb.connect()
    try:
        con.execute("SET memory_limit='4GB'")
        cal = con.execute(clean + """
            SELECT d FROM clean GROUP BY d HAVING count(DISTINCT symbol) >= 100 ORDER BY d
        """, [FIRST, end]).fetchnumpy()["d"].astype("datetime64[D]")
        df = con.execute(sql, [FIRST, end, MIN_DOLLAR_VOLUME]).df()
    finally:
        con.close()

    days = pd.Index(cal).get_indexer(df["d"])
    keep = days >= 0
    rows = days[keep]
    cols, symbols = pd.factorize(df["symbol"][keep], sort=True)
    out = {}
    for key, col in zip(("open", "high", "low", "close", "volume"), "ohlcv"):
        a = np.full((len(cal), len(symbols)), np.nan, dtype=np.float32)
        a[rows, cols] = df[col].to_numpy(np.float32)[keep]
        out[key] = a
    return {"dates": cal, "symbols": np.asarray(symbols, dtype=str), **out}


def _scaled_ranks(vals: np.ndarray) -> np.ndarray:
    out = np.empty_like(vals, dtype=np.float32)
    for start in range(0, len(vals), 128):
        rows = vals[start:start + 128]
        ranks = pd.DataFrame(np.where(np.isfinite(rows), rows, np.nan)).rank(axis=1)
        n = ranks.count(axis=1).to_numpy()[:, None]
        out[start:start + 128] = (ranks.to_numpy() - (n + 1) / 2) / np.maximum(n - 1, 1)
    return out


@dataclass
class Panel:
    dates: np.ndarray
    symbols: np.ndarray
    seq: np.ndarray
    slow: np.ndarray
    eligible: np.ndarray
    target: np.ndarray
    fwd: np.ndarray
    stuck: np.ndarray
    cache_id: object = field(default_factory=object, init=False, repr=False)


def _rolling_last(a: np.ndarray, window: int, kind: str) -> np.ndarray:
    df = pd.DataFrame(a)
    roll = df.rolling(window, min_periods=window)
    out = (roll.median() if kind == "median" else roll.mean() if kind == "mean" else roll.std(ddof=1))
    return out.to_numpy(dtype=np.float32)


def _first_listing(open_: np.ndarray, close: np.ndarray, eligible: np.ndarray) -> np.ndarray:
    """Drop repeat tickers: the source lists some renamed companies under old and new symbols.

    Two eligible columns are one company at t when open and close both match exactly on at
    least 90% of the MIN_HISTORY + 1 sessions ending at t. The first column (alphabetical) stays.
    """
    window = MIN_HISTORY + 1
    need = int(np.ceil(0.9 * window))
    pairs = Counter()
    for o, c in zip(open_, close):
        names = np.flatnonzero(np.isfinite(o) & np.isfinite(c))
        names = names[np.lexsort((names, c[names], o[names]))]
        for gap in range(1, len(names)):
            i, j = names[:-gap], names[gap:]
            same = (o[i] == o[j]) & (c[i] == c[j])
            if not same.any():
                break
            pairs.update(zip(i[same].tolist(), j[same].tolist()))
    out = eligible.copy()
    for (i, j), days in pairs.items():
        if days >= need:  # a pair below this in total can never reach it in one window
            same = (open_[:, i] == open_[:, j]) & (close[:, i] == close[:, j])
            total = np.concatenate([np.zeros(window, dtype=int), np.cumsum(same)])
            out[(total[window:] - total[:-window] >= need) & eligible[:, i], j] = False
    return out


def build(bars: dict[str, np.ndarray]) -> Panel:
    dates = np.asarray(bars["dates"], dtype="datetime64[D]")
    symbols = np.asarray(bars["symbols"], dtype=str)
    open_ = np.asarray(bars["open"], dtype=np.float32)
    high = np.asarray(bars["high"], dtype=np.float32)
    low = np.asarray(bars["low"], dtype=np.float32)
    close = np.asarray(bars["close"], dtype=np.float32)
    volume = np.asarray(bars["volume"], dtype=np.float32)
    d, s = close.shape

    dollar = close * volume
    med20 = _rolling_last(dollar, 20, "median")

    consec = np.zeros(s, dtype=np.int32)
    hist = np.empty((d, s), dtype=bool)
    for t in range(d):
        consec = np.where(np.isfinite(close[t]), consec + 1, 0)
        hist[t] = consec > MIN_HISTORY
    eligible = _first_listing(open_, close, hist & (med20 >= MIN_DOLLAR_VOLUME))

    with np.errstate(divide="ignore", invalid="ignore"):
        ret = np.full((d, s), np.nan, dtype=np.float32)
        ret[1:] = np.log(close[1:] / close[:-1])
        overnight = np.full((d, s), np.nan, dtype=np.float32)
        overnight[1:] = np.log(open_[1:] / close[:-1])
        rng = (high - low) / close
        rng = np.where(np.isfinite(rng), rng, np.nan).astype(np.float32)
        logv = np.log(volume)
        logv_mean = _rolling_last(logv, LOOKBACK, "mean")
        relvol = (logv - logv_mean).astype(np.float32)
        sigma = _rolling_last(ret, LOOKBACK, "std")
        sigma = np.where(sigma > 0, sigma, np.nan).astype(np.float32)

        elig_ret = np.where(eligible & np.isfinite(ret), ret, np.nan)
        cnt = np.isfinite(elig_ret).sum(axis=1, keepdims=True)
        rsum = np.where(np.isfinite(elig_ret), elig_ret, 0.0).sum(axis=1, keepdims=True)
        day_mean = np.where(cnt > 0, rsum / np.maximum(cnt, 1), np.nan)
        relret = (ret - day_mean).astype(np.float32)

    seq = np.stack([ret, overnight, rng, relvol, relret])
    del dollar, hist, ret, overnight, rng, logv, logv_mean, relvol, relret, elig_ret
    for i in (0, 1, 2, 4):
        with np.errstate(divide="ignore", invalid="ignore"):
            seq[i] = seq[i] / sigma
    np.clip(seq, -5, 5, out=seq)
    for channel in seq:
        np.nan_to_num(channel, copy=False)

    slow = np.full_like(seq, np.nan)
    slow[0, 5:] = close[5:] / close[:-5] - 1
    slow[1, 20:] = close[20:] / close[:-20] - 1
    if d > 252:
        slow[2, 252:] = close[231:-21] / close[:-252] - 1
    slow[3] = sigma
    slow[4] = np.log(med20)
    for channel in slow:
        channel[~eligible] = np.nan
        channel[:] = _scaled_ranks(channel)
        channel[np.isnan(channel) & eligible] = 0

    last_close = np.full(s, np.nan, dtype=np.float32)
    fwd = np.full((d, s), np.nan, dtype=np.float32)
    stuck = np.zeros((d, s), dtype=bool)
    for e in range(d):
        last_close = np.where(np.isfinite(close[e]), close[e], last_close)
        t = e - HORIZON - 1
        if t < 0:
            continue
        entry = open_[t + 1]
        stopped = ~np.isfinite(open_[e])
        exit_px = np.where(stopped, last_close, open_[e])
        fwd[t] = exit_px / entry - 1
        stuck[t] = stopped & np.isfinite(fwd[t])

    target_vals = np.where(eligible, fwd, np.nan)
    target = _scaled_ranks(target_vals)
    return Panel(dates=dates, symbols=symbols, seq=seq, slow=slow, eligible=eligible,
                 target=target, fwd=fwd, stuck=stuck)


def load_panel() -> Panel:
    with np.load(PANEL_PATH, allow_pickle=False) as z:
        dates = z["dates"].astype("datetime64[D]")
        if np.isnat(dates).any() or (dates > np.datetime64(DEV_END)).any():
            raise ValueError("invalid panel dates or past the sealed exam boundary")
        return Panel(dates=dates, symbols=z["symbols"], seq=z["seq"], slow=z["slow"],
                     eligible=z["eligible"], target=z["target"], fwd=z["fwd"], stuck=z["stuck"])


def main() -> None:
    if file_sha256(BARS_PATH) != SHA256:
        raise SystemExit(f"SHA-256 mismatch for {BARS_PATH}")
    bars = load_bars(BARS_PATH)
    panel = build(bars)
    PANEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    keep = panel.eligible.any(axis=0)  # the loose filter also loads names that never qualify
    np.savez(PANEL_PATH, dates=panel.dates, symbols=panel.symbols[keep], seq=panel.seq[..., keep],
             slow=panel.slow[..., keep], eligible=panel.eligible[:, keep], target=panel.target[:, keep],
             fwd=panel.fwd[:, keep], stuck=panel.stuck[:, keep])
    print(f"days={len(panel.dates)} symbols={int(keep.sum())}")
    years = panel.dates.astype("datetime64[Y]").astype(int) + 1970
    for year in np.unique(years):
        m = years == year
        print(f"{year}: days={int(m.sum())} eligible_mean={float(panel.eligible[m].sum(axis=1).mean()):.1f}")


if __name__ == "__main__":
    main()
