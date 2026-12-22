"""How often would the frozen earnings 8-K bar pass, if the edge were real?

Synthetic returns only. The one real input is WHEN each company filed an Item
2.02 8-K (timestamp and item codes, never prices or filing text). It scores
nothing, starts no record and does not replace the spec's pre-start checks.

    PYTHONPATH=src python experiments/earnings_8k_power.py <filings_dir> [--months 18] [--reps 400]

Bar: docs/superpowers/specs/2026-12-03-earnings-8k-drift-design.md

Simplifications, mostly in the strategy's favour: every filing parses and
fills, betas are known rather than estimated, daily returns are added rather
than compounded, volatility never clusters, entry earns the whole first day,
SPY is drawn like any other symbol, there are no 8-K/A amendments, line 1
resamples fixed ranks, 1,000 bootstrap draws instead of 10,000, and the
cutoff comes from the simulation rather than 2005-2018 data.

Result, 2026-12-22 (18 months, 1,000 histories each). The test should not start
as designed.

    average drift before costs     0.5%   1.0%   2.0%   3.0%
    passes all five lines            0%     0%     0%     0%
    passes, line 3 waived            1%     7%    38%    66%

The same at 1% drift, for each setting tried (flags added to the defaults):

    setting                                   all five  line 3 waived  matched
    (defaults)                                    0.0%           6.7%      65%
    --start 2020-03-01                            0.0%           7.5%      65%
    --jump 0.06                                   0.0%           6.1%      50%
    --jump 0.03                                   1.3%           6.9%      80%
    --idio 0.40                                   0.5%           4.3%      79%
    --idio 0.30 --jump 0.03                       2.4%           5.3%      85%
    --idio 0.14 --jump 0.018 --sector 0.05
      --market-vol 0.10 (a calm market)          11.3%          21.4%      87%
    --selected-only                               0.0%           3.3%      65%

The low pass rate comes from the sample and the strict lines together. About 133
events are selected and 118 get one of the 15 portfolio slots; lines 1-3 score
every selected event, and only the portfolio line depends on slots. Nearly
doubling the window (--months 34, 400 histories) raises the pass rate with line 3
waived from 7% to 16%.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import exchange_calendars as xcals
import numpy as np
import pandas as pd

HOLD, SLOTS, COST, BLOCK, TAIL, DAY = 20, 15, 0.0015, 21, 45, 252 ** 0.5
SECTORS = 10


def load_events(root: Path) -> tuple[list[str], pd.DataFrame, pd.DataFrame, pd.DatetimeIndex]:
    """Symbols, repeat-dropped events, all reaction sessions and session dates."""
    cal = xcals.get_calendar("XNYS")
    sess = cal.sessions_in_range("2018-06-01", "2022-06-30")
    closes = pd.DatetimeIndex(cal.closes.loc[sess].dt.tz_convert("America/New_York"))
    symbols, rows, reports = sorted(p.name for p in root.iterdir() if p.is_dir()), [], []
    for sym in symbols:
        last = -99
        stamps = []
        for f in (root / sym).glob("*.json"):
            d = json.loads(f.read_text())
            if "2.02" in d["items"] and "2018-07" <= d["accepted"][:7] <= "2022-03":
                t = pd.Timestamp(d["accepted"]).tz_convert("America/New_York")
                stamps.append((t, t.tz_localize(None).normalize()))
        for t, accepted in sorted(stamps):
            r = closes.searchsorted(t)
            before = sess.searchsorted(accepted) - 1  # D-1: last close before the announcement date
            reports.append((sym, r))
            if r - last > 5:
                rows.append((sym, r, r - before, accepted))
                last = r
    return (symbols, pd.DataFrame(rows, columns=["sym", "r", "k", "accepted"]).assign(
        month=lambda x: sess[x.r + 1].strftime("%Y-%m")), pd.DataFrame(reports, columns=["sym", "r"]), sess)


def block_weights(n: int, draws: int, rng) -> np.ndarray:
    """How often each session appears in each circular 21-session block resample."""
    starts = rng.integers(0, n, (draws, -(-n // BLOCK)))
    idx = ((starts[:, :, None] + np.arange(BLOCK)) % n).reshape(draws, -1)[:, :n]
    w = np.zeros((draws, n), np.float32)
    np.add.at(w, (np.arange(draws)[:, None], idx), 1)
    return w


def low_mean(w, day, x):
    ww = w[:, day]
    return np.percentile((ww @ x) / np.maximum(ww.sum(1), 1), 2.5)


def low_corr(w, day, a, b):
    ww = w[:, day]
    s = ww.sum(1)
    ma, mb = ww @ a / s, ww @ b / s
    c = ww @ (a * b) / s - ma * mb
    return np.percentile(c / np.sqrt((ww @ a**2 / s - ma**2) * (ww @ b**2 / s - mb**2)), 2.5)


def low_sharpe(w, x):
    n = len(x)
    m = w @ x / n
    return np.percentile(m / np.sqrt(w @ x**2 / n - m**2), 2.5) * DAY


def fat(rng, size, sd, df=4):
    return rng.standard_t(df, size) * sd / (df / (df - 2)) ** 0.5


def one(rng, sess, syms, ev, reports, w, start, stop, n, gross, a, cut, mean_sig):
    """One synthetic history. Returns the five lines and a few diagnostics."""
    S, T = len(syms), len(sess)
    mkt = rng.normal(a.market / 252, a.market_vol / DAY, T)
    beta = rng.normal(1, 0.25, S)
    sector = rng.normal(0, a.sector / DAY, (T, SECTORS))[:, np.arange(S) % SECTORS]
    ret = beta * mkt[:, None] + sector + fat(rng, (T, S), a.idio / DAY)
    si, r, k = ev.si.to_numpy(), ev.r.to_numpy(), ev.k.to_numpy()
    np.add.at(ret, (r, si), fat(rng, len(ev), a.jump))
    rel = ret - ret.mean(1, keepdims=True)
    cum = np.vstack([np.zeros(S), rel.cumsum(0)])
    sig = cum[r + 1, si] - cum[r + 1 - k, si]
    if cut is None:
        return sig
    if a.selected_only:
        for i, d, s in zip(si, r, sig):
            if s >= cut:
                ret[d + 1:d + 1 + HOLD, i] += gross / HOLD
    else:
        # Drift is proportional to the signal and averages `gross` over selected events.
        kappa = gross / mean_sig
        for i, d, s in zip(si, r, sig):
            ret[d + 1:d + 1 + HOLD, i] += kappa * s / HOLD
    adj = ret - ret.mean(1, keepdims=True) - (beta - beta.mean()) * mkt[:, None]
    acum = np.vstack([np.zeros(S), adj.cumsum(0)])

    e = np.flatnonzero(ev.inside.to_numpy())
    label = acum[r + 1 + HOLD, si] - acum[r + 1, si] - 2 * COST
    sel = e[sig[e] >= cut]
    day = np.maximum(r + 1 - start, 0)
    rank = lambda v: (pd.Series(v).rank().to_numpy() - 1) / len(v)  # noqa: E731
    out = {"L1 ranking": low_corr(w, day[e], rank(sig[e]), rank(label[e])) > 0,
           "L2 selected": low_mean(w, day[sel], label[sel]) > 0}

    # Line 3: nearest same-month, same-k mover that is 25+ sessions from its own report.
    near = np.zeros((T, S), bool)
    filing = reports.si.to_numpy()
    near[:, np.setdiff1d(np.arange(S), filing)] = True  # no filing history (SPY, BLK): never a control
    for i, d in zip(filing, reports.r.to_numpy()):
        near[max(0, d - 25):d + 26, i] = True
    month = sess.strftime("%Y-%m").to_numpy()
    pool = {}
    for kk in (1, 2):
        csig = cum[kk:] - cum[:-kk]  # row j is the move ending at session j + kk - 1
        t, i = np.nonzero(csig >= cut)
        d = t + kk - 1
        ok = (d >= start) & (d < stop)
        t, i, d = t[ok], i[ok], d[ok]
        ok = ~near[d, i]
        for tt, ii, dd in zip(t[ok], i[ok], d[ok]):
            pool.setdefault((kk, month[dd + 1]), []).append((csig[tt, ii], dd, ii))
    big = sig[sel] > 0.05
    reach = [any(abs(x[0] - sig[j]) <= 0.01 for x in pool.get((k[j], month[r[j] + 1]), [])) for j in sel]
    diff, pday = [], []
    for j in sel[np.lexsort((si[sel], r[sel]))]:
        c = pool.get((k[j], month[r[j] + 1]), [])
        best = min(c, key=lambda x: (abs(x[0] - sig[j]), x[1], x[2]), default=None)
        if best and abs(best[0] - sig[j]) <= 0.01:
            c.remove(best)
            _, dd, ii = best
            diff.append(label[j] - (acum[dd + 1 + HOLD, ii] - acum[dd + 1, ii] - 2 * COST))
            pday.append(min(day[j], dd + 1 - start))
    cover = len(diff) / len(sel)
    beat = len(diff) > 5 and low_mean(w, np.array(pday), np.array(diff)) > 0
    out |= {"L3 beats matched": beat, "L3 80% matched": cover >= 0.8}

    # Line 4: 15 equal slots, strongest signal first, idle cash earns nothing.
    cash, held, nav, port = 1.0, [], 1.0, np.zeros(n)
    byday, taken = {}, 0
    for j in sel[np.argsort(-sig[sel])]:
        byday.setdefault(r[j] + 1, []).append(j)
    for x in range(n):
        d, prior = start + x, nav
        for j in byday.get(d, [])[:SLOTS - len(held)]:
            b = min(prior / SLOTS, cash)
            cash -= b
            held.append([b / (1 + COST), si[j], d + HOLD - 1])
            taken += 1
        for h in held:
            h[0] *= 1 + ret[d, h[1]]
        for h in [h for h in held if h[2] == d]:
            cash += h[0] * (1 - COST)
            held.remove(h)
        nav = cash + sum(h[0] for h in held)
        port[x] = nav / prior - 1
    bench = ret[start:start + n].mean(1)
    sharpe = lambda v: v.mean() / v.std() * DAY  # noqa: E731
    out["L4 beats benchmark"] = sharpe(port) > sharpe(bench)
    out["L4 own Sharpe"] = low_sharpe(w, port) > 0
    out["L5 100 events"] = len(sel) >= 100 and np.bincount(si[sel]).max() <= 0.1 * len(sel)
    out["ALL FIVE"] = all(out.values())
    out["all but L4 own Sharpe"] = all(v for q, v in out.items() if q not in ("L4 own Sharpe", "ALL FIVE"))
    out["all but matching"] = all(v for q, v in out.items() if q[:2] in ("L1", "L2", "L4", "L5"))
    reach = np.asarray(reach)
    out |= {"~any control, move >5%": reach[big].mean() if big.any() else np.nan,
            "~any control, move <=5%": reach[~big].mean() if (~big).any() else np.nan,
            "~share >5%": big.mean() if len(big) else np.nan}
    out |= {"~selected": len(sel), "~positions taken": taken, "~matched share": cover, "~net per event": label[sel].mean()}
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("filings", type=Path)
    p.add_argument("--start", default="2019-02-01")
    p.add_argument("--months", type=int, default=18)
    p.add_argument("--reps", type=int, default=400)
    p.add_argument("--jump", type=float, default=0.045, help="sd of the earnings-day move")
    p.add_argument("--idio", type=float, default=0.22, help="company-specific volatility per year")
    p.add_argument("--market", type=float, default=0.08, help="average market return per year")
    p.add_argument("--market-vol", type=float, default=0.16, help="market volatility per year")
    p.add_argument("--sector", type=float, default=0.08, help="sector volatility per year")
    p.add_argument("--selected-only", action="store_true", help="drift only on selected events")
    p.add_argument("--gross", type=float, nargs="+", default=[0, .005, .01, .015, .02, .03])
    a = p.parse_args()
    syms, ev, reports, sess = load_events(a.filings)
    pos = {s: i for i, s in enumerate(syms)}
    ev["si"] = ev.sym.map(pos)
    reports["si"] = reports.sym.map(pos)
    start = sess.searchsorted(pd.Timestamp(a.start))
    stop = sess.searchsorted(pd.Timestamp(a.start) + pd.DateOffset(months=a.months))
    n = stop - start + TAIL
    assert start + n <= len(sess), "window runs past the calendar"
    ev = ev[ev.r < len(sess) - HOLD - 2].reset_index(drop=True)
    start_date = pd.Timestamp(a.start).normalize()
    end_date = start_date + pd.DateOffset(months=a.months)
    ev["inside"] = (ev.accepted >= start_date) & (ev.accepted < end_date)
    inside = ev[ev.inside]
    w = block_weights(n, 1000, np.random.default_rng(1))
    # The cutoff is the top-third line of the signal's own distribution, as in the spec.
    cal = np.concatenate([one(np.random.default_rng(10_000 + q), sess, syms, ev, reports, w,
                              start, stop, n, 0, a, None, None)
                          for q in range(60)])
    cut = float(np.quantile(cal, 2 / 3))
    mean_sig = float(cal[cal >= cut].mean())
    print(f"{ev.sym.nunique()} companies with reports, {len(inside)} reports in window, {n} sessions, cutoff {cut:.2%}, "
          f"k=1 {(inside.k == 1).mean():.0%}, reps {a.reps}, jump {a.jump:.1%}, market {a.market:.0%}, idio {a.idio:.0%}, "
          f"sector {a.sector:.0%}, market vol {a.market_vol:.0%}, selected-only {'on' if a.selected_only else 'off'}")
    table = {}
    for g in a.gross:
        rows = [one(np.random.default_rng(q), sess, syms, ev, reports, w, start, stop, n, g, a, cut, mean_sig)
                for q in range(a.reps)]
        table[f"{g:.1%}"] = pd.DataFrame(rows).astype(float).mean()
    print("columns: true average drift over 20 days, before the 0.30% round-trip cost")
    print(pd.DataFrame(table).round(3).to_string())


if __name__ == "__main__":
    main()
