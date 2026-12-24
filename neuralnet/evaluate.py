from __future__ import annotations

import math

import numpy as np
import pandas as pd

import data


def _period_days(panel, first_test=None, last_test=data.DEV_END):
    start = 0 if first_test is None else panel.dates.searchsorted(np.datetime64(first_test))
    end = panel.dates.searchsorted(np.datetime64(last_test), side="right")
    return range(start, end - 1 - data.HORIZON, data.HORIZON)


def _rank(v: np.ndarray) -> np.ndarray:
    return pd.Series(v).rank(method="average").to_numpy(dtype=np.float64)


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx = _rank(x)
    ry = _rank(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    den = math.sqrt(float((rx * rx).sum() * (ry * ry).sum()))
    if den <= 0:
        return float("nan")
    return float((rx * ry).sum() / den)


def weekly_ic(scores: np.ndarray, panel: data.Panel, **bounds):
    scores = np.asarray(scores, dtype=np.float32)
    ics = []
    kept = []
    for t in _period_days(panel, **bounds):
        t = int(t)
        m = (panel.eligible[t] & np.isfinite(scores[t]) & np.isfinite(panel.fwd[t]))
        if int(m.sum()) < 100:
            continue
        ic = _spearman(scores[t, m], panel.fwd[t, m])
        if np.isfinite(ic):
            ics.append(ic)
            kept.append(panel.dates[t])
    return np.array(kept, dtype="datetime64[D]"), np.array(ics, dtype=np.float32)


def boot_means(x, block: int, n: int, seed: int = 0) -> np.ndarray:
    """Means of n circular block resamples. The last block is cut to fit."""
    x = np.asarray(x, dtype=np.float64)
    blocks = math.ceil(len(x) / block)
    last = len(x) - (blocks - 1) * block
    total = np.concatenate([[0], np.cumsum(np.tile(x, 1 + math.ceil(block / len(x))))])
    starts = np.random.default_rng(seed).integers(0, len(x), size=(n, blocks))
    full = total[starts[:, :-1] + block] - total[starts[:, :-1]]
    return (full.sum(axis=1) + total[starts[:, -1] + last] - total[starts[:, -1]]) / len(x)


def block_ci(x, block: int = 4, n: int = 5000, seed: int = 0):
    x = np.asarray(x, dtype=np.float64)
    if len(x) == 0:
        return float("nan"), float("nan"), (float("nan"), float("nan"))
    mean = float(x.mean())
    p5, p25, p975 = np.percentile(boot_means(x, block, n, seed), [5, 2.5, 97.5])
    return mean, float(p5), (float(p25), float(p975))


def _pick_names(scores_t: np.ndarray, cand: np.ndarray, k: int) -> np.ndarray:
    vals = scores_t[cand]
    if len(cand) > k:
        part = np.argpartition(-vals, k - 1)[:k]
        picks = cand[part]
    else:
        picks = cand.copy()
    return picks[np.argsort(-scores_t[picks], kind="stable")]


def top_k(scores: np.ndarray, panel: data.Panel, k: int = 20, cost_bps: float = 10,
          stuck_loss: bool = False, clip: bool = False, choose=None, **bounds) -> dict:
    scores = np.asarray(scores, dtype=np.float32)
    dates, net, universe, turnover = [], [], [], []
    stuck_picks = 0
    prev, held = np.zeros(scores.shape[1]), np.array([], dtype=int)
    cost = cost_bps / 1e4

    periods = _period_days(panel, **bounds)
    for t in periods:
        cand = np.flatnonzero(panel.eligible[t] & np.isfinite(scores[t]))
        if not len(cand):
            continue
        picks = _pick_names(scores[t], cand, k) if choose is None else choose(
            scores[t], cand, held)
        # Names bought here count as held next time: a missing exit open is not known yet.
        filled = held = picks[np.isfinite(panel.fwd[t, picks])]
        target = np.zeros_like(prev)
        target[filled] = 1 / (k if choose is None else len(picks))
        returns = np.nan_to_num(panel.fwd[t].astype(float))
        if stuck_loss:
            returns[panel.stuck[t]] = -1
        if clip:
            returns = np.clip(returns, -1, 1)
        traded = np.abs(target - prev).sum()
        gain = target @ returns
        end = target * (1 + returns)
        prev = end / (1 + gain) if gain > -1 else np.zeros_like(prev)
        dates.append(panel.dates[t])
        net.append(gain - cost * traded)
        universe.append(returns[cand].mean())
        turnover.append(traded)
        stuck_picks += int(panel.stuck[t, filled].sum())

        # End a contiguous holding period at its exit open, including before a gap.
        if t + data.HORIZON >= periods.stop or not (
                panel.eligible[t + data.HORIZON] & np.isfinite(scores[t + data.HORIZON])).any():
            turnover[-1] += prev.sum()
            net[-1] -= cost * end.sum()
            prev.fill(0)
            held = held[:0]

    net = np.array(net, dtype=np.float32)
    universe = np.array(universe, dtype=np.float32)
    excess = net - universe
    turnover = np.array(turnover, dtype=np.float32)
    ppy = 252.0 / data.HORIZON
    if len(excess):
        ann = float(excess.mean() * ppy)
        vol = float(excess.std(ddof=1) * math.sqrt(ppy)) if len(excess) > 1 else float("nan")
        ir = ann / vol if np.isfinite(vol) and vol > 0 else float("nan")
        mt = float(turnover.mean())
    else:
        ann = vol = ir = mt = float("nan")
    return {
        "dates": np.array(dates, dtype="datetime64[D]"),
        "net": net, "universe": universe, "excess": excess, "turnover": turnover,
        "stuck_picks": int(stuck_picks),
        "summary": {
            "annualised_excess": ann, "volatility": vol,
            "information_ratio": ir, "mean_turnover": mt,
        },
    }


def _num(x):
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def _by_year(dates: np.ndarray, values: np.ndarray) -> dict:
    if len(dates) == 0:
        return {}
    years = dates.astype("datetime64[Y]").astype(np.int32) + 1970
    return {str(int(y)): _num(values[years == y].mean()) for y in np.unique(years)}


def _weekly(dates: np.ndarray, values: np.ndarray) -> dict:
    return {
        "dates": pd.DatetimeIndex(dates).strftime("%Y-%m-%d").tolist(),
        "values": [float(v) for v in values],
    }


def series(report: dict):
    """A report's weeks and values, or an error unless each week has one finite value, in order."""
    dates = report["ic_weekly"]["dates"]
    values = np.array(report["ic_weekly"]["values"], dtype=np.float64)
    if dates != sorted(set(dates)) or values.shape != (len(dates),) or not np.isfinite(values).all():
        raise ValueError("every week needs one finite value, in order")
    return dates, values


def paired(a: dict, b: dict) -> dict:
    (dates, x), (other, y) = series(a), series(b)
    if dates != other:
        raise ValueError("paired models must score the same weeks")
    diff = x - y
    mean, lower, (lo, hi) = block_ci(diff)
    return {
        "mean": _num(mean),
        "lower95": _num(lower),
        "ci95": [_num(lo), _num(hi)],
        "n": len(dates),
    }


def _newey_west_t(values, lags=4):
    x = np.asarray(values, dtype=float)
    if len(x) < 2:
        return None
    u = x - x.mean()
    lags = min(lags, len(x) - 1)
    variance = u @ u
    for lag in range(1, lags + 1):
        variance += 2 * (1 - lag / (lags + 1)) * (u[lag:] @ u[:-lag])
    return x.sum() / math.sqrt(variance) if variance > 0 else None


def report(scores: np.ndarray, panel: data.Panel, **bounds) -> dict:
    dates, ics = weekly_ic(scores, panel, **bounds)
    mean, lower, (lo, hi) = block_ci(ics)
    tk = top_k(scores, panel, **bounds)
    tk_loss = top_k(scores, panel, stuck_loss=True, **bounds)
    return {
        "ic_mean": _num(mean),
        "ic_lower95": _num(lower),
        "ic_ci95": [_num(lo), _num(hi)],
        "ic_newey_west_t": _num(_newey_west_t(ics)),
        "n_weeks": len(ics),
        "ic_by_year": _by_year(dates, ics.astype(np.float64)),
        "top_k": {k: _num(v) for k, v in tk["summary"].items()},
        "top_k_stuck_loss": {k: _num(v) for k, v in tk_loss["summary"].items()},
        "top_k_clipped": {k: _num(v) for k, v in top_k(scores, panel, clip=True, **bounds)["summary"].items()},
        "stuck_picks": int(tk["stuck_picks"]),
        "excess_by_year": _by_year(tk["dates"], tk["excess"].astype(np.float64)),
        "n_periods": int(len(tk["net"])),
        "ic_weekly": _weekly(dates, ics),
        "excess_weekly": _weekly(tk["dates"], tk["excess"]),
    }
