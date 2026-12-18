"""Text-signal model: entry timing, labels, splits and the pass bar.

Pure functions shared by every stage (Stage B word counts, Stage A distilled
transformer, the live record), so the lookahead rules live in one place.
Spec: docs/superpowers/specs/2026-11-22-text-signal-model-design.md.

Timing: a filing is tradeable at the first 09:30 New York open strictly
after EDGAR accepted it -- an 8-K accepted at 16:30 enters next morning,
never at that day's close.

Label: close[entry+4] / open[entry] - 1, minus the same-window equal-weight
return of the universe, minus 2 x cost. Market-relative, so the model is
judged on picking stocks, not on the market rising.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

# EDGAR acceptanceDateTime is real UTC: AAPL 0000320193-24-000120 accepted
# 20:30:25Z = 16:30 ET, the 4:30 pm earnings release (checked 2026-12-03).
ACCEPTED_TZ = "UTC"
_NY = "America/New_York"
_OPEN = pd.Timedelta(hours=9, minutes=30)

SPLITS: dict[str, tuple[str, str]] = {
    "train": ("2005-01-01", "2018-12-31"),
    "validation": ("2019-01-01", "2021-12-31"),
    "holdout": ("2022-01-01", "2025-05-31"),
}


def _accepted_ny(accepted: str) -> pd.Timestamp:
    t = pd.Timestamp(accepted.rstrip("Z")).tz_localize(None)
    return t.tz_localize(ACCEPTED_TZ).tz_convert(_NY)


def entry_date(accepted: str, trading_days: pd.DatetimeIndex) -> pd.Timestamp | None:
    t = _accepted_ny(accepted)
    day = pd.Timestamp(t.date())
    if len(trading_days) == 0 or day < trading_days[0]:
        # Accepted before the first cached bar: the true entry may be an
        # earlier session we do not have -- never clip to the first bar.
        return None
    after_open = t.tz_localize(None) >= day + _OPEN
    i = trading_days.searchsorted(day, side="right" if after_open else "left")
    return trading_days[i] if i < len(trading_days) else None


def _window_return(df: pd.DataFrame, entry: pd.Timestamp, end: pd.Timestamp) -> float | None:
    if entry not in df.index or end not in df.index:
        return None
    return float(df.at[end, "close"] / df.at[entry, "open"] - 1.0)


def _window_gapped(idx: pd.DatetimeIndex, i: int, n: int,
                   max_gap_days: int = 5) -> bool:
    """True if the n bars starting at position i skip a session: a weekend is
    3 days, a holiday weekend 4 -- more than max_gap_days means missing bars."""
    w = idx[i:i + n]
    return bool(((w[1:] - w[:-1]) > pd.Timedelta(days=max_gap_days)).any())


def label(sym: str, entry: pd.Timestamp, bars: dict[str, pd.DataFrame],
          horizon: int = 5, cost_bps: float = 7.0) -> float | None:
    idx = bars[sym].index
    if entry not in idx:
        return None
    i = idx.get_loc(entry)
    if i + horizon - 1 >= len(idx):
        return None
    if _window_gapped(idx, i, horizon):
        return None
    end = idx[i + horizon - 1]
    own = _window_return(bars[sym], entry, end)
    basket = [r for r in (_window_return(b, entry, end) for b in bars.values())
              if r is not None]
    return own - float(np.mean(basket)) - 2 * cost_bps / 1e4


def build_dataset(filings_dir="data/filings",
                  bars: dict[str, pd.DataFrame] | None = None,
                  label_end_before: str | None = None) -> pd.DataFrame:
    """One row per labelled filing. label_end_before (a date string) seals the
    holdout: rows whose label window would end on/after it are skipped BEFORE
    label() runs, so their labels are never computed (validation runs)."""
    cutoff = pd.Timestamp(label_end_before) if label_end_before else None
    rows = []
    n_precache = n_gapped = 0
    for path in sorted(Path(filings_dir).glob("*/*.json")):
        f = json.loads(path.read_text())
        sym = f["symbol"]
        if sym not in bars:
            continue
        idx = bars[sym].index
        accepted_ny = _accepted_ny(f["accepted"])
        if accepted_ny.date() < idx[0].date():
            n_precache += 1
            continue
        entry = entry_date(f["accepted"], idx)
        if entry is None:
            continue
        i = idx.get_loc(entry)
        label_end = idx[i + 4] if i + 4 < len(idx) else None
        if cutoff is not None and (label_end is None or label_end >= cutoff):
            continue
        if label_end is not None and _window_gapped(idx, i, 5):
            n_gapped += 1
            continue
        y = label(sym, entry, bars)
        if y is None:
            continue
        rows.append({"symbol": sym, "accession": f["accession"],
                     "accepted": accepted_ny.tz_localize(None),
                     "entry": entry, "label_end": label_end,
                     "items": " ".join(f["items"]),
                     "text": f["ex99"] + "\n" + f["main"], "label": y})
    print(f"build_dataset: dropped {n_precache} filings accepted before the "
          f"first bar, {n_gapped} with gapped label windows")
    return pd.DataFrame(rows)


def split(df: pd.DataFrame, name: str) -> pd.DataFrame:
    names = list(SPLITS)
    start, end = (pd.Timestamp(x) for x in SPLITS[name])
    k = names.index(name)
    limit = (pd.Timestamp(SPLITS[names[k + 1]][0]) if k + 1 < len(names)
             else end + pd.Timedelta(days=1))
    day = df["accepted"].dt.normalize()
    return df[(day >= start) & (day <= end) & (df["label_end"] < limit)]


def _ic(s: np.ndarray, y: np.ndarray) -> float:
    return float(pd.Series(s).rank(method="average")
                 .corr(pd.Series(y).rank(method="average")))


def _fail(n: int, note: str) -> dict:
    return {"ic": np.nan, "ic_lo": np.nan, "ic_hi": np.nan,
            "tercile_spread": np.nan, "n": n, "passed": False, "note": note}


def pass_bar(scores: pd.Series, df: pd.DataFrame, n_boot: int = 2000,
             seed: int = 0) -> dict:
    s = scores.reindex(df.index).to_numpy(float)
    y = df["label"].to_numpy(float)
    n = len(y)

    months = pd.to_datetime(df["entry"]).dt.to_period("M")
    if len(months) == 0 or months.nunique() < 3:
        return _fail(n, f"test set spans {months.nunique()} calendar months "
                        "(< 3): block bootstrap is meaningless")

    ic = _ic(s, y)
    if not np.isfinite(ic):
        return _fail(n, "scores or labels are constant; rank IC is undefined")

    groups = [np.flatnonzero(months == m) for m in pd.unique(months)]
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        take = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        boot.append(_ic(s[take], y[take]))
    lo, hi = (float(x) for x in np.percentile(boot, [2.5, 97.5]))

    # Terciles by rank, ties broken on (score, accession) -- never row order.
    acc = (df["accession"].astype(str) if "accession" in df.columns
           else pd.Series(df.index.astype(str), index=df.index))
    order = np.lexsort((acc.to_numpy(), s))
    rank_pos = np.empty(n)
    rank_pos[order] = np.arange(n)
    terc = np.floor(rank_pos * 3 / n).astype(int)
    spread = float(y[terc == 2].mean() - y[terc == 0].mean())
    return {"ic": ic, "ic_lo": lo, "ic_hi": hi, "tercile_spread": spread,
            "n": n, "passed": bool(np.isfinite(lo) and lo > 0 and spread > 0),
            "note": ""}


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def _within_centre(v: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Rank v within each group (average ties), then subtract the group's mean
    rank -- pooled centred ranks for the within-symbol IC."""
    r = pd.Series(v).groupby(groups).rank(method="average").to_numpy()
    return r - pd.Series(r).groupby(groups).transform("mean").to_numpy()


def _within_ic(s: np.ndarray, y: np.ndarray, syms: np.ndarray) -> float:
    return _pearson(_within_centre(s, syms), _within_centre(y, syms))


def tightened_bar(scores: pd.Series, sym_scores: pd.Series, df: pd.DataFrame,
                  n_boot: int = 2000, seed: int = 0) -> dict:
    """The four-line Stage B bar (owner ruling 2026-12-04):

    1. pooled rank IC bootstrap CI lower bound > 0      (pass_bar ic_lo)
    2. net tercile spread > 0                          (pass_bar)
    3. within-symbol IC CI lower bound > 0             (ranks centred per symbol)
    4. dIC = pooled IC(text) - pooled IC(symbol-only) > 0 AND its CI lo > 0,
       on the identical rows, paired month-block bootstrap.

    Lines 3-4 bootstrap whole calendar months by `entry`, recomputing ranks
    inside each draw with fitted scores held fixed. Any non-finite statistic
    or bound is a FAIL."""
    base = pass_bar(scores, df, n_boot=n_boot, seed=seed)
    out = {"ic": base["ic"], "ic_lo": base["ic_lo"], "ic_hi": base["ic_hi"],
           "tercile_spread": base["tercile_spread"],
           "within_ic": np.nan, "within_lo": np.nan, "within_hi": np.nan,
           "d_ic": np.nan, "d_ic_lo": np.nan, "d_ic_hi": np.nan,
           "n": base["n"], "passed": False, "note": base["note"]}
    if base["note"] or not np.isfinite(base["ic"]):
        return out

    s = scores.reindex(df.index).to_numpy(float)
    ss = sym_scores.reindex(df.index).to_numpy(float)
    y = df["label"].to_numpy(float)
    syms = df["symbol"].to_numpy()
    entry = pd.to_datetime(df["entry"])
    if (not np.isfinite(s).all() or not np.isfinite(ss).all()
            or not np.isfinite(y).all() or entry.isna().any()):
        # _ic drops NaN pairs per score vector, so dIC could compare
        # different rows; a NaN entry is in point estimates but missing
        # from every bootstrap draw. Fail closed instead.
        out["note"] = ("non-finite or missing scores, symbol-only scores, "
                       "labels or entry dates on the evaluation rows")
        return out
    months = entry.dt.to_period("M")
    groups = [np.flatnonzero(months == m) for m in pd.unique(months)]

    out["within_ic"] = _within_ic(s, y, syms)
    out["d_ic"] = _ic(s, y) - _ic(ss, y)

    rng = np.random.default_rng(seed)
    w_boot, d_boot = [], []
    for _ in range(n_boot):
        take = np.concatenate(
            [groups[j] for j in rng.integers(0, len(groups), len(groups))])
        w_boot.append(_within_ic(s[take], y[take], syms[take]))
        d_boot.append(_ic(s[take], y[take]) - _ic(ss[take], y[take]))
    out["within_lo"], out["within_hi"] = (
        float(x) for x in np.percentile(w_boot, [2.5, 97.5]))
    out["d_ic_lo"], out["d_ic_hi"] = (
        float(x) for x in np.percentile(d_boot, [2.5, 97.5]))

    out["passed"] = bool(
        base["passed"]
        and np.isfinite(out["within_lo"]) and out["within_lo"] > 0
        and np.isfinite(out["d_ic"]) and out["d_ic"] > 0
        and np.isfinite(out["d_ic_lo"]) and out["d_ic_lo"] > 0)
    return out
