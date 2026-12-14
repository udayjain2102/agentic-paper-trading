"""Forward paper calendars, drawdown breaches and conditional weekday forecasts."""

import re
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .evidence import POSITION_PATTERN, csv_source
from .sessions import valid_sessions

MAX_DRAWDOWN = -0.03
EXCLUDED_LIMIT = 0.10
DRAWDOWN_TOLERANCE = 1e-12


class EvidenceError(ValueError):
    """Bounded, public-safe description of an invalid evidence file."""


def dated_frame(path: Path, columns: list[str] | None) -> pd.DataFrame:
    """Read a genuine sequence of session dates without dropping or sorting rows."""
    if path.is_symlink() or not path.is_file():
        raise EvidenceError(f"{path.name}: missing or unsafe file")
    try:
        usecols = ["date", *columns] if columns is not None else None
        df = pd.read_csv(csv_source(path), usecols=usecols, dtype={"date": str, "pos": str})
        if not df["date"].str.match(r"^\d{4}-\d{2}-\d{2}(?:$|[T ])", na=False).all():
            raise ValueError("incomplete date")
        dates = pd.DatetimeIndex(pd.to_datetime(df.pop("date"), format="ISO8601"))
    except (TypeError, ValueError, OverflowError) as exc:
        raise EvidenceError(f"{path.name}: unreadable columns or dates") from exc
    if dates.hasnans or dates.tz is not None or not dates.equals(dates.normalize()):
        raise EvidenceError(f"{path.name}: invalid session date")
    if not dates.is_unique:
        day = dates[dates.duplicated()][0].date()
        raise EvidenceError(f"{path.name}: duplicate date {day}")
    if not dates.is_monotonic_increasing:
        raise EvidenceError(f"{path.name}: dates out of order")
    df.index = dates
    if "pos" in df:
        if not df["pos"].str.fullmatch(POSITION_PATTERN, na=False).all():
            raise EvidenceError(f"{path.name}: invalid or non-finite pos")
        df["pos"] = df["pos"].astype(float)
    if "net" in df and len(df):
        if df["net"].dtype.kind not in "iuf" or not np.isfinite(df["net"]).all():
            raise EvidenceError(f"{path.name}: invalid or non-finite net")
    return df


def _pos_frames(record_dir: Path, symbols: list[str]) -> dict[str, pd.DataFrame]:
    frames = {}
    for sym in symbols:
        path = record_dir / f"pos_{sym}.csv"
        df = dated_frame(path, ["pos", "status"])
        if df.empty or not df["status"].isin(["ok", "legacy", "failed"]).all():
            raise EvidenceError(f"{path.name}: empty or unknown decision status")
        frames[sym] = df
    return frames


def date_detail(record_dir: Path, run: dict, returns: pd.Series, *,
                data_dir: Path | None = None, agent: bool = True,
                strict: bool = False) -> dict:
    """Candidate dates and the dates that could still contribute before judgment."""
    symbols = run.get("symbols")
    if symbols is None and not strict:
        symbols = sorted(p.stem[4:] for p in record_dir.glob("pos_*.csv"))
    if not isinstance(symbols, list) or not all(
        isinstance(s, str) and re.fullmatch(r"[A-Z][A-Z0-9.-]{0,14}", s) for s in symbols
    ) or len(set(symbols)) != len(symbols):
        raise EvidenceError("run.json: invalid symbols")
    frames = _pos_frames(record_dir, symbols) if agent else {}
    all_dates = set().union(*(set(df.index) for df in frames.values()))
    first_ret = returns.index.min() if len(returns) else None
    last_ret = returns.index.max() if len(returns) else None
    start_raw = run.get("start", first_ret)
    if "start" not in run and first_ret is None and agent:
        # Older dashboard snapshots can lack run.json and scored returns.
        # The legacy seed is outside the candidate window in that case.
        starts = [df.index[df["status"] != "legacy"].min() for df in frames.values()]
        start_raw = min((d for d in starts if pd.notna(d)), default=None)
        if start_raw is None:
            all_dates = set()
    bar_paths = {sym: data_dir / f"{sym}.csv" for sym in symbols} \
        if data_dir is not None else {}
    from_bars = bool(bar_paths) and all(path.is_file() for path in bar_paths.values())
    start = pd.Timestamp(start_raw) if start_raw and not pd.isna(start_raw) else None
    last_pos = max(all_dates, default=None) if agent else last_ret
    bar_dates = {}
    if strict or from_bars:
        for sym, path in bar_paths.items():
            bars = dated_frame(path, []).index
            # forward._net_series requires each leg's entry and following bar.
            if strict and (not len(bars) or not returns.index.isin(bars[:-1]).all()):
                raise EvidenceError(f"{path.name}: missing entry or next bar for scored return")
            if strict and not valid_sessions(bars):
                raise EvidenceError(f"{path.name}: non-session price date")
            bar_dates[sym] = bars
    candidate_dates = set().union(*bar_dates.values()) if from_bars else all_dates
    candidates = {d for d in candidate_dates
                  if last_pos is not None and d <= last_pos
                  and (start is None or d >= start)}
    sorted_candidates = sorted(candidates)
    cand_rank = {d: i for i, d in enumerate(sorted_candidates)}

    excluded: set = set()
    permanent: set = set()
    # An absent prefix is ambiguous. Unlike an interior gap it has no
    # position anchor and cannot be inferred to be an undecided day.
    for sym, bars in bar_dates.items():
        if agent and len(bars):
            anchor = frames[sym].index.min()
            if any(d < anchor and d in bars for d in candidates):
                raise EvidenceError(f"pos_{sym}.csv: eligible bar before first position")
            if strict and not frames[sym].index[frames[sym].index >= start].isin(bars).all():
                raise EvidenceError(f"pos_{sym}.csv: position outside price calendar")
    for sym, df in frames.items():
        idx = df.index
        status = df["status"]
        if from_bars:
            bars = bar_dates[sym]
            idx = bars[(bars >= idx.min()) & (bars <= last_pos)]
            missing = ~idx.isin(df.index)
            status = status.reindex(idx)
            unsettled = (status == "failed").to_numpy() | missing
        else:
            unsettled = (status == "failed").to_numpy()
        excluded |= set(idx[(status != "ok").to_numpy()])
        # RETRY_BOUND limits each tick. Older failures can return to the
        # queue as newer ones heal, and skipped dates remain undecided.
        permanent |= set(idx[(status != "ok").to_numpy() & ~unsettled])
        succ_locs = unsettled.nonzero()[0] + 1
        succ_locs = succ_locs[succ_locs < len(idx)]
        if len(succ_locs):
            excluded |= set(idx.take(succ_locs))
        if from_bars:
            continue
        # Cap-skipped dates: forward.py omits them from pos_<SYM>.csv entirely,
        # so a candidate date inside this symbol's pos range but absent from
        # its index was skipped; its successor is held out too.
        pos_dates = set(idx)
        lo, hi = idx.min(), last_pos
        skipped = [d for d in sorted_candidates
                   if lo <= d <= hi and d not in pos_dates]
        excluded |= set(skipped)
        for d in skipped:
            j = cand_rank[d] + 1
            if j < len(sorted_candidates):
                excluded.add(sorted_candidates[j])
    excluded &= candidates
    # Forward's append filter can fill interior gaps and the tail, while
    # preserving the first recorded day as the start of the live record.
    scored = set(returns.index)
    reachable = ({d for d in candidates - permanent - scored if d > first_ret}
                 if first_ret is not None else set())
    missing = (sum(start <= d <= last_ret for d in all_dates - scored)
               if last_ret is not None and start is not None else None)
    return {"num": len(excluded), "den": len(candidates), "dates": sorted(excluded),
            "candidates": candidates, "permanent": excluded & permanent,
            "reachable": reachable, "last_pos": last_pos, "from_bars": from_bars,
            "missing_from_returns": missing}


def sessions_left(detail: dict | None, returns: pd.Series, judge_date: date) -> int:
    """Count weekdays after the candidate window, including market holidays."""
    last = detail["last_pos"] if detail else None
    if last is None and len(returns):
        last = returns.index.max()
    return len(pd.bdate_range(last + pd.Timedelta(days=1), judge_date)) if last is not None else 0


def locked(criterion_key: str, *, max_drawdown: float | None = None,
           days: int = 0, required_days: int = 0, excluded: int = 0,
           candidate: int = 0, remaining_bdays: int = 0,
           drawdown_tolerance: float = DRAWDOWN_TOLERANCE) -> bool:
    """Day-count limits assume an on-time run. Only drawdown is irreversible."""
    if criterion_key == "maxdd":
        # Compound returns can land slightly below the exact boundary.
        return (max_drawdown is not None
                and max_drawdown < MAX_DRAWDOWN - drawdown_tolerance)
    if criterion_key == "days":
        return days + remaining_bdays < required_days
    if criterion_key == "excluded":
        possible = candidate + remaining_bdays
        return possible > 0 and excluded >= EXCLUDED_LIMIT * possible
    return False
