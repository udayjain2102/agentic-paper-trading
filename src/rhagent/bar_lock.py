"""Irreversible failures under the forward paper-trading bar."""

from datetime import date
from pathlib import Path

import pandas as pd

MAX_DRAWDOWN = -0.03
EXCLUDED_LIMIT = 0.10


def _pos_frames(record_dir: Path) -> dict[str, pd.DataFrame]:
    frames = {}
    for path in sorted(record_dir.glob("pos_*.csv")):
        df = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
        if len(df):
            frames[path.stem.removeprefix("pos_")] = df
    return frames


def date_detail(record_dir: Path, run: dict, returns: pd.Series, *,
                data_dir: Path | None = None, agent: bool = True) -> dict:
    """Candidate dates and the dates that could still contribute before judgment."""
    frames = _pos_frames(record_dir) if agent else {}
    all_dates = set().union(*(set(df.index) for df in frames.values()))
    first_ret = returns.index.min() if len(returns) else None
    last_ret = returns.index.max() if len(returns) else None
    start_raw = run.get("start", first_ret)
    if "start" not in run and first_ret is None and agent:
        # Older dashboard snapshots can lack run.json and scored returns.
        # The legacy seed is outside the candidate window in that case.
        starts = [df.index[df["status"].fillna("legacy") != "legacy"].min()
                  for df in frames.values() if "status" in df]
        start_raw = min((d for d in starts if pd.notna(d)), default=None)
        if start_raw is None:
            all_dates = set()
    symbols = run.get("symbols", frames)
    bar_paths = {sym: data_dir / f"{sym}.csv" for sym in symbols
                 if Path(sym).name == sym} \
        if data_dir is not None else {}
    from_bars = bool(bar_paths) and all(path.is_file() for path in bar_paths.values())
    start = pd.Timestamp(start_raw) if start_raw and not pd.isna(start_raw) else None
    last_pos = max(all_dates, default=None) if agent else last_ret
    bar_dates = {
        sym: pd.DatetimeIndex(pd.read_csv(path, usecols=["date"],
                                          parse_dates=["date"])["date"])
        .unique().sort_values()
        for sym, path in bar_paths.items()
    } if from_bars else {}
    candidate_dates = set().union(*bar_dates.values()) if from_bars else all_dates
    candidates = {d for d in candidate_dates
                  if last_pos is not None and d <= last_pos
                  and (start is None or d >= start)}
    sorted_candidates = sorted(candidates)
    cand_rank = {d: i for i, d in enumerate(sorted_candidates)}

    excluded: set = set()
    permanent: set = set()
    # A missing position before a symbol's anchor will be seeded as legacy.
    for sym, bars in bar_dates.items():
        if agent and len(bars):
            anchor = frames[sym].index.min() if sym in frames else bars[-1]
            permanent.update(d for d in candidates if d < anchor and d in bars)
    for sym, df in frames.items():
        idx = df.index
        status = df["status"] if "status" in df.columns else \
            pd.Series("legacy", index=idx)
        if from_bars:
            if sym not in bar_dates:
                continue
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
           drawdown_tolerance: float = 1e-9) -> bool:
    """Check whether a criterion is impossible to meet even with every remaining weekday."""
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
