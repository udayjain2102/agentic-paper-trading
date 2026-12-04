"""Render the forward paper-trade record into a single self-contained HTML page.

Public by default: the embedded page contains ONLY allowlisted aggregates
computed from journal/forward/*/returns.csv, pos_*.csv, run.json, the price
cache, bars.yaml and experiments/results.jsonl. It never reads
journal/agent_memory.md, decisions.jsonl, paper_orders.jsonl or
paper_account.json -- those feed the --private Tickets tab only, which is
never built by CI.

    python scripts/make_dashboard.py --out site/index.html           # public
    python scripts/make_dashboard.py --private --out .tmp/private.html

Every section degrades to an empty/unknown state on missing or corrupt
input; a build must never raise.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import webbrowser
from datetime import date
from html import escape
from pathlib import Path

import pandas as pd
import yaml

# src-layout: make the rhagent package importable when run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rhagent.bar_lock import EXCLUDED_LIMIT, MAX_DRAWDOWN, locked  # noqa: E402
from rhagent.evaluate_robust import bootstrap_sharpe_ci  # noqa: E402
from rhagent.memory import archive_path, read_memory  # noqa: E402

REPO = Path(__file__).resolve().parents[1]

_ACTIONS_URL = ("https://github.com/udayjain2102/agentic-paper-trading/"
                "actions/workflows/daily-paper-run.yml")

# Narrow tolerance for threshold/tie checks: compounded floats land a few ulp
# off exact boundaries (e.g. -3.00% computing as -0.030000000000000027), which
# must not flip a verdict.
_EPS = 1e-9

# The bar, written down (README, 2026-09-03). Judge dates and day counts are
# transcribed from that section; the criteria themselves are evaluated in code
# below, never hardcoded. mean_reversion is the pinned continuity record: it
# has no bar and no judgment.
RECORDS = [
    {"id": "mean_reversion_real", "label": "Mean-reversion rule (realistic costs)",
     "basis": "7 bp cost · next-open fill",
     "note": "Pays 0.07% per trade and trades at the next morning’s opening price.",
     "judge": date(2027, 2, 2), "required_days": 110},
    {"id": "agent", "label": "AI agent",
     "basis": "config cost · config fill",
     "note": "A language model picks long, short or flat for each stock on a fixed list every day.",
     "judge": date(2027, 2, 2), "required_days": 90},
    {"id": "agent_ctx", "label": "AI agent with market summary",
     "basis": "config cost · config fill",
     "note": "The same agent also sees how the S&P 500 moved, how widely stocks rose or fell, "
             "and which stocks have been trending most strongly.",
     "judge": date(2027, 3, 2), "required_days": 90},
    {"id": "mean_reversion", "label": "Mean-reversion rule (old flattering fills, not judged)",
     "basis": "1 bp cost · close fill",
     "note": "Pays 0.01% per trade and uses the same day’s closing price.",
     "judge": None, "required_days": None},
]

# Head-to-head pairs from the bar: (challenger, reference). agent_ctx is also
# compared against the control agent (criterion 4).
SHARED_PAIRS = [("agent", "mean_reversion_real"),
                ("agent_ctx", "mean_reversion_real"),
                ("agent_ctx", "agent")]

STAGES = ["idea", "spec", "backtest", "forward", "judged", "retired"]
AGENT_RECORDS = ("agent", "agent_ctx")
_TICKET_LIMIT = 30
_COST_FALLBACK_BPS = 7.0


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def _rows_jsonl(path: Path) -> list[dict]:
    """Parse a jsonl file line-by-line; bad lines and missing files yield []."""
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        if isinstance(obj, dict):   # skip nulls, arrays and scalars
            out.append(obj)
    return out


def _pct(x: float | None, dp: int = 2) -> str:
    return "—" if x is None else f"{x * 100:+.{dp}f}%"


def _esc(x) -> str:
    return escape(str(x))


def _bdays_between(start: date, end: date) -> int:
    """Weekday sessions d with start < d <= end (0 when end <= start)."""
    if end <= start:
        return 0
    return len(pd.bdate_range(pd.Timestamp(start) + pd.Timedelta(days=1),
                              pd.Timestamp(end)))


# ---------------------------------------------------------------------------
# record statistics (the judged numbers)
# ---------------------------------------------------------------------------

def _load_returns(eval_dir: Path) -> pd.Series:
    path = eval_dir / "returns.csv"
    if not path.exists():
        return pd.Series(dtype=float)
    try:
        df = pd.read_csv(path)
        if "date" not in df or "net" not in df or not len(df):
            return pd.Series(dtype=float)
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["net"] = pd.to_numeric(df["net"], errors="coerce")
        df = df.dropna(subset=["date", "net"])
        df = df[df["net"].map(math.isfinite)]
        if not len(df):
            return pd.Series(dtype=float)
        return df.set_index("date")["net"].astype(float).sort_index()
    except Exception:  # noqa: BLE001
        return pd.Series(dtype=float)


def _cum(net: pd.Series) -> float | None:
    if not len(net):
        return None
    return float((1 + net).prod() - 1)


def _max_drawdown(net: pd.Series) -> tuple[float | None, str | None]:
    eq = (1 + net).cumprod()
    dd = (eq / eq.cummax() - 1).dropna()
    if dd.empty:
        return None, None
    return float(dd.min()), dd.idxmin().date().isoformat()


def _record_stats(eval_dir: Path) -> dict:
    net = _load_returns(eval_dir)
    ci = bootstrap_sharpe_ci(net) if len(net) else (None, None)
    dd, trough = _max_drawdown(net)
    return {"net": net, "days": int(len(net)),
            "start": str(net.index[0].date()) if len(net) else None,
            "end": str(net.index[-1].date()) if len(net) else None,
            "totalReturn": _cum(net), "maxDrawdown": dd, "drawdownTrough": trough,
            "sharpeCi": [ci[0], ci[1]] if ci[0] is not None else None}


def _shared(a: pd.Series, b: pd.Series) -> dict:
    """Compounded cumulative return of each series on the intersection of dates."""
    if not len(a) or not len(b):
        return {"days": 0, "a": None, "b": None}
    both = pd.concat({"a": a, "b": b}, axis=1, sort=False).dropna()
    return {"days": int(len(both)),
            "a": _cum(both["a"]) if len(both) else None,
            "b": _cum(both["b"]) if len(both) else None}


def _excluded_rate(eval_dir: Path) -> dict | None:
    """Share of candidate days the forward scorer held out of the net series.

    Mirrors rhagent.forward's exclusion + successor rules, computed from the
    pos_*.csv files alone:
      * window: [first day any symbol has a non-legacy row,
                 last potentially scorable session -- the newest non-legacy
                 pos row, so trailing failures after the last scored day
                 still count]. The seeded/legacy prefix is not candidate.
      * candidate day: a session in the window where at least one symbol has
                 a non-legacy row. (Blank status cells read as 'legacy'; blank
                 pos cells are undecided dates, i.e. pending.)
      * excluded day: a candidate day where ANY symbol's status is not 'ok'
                 (the scorer drops a day when any leg's verdict is missing),
                 OR the day is the successor of a pending date -- pending =
                 status 'failed' or a missing pos -- on that symbol's own row
                 index. The scorer holds the session after a failure out too,
                 because its P&L is computed against a position the retry will
                 change. A skipped date leaves no row, so the successor is
                 approximated as the next row date on that symbol's file.
    Returns counts, the exclusion rate, and the last pos date, or None when
    there are no candidate days.
    """
    frames = []
    lo = hi = None
    for f in sorted(eval_dir.glob("pos_*.csv")):
        try:
            df = pd.read_csv(f, parse_dates=["date"])
        except Exception:  # noqa: BLE001
            continue
        if "status" not in df:
            df["status"] = "legacy"
        df["status"] = df["status"].fillna("legacy")
        df["pos"] = (pd.to_numeric(df["pos"], errors="coerce")
                     if "pos" in df else float("nan"))
        frames.append(df)
        nl = df.loc[df["status"] != "legacy", "date"]
        if len(nl):
            lo = nl.min() if lo is None else min(lo, nl.min())
            hi = nl.max() if hi is None else max(hi, nl.max())
    if lo is None:
        return None
    per_date: dict = {}
    successors = set()
    for df in frames:
        df = df[(df["date"] >= lo) & (df["date"] <= hi)]
        pending = sorted(set(df.loc[(df["status"] == "failed")
                                    | df["pos"].isna(), "date"]))
        own_dates = sorted(set(df["date"]))
        for p in pending:  # next session on THIS symbol's own index
            later = [d for d in own_dates if d > p]
            if later:
                successors.add(later[0])
        for d, st in zip(df["date"], df["status"]):
            per_date.setdefault(d, []).append(st)
    cand = {d for d, sts in per_date.items() if any(s != "legacy" for s in sts)}
    if not cand:
        return None
    excluded = {d for d in cand
                if d in successors or any(s != "ok" for s in per_date[d])}
    return {"candidate": len(cand), "excluded": len(excluded),
            "rate": len(excluded) / len(cand), "lastPos": hi.date().isoformat()}


def _drawdown_reason(dd: float, trough: str) -> str:
    return f"fell {abs(dd):.2%} from its peak on {trough}, beyond the {abs(MAX_DRAWDOWN):.0%} limit"


def _criteria(spec: dict, stats: dict, excluded, shared_map) -> list[dict]:
    """The bar's provisional checks and any irreversible failures."""
    rid = spec["id"]
    out = []

    def chip(key, label, value, ok, *, reason="", title=""):
        out.append({"key": key, "label": label, "value": value, "ok": ok,
                    "locked": bool(reason), "reason": reason, "title": title})

    if not len(stats["net"]):
        return out
    days, ret, dd = stats["days"], stats["totalReturn"], stats["maxDrawdown"]
    remaining = (_bdays_between(date.fromisoformat(stats["end"]), spec["judge"])
                 if spec["judge"] else 0)
    required = spec["required_days"]
    if required:
        days_locked = locked("days", days=days, required_days=required,
                             remaining_bdays=remaining)
        chip("days", f"At least {required} scored days", f"{days}", days >= required,
             reason=f"can reach only {days + remaining} of {required} scored days"
             if days_locked else "")
    if rid == "mean_reversion_real":
        chip("cum", "Gain after trading costs", _pct(ret),
             ret is not None and ret > _EPS)
        ci = stats["sharpeCi"]
        chip("sharpeCi", "Evidence of gains after accounting for risk",
             f"[{ci[0]:.2f}, {ci[1]:.2f}]" if ci else "—", ci[0] > _EPS if ci else None,
             title="The lower end of the bootstrap 95% confidence interval for Sharpe must be above zero.")
        dd_locked = locked("maxdd", max_drawdown=dd)
        chip("maxdd", f"Biggest fall from a peak: {abs(MAX_DRAWDOWN):.0%} limit", _pct(dd),
             None if dd is None else not dd_locked,
             reason=_drawdown_reason(dd, stats["drawdownTrough"]) if dd_locked else "")
    else:
        chip("cum", "Return after trading costs", _pct(ret), None)
        chip("maxdd", "Biggest fall from a peak", _pct(dd), None)
    if rid in AGENT_RECORDS:
        ex = excluded or {}
        ex_remaining = (_bdays_between(date.fromisoformat(ex["lastPos"]), spec["judge"])
                        if ex and spec["judge"] else 0)
        ex_locked = ex and locked("excluded", excluded=ex["excluded"],
                                  candidate=ex["candidate"], remaining_bdays=ex_remaining)
        chip("excluded", f"Fewer than {EXCLUDED_LIMIT:.0%} of days skipped",
             (f"{ex['rate'] * 100:.1f}% ({ex['excluded']}/{ex['candidate']})"
              if ex else "—"),
             (ex["rate"] < EXCLUDED_LIMIT - _EPS) if ex else None,
             reason=f"at least {EXCLUDED_LIMIT:.0%} of days will still be skipped"
             if ex_locked else "")
        ref = shared_map.get((rid, "mean_reversion_real"))
        if ref and ref["days"]:
            chip("sharedRule", "Match or beat the mean-reversion rule on shared days",
                 f"{_pct(ref['a'])} vs {_pct(ref['b'])} ({ref['days']}d)",
                 (ref["a"] >= ref["b"] - _EPS)
                 if ref["a"] is not None and ref["b"] is not None else None)
        if rid == "agent_ctx":
            ref2 = shared_map.get(("agent_ctx", "agent"))
            if ref2 and ref2["days"]:
                chip("sharedAgent", "Beat the AI agent on shared days",
                     f"{_pct(ref2['a'])} vs {_pct(ref2['b'])} ({ref2['days']}d)",
                     (ref2["a"] > ref2["b"] + _EPS)
                     if ref2["a"] is not None and ref2["b"] is not None else None)
    return out


# ---------------------------------------------------------------------------
# staleness, pipeline, ledger, activity
# ---------------------------------------------------------------------------

def _data_through(data_dir: Path) -> date | None:
    """Latest bar date anywhere in the price cache."""
    best = None
    if not data_dir.is_dir():
        return None
    for f in sorted(data_dir.glob("*.csv")):
        try:
            d = pd.read_csv(f, usecols=["date"], parse_dates=["date"])["date"].max()
        except Exception:  # noqa: BLE001
            continue
        if pd.notna(d) and (best is None or d > best):
            best = d
    return best.date() if best is not None else None


def _load_bars_yaml(path: Path) -> list[dict]:
    """bars.yaml is hand-edited and dashboard-read-only. Missing/invalid -> []."""
    if not path.exists():
        return []
    try:
        data = yaml.safe_load(path.read_text()) or {}
    except Exception:  # noqa: BLE001
        return []
    entries = data.get("entries", data) if isinstance(data, dict) else data
    if not isinstance(entries, list):
        return []
    out = []
    for e in entries:
        if isinstance(e, dict) and e.get("id"):
            raw = e.get("spec")
            if raw is None:
                spec = None
            elif isinstance(raw, str) and raw.strip():
                spec = raw.strip()
            else:
                # spec present but not a nonempty string (a YAML list, a
                # number, ...): render it as an unknown spec, never join it
                # into a path.
                spec = "(invalid spec value)"
            evidence = e.get("evidence")
            out.append({"id": str(e["id"]),
                        "stage": str(e.get("stage", "idea")),
                        "spec": spec or None,
                        "judge_date": e.get("judge_date"),
                        "bar": e.get("bar"),
                        "evidence": [str(x) for x in evidence]
                        if isinstance(evidence, list) else []})
    return out


def _ledger(path: Path) -> dict:
    """Aggregates only: how many experiment runs, how many CI-lo > 0."""
    rows = _rows_jsonl(path)
    pos = sum(1 for r in rows
              if isinstance(r.get("sharpe_ci_lo"), (int, float)) and r["sharpe_ci_lo"] > 0)
    return {"runs": len(rows), "ciPositive": pos}


def _activity(records: list, data_through: date | None, today: date) -> list:
    ev = []
    for r in records:
        st = r["stats"]
        if st["start"]:
            ev.append({"date": st["start"],
                       "event": f"{r['label']}: first scored day"})
        if st["end"]:
            tail = (f" · {st['days']}/{r['required_days']} toward the bar"
                    if r["required_days"] else f" · {st['days']} scored days")
            ev.append({"date": st["end"],
                       "event": f"{r['label']}: latest scored day{tail}"})
        if r["judge"]:
            ev.append({"date": r["judge"].isoformat(),
                       "event": f"{r['label']}: judgment due"})
    if data_through:
        ev.append({"date": data_through.isoformat(),
                   "event": f"price cache through {data_through.isoformat()}"})
    ev.sort(key=lambda e: e["date"], reverse=True)
    return ev[:10]


# ---------------------------------------------------------------------------
# private: decision tickets, order tickets, memory
# ---------------------------------------------------------------------------

def _ticket_side(f: float, t: float) -> str:
    """Classify a position move. pos values are targets in {-1, 0, +1}."""
    if f == 0 and t > 0:
        return "BUY"
    if f == 0 and t < 0:
        return "SHORT"
    if f > 0 and t == 0:
        return "SELL"
    if f < 0 and t == 0:
        return "COVER"
    if f * t < 0:
        return "REVERSE"
    return "ADJUST"  # same-sign resize, e.g. +1 -> +0.5


def _pos_label(v: float) -> str:
    return "flat" if v == 0 else f"{v:+g}"


def _decision_index(eval_dir: Path) -> dict:
    """(date, symbol) -> the LATEST decisions.jsonl row's fields + attempt count.

    The latest row wins as a unit: a retry's ok row carrying reason:null must
    not inherit the failed attempt's reason. attempts counts every row seen
    for the pair. Fields the log does not carry (inputs seen, model name)
    stay absent and render as '—' on the ticket; nothing is invented.
    """
    idx: dict = {}
    for r in _rows_jsonl(eval_dir / "decisions.jsonl"):
        key = (str(r.get("date")), str(r.get("symbol")))
        idx[key] = {"reason": r.get("reason"), "status": r.get("status"),
                    "model": r.get("model"), "inputs": r.get("inputs"),
                    "attempts": idx.get(key, {}).get("attempts", 0) + 1}
    return idx


def _finite(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _symbol_bars(data_dir: Path, sym: str, cache: dict) -> pd.DataFrame | None:
    if sym in cache:
        return cache[sym]
    path = data_dir / f"{sym}.csv"
    df = None
    if path.exists():
        try:
            df = pd.read_csv(path, parse_dates=["date"]).sort_values("date")
        except Exception:  # noqa: BLE001
            df = None
    cache[sym] = df
    return df


def _fill_mark(bars: pd.DataFrame | None, decision: str,
               fill_mode: str = "next_open"):
    """(fill_date, fill_px, mark_date, mark_px), each independently '—'.

    Fill follows the record's run.json fill_mode: 'close' fills at the
    decision date's own close (fill date = the decision date); 'next_open'
    (the default when run.json is missing or unreadable) fills at the next
    session's open -- absent when no later bar exists. Mark = the latest
    cached close, derived independently so a decision on the newest cached
    date still shows that day's close.
    """
    fill_date = fill_px = mark_date = mark_px = None
    if bars is not None and len(bars) and "date" in bars:
        d = pd.Timestamp(decision)
        if fill_mode == "close":
            same = bars[bars["date"] == d]
            if len(same):
                row = same.iloc[0]
                fill_date = str(row["date"].date())
                fill_px = _finite(row["close"]) if "close" in bars else None
        else:
            after = bars[bars["date"] > d]
            if len(after):
                row = after.iloc[0]
                fill_date = str(row["date"].date())
                fill_px = _finite(row["open"]) if "open" in bars else None
        last = bars.iloc[-1]
        mark_date = str(last["date"].date())
        mark_px = _finite(last["close"]) if "close" in bars else None
    return fill_date, fill_px, mark_date, mark_px


def _sessions_held(bars: pd.DataFrame | None, start: str | None,
                   end: str | None, *, closed: bool) -> int | None:
    """Sessions a position was exposed: bar dates in [start, end) once closed
    (a position filled at the open of `start` and exited at the open of `end`
    saw the sessions start..end-1), [start, end] while still open."""
    if bars is None or not len(bars) or not start or not end:
        return None
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    if closed:
        return int(((bars["date"] >= s) & (bars["date"] < e)).sum())
    return int(((bars["date"] >= s) & (bars["date"] <= e)).sum())


def _ticket(rid: str, sym: str, side: str, move: str, d: str,
            fill_date, fill_px, mark_date, mark_px, cost_bps: float,
            basis: str, net, held, dec: dict, last_scored) -> dict:
    return {"rid": rid, "sym": sym, "side": side, "date": d,
            "move": move, "fillDate": fill_date, "fill": fill_px,
            "markDate": mark_date, "mark": mark_px, "costBps": cost_bps,
            "basis": basis,
            "net": net, "held": held,
            "reason": dec.get("reason"), "status": dec.get("status"),
            "attempts": dec.get("attempts") or None,
            "model": dec.get("model"), "inputs": dec.get("inputs"),
            "notScored": last_scored is None or d > last_scored,
            "evidence": [f"journal/forward/{rid}/pos_{sym}.csv",
                         f"journal/forward/{rid}/decisions.jsonl",
                         f"journal/forward/{rid}/returns.csv"]}


def _decision_tickets(journal: Path, data_dir: Path) -> list[dict]:
    """Tickets for position changes on ok rows of agent pos_*.csv files.

    Moves are derived against the last RECORDED target (any status -- a
    +1,legacy row followed by 0,ok is a real SELL whose entry price is simply
    unknown). Blank pos cells are skipped without touching the prior target.
    A reversal emits two tickets: the closing leg (realized at the exit
    fill, both fees) and the opening leg (unrealized at the latest close,
    finalized retroactively if the position later closes -- an entry ticket
    never keeps accruing after its exit). Fills follow the record's
    run.json fill_mode ('close' fills at the decision date's own close,
    'next_open' at the next session's open; missing run.json -> next_open).
    Newest first, capped.
    """
    forward_dir = journal / "forward"
    bars_cache: dict = {}
    tickets: list[dict] = []
    for rid in AGENT_RECORDS:
        eval_dir = forward_dir / rid
        if not eval_dir.is_dir():
            continue
        last_scored = _record_stats(eval_dir)["end"]
        cost_bps = _COST_FALLBACK_BPS
        fill_mode = "next_open"
        run_json = eval_dir / "run.json"
        if run_json.exists():
            try:
                run = json.loads(run_json.read_text())
                cost_bps = float(run.get("cost_bps", _COST_FALLBACK_BPS))
                # the record's fill basis: 'close' fills at the decision
                # date's own close; anything else/absent is next_open.
                if run.get("fill_mode") == "close":
                    fill_mode = "close"
            except Exception:  # noqa: BLE001
                pass
        basis = "close" if fill_mode == "close" else "next open"
        cost = cost_bps / 1e4
        dec = _decision_index(eval_dir)
        for f in sorted(eval_dir.glob("pos_*.csv")):
            sym = f.stem[len("pos_"):]
            try:
                df = pd.read_csv(f).sort_values("date")
            except Exception:  # noqa: BLE001
                continue
            if "status" not in df:
                df["status"] = "legacy"
            prev, open_leg = None, None
            for row in df.itertuples():
                to = _finite(getattr(row, "pos", None))
                if to is None:
                    continue          # unknown target: skip, keep prior
                d = str(row.date)[:10]
                frm = prev if prev is not None else 0.0
                status = row.status if isinstance(row.status, str) else "legacy"
                if status == "ok" and to != frm:
                    bars = _symbol_bars(data_dir, sym, bars_cache)
                    fill_date, fill_px, mark_date, mark_px = _fill_mark(
                        bars, d, fill_mode)
                    dj = dec.get((d, sym), {})
                    closing = frm != 0 and (to == 0 or (to > 0) != (frm > 0))
                    opening = to != 0 and (frm == 0 or (to > 0) != (frm > 0))
                    if closing:
                        realized = held = None
                        if open_leg is not None:
                            if open_leg["fill"] and fill_px:
                                realized = open_leg["dir"] * (
                                    fill_px / open_leg["fill"] - 1) - 2 * cost
                            held = _sessions_held(bars, open_leg["fill_date"],
                                                  fill_date, closed=True)
                            if open_leg["ticket"] is not None:
                                # the trade is closed: finalize the entry
                                # ticket's net/held instead of letting it
                                # accrue against later marks.
                                open_leg["ticket"]["net"] = realized
                                open_leg["ticket"]["held"] = held
                        tickets.append(_ticket(
                            rid, sym,
                            "SELL" if frm > 0 else "COVER",
                            f"{_pos_label(frm)} → flat", d,
                            fill_date, fill_px, mark_date, mark_px,
                            cost_bps, basis, realized, held, dj, last_scored))
                    if opening:
                        unreal = held_new = None
                        if fill_px and mark_px:
                            unreal = ((1 if to > 0 else -1)
                                      * (mark_px / fill_px - 1) - cost)
                        held_new = _sessions_held(bars, fill_date, mark_date,
                                                  closed=False)
                        t = _ticket(
                            rid, sym,
                            "BUY" if to > 0 else "SHORT",
                            f"flat → {_pos_label(to)}", d,
                            fill_date, fill_px, mark_date, mark_px,
                            cost_bps, basis, unreal, held_new, dj, last_scored)
                        tickets.append(t)
                        open_leg = {"dir": 1 if to > 0 else -1, "fill": fill_px,
                                    "fill_date": fill_date, "ticket": t}
                    elif to == 0:
                        open_leg = None
                    # same-sign resize (ADJUST): the leg continues unchanged
                prev = to
    tickets.sort(key=lambda t: t["date"], reverse=True)
    return tickets[:_TICKET_LIMIT]


def _order_tickets(journal: Path) -> list[dict]:
    out = []
    for r in _rows_jsonl(journal / "paper_orders.jsonl"):
        ev = r.get("event")
        if ev == "order_placed":
            status = str(r.get("status") or "filled").upper()
        elif ev == "order_rejected":
            status = "REJECTED"
        else:
            continue
        out.append({"ts": str(r.get("ts", "")), "sym": r.get("symbol"),
                    "side": r.get("side"), "amount": r.get("notional_usd"),
                    "status": status, "reason": r.get("reason")})
    out.sort(key=lambda t: t["ts"], reverse=True)
    return out[:_TICKET_LIMIT]


def _memory(journal: Path) -> dict:
    mem_path = journal / "agent_memory.md"
    arch = archive_path(mem_path)
    text = read_memory(mem_path)
    lines = text.strip().splitlines()
    return {"date": lines[0][3:].strip() if lines else None,
            "bullets": [ln.lstrip("-*• ").strip() for ln in lines[1:] if ln.strip()],
            "legacy": not arch.exists(),
            "archiveEntries": arch.read_text().count("\n## ") if arch.exists() else 0}


# ---------------------------------------------------------------------------
# payload assembly -- the public allowlist lives here
# ---------------------------------------------------------------------------

def _empty_stats() -> dict:
    return {"net": pd.Series(dtype=float), "days": 0, "start": None, "end": None,
            "totalReturn": None, "maxDrawdown": None, "drawdownTrough": None,
            "sharpeCi": None}


def _plain_date(day: date, today: date) -> str:
    return f"{day:%B} {day.day}" + (f", {day.year}" if day.year != today.year else "")


def _gain_loss(ret: float) -> str:
    if abs(ret) < 0.00005:
        return "broke even"
    return f"{'gained' if ret > 0 else 'lost'} {abs(ret):.2%}"


def _overview_answer(records: list, shared_map: dict, today: date) -> str:
    by_id = {r["id"]: r for r in records}
    rule = by_id["mean_reversion_real"]
    st = rule["stats"]
    if rule["locked"]:
        failures = {c["key"]: c["reason"] for c in rule["criteria"] if c["locked"]}
        if "maxdd" in failures:
            trough = _plain_date(date.fromisoformat(st["drawdownTrough"]), today)
            reason = "it " + _drawdown_reason(st["maxDrawdown"], trough)
        else:
            reason = "it " + failures["days"]
        answer = f"The mean-reversion rule can no longer pass because {reason}. Real money stays off the table."
    else:
        answer = f"No verdict yet. The rule is judged on {_plain_date(rule['judge'], today)}"
        ret = st["totalReturn"]
        answer += (f" and so far it {_gain_loss(ret)} after costs." if ret is not None
                   else ". The rule has no scored days yet.")
    shared = shared_map[("agent", "mean_reversion_real")]
    if shared["days"]:
        days = shared["days"]
        window = "On the one day both ran" if days == 1 else f"Over the {days} days both ran"
        answer += (f" {window}, the AI agent {_gain_loss(shared['a'])}"
                   f" and the rule {_gain_loss(shared['b'])}.")
    if by_id["agent_ctx"]["locked"]:
        answer += " The AI agent with market summary can no longer pass."
    return answer


def _spy_comparison(data_dir: Path, stats: dict) -> str:
    if not stats["start"] or stats["totalReturn"] is None:
        return ""
    bars = _symbol_bars(data_dir, "SPY", {})
    if bars is None or "close" not in bars:
        return ""
    closes = bars.set_index("date")["close"]
    start, end = pd.Timestamp(stats["start"]), pd.Timestamp(stats["end"])
    prior = closes[closes.index < start]
    base = _finite(prior.iloc[-1] if len(prior) else closes.get(start))
    last = _finite(closes.get(end))
    if base is None or base <= 0 or last is None or last <= 0:
        return ""
    return (f"Over the rule’s full scored window, the rule {_gain_loss(stats['totalReturn'])} after costs"
            f" and S&P 500 buy-and-hold {_gain_loss(last / base - 1)}.")


def _build(journal: Path, data_dir: Path, bars_path: Path, ledger_path: Path,
           today: date) -> dict:
    forward_dir = journal / "forward"
    problems: list[str] = []

    def safe(key, fn, empty):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 -- reporting must never raise
            problems.append(f"{key}: {type(e).__name__}: {e}")
            return empty

    # --- judged records ---
    stats_map, excluded_map = {}, {}
    for spec in RECORDS:
        rid = spec["id"]
        st = safe(f"record:{rid}", lambda s=spec: _record_stats(
            forward_dir / s["id"]), _empty_stats())
        stats_map[rid] = st
        if rid in AGENT_RECORDS:
            excluded_map[rid] = safe(f"excluded:{rid}",
                                     lambda s=spec: _excluded_rate(
                                         forward_dir / s["id"]), None)
    shared_map = {}
    for a, b in SHARED_PAIRS:
        shared_map[(a, b)] = safe(f"shared:{a}:{b}",
                                  lambda a=a, b=b: _shared(stats_map[a]["net"],
                                                           stats_map[b]["net"]),
                                  {"days": 0, "a": None, "b": None})
    records = []
    for spec in RECORDS:
        rid = spec["id"]
        st = stats_map[rid]
        judge = spec["judge"]
        to_judge = _bdays_between(today, judge) if judge else None
        criteria = safe(f"criteria:{rid}",
                        lambda: _criteria(spec, st, excluded_map.get(rid), shared_map), [])
        records.append({
            **spec,
            "stats": {k: v for k, v in st.items() if k != "net"},
            "criteria": criteria,
            "locked": any(c["locked"] for c in criteria),
            "excluded": excluded_map.get(rid),
            "toJudgment": to_judge,
            "projectedDays": (st["days"] + to_judge) if to_judge is not None else None,
        })
    answer = safe("answer", lambda: _overview_answer(records, shared_map, today),
                  "The verdict is unavailable.")
    benchmark = safe("benchmark", lambda: _spy_comparison(data_dir, stats_map["mean_reversion_real"]), "")

    # --- staleness banner ---
    last_scored = max((r["stats"]["end"] for r in records if r["stats"]["end"]),
                      default=None)
    data_through = safe("dataThrough", lambda: _data_through(data_dir), None)
    behind = (_bdays_between(data_through, today) if data_through else None)

    # --- pipeline / ledger / activity ---
    entries = safe("pipeline", lambda: _load_bars_yaml(bars_path), [])
    for e in entries:  # tolerate spec paths that do not exist on this branch
        e["specExists"] = bool(e["spec"]) and (REPO / e["spec"]).exists()
    ledger = safe("ledger", lambda: _ledger(ledger_path),
                  {"runs": 0, "ciPositive": 0})
    activity = safe("activity", lambda: _activity(records, data_through, today), [])

    shared_disp = [{"a": a, "b": b, "days": m["days"], "aRet": m["a"],
                    "bRet": m["b"]} for (a, b), m in shared_map.items()]
    return {"today": today.isoformat(), "records": records,
            "answer": answer, "benchmark": benchmark,
            "lastScored": last_scored, "dataThrough": data_through.isoformat()
            if data_through else None,
            "sessionsBehind": behind, "stale": bool(behind is not None and behind > 2),
            "shared": shared_disp,
            "pipeline": entries, "ledger": ledger, "activity": activity,
            "actionsUrl": _ACTIONS_URL, "problems": problems}


def _build_private(journal: Path, data_dir: Path, problems: list) -> dict:
    def safe(key, fn, empty):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            problems.append(f"private:{key}: {type(e).__name__}: {e}")
            return empty

    return {"tickets": safe("tickets", lambda: _decision_tickets(journal, data_dir), []),
            "orders": safe("orders", lambda: _order_tickets(journal), []),
            "memory": safe("memory", lambda: _memory(journal),
                           {"date": None, "bullets": [], "legacy": False,
                            "archiveEntries": 0})}


# ---------------------------------------------------------------------------
# HTML rendering
# ---------------------------------------------------------------------------

_CSS = """
:root{--bg:#171614;--panel:#1e1c18;--line:#34312b;--line2:#3b3832;
--fg:#ece7dc;--sec:#b4aea1;--mut:#a8a295;--mut2:#8f897d;--dim:#6f6a60;
--acc:#e0b46a;--good:#a6d096;--bad:#f08a78;--warn:#f0a35e}
*{box-sizing:border-box}
html,body{margin:0}
body{background:var(--bg);color:var(--fg);font:14px/1.55 Inter,system-ui,sans-serif;
-webkit-font-smoothing:antialiased}
.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-variant-numeric:tabular-nums}
.num{font-variant-numeric:tabular-nums}
.wrap{max-width:1440px;margin:0 auto;padding:0 40px 80px}
header.top{display:flex;align-items:center;gap:28px;padding:22px 40px;
border-bottom:1px solid var(--line);max-width:1440px;margin:0 auto}
.brand{font-weight:650;letter-spacing:.16em;font-size:13px;text-transform:uppercase}
.brand span{color:var(--mut2);font-weight:400;letter-spacing:.1em}
nav.tabs{display:flex;gap:4px;margin-left:auto}
.tabbtn{background:none;border:1px solid transparent;color:var(--mut);
font:600 11px/1 Inter,system-ui,sans-serif;letter-spacing:.14em;text-transform:uppercase;
padding:8px 14px;border-radius:4px;cursor:pointer}
.tabbtn:hover{color:var(--fg)}
.tabbtn.on{color:var(--acc);border-color:var(--line2)}
.badge{font:600 10px/1 Inter,system-ui,sans-serif;letter-spacing:.14em;
text-transform:uppercase;padding:6px 10px;border:1px solid var(--line2);
border-radius:4px;color:var(--sec)}
.badge.priv{color:var(--warn);border-color:var(--warn)}
.stale{max-width:1440px;margin:18px auto 0;padding:0 40px}
.stale .box{border:1px solid var(--line);border-left:2px solid var(--good);
border-radius:6px;padding:10px 16px;font-size:12.5px;color:var(--sec)}
.stale .box.bad{border-left-color:var(--bad);color:var(--fg)}
.stale b{color:var(--fg);font-weight:600}
section.panel{background:var(--panel);border:1px solid var(--line);
border-radius:6px;padding:22px 24px;margin-top:22px}
.panel.answer{border-left:2px solid var(--acc)}
.answer p{margin:0;line-height:1.6}
.answer p+p{margin-top:8px;color:var(--sec)}
.behind{margin-top:24px}
.behind summary{cursor:pointer;color:var(--sec);font-weight:600}
.seclabel{font-size:11px;letter-spacing:.15em;text-transform:uppercase;
color:var(--mut2);font-weight:600;margin:0 0 4px}
.panel .sub{color:var(--mut);font-size:12.5px;margin:0 0 18px}
.cols{display:grid;grid-template-columns:minmax(0,1.6fr) minmax(0,1fr);gap:22px}
@media(max-width:1000px){.cols{grid-template-columns:1fr}}
.rec{border-top:1px solid var(--line);padding:18px 0}
.rec:first-of-type{border-top:none;padding-top:6px}
.rec .top{display:flex;justify-content:space-between;gap:18px;flex-wrap:wrap}
.rec .name{font-weight:600;font-size:15px}
.rec .name small{display:block;color:var(--mut);font-weight:400;font-size:12px;margin-top:2px}
.rec .stats{color:var(--mut);font-size:12px;margin-top:6px}
.right{display:flex;flex-direction:column;align-items:flex-end;gap:8px}
.chip{display:inline-flex;align-items:center;gap:6px;padding:3px 9px;
border-radius:4px;font-size:10.5px;font-weight:600;letter-spacing:.1em;
text-transform:uppercase;border:1px solid var(--line2);color:var(--mut);white-space:nowrap}
.chip.met{color:var(--good);border-color:rgba(166,208,150,.4)}
.chip.short{color:var(--bad);border-color:rgba(240,138,120,.4)}
.chip.unk{color:var(--mut2)}
.chip.await{color:var(--acc);border-color:rgba(224,180,106,.45)}
.chip.locked,.crit.locked{color:var(--bad);border-color:var(--bad)}
.chip.noscore{color:var(--warn);border-color:rgba(240,163,94,.45)}
.chips{display:flex;gap:6px;flex-wrap:wrap;margin-top:10px}
.crit{display:inline-flex;flex-direction:column;gap:2px;padding:6px 10px;
border:1px solid var(--line2);border-radius:4px;background:var(--bg);
font-size:11px;min-width:150px}
.crit .k{color:var(--mut2);font-size:9.5px;letter-spacing:.12em;
text-transform:uppercase;font-weight:600}
.crit .v{color:var(--fg);font-variant-numeric:tabular-nums}
.crit.met{border-color:rgba(166,208,150,.45)}
.crit.short{border-color:rgba(240,138,120,.45)}
.crit .verdict{font-size:9px;font-weight:700;letter-spacing:.14em}
.crit.met .verdict{color:var(--good)}
.crit.short .verdict{color:var(--bad)}
.meter{position:relative;height:14px;margin-top:14px;
background:var(--bg);border:1px solid var(--line);border-radius:4px;overflow:hidden}
.meter .solid{position:absolute;left:0;top:0;bottom:0;background:var(--acc);opacity:.85}
.meter .proj{position:absolute;top:0;bottom:0;
background:repeating-linear-gradient(45deg,rgba(224,180,106,.35) 0 4px,transparent 4px 8px)}
.meter .tick{position:absolute;top:-2px;bottom:-2px;width:2px;background:var(--fg)}
.meterlbl{display:flex;justify-content:space-between;color:var(--mut2);
font-size:10.5px;margin-top:5px;letter-spacing:.06em}
.shared{width:100%;border-collapse:collapse;margin-top:8px;font-size:12.5px}
.shared td,.shared th{padding:7px 10px;border-bottom:1px solid var(--line);
text-align:left;color:var(--sec)}
.shared th{color:var(--mut2);font-size:10px;letter-spacing:.13em;
text-transform:uppercase;font-weight:600}
.shared td.num,.shared th.num{text-align:right;font-variant-numeric:tabular-nums}
.pipe{display:grid;grid-template-columns:repeat(6,1fr);gap:10px}
@media(max-width:1100px){.pipe{grid-template-columns:repeat(3,1fr)}}
.stage{min-width:0}
.stage .sl{font-size:10px;letter-spacing:.14em;text-transform:uppercase;
color:var(--mut2);font-weight:600;margin-bottom:8px}
.card{background:var(--bg);border:1px solid var(--line);border-radius:6px;
padding:10px 12px;margin-bottom:8px}
.card .cid{font-weight:600;font-size:12.5px}
.card .cmeta{color:var(--mut2);font-size:10.5px;margin-top:5px;line-height:1.5;
word-break:break-all;overflow-wrap:anywhere}
.card .cev{color:var(--dim);font-size:10px;margin-top:5px;font-family:ui-monospace,Menlo,monospace}
.bignum{font-size:34px;font-weight:650;font-variant-numeric:tabular-nums;line-height:1.1}
.bignum small{display:block;font-size:11px;color:var(--mut2);font-weight:500;
letter-spacing:.12em;text-transform:uppercase;margin-top:6px}
.ledgerrow{display:flex;gap:34px;margin-top:10px;flex-wrap:wrap}
.act{list-style:none;margin:0;padding:0}
.act li{display:flex;gap:16px;padding:9px 0;border-bottom:1px solid var(--line);
font-size:12.5px;color:var(--sec)}
.act li:last-child{border-bottom:none}
.act .d{color:var(--mut2);font-variant-numeric:tabular-nums;white-space:nowrap;min-width:86px}
.foot{margin-top:26px;padding-top:16px;border-top:1px solid var(--line);
color:var(--dim);font-size:11.5px;line-height:1.7}
.foot b{color:var(--mut2);font-weight:600}
.empty{color:var(--dim);font-size:12.5px;padding:14px 0}
.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}
@media(max-width:1100px){.grid3{grid-template-columns:repeat(2,1fr)}}
@media(max-width:760px){.grid3{grid-template-columns:1fr}}
.tcard{background:var(--bg);border:1px solid var(--line);border-radius:6px;
padding:14px 16px}
.tcard .ttop{display:flex;align-items:center;gap:10px;margin-bottom:10px}
.tcard .sym{font-size:17px;font-weight:650;letter-spacing:.02em}
.tcard .rid{color:var(--mut2);font-size:10.5px;letter-spacing:.1em;
text-transform:uppercase;margin-left:auto}
.kv{display:grid;grid-template-columns:auto 1fr;gap:4px 14px;font-size:12px}
.kv .k{color:var(--mut2);font-size:10.5px;letter-spacing:.08em;
text-transform:uppercase;padding-top:1px;white-space:nowrap}
.kv .v{color:var(--fg);font-variant-numeric:tabular-nums;text-align:right}
.reason{border-left:2px solid var(--line2);padding:6px 12px;margin:10px 0;
color:var(--sec);font-size:12px;font-style:italic}
.inputs{color:var(--dim);font-size:10.5px;margin-top:8px;font-family:ui-monospace,Menlo,monospace}
.ev{color:var(--dim);font-size:9.5px;margin-top:8px;font-family:ui-monospace,Menlo,monospace;
word-break:break-all;line-height:1.6}
.mem{font-size:13px;color:var(--sec)}
.mem li{margin:6px 0;line-height:1.55}
.side-BUY,.side-COVER{color:var(--good);border-color:rgba(166,208,150,.5)}
.side-SELL,.side-SHORT{color:var(--bad);border-color:rgba(240,138,120,.5)}
.side-REVERSE{color:var(--warn);border-color:rgba(240,163,94,.5)}
.side-ADJUST{color:var(--mut)}
.occur{display:flex;align-items:center;gap:10px;padding:9px 0;
border-bottom:1px solid var(--line);font-size:12.5px}
.occur .t{color:var(--mut2);font-variant-numeric:tabular-nums;white-space:nowrap}
.probs{margin-top:18px;color:var(--warn);font-size:11px}
.probs div{margin-top:3px}
"""


def _chip(text: str, kind: str = "") -> str:
    cls = {"met": "met", "short": "short", "unk": "unk", "await": "await",
           "noscore": "noscore", "locked": "locked"}.get(kind, "")
    return f'<span class="chip {cls}">{_esc(text)}</span>'


def _crit_chip(c: dict) -> str:
    ok = c["ok"]
    if c["locked"]:
        cls, text = "locked", "can't pass"
    elif ok is None:
        cls, text = "", ""
    else:
        cls, text = ("met", "on track") if ok else ("short", "behind")
    verdict = f'<span class="verdict">{_esc(text)}</span>' if text else ""
    reason = f'<span>{_esc(c["reason"])}</span>' if c["reason"] else ""
    title = f' title="{_esc(c["title"])}"' if c["title"] else ""
    return (f'<span class="crit {cls}"{title}><span class="k">{_esc(c["label"])}</span>'
            f'<span class="v">{_esc(c["value"])}</span>{verdict}{reason}</span>')


def _meter(days: int, required: int | None, projected: int | None) -> str:
    if not required:
        return ""
    scale = max(required, projected or 0, days, 1)
    solid = min(days / scale * 100, 100)
    proj = max(0.0, min(((projected or days) - days) / scale * 100, 100 - solid))
    tick = required / scale * 100
    return (f'<div class="meter"><div class="solid" style="width:{solid:.2f}%"></div>'
            f'<div class="proj" style="left:{solid:.2f}%;width:{proj:.2f}%"></div>'
            f'<div class="tick" style="left:{tick:.2f}%"></div></div>'
            f'<div class="meterlbl"><span>{days} scored</span>'
            f'<span>bar at {required}</span>'
            f'<span>{projected if projected is not None else "—"} projected</span></div>')


def _render_records(records: list) -> str:
    out = []
    for r in records:
        st = r["stats"]
        judge = r["judge"]
        right = ""
        if r["locked"]:
            right = f'<div class="right">{_chip("CAN NO LONGER PASS", "locked")}</div>'
        elif judge:
            n = r["toJudgment"]
            countdown = (f"{n} session{'s' if n != 1 else ''} to judgment"
                         if n else "judgment due")
            right = (f'<div class="right">{_chip("AWAITING JUDGMENT", "await")}'
                     f'<span class="mono" style="color:var(--acc);font-size:12px">'
                     f'{_esc(countdown)}</span></div>')
        else:
            right = f'<div class="right">{_chip("HISTORICAL ONLY", "unk")}</div>'
        stats_line = (f'{st["days"]} scored days'
                      + (f' · {_pct(st["totalReturn"])} after trading costs'
                         f' · {_pct(st["maxDrawdown"])} biggest fall from a peak'
                         if st["totalReturn"] is not None else " · no scored days")
                      + (f'<br><span style="color:var(--dim)">{st["start"]} → '
                         f'{st["end"]}</span>' if st["end"] else ""))
        crits = "".join(_crit_chip(c) for c in r["criteria"])
        out.append(f'''<div class="rec">
  <div class="top"><div class="name">{_esc(r["label"])}
    <small title="{_esc(r["basis"])}">{_esc(r["note"])}</small></div>{right}</div>
  <div class="stats">{stats_line}</div>
  {_meter(st["days"], r["required_days"], r["projectedDays"]) if r["required_days"] else ""}
  <div class="chips">{crits}</div></div>''')
    return "".join(out)


_PAIR_LABEL = {"agent": "AI agent", "agent_ctx": "AI agent with market summary",
               "mean_reversion_real": "Mean-reversion rule"}


def _render_shared(shared: list) -> str:
    rows = []
    for s in shared:
        rows.append(
            f'<tr><td>{_esc(_PAIR_LABEL.get(s["a"], s["a"]))} vs '
            f'{_esc(_PAIR_LABEL.get(s["b"], s["b"]))}</td>'
            f'<td class="num">{s["days"]}d</td>'
            f'<td class="num">{_esc(_pct(s["aRet"]))}</td>'
            f'<td class="num">{_esc(_pct(s["bRet"]))}</td></tr>')
    if not rows:
        return ""
    return (f'<div style="margin-top:20px"><div class="seclabel">Head-to-head, '
            f'shared days only</div><table class="shared"><tr><th>pair</th>'
            f'<th class="num">days</th><th class="num">first record</th>'
            f'<th class="num">second record</th></tr>{"".join(rows)}</table></div>')


def _render_pipeline(entries: list) -> str:
    if not entries:
        return ('<div class="empty">No bars.yaml entries (or bars.yaml missing). '
                'The pipeline is hand-edited at the repo root; the dashboard only reads it.</div>')
    by_stage = {s: [] for s in STAGES}
    for e in entries:
        by_stage.setdefault(e["stage"], []).append(e)
    cols = []
    for s in STAGES:
        cards = []
        for e in by_stage.get(s, []):
            meta = []
            if e.get("judge_date"):
                meta.append(f"judge {_esc(e['judge_date'])}")
            if e.get("bar"):
                meta.append(f"bar {_esc(e['bar'])}")
            spec = e.get("spec")
            spec_html = ""
            if spec:
                miss = "" if e.get("specExists", True) else " · not in this checkout"
                spec_html = (f'<div class="cmeta mono" title="{_esc(spec)}">'
                             f'spec {_esc(spec)}'
                             f'<span style="color:var(--dim)">{miss}</span></div>')
            ev = "".join(f'<div class="cev">{_esc(x)}</div>' for x in e["evidence"])
            cards.append(f'<div class="card"><div class="cid">{_esc(e["id"])}</div>'
                         f'{spec_html}'
                         + (f'<div class="cmeta">{" · ".join(meta)}</div>' if meta else "")
                         + ev + "</div>")
        cols.append(f'<div class="stage"><div class="sl">{_esc(s)}</div>'
                    + ("".join(cards) if cards else
                       '<div class="empty" style="padding:8px 0">—</div>')
                    + "</div>")
    return ('<div class="pipe">' + "".join(cols) + "</div>"
            '<div class="foot" style="border:none;margin-top:14px;padding-top:0">'
            'stage from bars.yaml · advances only by a commit citing evidence</div>')


def _render_ledger(ledger: dict) -> str:
    return (f'<div class="ledgerrow">'
            f'<div><div class="bignum">{ledger["runs"]}<small>experiment runs</small></div></div>'
            f'<div><div class="bignum" style="color:var(--good)">{ledger["ciPositive"]}'
            f'<small>CI lower bound &gt; 0</small></div></div></div>'
            '<div class="sub" style="margin:14px 0 0">experiments/results.jsonl · append-only ledger</div>')


def _render_activity(activity: list) -> str:
    if not activity:
        return '<div class="empty">No dated events yet.</div>'
    items = "".join(f'<li><span class="d">{_esc(e["date"])}</span>'
                    f'<span>{_esc(e["event"])}</span></li>' for e in activity)
    return f'<ul class="act">{items}</ul>'


def _side_chip(side: str) -> str:
    return f'<span class="chip side-{_esc(side)}">{_esc(side)}</span>'


def _fmt_px(x) -> str:
    return "—" if x is None else f"{x:,.2f}"


def _render_decision_tickets(tickets: list) -> str:
    if not tickets:
        return '<div class="empty">No position changes logged yet.</div>'
    cards = []
    for t in tickets:
        kv = [("move", t["move"]), ("decided", t["date"]),
              ("fill", f'{_fmt_px(t["fill"])} · {t["fillDate"] or "—"}'),
              ("cost", f'{t["costBps"]:g} bp · {t.get("basis") or "next open"}'),
              ("mark", f'{_fmt_px(t["mark"])} · {t["markDate"] or "—"}'),
              ("net", (f'{t["net"] * 100:+.2f}%'
                       if t["net"] is not None else "—")),
              ("held", f'{t["held"]} sessions' if t["held"] is not None else "—"),
              ("status", f'{t["status"] or "—"}'
               + (f' · {t["attempts"]} attempt{"s" if t["attempts"] != 1 else ""}'
                  if t["attempts"] else "")),
              ("model", t["model"] or "—")]
        kv_html = "".join(f'<span class="k">{_esc(k)}</span><span class="v">'
                          f'{_esc(v)}</span>' for k, v in kv)
        reason = (f'<div class="reason">“{_esc(t["reason"])}”</div>'
                  if t["reason"] else "")
        inputs = (f'<div class="inputs">inputs: {_esc(t["inputs"])}</div>'
                  if t["inputs"] else "")
        ev = "".join(f'<div>{_esc(x)}</div>' for x in t["evidence"])
        noscore = _chip("NOT SCORED YET", "noscore") if t["notScored"] else ""
        cards.append(f'''<div class="tcard">
  <div class="ttop">{_side_chip(t["side"])}<span class="sym">{_esc(t["sym"])}</span>
    <span class="rid">{_esc(t["rid"])}</span></div>
  <div class="kv">{kv_html}</div>{reason}{inputs}
  <div class="ev">{ev}</div>{noscore and '<div style="margin-top:8px">' + noscore + '</div>'}
</div>''')
    return '<div class="grid3">' + "".join(cards) + "</div>"


def _render_order_tickets(orders: list) -> str:
    if not orders:
        return '<div class="empty">No paper orders journaled yet.</div>'
    rows = []
    for o in orders:
        amt = f'${o["amount"]:,.0f}' if isinstance(o["amount"], (int, float)) else "—"
        reason = f' <span style="color:var(--bad)">· {_esc(o["reason"])}</span>' \
            if o["status"] == "REJECTED" and o["reason"] else ""
        rows.append(f'''<div class="occur">
  <span class="t">{_esc(o["ts"][:16].replace("T", " "))}</span>
  <span class="chip" style="color:{"var(--good)" if o["status"]=="FILLED" else "var(--bad)"};
    border-color:currentColor">{_esc(o["status"])}</span>
  <span style="font-weight:600">{_esc(o["sym"] or "—")}</span>
  <span style="color:var(--mut)">{_esc(str(o["side"] or "").upper())}</span>
  <span class="mono" style="margin-left:auto">{amt}</span>{reason}</div>''')
    return "".join(rows)


def _render_memory(memory: dict) -> str:
    if not memory["bullets"]:
        return '<div class="empty">No lessons recorded yet.</div>'
    lis = "".join(f"<li>{_esc(b)}</li>" for b in memory["bullets"])
    tag = ('<span class="chip unk" style="margin-left:10px">legacy log</span>'
           if memory["legacy"] else "")
    return (f'<div class="mem"><div style="color:var(--mut2);font-size:11px;'
            f'margin-bottom:8px">{_esc(memory["date"] or "undated")}{tag}</div>'
            f'<ul style="margin:0;padding-left:18px">{lis}</ul></div>')


def _stale_banner(d: dict) -> str:
    if not d["lastScored"] and not d["dataThrough"]:
        return ('<div class="stale"><div class="box">'
                'No scored days or price data found.</div></div>')
    cls = "box bad" if d["stale"] else "box"
    behind = (f'{d["sessionsBehind"]} weekday session{"s" if d["sessionsBehind"] != 1 else ""} behind today'
              if d["sessionsBehind"] is not None else "freshness unknown")
    return (f'<div class="stale"><div class="{cls}">'
            f'Last scored session <b>{_esc(d["lastScored"] or "—")}</b> · '
            f'price data through <b>{_esc(d["dataThrough"] or "—")}</b> · '
            f'{_esc(behind)}.'
            f'</div></div>')


def render(d: dict, private: dict | None) -> str:
    badge = ('<span class="badge priv">PRIVATE · LOCAL BUILD</span>'
             if private else '<span class="badge">PUBLIC · PAPER ONLY</span>')
    tabs = ['<button class="tabbtn on" data-tab="overview">Overview</button>']
    if private:
        tabs.append('<button class="tabbtn" data-tab="tickets">Tickets</button>')
    benchmark = f'<p>{_esc(d["benchmark"])}</p>' if d["benchmark"] else ""
    overview = f'''
<section class="panel answer">
  <p>{_esc(d["answer"])}</p>{benchmark}
</section>
<section class="panel"><div class="seclabel">Paper-trading records</div>
  <p class="sub">The passing requirements were set before these results. Checks marked
  “on track” or “behind” can still change before judgment.</p>
  {_render_records(d["records"])}
  {_render_shared(d.get("shared", []))}</section>
<details class="behind"><summary>Behind the scenes</summary>
<div class="cols">
  <section class="panel"><div class="seclabel">Hypothesis pipeline</div>
    <p class="sub">Every strategy idea, its stage, and the evidence that moved it.</p>
    {_render_pipeline(d["pipeline"])}</section>
  <section class="panel"><div class="seclabel">Ledger</div>
    <p class="sub">Research runs recorded in the append-only experiments ledger.</p>
    {_render_ledger(d["ledger"])}</section>
</div>
<section class="panel"><div class="seclabel">Activity</div>
  <p class="sub">Dated events derivable from the public aggregates.</p>
  {_render_activity(d["activity"])}</section>
<div class="foot">
  <b>Excluded-day rate</b> (agent records): candidate days are sessions between
  the first non-legacy decision day and the last potentially scorable session
  (the latest bar date in the price cache) where at least one symbol has a
  non-legacy decision row. A candidate day is excluded when any symbol's
  decision that day is not status ok — or, mirroring rhagent.forward, the next
  session on that symbol's own bar index after a failed or undecided date is
  also held out, so both days of a failed pair count as excluded.<br>
  <a href="{_esc(d["actionsUrl"])}" style="color:var(--acc)">Run &amp; cancel history on GitHub Actions</a>
</div>
</details>
<div class="foot">
  Numbers reproduced from journal/forward returns and rhagent.evaluate_robust ·
  paper trading only · not investment advice.
  {'Private build: includes agent memory, decision reasons and paper orders.' if private else ''}
</div>'''
    tickets_page = ""
    if private:
        tickets_page = f'''
<section class="panel"><div class="seclabel">Decision tickets</div>
  <p class="sub">Every position change on an ok decision row, newest first
  (last {_TICKET_LIMIT}). Fill follows each record's run.json fill_mode
  (next session's open, or the decision date's close); mark is the latest
  cached close.</p>
  {_render_decision_tickets(private["tickets"])}</section>
<section class="panel"><div class="seclabel">Order tickets</div>
  <p class="sub">The paper account's order journal, newest first.</p>
  {_render_order_tickets(private["orders"])}</section>
<section class="panel"><div class="seclabel">Agent memory · lessons</div>
  <p class="sub">The self-written lessons block the agent reads before deciding.</p>
  {_render_memory(private["memory"])}</section>'''
    probs = ""
    if d["problems"]:
        probs = ('<div class="probs">' + "".join(
            f"<div>could not build {escape(p)}</div>" for p in d["problems"]) + "</div>")
    pages = (f'<div class="page" id="page-overview">{overview}{probs}</div>'
             + (f'<div class="page" id="page-tickets" hidden>{tickets_page}</div>'
                if private else ""))
    return f'''<!doctype html>
<html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>rhagent · forward paper record</title>
<style>{_CSS}</style></head>
<body>
<header class="top">
  <div class="brand">rhagent<span> / forward paper record</span></div>
  <nav class="tabs">{"".join(tabs)}</nav>
  {badge}
</header>
{_stale_banner(d)}
<main class="wrap">{pages}</main>
<script>
document.querySelectorAll('.tabbtn').forEach(b => b.addEventListener('click', () => {{
  document.querySelectorAll('.tabbtn').forEach(x => x.classList.toggle('on', x === b));
  document.querySelectorAll('.page').forEach(p =>
    p.hidden = p.id !== 'page-' + b.dataset.tab);
}}));
</script>
</body></html>'''


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--journal-dir", default="journal",
                    help="forward-record and paper journal directory (default: journal)")
    ap.add_argument("--data-dir", default="data",
                    help="price cache directory (default: data)")
    ap.add_argument("--out", default="site/index.html",
                    help="output HTML path (default: site/index.html)")
    ap.add_argument("--bars-yaml", default=str(REPO / "bars.yaml"),
                    help="hypothesis pipeline file (default: <repo>/bars.yaml)")
    ap.add_argument("--experiments", default=str(REPO / "experiments" / "results.jsonl"),
                    help="experiments ledger (default: <repo>/experiments/results.jsonl)")
    ap.add_argument("--private", action="store_true",
                    help="add the Tickets tab: decision/order tickets and agent "
                         "memory. LOCAL ONLY -- never wire into CI.")
    ap.add_argument("--open", action="store_true", help="open the page in a browser")
    args = ap.parse_args(argv)

    journal, data_dir = Path(args.journal_dir), Path(args.data_dir)
    today = date.today()
    data = _build(journal, data_dir, Path(args.bars_yaml),
                  Path(args.experiments), today)
    private = (_build_private(journal, data_dir, data["problems"])
               if args.private else None)
    html = render(data, private)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html)
    print(f"wrote {out} ({'private' if args.private else 'public'} build, "
          f"{len(html) // 1024} KiB)")
    if args.open:
        webbrowser.open(out.resolve().as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
