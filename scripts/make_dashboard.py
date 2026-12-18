"""Render the forward paper-trade record into a single self-contained HTML page.

Public by default: the embedded page contains ONLY allowlisted aggregates
computed from journal/forward/*/returns.csv, pos_*.csv, run.json, the price
cache, bars.yaml, experiments/results.jsonl and verified checkpoint reports. It never reads
journal/agent_memory.md, decisions.jsonl, paper_orders.jsonl or
paper_account.json -- those feed the --private tabs only, which is
never built by CI.

    python scripts/make_dashboard.py --out site/index.html           # public
    python scripts/make_dashboard.py --private                       # state/private.html

Every section degrades to an empty/unknown state on missing or corrupt
input; a build must never raise.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import webbrowser
from datetime import date, datetime, timezone
from html import escape
from pathlib import Path

import exchange_calendars as xcals
import pandas as pd
import yaml

# src-layout: make the rhagent package importable when run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rhagent.backtest import drawdowns  # noqa: E402
from rhagent.bar_lock import EXCLUDED_LIMIT, MAX_DRAWDOWN, EvidenceError, date_detail, dated_frame  # noqa: E402
from rhagent.evidence import atomic_output, csv_source, in_directory, private_destination  # noqa: E402
from rhagent.verdict import (  # noqa: E402
    AGENT_RECORDS, JUDGE_DATES, MIN_DAYS, RULE, checkpoint_views, forecast, judge,
    line_value, metrics, percent, preview_record, read_returns, shared_percent, shared_returns,
)
from rhagent.paper_account import DEFAULT_STARTING_CASH_USD, AccountState  # noqa: E402
from rhagent.memory import archive_path, read_memory  # noqa: E402

REPO = Path(__file__).resolve().parents[1]

_ACTIONS_URL = ("https://github.com/udayjain2102/agentic-paper-trading/"
                "actions/workflows/daily-paper-run.yml")

# The historical continuity record has no bar and no judgment.
RECORDS = [
    {"id": "mean_reversion_real", "label": "Mean-reversion rule (realistic costs)",
     "basis": "7 bp cost · next-open fill",
     "note": "Pays 0.07% per trade and trades at the next morning’s opening price.",
     "judge": JUDGE_DATES["mean_reversion_real"], "required_days": MIN_DAYS["mean_reversion_real"]},
    {"id": "agent", "label": "AI agent",
     "basis": "config cost · config fill",
     "note": "A language model picks long, short or flat for each stock on a fixed list every day.",
     "judge": JUDGE_DATES["agent"], "required_days": MIN_DAYS["agent"]},
    {"id": "agent_ctx", "label": "AI agent with market summary",
     "basis": "config cost · config fill",
     "note": "The same agent also sees how the S&P 500 moved, how widely stocks rose or fell, "
             "and which stocks have been trending most strongly.",
     "judge": JUDGE_DATES["agent_ctx"], "required_days": MIN_DAYS["agent_ctx"]},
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
_TICKET_LIMIT = 30
_COST_FALLBACK_BPS = 7.0
_PRIVATE_FILES = {"agent_memory.md", "agent_memory_archive.md", "decisions.jsonl", "trades.jsonl",
                  "paper_orders.jsonl", "paper_account.json"}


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


def _tint(value: str) -> str:
    """Style a signed performance label without changing its precision."""
    if value.startswith(("+", "-", "−")) and value not in {"+0.00%", "-0.00%"}:
        color = "good" if value.startswith("+") else "bad"
        return f'<span style="color:var(--{color})">{_esc(value)}</span>'
    return _esc(value)


def _bdays_between(start: date, end: date) -> int:
    """Weekday sessions d with start < d <= end (0 when end <= start)."""
    if end <= start:
        return 0
    return len(pd.bdate_range(pd.Timestamp(start) + pd.Timedelta(days=1),
                              pd.Timestamp(end)))


# ---------------------------------------------------------------------------
# record statistics (the judged numbers)
# ---------------------------------------------------------------------------

def _stats(net: pd.Series, m: dict) -> dict:
    if net.empty:
        return _empty_stats()
    return {"net": net, "days": m["days"], "start": m["start"], "end": m["end"],
            "totalReturn": m["cum"], "maxDrawdown": m["maxdd"],
            "drawdownTrough": m["drawdown_date"],
            "sharpeCi": [m["sharpe_lo"], m["sharpe_hi"]] if m["sharpe_lo"] is not None else None}


def _record_stats(eval_dir: Path) -> dict:
    try:
        net = read_returns(eval_dir)
        return _stats(net, metrics(net))
    except EvidenceError:
        return _empty_stats()


def _shared(a: pd.Series, b: pd.Series) -> dict:
    pair = shared_returns(a, b)
    return {"days": pair["days"], "start": pair["start"], "end": pair["end"],
            "a": pair["left_cum"], "b": pair["right_cum"]}


def _comparison_paths(a: pd.Series, b: pd.Series) -> dict:
    """Only shared dates and compounded portfolio results can reach the chart."""
    shared = a.index.intersection(b.index)
    paths = {}
    for key, dates in (("all", shared), ("30", shared[-30:])):
        left, right = ((1.0 + s.loc[dates]).cumprod() - 1.0 for s in (a, b))
        rows = []
        for day, x, y in zip(dates, left, right):
            if not all(math.isfinite(v) for v in (x, y, x - y)):
                raise EvidenceError("returns.csv: non-finite comparison")
            rows.append([day.date().isoformat(), x, y, *shared_percent(x, y)])
        paths[key] = rows
    return paths


def _record_dates(eval_dir: Path, stats: dict, data_dir: Path, agent: bool) -> dict:
    path = eval_dir / "run.json"
    run = json.loads(path.read_text()) if path.exists() else {}
    return date_detail(eval_dir, run, stats["net"], data_dir=data_dir, agent=agent)


def _excluded_rate(detail: dict | None) -> dict | None:
    if not detail or not detail["den"]:
        return None
    num, den = detail["num"], detail["den"]
    return {"candidate": den, "excluded": num, "rate": num / den,
            "lastPos": detail["last_pos"].date().isoformat()}


def _drawdown_reason(dd: float, trough: str) -> str:
    magnitude = percent(dd, MAX_DRAWDOWN).lstrip("-")
    return f"fell {magnitude} from its peak on {trough}, beyond the {abs(MAX_DRAWDOWN):.0%} limit"


def _criteria(spec: dict, result: dict, risks: dict) -> list[dict]:
    """Label evaluated lines. The dashboard never re-compares their values."""
    labels = {
        "days": f"At least {spec['required_days']} scored days",
        "cum": "Gain after trading costs",
        "sharpe_ci_lower": "Lower bound of the 95% Sharpe interval above zero",
        "maxdd": f"Biggest fall from a peak · {abs(MAX_DRAWDOWN):.0%} limit",
        "excluded": f"Fewer than {EXCLUDED_LIMIT:.0%} of days skipped",
        "rule_shared": "Match or beat the mean-reversion rule on shared days",
        "agent_shared": "Beat the AI agent on shared days",
    }
    out = []
    for line in result["lines"]:
        key = line["key"]
        breach = key == "maxdd" and not line["passed"]
        reason = (_drawdown_reason(line["value"], result["metrics"]["drawdown_date"])
                  if breach else risks.get(key, ""))
        unknown = line.get("reason") in ("missing_comparator", "no_candidates")
        out.append({"key": key, "label": labels[key], "value": line_value(line),
                    "ok": None if unknown else line["passed"], "locked": breach,
                    "atRisk": key in risks, "reason": reason})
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
        if f.is_symlink():
            continue
        try:
            d = pd.read_csv(f, usecols=["date"], parse_dates=["date"])["date"].max()
        except Exception:  # noqa: BLE001
            continue
        if pd.notna(d) and (best is None or d > best):
            best = d
    return best.date() if best is not None else None


def _load_bars_yaml(path: Path) -> list[dict]:
    """bars.yaml is hand-edited and dashboard-read-only. Missing/invalid -> []."""
    if path.is_symlink() or path.name in _PRIVATE_FILES or not path.exists():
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
    rows = [] if path.is_symlink() or path.name in _PRIVATE_FILES else _rows_jsonl(path)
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
    if not re.fullmatch(r"[A-Z][A-Z0-9.-]{0,14}", sym):
        return None
    if sym in cache:
        return cache[sym]
    path = data_dir / f"{sym}.csv"
    df = None
    if path.exists() and not path.is_symlink():
        try:
            df = dated_frame(path, None).reset_index()
        except Exception:  # noqa: BLE001
            df = None
    cache[sym] = df
    return df


def _price(x) -> float | None:
    price = _finite(x)
    return price if price is not None and price > 0 else None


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
                fill_px = _price(row["close"]) if "close" in bars else None
        else:
            # A gap in the cache cannot turn a later opening price into a fill.
            after = bars[bars["date"] == xcals.get_calendar("XNYS").next_session(d)]
            if len(after):
                row = after.iloc[0]
                fill_date = str(row["date"].date())
                fill_px = _price(row["open"]) if "open" in bars else None
        last = bars.iloc[-1]
        mark_date = str(last["date"].date())
        mark_px = _price(last["close"]) if "close" in bars else None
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


def _decision_tickets(journal: Path, data_dir: Path,
                      *, limit: int | None = _TICKET_LIMIT) -> list[dict]:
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
    Newest first, capped at `limit` tickets (None returns all of them).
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
                if (not math.isfinite(cost_bps) or cost_bps < 0
                        or run.get("fill_mode", "next_open") not in ("next_open", "close")):
                    raise ValueError("invalid simulation basis")
                if run.get("fill_mode") == "close":
                    fill_mode = "close"
            except (AttributeError, TypeError, ValueError, OSError):
                raise ValueError("unavailable ticket cost or fill assumptions") from None
        basis = "close" if fill_mode == "close" else "next open"
        cost = cost_bps / 1e4
        dec = _decision_index(eval_dir)
        for f in sorted(eval_dir.glob("pos_*.csv")):
            sym = f.stem[len("pos_"):]
            # Ambiguous input must never look like a complete trade history.
            df = pd.read_csv(csv_source(f), dtype={"date": str})
            if not df["date"].is_unique or not df["date"].is_monotonic_increasing:
                raise ValueError("ambiguous decision dates")
            if "status" not in df:
                df["status"] = "legacy"
            prev, open_leg = None, None
            for row in df.itertuples():
                to = _finite(getattr(row, "pos", None))
                if to is None:
                    continue          # unknown target: skip, keep prior
                d = date.fromisoformat(row.date).isoformat()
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
                                open_leg["ticket"]["closed"] = True
                                open_leg["ticket"]["exitFill"] = fill_px
                                open_leg["ticket"]["exitFillDate"] = fill_date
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
    return tickets[:limit]


def _order_tickets(journal: Path) -> list[dict]:
    out = []
    for r in _rows_jsonl(journal / "paper_orders.jsonl"):
        ev = r.get("event")
        if ev == "order_placed":
            status = str(r.get("status") or "unknown").upper()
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
# private paper account
# ---------------------------------------------------------------------------

def _latest_close(bars: pd.DataFrame | None):
    """(date, close) of the latest row with a finite close, else (None, None)."""
    if bars is None or not len(bars) or "close" not in bars:
        return None, None
    for i in range(len(bars) - 1, -1, -1):
        row = bars.iloc[i]
        px = _price(row["close"])
        if px is not None:
            return str(row["date"])[:10], px
        if pd.notna(row["close"]):
            break
    return None, None


def _account_summary(journal: Path, data_dir: Path) -> dict:
    """Lifetime paper-account summary for the private build only.

    Same accounting as paper_run: AccountState.load with the default starting
    cash (no deposits). realized = cash + open cost basis - starting cash;
    unrealized = marked holdings - open cost basis; net = realized +
    unrealized; equity = cash + marked holdings. Marks are the latest valid
    cached close per held symbol; a held symbol without one makes
    unrealized/net/equity unavailable rather than inventing a price. A
    missing account file yields {"available": False} -- never a synthetic
    account.
    """
    path = journal / "paper_account.json"
    if not path.exists():
        return {"available": False}
    state = AccountState.load(path)
    bars_cache: dict = {}
    holdings, missing = [], []
    for sym, pos in sorted(state.positions.items()):
        mark_date, mark_px = _latest_close(
            _symbol_bars(data_dir, sym, bars_cache))
        cost = pos.cost_basis_usd
        row = {"sym": sym, "shares": pos.shares, "costUsd": cost,
               "mark": mark_px, "markDate": mark_date}
        if mark_px is None or not math.isfinite(pos.shares * mark_px):
            missing.append(sym)
        else:
            row["valueUsd"] = pos.shares * mark_px
            row["unrealizedUsd"] = row["valueUsd"] - cost
        holdings.append(row)
    open_cost = sum(h["costUsd"] for h in holdings)
    realized = state.cash_usd + open_cost - DEFAULT_STARTING_CASH_USD
    marked = sum(h.get("valueUsd", 0.0) for h in holdings)
    mark_dates = {h["markDate"] for h in holdings if h["markDate"]}
    if missing or len(mark_dates) > 1:
        unrealized = net = equity = None
    else:
        unrealized = marked - open_cost
        net = realized + unrealized
        equity = state.cash_usd + marked
    return {"available": True, "cashUsd": state.cash_usd,
            "startingCashUsd": DEFAULT_STARTING_CASH_USD,
            "accountDate": state.date, "realizedUsd": realized,
            "unrealizedUsd": unrealized, "netUsd": net, "equityUsd": equity,
            "holdings": holdings, "missingMarks": missing}


# Public aggregates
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
    rule = by_id[RULE]
    st = rule["stats"]
    if rule["settled"]:
        answer = "The current record can change after the checkpoint. Its saved status appears above."
    elif today >= rule["judge"]:
        answer = "The rule is due. Current results are provisional."
    elif rule["locked"]:
        trough = _plain_date(date.fromisoformat(st["drawdownTrough"]), today)
        reason = _drawdown_reason(st["maxDrawdown"], trough)
        answer = f"The mean-reversion rule can no longer pass because it {reason}. Real money stays off the table."
    else:
        answer = ("No verdict yet. The rule is judged on the first scheduled run "
                  f"on or after {_plain_date(rule['judge'], today)}")
        ret = st["totalReturn"]
        answer += (f" and so far it {_gain_loss(ret)} after costs." if ret is not None
                   else ". The rule has no scored days yet.")
    shared = shared_map[("agent", "mean_reversion_real")]
    if shared["days"]:
        days = shared["days"]
        window = "On the one day both ran" if days == 1 else f"Over the {days} days both ran"
        answer += (f" {window} ({shared['start']} to {shared['end']}), the AI agent {_gain_loss(shared['a'])}"
                   f" and the rule {_gain_loss(shared['b'])}.")
    for rid in AGENT_RECORDS:
        if by_id[rid]["atRisk"]:
            answer += f" The {by_id[rid]['label']} is at risk by the scheduled date."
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
    return (f"From {stats['start']} to {stats['end']}, the rule {_gain_loss(stats['totalReturn'])} after costs"
            f" and S&P 500 buy-and-hold {_gain_loss(last / base - 1)}.")


def _build(journal: Path, data_dir: Path, bars_path: Path, ledger_path: Path,
           today: date, checkpoint_repo: Path | None = None) -> dict:
    views = checkpoint_views(checkpoint_repo, today)
    settled = {v["date"] for v in views if v["status"] != "pending"}
    forward_dir = journal / "forward"
    problems: list[str] = []

    def safe(key, fn, empty):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 -- reporting must never raise
            problems.append(f"{key} · {e}" if isinstance(e, EvidenceError) else f"{key} · invalid input")
            return empty

    # The current checkout can only drive the preview, independently of saved evidence.
    config = safe("configuration", lambda: yaml.safe_load((REPO / "config.yaml").read_text()), {})
    infos = {}
    for rid in JUDGE_DATES:
        directory = forward_dir / rid
        if directory.is_dir():
            info = safe(rid, lambda: preview_record(directory, data_dir, rid, config), None)
            if info:
                infos[rid] = info
    series = {name: info["series"] for name, info in infos.items()}
    excluded = {name: (info["excluded"]["num"], info["excluded"]["den"])
                for name, info in infos.items() if "excluded" in info}
    results = safe("preview", lambda: judge(series, excluded), {})
    stats_map = {name: _stats(series[name], result["metrics"]) for name, result in results.items()}
    for rid in JUDGE_DATES:
        stats_map.setdefault(rid, _empty_stats())
    stats_map["mean_reversion"] = safe("historical", lambda: _record_stats(
        forward_dir / "mean_reversion"), _empty_stats())
    shared_map, comparisons = {}, {}
    for a, b in SHARED_PAIRS:
        comparisons[f"{a}:{b}"] = safe(
            f"chart:{a}:{b}", lambda: _comparison_paths(stats_map[a]["net"], stats_map[b]["net"]), {})
        shared_map[a, b] = safe(f"shared:{a}:{b}",
                                lambda: _shared(stats_map[a]["net"], stats_map[b]["net"]),
                                {"days": 0, "start": None, "end": None, "a": None, "b": None})
    records = []
    for spec in RECORDS:
        rid, day = spec["id"], spec["judge"]
        st = stats_map[rid]
        info = infos.get(rid, {})
        detail = info.get("calendar")
        finished = bool(day and day.isoformat() in settled)
        projected, risks = None, {}
        if day and today < day and not finished:
            projected, risks = safe(f"projection:{rid}", lambda: forecast(
                st["net"], detail, day, spec["required_days"]), (None, {}))
        criteria = (_criteria(spec, results[rid], risks)
                    if rid in results and not finished else [])
        records.append({
            **spec,
            "stats": {k: v for k, v in st.items() if k != "net"},
            "criteria": criteria,
            "locked": bool(day and today < day and any(c["locked"] for c in criteria)),
            "atRisk": bool(risks),
            "settled": finished,
            "issue": info.get("issue"),
            "excluded": _excluded_rate(detail) if rid in AGENT_RECORDS else None,
            "toJudgment": _bdays_between(today, day) if day else None,
            "projectedDays": projected,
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

    shared_disp = [{"a": a, "b": b, "start": m["start"], "end": m["end"],
                    "days": m["days"], "aRet": m["a"],
                    "bRet": m["b"]} for (a, b), m in shared_map.items()]
    rule = stats_map[RULE]["net"]
    equity = (1.0 + rule).cumprod()
    history = [(stamp.date().isoformat(), float(value - 1), float(dd))
               for stamp, value, dd in zip(rule.index, equity, drawdowns(equity))]
    return {"today": today.isoformat(), "records": records, "checkpoints": views,
            "history": history,
            "answer": answer, "benchmark": benchmark,
            "lastScored": last_scored, "dataThrough": data_through.isoformat()
            if data_through else None,
            "sessionsBehind": behind, "stale": bool(behind is not None and behind > 2),
            "shared": shared_disp, "comparisons": comparisons,
            "pipeline": entries, "ledger": ledger, "activity": activity,
            "actionsUrl": _ACTIONS_URL, "problems": problems}


def _build_private(journal: Path, data_dir: Path, problems: list) -> dict:
    def safe(key, fn, empty):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            problems.append(f"private:{key} · invalid input")
            return empty

    tickets = safe("tickets",
                   lambda: _decision_tickets(journal, data_dir, limit=None), [])
    return {"tickets": tickets[:_TICKET_LIMIT],
            "trades": [t for t in tickets if t["side"] in ("BUY", "SHORT")],
            "orders": safe("orders", lambda: _order_tickets(journal), []),
            "memory": safe("memory", lambda: _memory(journal),
                           {"date": None, "bullets": [], "legacy": False,
                            "archiveEntries": 0}),
            "account": safe("account",
                            lambda: _account_summary(journal, data_dir),
                            {"available": False})}


# ---------------------------------------------------------------------------
# HTML rendering
# ---------------------------------------------------------------------------

_PRIVATE_CSS = """
.badge.priv{color:var(--warn);border:1px solid var(--warn)}
.filters{display:flex;align-items:center;flex-wrap:wrap;gap:12px;padding:0 0 16px}
.filters input,.filters button{background:var(--bg);border:1px solid var(--line2);
  padding:9px 12px;font-size:13px;border-radius:6px;max-width:100%;min-width:0}
.filters input{width:150px}
.filters button{color:var(--acc);background:none}
.filters output{margin-left:auto;color:var(--sec);font-size:12px}
.tscroll{overflow-x:auto}
.tscroll table{min-width:590px}
.tscroll .trades{min-width:990px}
.trades td:first-child{white-space:nowrap}
.trades th,.trades td{padding:10px 7px;line-height:1.4}
.trades td.num{white-space:nowrap}
.trades td:last-child{min-width:110px;max-width:230px}
.treason summary{color:var(--acc);font-size:12px}
.treason div{font-size:12px;line-height:1.5;margin-top:8px}
.account-figures{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:20px}
.account-figures .bignum{font-size:clamp(22px,2.15vw,31px)}
.account-figures small{line-height:1.45;font-size:10px;letter-spacing:.1em}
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
.occur{display:flex;align-items:center;gap:10px;padding:9px 0;flex-wrap:wrap;
border-bottom:1px solid var(--line);font-size:12.5px}
.occur .t{color:var(--mut2);font-variant-numeric:tabular-nums;white-space:nowrap}
.tcard,.grid3,.kv .v{min-width:0}
.tcard .ttop{flex-wrap:wrap}
.inputs,.ev{font-size:11px}

@media(max-width:980px){
 .account-figures{grid-template-columns:repeat(3,minmax(0,1fr))}
}
@media(max-width:760px){
 .account-figures,.filters{display:grid;grid-template-columns:repeat(2,minmax(0,1fr))}
 .filters input,.filters select{width:100%;min-width:0}
 .filters output{grid-column:1/-1;margin-left:0}
 .tscroll table{margin-top:0}
 .account-figures{gap:16px 10px}
}
@media(max-width:600px){
 .tabs{display:grid;grid-template-columns:auto auto auto;gap:0 8px}
 .tabs .tabbtn{text-align:left}
}
@media(max-width:410px){.account-figures .bignum{font-size:19px}}
@media(pointer:coarse){.filters input{min-height:44px;font-size:16px}}
"""

_PRIVATE_FILTERS = """
document.querySelectorAll('.filters').forEach(group => {
  const symbol=group.querySelector('input'), [record,kind]=group.querySelectorAll('select');
  const rows=Array.from(group.nextElementSibling.querySelectorAll('[data-symbol]'));
  function filter() {
    const prefix=symbol.value.trim().toUpperCase();
    let count=0;
    for(const row of rows){
      const d=row.dataset;
      row.hidden=!d.symbol.startsWith(prefix)||(record.value && record.value!==d.record)
                 ||(kind.value && kind.value!==d.kind);
      if(!row.hidden)count++;
    }
    group.querySelector('output').textContent=count ? count+' of '+rows.length : 'No matches';
  }
  group.oninput=filter;
  group.querySelector('button').onclick=()=>{symbol.value=record.value=kind.value='';filter()};
});
"""


def _chip(text: str, kind: str = "") -> str:
    cls = {"met": "met", "short": "short", "unk": "unk", "await": "await",
           "noscore": "noscore", "locked": "locked"}.get(kind, "")
    return f'<span class="chip {cls}">{_esc(text)}</span>'


def _crit_chip(c: dict) -> str:
    ok = c["ok"]
    if c["locked"]:
        cls, text = "locked", "drawdown limit breached"
    elif c["atRisk"]:
        cls, text = "short", "at risk by the scheduled date"
    elif ok is None:
        cls, text = "", ""
    else:
        cls, text = ("met", "on track") if ok else ("short", "behind")
    verdict = f'<span class="verdict">{_esc(text)}</span>' if text else ""
    reason = f'<span>{_esc(c["reason"])}</span>' if c["reason"] else ""
    value = _tint(c["value"]) if c["key"] in {"cum", "maxdd"} else _esc(c["value"])
    return (f'<span class="crit {cls}"><span class="k">{_esc(c["label"])}</span>'
            f'<span class="v">{value}</span>{verdict}{reason}</span>')


def _meter(days: int, required: int | None, projected: int | None) -> str:
    if not required:
        return ""
    scale = max(required, projected or 0, days, 1)
    solid = min(days / scale * 100, 100)
    proj = max(0.0, min(((projected or days) - days) / scale * 100, 100 - solid))
    tick = required / scale * 100
    return (f'<div class="meter" role="img" aria-label="{days} scored days, {required} required">'
            f'<div class="solid" style="width:{solid:.2f}%"></div>'
            f'<div class="proj" style="left:{solid:.2f}%;width:{proj:.2f}%"></div>'
            f'<div class="tick" style="left:min({tick:.2f}%, 100% - 2px)"></div></div>'
            f'<div class="meterlbl"><span>{days} scored</span>'
            f'<span>bar at {required}</span>'
            f'<span>{projected if projected is not None else "—"} projected</span></div>')


def _render_records(records: list) -> str:
    out = []
    for r in records:
        st = r["stats"]
        judge = r["judge"]
        right = ""
        if r["settled"]:
            right = f'<div class="right">{_chip("SEE DECISION BRIEF", "unk")}</div>'
        elif r["locked"]:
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
                      + (f' · {_tint(percent(st["totalReturn"]))} after trading costs'
                         f' · {_tint(percent(st["maxDrawdown"], MAX_DRAWDOWN))} biggest fall from a peak'
                         if st["totalReturn"] is not None else " · no scored days")
                      + (f'<br><span style="color:var(--dim)">{st["start"]} → '
                         f'{st["end"]}</span>' if st["end"] else ""))
        if r["issue"]:
            stats_line += f'<br>Incomplete preview · {_esc(r["issue"])}'
        crits = "".join(_crit_chip(c) for c in r["criteria"]) if st["days"] else ""
        out.append(f'''<div class="rec">
  <div class="top"><div class="name">{_esc(r["label"])}
    <small title="{_esc(r["basis"])}">{_esc(r["note"])}</small></div>{right}</div>
  <div class="stats">{stats_line}</div>
  {_meter(st["days"], r["required_days"], r["projectedDays"]) if r["required_days"] and not r["settled"] else ""}
  <div class="chips">{crits}</div></div>''')
    return "".join(out)


_PAIR_LABEL = {"agent": "AI agent", "agent_ctx": "AI agent with market summary",
               "mean_reversion_real": "Mean-reversion rule"}


def _render_shared(shared: list) -> str:
    rows = []
    for s in shared:
        a, b = shared_percent(s["aRet"], s["bRet"])
        window = f'<br>{s["start"]} to {s["end"]}' if s["days"] else ""
        rows.append(
            f'<tr><td>{_esc(_PAIR_LABEL.get(s["a"], s["a"]))} vs '
            f'{_esc(_PAIR_LABEL.get(s["b"], s["b"]))}{window}</td>'
            f'<td class="num" data-label="Days">{s["days"]}</td>'
            f'<td class="num" data-label="First">{_tint(a)}</td>'
            f'<td class="num" data-label="Second">{_tint(b)}</td></tr>')
    if not rows:
        return ""
    return (f'<div style="margin-top:20px"><div class="seclabel">Head-to-head, '
            f'shared days only</div><div class="table-wrap"><table class="shared"><tr><th>pair</th>'
            f'<th class="num">days</th><th class="num">first record</th>'
            f'<th class="num">second record</th></tr>{"".join(rows)}</table></div></div>')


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


def _fmt_usd(x) -> str:
    if x is None:
        return "—"
    return f"-${abs(x):,.2f}" if x < 0 else f"${x:,.2f}"


def _fmt_pnl(x) -> str:
    if x is None:
        return "—"
    c = round(x, 2)
    if c == 0:
        return "$0.00"
    color = "var(--good)" if c > 0 else "var(--bad)"
    return f'<span style="color:{color}">{"+" if c > 0 else "-"}${abs(c):,.2f}</span>'


def _render_account(acct: dict) -> str:
    """Lifetime USD summary of the persisted paper account (private only)."""
    if not acct.get("available"):
        return ('<div class="empty">Paper account summary unavailable — '
                'journal/paper_account.json is missing or unreadable.</div>')
    cells = [("Equity (USD)", acct["equityUsd"], _fmt_usd),
             ("Net P&L · since inception (USD)", acct["netUsd"], _fmt_pnl),
             ("Realized P&L · since inception (USD)", acct["realizedUsd"], _fmt_pnl),
             ("Unrealized P&L (USD)", acct["unrealizedUsd"], _fmt_pnl),
             ("Cash (USD)", acct["cashUsd"], _fmt_usd)]
    bignums = "".join(
        f'<div><div class="bignum">{fmt(v)}'
        f'<small>{_esc(label)}</small></div></div>' for label, v, fmt in cells)
    miss = ""
    if acct["missingMarks"]:
        miss = ('<div class="sub" style="margin-top:14px;color:var(--warn)">'
                'No valid cached close for '
                f'{_esc(", ".join(acct["missingMarks"]))}: unrealized, net '
                'and equity are unavailable.</div>')
    elif acct["equityUsd"] is None:
        miss = '<p style="color:var(--warn)">Mark dates differ. Portfolio totals are unavailable.</p>'
    rows = []
    for h in acct["holdings"]:
        mark = (f'{_fmt_px(h["mark"])} · {_esc(h["markDate"] or "—")}'
                if h["mark"] is not None else "—")
        rows.append(
            f'<tr><td>{_esc(h["sym"])}</td><td class="num">{h["shares"]:g}</td>'
            f'<td class="num">{_fmt_usd(h["costUsd"])}</td>'
            f'<td class="num">{mark}</td>'
            f'<td class="num">{_fmt_usd(h.get("valueUsd"))}</td>'
            f'<td class="num">{_fmt_pnl(h.get("unrealizedUsd"))}</td></tr>')
    table = ""
    if rows:
        table = ('<div class="tscroll"><table class="shared" style="margin-top:14px"><tr>'
                 '<th>symbol</th><th class="num">shares</th>'
                 '<th class="num">cost basis</th><th class="num">mark · date</th>'
                 '<th class="num">value</th><th class="num">unrealized</th></tr>'
                 + "".join(rows) + "</table></div>")
    return (f'<div class="account-figures">{bignums}</div>{miss}{table}'
            f'<div class="sub" style="margin:14px 0 0">Account date {_esc(acct["accountDate"])} · '
            f'Starting cash {_fmt_usd(acct["startingCashUsd"])} · Assumes no deposits or withdrawals.'
            ' Holdings use the dated closing prices shown above.</div>')


def _filters(rows: list[dict], *, trades: bool) -> str:
    label = "Status" if trades else "Side"
    values = sorted({_trade_status(t)[0] if trades else t["side"] for t in rows})
    options = "".join(f'<option>{_esc(value)}</option>' for value in values)
    return f'''<div class="filters" role="group" aria-label="Filter by symbol, record or {label.lower()}">
      <input type="search" placeholder="Find symbol" aria-label="Symbol">
      <select aria-label="Record"><option value="">Both agents</option>
        <option value="agent">AI agent</option><option value="agent_ctx">Market summary</option></select>
      <select aria-label="{label}"><option value="">All {"statuses" if trades else "sides"}</option>{options}</select>
      <button type="button">Clear</button><output aria-live="polite">{len(rows)} of {len(rows)}</output>
    </div>'''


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
        cards.append(f'''<div class="tcard" data-symbol="{_esc(t["sym"])}"
  data-record="{_esc(t["rid"])}" data-kind="{_esc(t["side"])}">
  <div class="ttop">{_side_chip(t["side"])}<span class="sym">{_esc(t["sym"])}</span>
    <span class="rid">{_esc(t["rid"])}</span></div>
  <div class="kv">{kv_html}</div>{reason}{inputs}
  <div class="ev">{ev}</div>{noscore and '<div style="margin-top:8px">' + noscore + '</div>'}
</div>''')
    return _filters(tickets, trades=False) + '<div class="grid3">' + "".join(cards) + "</div>"


def _trade_status(t: dict) -> tuple[str, str]:
    """(label, chip kind) for one simulated entry ticket."""
    if not t.get("fill"):
        if t.get("closed") or (t.get("markDate") and t["markDate"] > t["date"]):
            return "Missing entry", "noscore"
        return "Awaiting fill", "await"
    if t.get("closed"):
        return (("Awaiting exit fill", "await") if not t.get("exitFill")
                else ("Closed", "met"))
    return "Open", ""


def _render_trade_history(trades: list) -> str:
    """Render one row per simulated position, newest entry first."""
    if not trades:
        return '<div class="empty">No simulated trades logged yet.</div>'
    rows = []
    for t in trades:
        status, kind = _trade_status(t)
        if t.get("closed"):
            exit_cell = (f'{_fmt_px(t["exitFill"])} · '
                         f'{_esc(t.get("exitFillDate") or "—")}'
                         if t.get("exitFill") else "—")
        elif t.get("fill") is not None and t.get("mark") is not None:
            exit_cell = (f'{_fmt_px(t["mark"])} · '
                         f'{_esc(t.get("markDate") or "—")}'
                         ' <span style="color:var(--dim)">(mark)</span>')
        else:
            exit_cell = "—"
        reason = (f'<details class="treason"><summary>entry reason</summary>'
                  f'<div>{_esc(t["reason"])}</div></details>'
                  if t.get("reason") else "")
        side = "long" if t["side"] == "BUY" else "short"
        rows.append(
            f'<tr data-symbol="{_esc(t["sym"])}" data-record="{_esc(t["rid"])}" '
            f'data-kind="{_esc(status)}"><td>{_esc(t["rid"])}</td>'
            f'<td style="font-weight:600">{_esc(t["sym"])}</td>'
            f'<td><span class="chip side-{"BUY" if side == "long" else "SHORT"}">'
            f'{side}</span></td>'
            f'<td>{_esc(t["date"])}</td>'
            f'<td class="num">{_fmt_px(t["fill"])} · '
            f'{_esc(t["fillDate"] or "—")}</td>'
            f'<td class="num">{exit_cell}</td>'
            f'<td class="num">{t["held"] if t["held"] is not None else "—"}</td>'
            f'<td class="num">{t["costBps"]:g}</td>'
            f'<td class="num">{_tint(_pct(t["net"]))}</td>'
            f'<td>{_chip(status, kind)}</td>'
            f'<td>{reason}</td></tr>')
    return (_filters(trades, trades=True) + '<div class="tscroll"><table class="shared trades"><tr>'
            '<th>record</th><th>symbol</th><th>side</th>'
            '<th>entry decided</th><th class="num">entry fill · date</th>'
            '<th class="num">exit fill · mark</th><th class="num">sessions</th>'
            '<th class="num">cost bp/side</th><th class="num">net</th>'
            '<th>status</th><th>entry reason</th></tr>'
            + "".join(rows) + "</table></div>")


def _render_order_tickets(orders: list) -> str:
    if not orders:
        return '<div class="empty">No paper orders journaled yet.</div>'
    rows = []
    for o in orders:
        amt = _fmt_usd(_finite(o["amount"]))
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
        return ('<div class="stale"><div class="box bad">'
                'No scored days or price data found.</div></div>')
    cls = "box bad" if d["stale"] or not d["lastScored"] or not d["dataThrough"] else "box"
    behind = (f'{d["sessionsBehind"]} weekday session{"s" if d["sessionsBehind"] != 1 else ""} behind today'
              if d["sessionsBehind"] is not None else "freshness unknown")
    return (f'<div class="stale"><div class="{cls}">'
            f'Last scored session <b>{_esc(d["lastScored"] or "—")}</b> · '
            f'price data through <b>{_esc(d["dataThrough"] or "—")}</b> · '
            f'{_esc(behind)}.'
            f'</div></div>')


def _render_checkpoints(views: list[dict]) -> str:
    out = []
    for view in views:
        out.append(f'<section class="panel checkpoint"><div class="seclabel">{_esc(view["title"])}</div>')
        if view["source"]:
            out.append(f'<p class="sub mono">{_esc(view["source"])}</p>')
        for name, record in view["records"].items():
            kind = {"PASS": "met", "FAIL": "short", "BLOCKED": "noscore"}[record["verdict"]]
            out.append(f'<div class="rec"><b>{_esc(_PAIR_LABEL[name])}</b> '
                       f'{_chip(record["verdict"], kind)}')
            out.extend(f'<div class="stats">{_esc(row)}</div>' for row in record["rows"])
            out.append("</div>")
        if view["notes"]:
            out.append(f'<p>{_esc(view["notes"][0])}</p>')
            if len(view["notes"]) > 1:
                out.append("<details><summary>Context and caveats</summary>")
                out.extend(f'<p>{_esc(note)}</p>' for note in view["notes"][1:])
                out.append("</details>")
        out.append("</section>")
    return "".join(out)


def _plot(label: str) -> str:
    return f'''<div class="plot">
      <svg role="img" aria-label="{label}"></svg>
      <input type="range" min="0" step="1" aria-label="{label} by scored date">
    </div><output class="readout"></output>'''


def _history(rows: list) -> str:
    if len(rows) < 2:
        return '<p class="empty">The chart needs two scored days.</p>'
    points = [[day, net, dd, percent(net), percent(dd, MAX_DRAWDOWN)] for day, net, dd in rows]
    payload = _esc(json.dumps(points, allow_nan=False, separators=(",", ":")))
    return f'''<div class="history" data-points="{payload}" data-limit="{MAX_DRAWDOWN}">
      <div class="chart-top"><div class="switch" role="group" aria-label="Rule chart">
        <button type="button" aria-pressed="true">Drawdown</button>
        <button type="button" aria-pressed="false">Net return</button>
      </div><span>{_esc(rows[0][0])} to {_esc(rows[-1][0])}</span></div>
      {_plot("Rule history")}
    </div>'''


def _requirements(rule: dict) -> str:
    """Use the evaluator's status and precision, including near the cutoff."""
    if not rule["criteria"] or not rule["stats"]["days"]:
        return ""
    labels = {
        "maxdd": ("Worst drawdown", f"Limit of {abs(MAX_DRAWDOWN):.2%}"),
        "sharpe_ci_lower": ("Sharpe lower bound", "Above zero at 95% confidence"),
        "days": ("Scored days", f'At least {rule["required_days"]}'),
        "cum": ("Net return", "Above zero after costs"),
    }
    lines = {c["key"]: c for c in rule["criteria"]}
    rows = []
    for key, (name, target) in labels.items():
        check = lines[key]
        if check["atRisk"]:
            status, icon, color = "At risk", "!", "bad"
            target = check["reason"]
        elif check["ok"]:
            status, icon, color = "On track", "✓", "good"
        elif check["value"] == "n/a" or key == "days":
            status, icon, color = "Pending", "◷", "waiting"
        else:
            status, icon, color = "Limit breached" if check["locked"] else "Behind", "−", "bad"
        rows.append(f'''<li class="{color}">
          <span class="signal" aria-label="{status}" role="img">{icon}</span>
          <span>{name}<small>{_esc(target)}</small></span><strong>{_esc(check["value"])}</strong>
        </li>''')
    return f'''<aside class="requirements">
      <div class="chart-top"><h2>{rule["judge"]:%B} criteria</h2><span>All required</span></div>
      <ul>{"".join(rows)}</ul></aside>'''


def _brief(d: dict) -> str:
    rule = next((r for r in d["records"] if r["id"] == RULE), None)
    if not rule:
        return ""
    stats = rule["stats"]
    due = rule["judge"]
    if rule["settled"]:
        title = "Current rule performance"
    elif d["today"] >= due.isoformat():
        title = "Rule checkpoint due"
    elif rule["locked"]:
        title = "Drawdown crossed the limit."
    elif stats["days"]:
        title = "The rule is still under review."
    else:
        title = "Waiting for scored days."
    date_label = f'<time>{_esc(stats["end"])}</time>' if stats["end"] else ""
    headline, sep, tail = d["answer"].partition(" Over the ")
    more = (sep + tail).strip()
    benchmark = f'<p>{_esc(d["benchmark"])}</p>' if d["benchmark"] else ""
    issue = f'<p class="probs">Incomplete preview · {_esc(rule["issue"])}</p>' if rule["issue"] else ""
    policy = ""
    if d["today"] < due.isoformat() and not rule["settled"]:
        policy = f'''<div class="policy">
          <div><b>Verdict pending</b><small>First scheduled run on or after {due:%d %b %Y}</small></div>
          <span>A failed rule calls for stopping collection. March becomes unavailable if a required record ends.</span>
        </div>'''
    return f'''<section class="panel answer">
      <div class="eyebrow">Mean reversion · Preview{date_label}</div>
      <h1>{title}</h1><p class="lead">{_esc(headline)}</p>{issue}
      <div class="brief-layout">{_history(d["history"])}{_requirements(rule)}</div>
      {policy}
    </section>
    <div class="context">{f"<p>{_esc(more)}</p>" if more else ""}{benchmark}</div>'''


def _compare(d: dict) -> str:
    payload = _esc(json.dumps(d.get("comparisons", {}), allow_nan=False, separators=(",", ":")))
    warnings = "".join(
        f'<p class="probs">Incomplete preview · {_esc(_PAIR_LABEL[r["id"]])} · {_esc(r["issue"])}</p>'
        for r in d["records"] if r["id"] in _PAIR_LABEL and r["issue"])

    def picker(which, selected):
        options = "".join(f'<option value="{name}"{" selected" if name == selected else ""}>{_PAIR_LABEL[name]}</option>'
                          for name in (RULE, "agent", "agent_ctx"))
        return f'<select aria-label="{which} strategy">{options}</select>'

    return f'''<section class="panel compare" data-pairs="{payload}">
      <div class="eyebrow">Shared days · Preview</div>
      <div class="chart-top">
        <h1>Compare strategies</h1>
        <div class="switch" role="group" aria-label="Comparison window">
          <button type="button" aria-pressed="true">All shared days</button>
          <button type="button" aria-pressed="false">Last 30</button>
        </div>
      </div>
      {warnings}
      <div class="pickers">
        {picker("First", RULE)}<span>vs</span>{picker("Second", "agent")}
        <span class="period"></span>
      </div>
      <div class="summary" aria-live="polite"></div>
      {_plot("Shared net returns")}
      <p class="caption">Both returns start from the same capital and compound only on dates both records scored.</p>
    </section>
    <section class="panel"><h2>Full comparison</h2>{_render_shared(d.get("shared", []))}</section>'''


def render(d: dict, private: dict | None) -> str:
    css = Path(__file__).with_name("dashboard.css").read_text(encoding="utf-8")
    script = Path(__file__).with_name("dashboard.js").read_text(encoding="utf-8")
    badge = ('<span class="badge priv">PRIVATE · LOCAL BUILD</span>'
             if private else '<span class="badge">PUBLIC · PAPER ONLY</span>')
    tabs = ['<button class="tabbtn on" data-tab="overview">Decision brief</button>',
            '<button class="tabbtn" data-tab="compare">Compare</button>',
            '<button class="tabbtn" data-tab="records">Records</button>']
    if private:
        css += _PRIVATE_CSS
        script += _PRIVATE_FILTERS
        tabs.append('<button class="tabbtn" data-tab="tickets">Tickets</button>')
        tabs.append('<button class="tabbtn" data-tab="trades">Trade details</button>')
    records = f'''
<section class="panel"><div class="eyebrow">Forward records · Preview</div>
  <h1>Paper-trading records</h1>
  <p class="sub">The passing requirements were set before these results. Checks marked
  “on track” or “behind” can still change. Weekday projections assume on-time collection.
  A delayed first run can add days.</p>
  {_render_records(d["records"])}</section>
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
  <b>Excluded-day rate</b> (agent records): candidate sessions come from the
  price bars through the last position date, with a fallback to the position
  files. A session is excluded when any symbol's decision is missing or its
  status is other than ok. The next session for that symbol is also held out
  after a failed or undecided date. Only permanent exclusions count toward
  the projected minimum exclusion rate.<br>
  <a href="{_esc(d["actionsUrl"])}" style="color:var(--acc)">Run &amp; cancel history on GitHub Actions</a>
</div>
</details>'''
    tickets_page = trades_page = ""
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
        trades_page = f'''
<section class="panel"><div class="seclabel">Paper account</div>
  <p class="sub">Lifetime summary of the persisted paper account
  (journal/paper_account.json), marked at the latest cached closes.</p>
  {_render_account(private["account"])}</section>
<section class="panel"><div class="seclabel">Simulated trade history</div>
  <p class="sub">Simulated agent positions, newest entry first. Open returns use the latest
  cached close and entry cost. Closed returns include entry and exit costs.</p>
  {_render_trade_history(private["trades"])}</section>'''
    probs = ""
    if d["problems"]:
        probs = ('<div class="probs">' + "".join(
            f"<div>could not build {escape(p)}</div>" for p in d["problems"]) + "</div>")
    pages = (f'<div class="page" id="page-overview">{_render_checkpoints(d["checkpoints"])}{_brief(d)}</div>'
             f'<div class="page" id="page-compare" hidden>{_compare(d)}</div>'
             f'<div class="page" id="page-records" hidden>{records}</div>'
             + (f'<div class="page" id="page-tickets" hidden>{tickets_page}</div>'
                f'<div class="page" id="page-trades" hidden>{trades_page}</div>'
                if private else ""))
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="referrer" content="no-referrer">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Paper desk · rhagent</title>
<style>{css}</style></head>
<body>
<header class="top">
  <div class="brand"><span class="mark" aria-hidden="true"><i></i><i></i><i></i></span>Paper desk</div>
  <nav class="tabs" aria-label="Dashboard">{"".join(tabs)}</nav>
  {badge}
</header>
{_stale_banner(d)}
<main class="wrap">{probs}{pages}
  <footer class="foot">rhagent · Paper trading only · Not investment advice.
  {'Private build includes agent memory, decision reasons and paper orders.' if private else ''}</footer>
</main>
<script>{script}</script>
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
    ap.add_argument("--out", type=Path,
                    help="output HTML path (site/index.html or state/private.html for --private)")
    ap.add_argument("--bars-yaml", default=str(REPO / "bars.yaml"),
                    help="hypothesis pipeline file (default: <repo>/bars.yaml)")
    ap.add_argument("--experiments", default=str(REPO / "experiments" / "results.jsonl"),
                    help="experiments ledger (default: <repo>/experiments/results.jsonl)")
    ap.add_argument("--checkpoint-repo", type=Path,
                    help="repository with fetched origin/paper-state history")
    ap.add_argument("--private", action="store_true",
                    help="include Tickets, Trade details and agent "
                         "memory. LOCAL ONLY -- never wire into CI.")
    ap.add_argument("--open", action="store_true", help="open the page in a browser")
    args = ap.parse_args(argv)

    out = args.out or Path("state/private.html" if args.private else "site/index.html")
    if out.is_symlink() or out.suffix.lower() not in {".html", ".htm"}:
        ap.error("Choose an HTML file that is not a symlink")
    if args.private and any(in_directory(out, site) for site in (Path("site"), REPO / "site")):
        ap.error("Keep private dashboards outside the public site directory")
    if args.private and not private_destination(out):
        ap.error("Private dashboards inside a repository require an untracked, ignored destination")

    journal, data_dir = Path(args.journal_dir), Path(args.data_dir)
    today = datetime.now(timezone.utc).date()
    data = _build(journal, data_dir, Path(args.bars_yaml),
                  Path(args.experiments), today, args.checkpoint_repo)
    private = (_build_private(journal, data_dir, data["problems"])
               if args.private else None)
    html = render(data, private)

    with atomic_output(out) as tmp:
        tmp.write_text(html, encoding="utf-8")
    print(f"wrote {out} ({'private' if args.private else 'public'} build, "
          f"{len(html) // 1024} KiB)")
    if args.open:
        webbrowser.open(out.resolve().as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
