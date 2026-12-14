"""Read paper evidence and evaluate the published bar, independently of the clock."""
from __future__ import annotations

import math
from datetime import date
from pathlib import Path

import exchange_calendars as xcals
import numpy as np
import pandas as pd

from .backtest import drawdowns
from .bar_lock import (
    DRAWDOWN_TOLERANCE, EXCLUDED_LIMIT, MAX_DRAWDOWN, EvidenceError,
    date_detail, dated_frame, locked, sessions_left,
)
from .evidence import read_json
from .evaluate_robust import bootstrap_sharpe_ci

RULE = "mean_reversion_real"
RECORDS = (RULE, "agent", "agent_ctx")
JUDGE_DATES = {RULE: date(2027, 2, 2), "agent": date(2027, 2, 2), "agent_ctx": date(2027, 3, 2)}
MIN_DAYS = {RULE: 110, "agent": 90, "agent_ctx": 90}
AGENT_RECORDS = ("agent", "agent_ctx")

WARNINGS = (
    "Both agents changed models on 2026-09-03 and 2026-11-12. The third model later "
    "decided 18 trading days from 2026-10-19 through 2026-11-12 under the retry rule.",
    "Every agent call failed from 2026-10-28 through 2026-11-04. Those dates were retried.",
    "Bad HON prices inflated 20-day volatility in six decisions from 2026-07-24 to "
    "2026-07-31. The estimated impact was at most 0.2% of the record return.",
    "Rebuilding the 65-stock list annually reduced backtest Sharpe from 0.54 to 0.36. "
    "Missing delisted names make 0.36 an upper bound.",
    "Frozen returns omit the close-to-next-open gap on exits. Corrections are for information only.",
    "SPY buy-and-hold provides context only.",
)


def read_returns(record_dir: Path, *, allow_empty: bool = False) -> pd.Series:
    if (record_dir / ".pending").exists() or (record_dir / ".pending").is_symlink():
        raise EvidenceError("forward record update pending")
    frame = dated_frame(record_dir / "returns.csv", ["net"])
    if frame.empty and not allow_empty:
        raise EvidenceError("returns.csv: no scored days")
    return frame["net"].astype(float)


def _run(record_dir: Path) -> dict:
    path = record_dir / "run.json"
    if path.is_symlink() or not path.is_file():
        raise EvidenceError("run.json: missing or unsafe file")
    try:
        run = read_json(path)
    except ValueError as exc:
        raise EvidenceError("run.json: unreadable metadata") from exc
    if not isinstance(run, dict):
        raise EvidenceError("run.json: invalid metadata")
    return run


def _validate_run(run: dict, name: str, config: dict, series: pd.Series) -> None:
    try:
        cfg = config["strategy"]
        expected = {"run_id": name, "engine": "agent" if name in AGENT_RECORDS else cfg["name"],
                    "symbols": cfg["universe"], "cost_bps": cfg["cost_bps"],
                    "fill_mode": cfg["fill_mode"]}
    except (KeyError, TypeError) as exc:
        raise EvidenceError("config.yaml: incomplete strategy configuration") from exc
    for field, value in expected.items():
        if run.get(field) != value or (field == "cost_bps" and type(run[field]) not in (int, float)):
            raise EvidenceError(f"run.json: mismatched {field}")
    if not run["symbols"]:
        raise EvidenceError("run.json: empty symbols")
    if name in AGENT_RECORDS and run.get("market_context") is not (name == "agent_ctx"):
        raise EvidenceError("run.json: mismatched market_context")
    for field, day in (("start", series.index[0]), ("end", series.index[-1])):
        raw = run.get(field)
        if (not isinstance(raw, str) or raw[:10] != day.date().isoformat()
                or pd.to_datetime(raw, format="ISO8601", errors="coerce") != day):
            raise EvidenceError(f"run.json: mismatched {field}")
    if not series.index.isin(xcals.get_calendar("XNYS").sessions).all():
        raise EvidenceError("returns.csv: non-session date")


def _calendar(record_dir: Path, data_dir: Path, run: dict, series: pd.Series, agent: bool) -> dict:
    detail = date_detail(record_dir, run, series, data_dir=data_dir, agent=agent, strict=True)
    if agent:
        if not detail["den"] or not set(series.index) <= detail["candidates"]:
            raise EvidenceError("returns.csv: scored date outside position window")
        if set(series.index).intersection(detail["dates"]):
            raise EvidenceError("returns.csv: scored date excluded by positions")
    return detail


def load_record(state: Path, name: str, config: dict) -> tuple[pd.Series, dict | None]:
    """Strict input boundary for a checkpoint, using its pinned configuration."""
    if name not in RECORDS:
        raise EvidenceError("unknown record")
    record_dir = state / "journal" / "forward" / name
    series, run = read_returns(record_dir), _run(record_dir)
    _validate_run(run, name, config, series)
    agent = name in AGENT_RECORDS
    detail = _calendar(record_dir, state / "data", run, series, agent)
    return series, detail if agent else None


def preview_record(record_dir: Path, data_dir: Path, name: str, config: dict) -> dict:
    """Allow a partial local calendar for diagnostics only. Never certify it."""
    series = read_returns(record_dir, allow_empty=True)
    issue = None
    run = {}
    agent = name in AGENT_RECORDS
    try:
        run = _run(record_dir)
        if series.empty:
            raise EvidenceError("returns.csv: no scored days")
        _validate_run(run, name, config, series)
        calendar = _calendar(record_dir, data_dir, run, series, agent)
    except EvidenceError as exc:
        issue = str(exc)
        calendar = date_detail(record_dir, run, series, data_dir=data_dir, agent=agent)
    info = {"dir": record_dir, "run": run, "series": series, "calendar": calendar,
            "issue": issue}
    if agent:
        info["excluded"] = calendar
    return info


def metrics(s: pd.Series) -> dict:
    if s.empty:
        return {"days": 0, "start": None, "end": None, "cum": 0.0, "maxdd": 0.0,
                "drawdown_date": None, "sharpe_lo": None, "sharpe_hi": None}
    if (not isinstance(s.index, pd.DatetimeIndex) or s.index.hasnans
            or not s.index.is_unique or not s.index.is_monotonic_increasing
            or not s.index.equals(s.index.normalize()) or not np.isfinite(s).all()):
        raise EvidenceError("returns.csv: invalid dates or values")
    equity = (1.0 + s).cumprod()
    drawdown = drawdowns(equity)
    lo, hi = bootstrap_sharpe_ci(s)
    cum, maxdd = float(equity.iloc[-1] - 1), float(drawdown.min())
    if not all(math.isfinite(v) for v in (cum, maxdd, lo, hi) if v is not None):
        raise EvidenceError("returns.csv: non-finite metrics")
    return {"days": len(s), "start": s.index[0].date().isoformat(),
            "end": s.index[-1].date().isoformat(), "cum": cum, "maxdd": maxdd,
            "drawdown_date": drawdown.idxmin().date().isoformat(), "sharpe_lo": lo,
            "sharpe_hi": hi}


def shared_returns(a: pd.Series, b: pd.Series) -> dict:
    idx = a.index.intersection(b.index)
    if idx.empty:
        return {"days": 0, "start": None, "end": None, "left_cum": None, "right_cum": None}
    left, right = (float((1.0 + s[idx]).prod() - 1.0) for s in (a, b))
    if not math.isfinite(left) or not math.isfinite(right):
        raise EvidenceError("returns.csv: non-finite shared returns")
    return {"days": len(idx), "start": idx[0].date().isoformat(),
            "end": idx[-1].date().isoformat(), "left_cum": left, "right_cum": right}


def _line(key, label, value, threshold, passed, reason=None) -> dict:
    return {"key": key, "label": label, "value": value, "threshold": threshold,
            "comparison": threshold.split()[0], "passed": bool(passed),
            "reason": None if passed else reason or "threshold_not_met"}


def score_record(name: str, m: dict, excluded: tuple[int, int],
                 comparisons: dict[str, dict]) -> dict:
    """Build each criterion from its raw operands, including on report verification."""
    lines = [_line("days", "scored days", m["days"],
                   f">= {MIN_DAYS[name]}", m["days"] >= MIN_DAYS[name])]
    if name == RULE:
        lines += [
            _line("cum", "cumulative net return", m["cum"], "> 0", m["cum"] > 0),
            _line("sharpe_ci_lower", "Sharpe CI lower", m["sharpe_lo"], "> 0",
                  m["sharpe_lo"] is not None and m["sharpe_lo"] > 0,
                  "insufficient_days" if m["sharpe_lo"] is None else None),
            _line("maxdd", "max drawdown", m["maxdd"], f">= {MAX_DRAWDOWN:.2%}",
                  not locked("maxdd", max_drawdown=m["maxdd"])),
        ]
    else:
        def comparison(other: str) -> dict:
            strict = other == "agent"
            shared = comparisons.get(other)
            if shared is None:
                shared = {"days": 0, "start": None, "end": None, "left_cum": None, "right_cum": None}
            left, right = shared["left_cum"], shared["right_cum"]
            passed = shared["days"] > 0 and (left > right if strict else left >= right)
            reason = None if shared["days"] else (
                "no_shared_days" if other in comparisons else "missing_comparator")
            return _line("agent_shared" if strict else "rule_shared",
                         f"shared-days cumulative net return vs {other}",
                         {"left": name, "right": other, **shared}, ">" if strict else ">=", passed, reason)

        num, den = excluded
        frac = num / den if den else None
        lines += [
            comparison(RULE),
            _line("excluded", "excluded for failed decisions",
                  {"excluded": num, "candidate": den, "fraction": frac},
                  f"< {EXCLUDED_LIMIT:.0%}", frac is not None and frac < EXCLUDED_LIMIT,
                  "no_candidates" if frac is None else None),
        ]
        if name == "agent_ctx":
            lines.append(comparison("agent"))
    return {"judge_date": JUDGE_DATES[name], "metrics": m, "lines": lines,
            "pass": all(line["passed"] for line in lines)}


def judge(series: dict[str, pd.Series], excluded: dict[str, tuple[int, int]]) -> dict:
    """Pure comparisons. Only checkpoint publication can certify the evidence."""
    results = {}
    for i, name in enumerate(RECORDS):
        if name in series:
            comparisons = {other: shared_returns(series[name], series[other])
                           for other in RECORDS[:i] if other in series}
            results[name] = score_record(name, metrics(series[name]), excluded.get(name, (0, 0)),
                                         comparisons)
    return results


def forecast(series: pd.Series, detail: dict | None, day: date, minimum: int) -> tuple[int | None, dict]:
    """Optimistic upper bounds if the first scheduled run is on time."""
    if series.empty and (not detail or detail["last_pos"] is None):
        return None, {}
    remaining = sessions_left(detail, series, day)
    gaps = sum(d.date() <= day for d in detail["reachable"]) if detail else 0
    projected = len(series) + gaps + remaining
    risks = {}
    if len(series) and locked("days", days=len(series) + gaps, required_days=minimum,
                              remaining_bdays=remaining):
        risks["days"] = f"at most {projected} of {minimum} scored days by {day}"
    if detail and locked("excluded", excluded=len(detail["permanent"]),
                         candidate=detail["den"], remaining_bdays=remaining):
        n = len(detail["permanent"])
        risks["excluded"] = (f"{n} permanent exclusion{'s' if n != 1 else ''} in at most "
                             f"{detail['den'] + remaining} candidate days by {day}")
    return projected, risks


def percent(x: float | None, boundary: float = 0.0) -> str:
    if x is None:
        return "n/a"
    # Don't turn a small positive return into zero or a breach into a tie.
    tolerance = DRAWDOWN_TOLERANCE if boundary == MAX_DRAWDOWN else 0
    if abs(x - boundary) > tolerance and round(x * 100, 2) == boundary * 100:
        return f"{x * 100:+.16g}%"
    return f"{x:+.2%}"


def shared_percent(left, right) -> tuple[str, str]:
    a, b = percent(left), percent(right)
    if a == b and left != right:
        return f"{left * 100:+.17g}%", f"{right * 100:+.17g}%"
    return a, b


def _number(x) -> str:
    if x is None:
        return "n/a"
    return f"{x:.3g}" if 0 < abs(x) < 0.0005 else f"{x:.3f}"


def line_value(line: dict) -> str:
    key, v = line["key"], line["value"]
    if key == "days":
        return str(v)
    if key in ("cum", "maxdd"):
        return percent(v, MAX_DRAWDOWN if key == "maxdd" else 0)
    if key == "sharpe_ci_lower":
        return _number(v)
    if key == "excluded":
        rate = percent(v["fraction"], EXCLUDED_LIMIT).lstrip("+")
        return f"{v['excluded']} / {v['candidate']} candidate days = {rate}"
    if not v["days"]:
        return "missing comparator" if line.get("reason") == "missing_comparator" else "no shared days"
    a, b = shared_percent(v["left_cum"], v["right_cum"])
    return (f"{v['days']} shared days ({v['start']} to {v['end']}) · "
            f"{v['left']} {a} {line['threshold']} {v['right']} {b}")


def criterion(line: dict) -> str:
    threshold = "" if line["key"].endswith("_shared") else " " + line["threshold"]
    return f"{line['label']}: {line_value(line)}{threshold}"


def metrics_text(m: dict) -> str:
    dates = f"{m['start']} to {m['end']} · " if m.get("start") else ""
    trough = f" on {m['drawdown_date']}" if m.get("drawdown_date") else ""
    return (f"{dates}{m['days']} scored days · net {percent(m['cum'])} · "
            f"drawdown {percent(m['maxdd'], MAX_DRAWDOWN)}{trough} · "
            f"95% Sharpe interval [{_number(m['sharpe_lo'])}, {_number(m['sharpe_hi'])}]")


def recommendation(results: dict) -> str:
    """Only call with February or March results from a verified report."""
    if RULE in results:
        if not results[RULE]["pass"]:
            return ("The rule showed no evidence of edge. The February stop rule calls for "
                    "ending daily collection. Nothing goes live, even if the agent passed.")
        if "agent" not in results:
            return "The rule passed. The control verdict is blocked."
        if results["agent"]["pass"]:
            return "Both passed. The agent qualifies for rung 4 and the rule stays as the control."
        return "The rule qualifies for rung 4. The February decision calls for retiring the control agent."
    if "agent_ctx" in results:
        ctx = results["agent_ctx"]
        passed = {line["key"]: line["passed"] for line in ctx["lines"]}
        if not passed["agent_shared"]:
            return "Market context did not beat the control. Retire the context tick."
        if not passed["rule_shared"]:
            return "Context beat the control but fell short of the rule. It qualifies as the new control."
        if ctx["pass"]:
            return "Context passed all four criteria and qualifies to replace the control."
    return ""


def checkpoint_views(repo: Path | None, today: date) -> list[dict]:
    """Present only verified aggregates. The local clock may signal pending, never finality."""
    if repo is None:
        return _checkpoint_views({}, today)
    from .checkpoints import read_checkpoints

    try:
        return _checkpoint_views(read_checkpoints(repo), today)
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError):
        # Never expose a path, Git diagnostic or malformed report contents.
        return [{"date": None, "title": "Checkpoint history could not be verified",
                 "status": "blocked", "records": {}, "notes": [], "source": ""}]


def _checkpoint_views(reports: dict, today: date) -> list[dict]:
    views = []
    for day in sorted(set(JUDGE_DATES.values())):
        key = day.isoformat()
        report = reports.get(key)
        if report is None and today < day:
            continue
        view = {"date": key, "title": key, "status": "pending", "records": {}, "notes": [], "source": ""}
        views.append(view)
        if report is None:
            view["title"] += " · Pending verified evidence from the first scheduled run"
            continue
        status = report["status"]
        view["status"] = status
        if status == "unavailable":
            view["title"] += " · March unavailable"
            view["notes"].append(report["reason"])
            if report.get("stop_change"):
                view["source"] = f"Collection change {report['stop_change']}"
            continue
        view["title"] += " · Verified checkpoint"
        source = f"Run {report['run_id']}"
        if report.get("created_at"):
            source += f" · {report['created_at']}"
        if report["state_sha"]:
            source += f" · Evidence {report['state_sha']}"
        view["source"] = f"{source} · Source {report['code_sha']}"
        if status == "blocked":
            view["title"] += " · BLOCKED"
            view["notes"].append("The first scheduled attempt did not preserve its evidence.")
            continue
        for name in RECORDS:
            if JUDGE_DATES[name] != day:
                continue
            result = report["results"].get(name)
            if result is None:
                view["status"] = "blocked"
                rows = [report["blocked"].get(name, "No verified result")]
                verdict = "BLOCKED"
            else:
                verdict = "PASS" if result["pass"] else "FAIL"
                rows = [metrics_text(result["metrics"])]
                for line in result["lines"]:
                    outcome = "PASS" if line["passed"] else "FAIL"
                    rows.append(f"{outcome} · {criterion(line)}")
            view["records"][name] = {"verdict": verdict, "rows": rows}
        context = report["context"]
        notes = [recommendation(report["results"]), context["spy"]]
        for name in RECORDS:
            if name in context["corrected"]:
                notes.append(f"Exit-gap correction (information only) · {name} · "
                             f"{metrics_text(context['corrected'][name])}")
        notes += [context.get("corrected_reason"), *context["warnings"]]
        view["notes"] = [note for note in notes if note]
    return views
