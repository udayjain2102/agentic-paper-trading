#!/usr/bin/env python3
"""Print the pass/fail verdict for each judged forward record.

Judges exactly the bar written down in README.md, "The bar, written down
(2026-09-03)". Reads the frozen records from a checkout of the paper-state
branch (--state) and imports rhagent from this script's own repo, not the
state checkout's older src/.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from rhagent.bar_lock import EXCLUDED_LIMIT, MAX_DRAWDOWN, locked  # noqa: E402
from rhagent.evaluate_robust import bootstrap_sharpe_ci  # noqa: E402

RECORDS = ("mean_reversion_real", "agent", "agent_ctx")
JUDGE_DATES = {
    "mean_reversion_real": date(2027, 2, 2),
    "agent": date(2027, 2, 2),
    "agent_ctx": date(2027, 3, 2),
}
MIN_DAYS = {"mean_reversion_real": 110, "agent": 90, "agent_ctx": 90}
AGENT_RECORDS = {"agent", "agent_ctx"}
_DRAWDOWN_TOLERANCE = 1e-12


def _metrics(s: pd.Series) -> dict:
    n = len(s)
    if n == 0:
        return {"days": 0, "cum": 0.0, "maxdd": 0.0,
                "sharpe_lo": None, "sharpe_hi": None}
    eq = (1.0 + s).cumprod()
    cum = float(eq.iloc[-1] - 1.0)
    maxdd = float((eq / eq.cummax() - 1.0).min())
    lo, hi = bootstrap_sharpe_ci(s)
    return {"days": n, "cum": cum, "maxdd": maxdd,
            "sharpe_lo": lo, "sharpe_hi": hi}


def _shared_cum(a: pd.Series, b: pd.Series) -> tuple[float, float, int]:
    idx = a.index.intersection(b.index)
    if len(idx) == 0:
        return 0.0, 0.0, 0
    return (float((1.0 + a[idx]).prod() - 1.0),
            float((1.0 + b[idx]).prod() - 1.0), len(idx))


def _line(key, label, value, threshold, passed) -> dict:
    return {"key": key, "label": label, "value": value,
            "threshold": threshold, "passed": bool(passed)}


def _excluded_line(name, excluded) -> dict:
    num, den = excluded.get(name, (0, 0))
    frac = num / den if den else None
    return _line("excluded", "excluded for failed decisions",
                 {"excluded": num, "candidate": den, "fraction": frac},
                 f"< {EXCLUDED_LIMIT * 100:.0f}%",
                 den > 0 and frac is not None and frac < EXCLUDED_LIMIT)


def judge(series: dict[str, pd.Series],
          excluded: dict[str, tuple[int, int]]) -> dict:
    """Pure verdict: frozen series + excluded counts -> per-line PASS/FAIL.

    Takes no corrected/exit-gap input; those figures are display-only and are
    computed separately for printing.
    """
    results = {}
    metrics = {name: _metrics(s) for name, s in series.items()}
    have_rule = "mean_reversion_real" in series
    have_agent = "agent" in series

    for name in RECORDS:
        if name not in series:
            continue
        m = metrics[name]
        lines = [_line("days", "scored days", m["days"],
                       f">= {MIN_DAYS[name]}", m["days"] >= MIN_DAYS[name])]

        if name == "mean_reversion_real":
            lines += [
                _line("cum", "cumulative net return", m["cum"], "> 0",
                      m["cum"] > 0),
                _line("sharpe_ci_lower", "Sharpe CI lower", m["sharpe_lo"],
                      "> 0",
                      m["sharpe_lo"] is not None and m["sharpe_lo"] > 0),
                _line("maxdd", "max drawdown", m["maxdd"], f">= {MAX_DRAWDOWN:.2%}",
                      m["maxdd"] >= MAX_DRAWDOWN - _DRAWDOWN_TOLERANCE),
            ]
        elif name == "agent":
            if have_rule:
                ca, cb, n = _shared_cum(series[name], series["mean_reversion_real"])
                shared = {"left": name, "right": "mean_reversion_real",
                          "left_cum": ca, "right_cum": cb, "days": n}
                ok = n > 0 and ca >= cb
            else:
                shared = {"left": name, "right": "mean_reversion_real",
                          "left_cum": None, "right_cum": None, "days": 0}
                ok = False
            lines += [
                _line("rule_shared", "shared-days cumulative net return vs "
                      "mean_reversion_real", shared, ">=", ok),
                _excluded_line(name, excluded),
            ]
        elif name == "agent_ctx":
            if have_rule:
                ca, cb, n = _shared_cum(series[name], series["mean_reversion_real"])
                rule_shared = {"left": name, "right": "mean_reversion_real",
                               "left_cum": ca, "right_cum": cb, "days": n}
                ok_rule = n > 0 and ca >= cb
            else:
                rule_shared = {"left": name, "right": "mean_reversion_real",
                               "left_cum": None, "right_cum": None, "days": 0}
                ok_rule = False
            if have_agent:
                ca, cb, n = _shared_cum(series[name], series["agent"])
                agent_shared = {"left": name, "right": "agent",
                                "left_cum": ca, "right_cum": cb, "days": n}
                ok_agent = n > 0 and ca > cb
            else:
                agent_shared = {"left": name, "right": "agent",
                                "left_cum": None, "right_cum": None, "days": 0}
                ok_agent = False
            lines += [
                _line("rule_shared", "shared-days cumulative net return vs "
                      "mean_reversion_real", rule_shared, ">=", ok_rule),
                _excluded_line(name, excluded),
                _line("agent_shared", "shared-days cumulative net return vs "
                      "agent (control)", agent_shared, ">", ok_agent),
            ]

        results[name] = {
            "judge_date": JUDGE_DATES[name],
            "metrics": m,
            "lines": lines,
            "pass": all(line["passed"] for line in lines),
        }
    return results


def _pos_frames(record_dir: Path) -> dict[str, pd.DataFrame]:
    frames = {}
    for path in sorted(record_dir.glob("pos_*.csv")):
        df = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
        if len(df):
            frames[path.stem.removeprefix("pos_")] = df
    return frames


def _excluded_detail(record_dir: Path, run: dict, returns: pd.Series,
                     *, state: Path | None = None) -> dict:
    frames = _pos_frames(record_dir)
    bar_paths = {sym: state / "data" / f"{sym}.csv" for sym in run.get("symbols", [])} \
        if state is not None else {}
    from_bars = bool(bar_paths) and all(path.is_file() for path in bar_paths.values())
    empty = {"num": 0, "den": 0, "dates": [], "ever_failed": (0, None),
             "missing_from_returns": None, "last_pos": None, "from_bars": from_bars}
    if not frames:
        return empty

    all_dates = set().union(*(set(df.index) for df in frames.values()))
    start_raw = run.get("start")
    start = pd.Timestamp(start_raw) if start_raw else None
    last_pos = max(df.index.max() for df in frames.values())
    bar_dates = {
        sym: pd.DatetimeIndex(pd.read_csv(path, usecols=["date"],
                                          parse_dates=["date"])["date"])
        .unique().sort_values()
        for sym, path in bar_paths.items()
    } if from_bars else {}
    candidate_dates = set().union(*bar_dates.values()) if from_bars else all_dates
    candidates = {d for d in candidate_dates
                  if (start is None or d >= start) and d <= last_pos}
    sorted_candidates = sorted(candidates)
    cand_rank = {d: i for i, d in enumerate(sorted_candidates)}

    excluded: set = set()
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

    ever_failed_dates = set()
    decisions = record_dir / "decisions.jsonl"
    if decisions.exists():
        for line in decisions.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("status") != "failed" or not row.get("date"):
                continue
            try:
                d = pd.Timestamp(row["date"])
            except (TypeError, ValueError):
                continue
            if d in candidates:
                ever_failed_dates.add(d)
    den = len(candidates)
    ever_frac = len(ever_failed_dates) / den if den else None

    missing = None
    if len(returns) and start is not None:
        last_ret = returns.index.max()
        window = {d for d in all_dates if start <= d <= last_ret}
        missing = len(window - set(returns.index))

    return {"num": len(excluded), "den": den,
            "dates": sorted(excluded),
            "ever_failed": (len(ever_failed_dates), ever_frac),
            "missing_from_returns": missing, "last_pos": last_pos,
            "from_bars": from_bars}


def _fixed_returns(bars: pd.DataFrame, pos: pd.Series, cost_bps: float) -> pd.Series:
    from rhagent.backtest import net_returns

    buggy = net_returns(bars, pos, cost_bps, "next_open")
    close = bars["close"].astype(float)
    open_ = bars["open"].astype(float)
    p = pos.reindex(close.index).fillna(0).astype(float)
    turnover = p.diff().abs()
    turnover.iloc[0] = abs(p.iloc[0])
    gap = open_.shift(-1) / close - 1.0
    add = (p.shift(1).fillna(0) * gap).where(turnover > 0, 0.0)
    return buggy + add.reindex(buggy.index).fillna(0.0)


def _corrected(state: Path, infos: dict) -> tuple[dict, str | None]:
    data_dir = state / "data"
    if not data_dir.is_dir():
        return {}, "unavailable (no price cache)"
    cfg = yaml.safe_load((state / "config.yaml").read_text())
    from rhagent.strategies import build

    out = {}
    for name, info in infos.items():
        run = info["run"]
        recorded = info["series"]
        fixes = {}
        for sym in run["symbols"]:
            bars = pd.read_csv(data_dir / f"{sym}.csv",
                               parse_dates=["date"]).set_index("date").sort_index()
            if run["engine"] == "agent":
                pos = pd.read_csv(info["dir"] / f"pos_{sym}.csv",
                                  parse_dates=["date"]).set_index("date")["pos"]
            else:
                strat = build(run["engine"], cfg["strategy"]["params"])
                pos = strat.positions(bars)
                if cfg["strategy"].get("overlay") == "conviction":
                    from rhagent.overlay import apply_conviction
                    pos = apply_conviction(pos, strat.signal(bars))
            pos = pos.reindex(bars.index)
            fixes[sym] = _fixed_returns(bars, pos, run["cost_bps"])
        out[name] = pd.concat(fixes, axis=1).reindex(recorded.index).mean(axis=1)
    return out, None


def _pct(x) -> str:
    return "n/a" if x is None else f"{x * 100:+.2f}%"


def _num(x) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def _sharpe_ci(m: dict) -> str:
    if m["sharpe_lo"] is None:
        return "n/a"
    return f"[{m['sharpe_lo']:.3f}, {m['sharpe_hi']:.3f}]"


def _sessions_left(last: pd.Timestamp, judge_date: date) -> int:
    # Weekdays include market holidays, giving a conservative upper bound.
    return len(pd.bdate_range(last + pd.Timedelta(days=1), judge_date))


def _line_status(name: str, line: dict, judge_date: date, today: date,
                 info: dict) -> tuple[str, str | None]:
    """Return the display status and, for a locked line, its explanation."""
    if line["passed"]:
        return "PASS", None
    if today >= judge_date:
        return "FAIL", None

    key = line["key"]
    value = line["value"]
    if key == "maxdd" and locked(key, max_drawdown=value,
                                 drawdown_tolerance=_DRAWDOWN_TOLERANCE):
        eq = (1.0 + info["series"]).cumprod()
        reached = (eq / eq.cummax() - 1.0).idxmin().date()
        return "FAILED (locked)", (f"it fell {-value:.2%} from its peak "
                                  f"on {reached}, beyond the {abs(MAX_DRAWDOWN):.0%} limit.")
    if key == "days" and value:
        sessions = _sessions_left(info["series"].index.max(), judge_date)
        minimum = MIN_DAYS[name]
        if locked(key, days=value, required_days=minimum, remaining_bdays=sessions):
            return "FAILED (locked)", (f"it has {value} scored days and at most "
                                      f"{sessions} sessions left before "
                                      f"{judge_date}, short of {minimum}.")
    if key == "excluded" and info["excluded"]["last_pos"] is not None:
        sessions = _sessions_left(info["excluded"]["last_pos"], judge_date)
        if locked(key, excluded=value["excluded"], candidate=value["candidate"],
                  remaining_bdays=sessions):
            maximum = value["candidate"] + sessions
            return "FAILED (locked)", (f"{value['excluded']} excluded days "
                                      f"already reach {EXCLUDED_LIMIT:.0%} of the most candidate "
                                      f"days possible by {judge_date} ({maximum}).")
    return "SHORT", None


def _line_text(line: dict, status: str, corrected: dict,
               corr_metrics: dict | None) -> str:
    key = line["key"]
    if key == "days":
        value = str(line["value"])
        corr = ""
    elif key == "cum":
        value = _pct(line["value"])
        corr = (f"; corrected cum {_pct(corr_metrics['cum'])}"
                if corr_metrics else "")
    elif key == "sharpe_ci_lower":
        value = _num(line["value"])
        corr = (f"; corrected Sharpe CI lower {_num(corr_metrics['sharpe_lo'])}"
                if corr_metrics else "")
    elif key == "maxdd":
        value = _pct(line["value"])
        corr = (f"; corrected maxdd {_pct(corr_metrics['maxdd'])}"
                if corr_metrics else "")
    elif key in ("rule_shared", "agent_shared"):
        v = line["value"]
        if v["left_cum"] is None:
            value = "n/a"
            corr = ""
        else:
            value = (f"{v['days']} shared days: {v['left']} "
                     f"{_pct(v['left_cum'])} vs {v['right']} {_pct(v['right_cum'])}")
            corr = ""
            if v["left"] in corrected and v["right"] in corrected:
                ca, cb, cn = _shared_cum(corrected[v["left"]], corrected[v["right"]])
                corr = (f"; corrected {v['left']} {_pct(ca)} vs "
                        f"{v['right']} {_pct(cb)} over {cn} shared days")
    elif key == "excluded":
        v = line["value"]
        frac = v["fraction"]
        value = (f"{v['excluded']} / {v['candidate']} candidate days"
                 + (f" = {frac * 100:.2f}%" if frac is not None else ""))
        corr = ""
    else:
        value = str(line["value"])
        corr = ""
    return f"{line['label']}: {value} {line['threshold']} -> {status}{corr}"


def _print_record(name: str, result: dict, info: dict, corrected: dict,
                  corrected_note: str | None, today: date,
                  statuses: list[str]) -> None:
    jd = result["judge_date"]
    print(f"== {name} (judge date {jd.isoformat()}) ==")
    if today < jd:
        print(f"PREVIEW, not the judgment (judged on the first run on or after "
              f"{jd.isoformat()})")
    corr_metrics = _metrics(corrected[name]) if name in corrected else None
    for i, (line, status) in enumerate(zip(result["lines"], statuses), 1):
        print(f"{i}. {_line_text(line, status, corrected, corr_metrics)}")

    m = result["metrics"]
    frozen = (f"cum {_pct(m['cum'])}, maxdd {_pct(m['maxdd'])}, "
              f"Sharpe CI {_sharpe_ci(m)}")
    if corr_metrics is not None:
        fixed = (f"cum {_pct(corr_metrics['cum'])}, "
                 f"maxdd {_pct(corr_metrics['maxdd'])}, "
                 f"Sharpe CI {_sharpe_ci(corr_metrics)}")
        print(f"metrics: frozen {frozen}; exit-gap corrected (info only, Codex "
              f"ruling 2026-12-04): {fixed}")
    else:
        note = corrected_note or "unavailable"
        print(f"metrics: frozen {frozen}; exit-gap corrected: {note}")

    detail = info.get("excluded")
    if detail is not None:
        num, den = detail["num"], detail["den"]
        frac = num / den if den else None
        print(f"excluded for failed decisions: {num} / {den} candidate days"
              + (f" = {frac * 100:.2f}%" if frac is not None else ""))
        dates = ", ".join(d.date().isoformat() for d in detail["dates"])
        print(f"excluded dates: {dates if dates else 'none'}")
        ever_n, ever_frac = detail["ever_failed"]
        ever_txt = (f"{ever_n} / {den} = {ever_frac * 100:.2f}%"
                    if ever_frac is not None else f"{ever_n} / {den}")
        print(f"info, not the criterion (Codex ruling 2026-12-04): ever failed "
              f"in decisions.jsonl on {ever_txt} candidate days")
        missing = detail["missing_from_returns"]
        if missing is not None:
            print(f"info: {missing} date(s) in [run.start, last returns.csv date] "
                  f"missing from returns.csv")
        if not detail["from_bars"]:
            print("candidate dates from pos files (no price cache): "
                  "a bar skipped by every symbol would be missed")
    if "FAILED (locked)" in statuses:
        record_status = "FAILED (locked)"
    elif result["pass"]:
        record_status = "PASS"
    else:
        record_status = "SHORT" if today < jd else "FAIL"
    print(f"record: {record_status}")
    print()


def _line_pass(result: dict, key: str) -> bool:
    for line in result["lines"]:
        if line["key"] == key:
            return line["passed"]
    return False


def _print_overall(results: dict, today: date) -> None:
    print("== overall ==")
    involved = [name for name in RECORDS if name in results]
    if any(today < results[name]["judge_date"] for name in involved):
        print("PREVIEW, not the judgment (one or more records are before their "
              "judge date)")

    rule = results.get("mean_reversion_real")
    agent = results.get("agent")
    if rule is not None and agent is not None:
        if rule["pass"] and agent["pass"]:
            print("both PASS -> agent gets rung 4; the rule stays running as "
                  "the control")
        elif rule["pass"]:
            print("rule PASS + agent FAIL -> rule gets rung 4; the agent tick "
                  "is removed from scripts/paper_cron.sh")
        elif agent["pass"]:
            print("agent PASS + rule FAIL -> nothing goes live")
            print("rule FAIL -> no evidence of edge; the daily run stops; no "
                  "new strategy search without a new bar")
        else:
            print("rule FAIL -> no evidence of edge; the daily run stops; no "
                  "new strategy search without a new bar")
    elif rule is not None:
        if rule["pass"]:
            print("rule PASS (agent record absent)")
        else:
            print("rule FAIL -> no evidence of edge; the daily run stops; no "
                  "new strategy search without a new bar")

    ctx = results.get("agent_ctx")
    if ctx is not None:
        p2 = _line_pass(ctx, "rule_shared")
        p4 = _line_pass(ctx, "agent_shared")
        if not p4:
            print("agent_ctx fails criterion 4 -> market context did not help; "
                  "its tick is removed and the next experiment is news")
        elif p4 and not p2:
            print("agent_ctx passes criterion 4 but fails criterion 2 -> "
                  "context helped, not fundable; it becomes the new control")
        elif ctx["pass"]:
            print("agent_ctx passes all four -> it replaces the control agent "
                  "in the ladder")
        else:
            print("agent_ctx: README does not specify")
    print()


def _caveats() -> None:
    print("== standing caveats ==")
    for line in [
        "- The agent's model changed on 2026-09-03 and again on 2026-11-12; "
        "the 18 trading days 2026-10-19..2026-11-12 were decided afterwards by "
        "the third model through the retry rule. The record is continuous but "
        "the decider is not (applies to agent and agent_ctx).",
        "- Every agent call failed 2026-10-28 through 2026-11-04 (outage); "
        "those dates were later retried.",
        "- HON July: bad HON bars in the price cache inflated HON vol_20d in "
        "six agent decisions 2026-07-24..07-31; bound about 0.2% of record "
        "return.",
        "- Backtest hindsight on the 65-stock list: on a yearly-rebuilt "
        "top-65 list the backtest Sharpe was 0.36 vs 0.54 on the fixed list "
        "(about a third is hindsight in picking names); delisted names still "
        "missing, so 0.36 is an upper bound.",
        "- Exit-gap: frozen series omit the close-to-next-open gap on exit "
        "legs; corrected figures above are information only and do not decide "
        "PASS/FAIL.",
        "- SPY buy-and-hold is not a criterion (README).",
    ]:
        print(line)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--state", default=".",
                    help="checkout of the paper-state branch (default: cwd)")
    ap.add_argument("--today", default=None,
                    help="YYYY-MM-DD; defaults to today (for tests)")
    args = ap.parse_args(argv)
    state = Path(args.state)
    today = date.fromisoformat(args.today) if args.today else date.today()

    infos = {}
    for name in RECORDS:
        record_dir = state / "journal" / "forward" / name
        returns_path = record_dir / "returns.csv"
        if not returns_path.exists():
            continue
        run = json.loads((record_dir / "run.json").read_text())
        series = pd.read_csv(returns_path, parse_dates=["date"]) \
            .set_index("date")["net"]
        infos[name] = {"dir": record_dir, "run": run, "series": series}

    if not infos:
        print(f"no judged forward records found under "
              f"{state / 'journal' / 'forward'}")
        return 0

    for name in [n for n in infos if n in AGENT_RECORDS]:
        infos[name]["excluded"] = _excluded_detail(
            infos[name]["dir"], infos[name]["run"], infos[name]["series"],
            state=state)

    series = {name: info["series"] for name, info in infos.items()}
    excluded = {name: (info["excluded"]["num"], info["excluded"]["den"])
                for name, info in infos.items() if "excluded" in info}
    results = judge(series, excluded)

    try:
        corrected, corrected_note = _corrected(state, infos)
    except Exception as exc:  # report must not die on the info-only figures
        corrected, corrected_note = {}, f"unavailable ({exc})"

    statuses = {}
    for name, result in results.items():
        statuses[name] = []
        for line in result["lines"]:
            status, reason = _line_status(name, line, result["judge_date"],
                                          today, infos[name])
            statuses[name].append(status)
            if reason:
                print(f"{name} can no longer pass: {reason}")

    for name in RECORDS:
        if name in results:
            _print_record(name, results[name], infos[name], corrected,
                          corrected_note, today, statuses[name])
    _print_overall(results, today)
    _caveats()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
