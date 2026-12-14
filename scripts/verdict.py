#!/usr/bin/env python3
"""Preview current paper records and display verified checkpoint verdicts.

--state is a local, provisional checkout. Only --checkpoint-repo reads final
evidence from the fetched origin/paper-state Git history.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from rhagent.bar_lock import EvidenceError, date_detail  # noqa: E402
from rhagent.verdict import (  # noqa: E402
    JUDGE_DATES, MIN_DAYS, RECORDS, WARNINGS, checkpoint_views, criterion, forecast,
    judge, metrics as _metrics, metrics_text, preview_record,
)


def _ever_failed(record_dir: Path, detail: dict) -> tuple[int, float | None]:
    """Optional private diagnostic. Never used by the dashboard or evaluator."""
    candidates = detail["candidates"]
    ever_failed_dates = set()
    decisions = record_dir / "decisions.jsonl"
    if decisions.exists():
        for line in decisions.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, dict) or row.get("status") != "failed" or not row.get("date"):
                continue
            try:
                d = pd.Timestamp(row["date"])
            except (TypeError, ValueError):
                continue
            if d in candidates:
                ever_failed_dates.add(d)
    den = detail["den"]
    return len(ever_failed_dates), len(ever_failed_dates) / den if den else None


def _excluded_detail(record_dir: Path, run: dict, returns: pd.Series,
                     *, state: Path | None = None) -> dict:
    detail = date_detail(record_dir, run, returns,
                         data_dir=state / "data" if state is not None else None)
    detail["ever_failed"] = _ever_failed(record_dir, detail)
    return detail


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


def _print_checkpoint(view: dict) -> None:
    print(f"== {view['title']} ==")
    if view["source"]:
        print(view["source"])
    for name, record in view["records"].items():
        print(f"{name} · {record['verdict']}")
        for row in record["rows"]:
            print(f"  {row}")
    for note in view["notes"]:
        print(note)
    print()


def _print_preview(name: str, result: dict, info: dict, corrected: dict, today: date,
                   settled: bool) -> None:
    jd = result["judge_date"]
    print(f"== {name} (judge date {jd}) ==")
    print("PREVIEW · Current working files only")
    if info["issue"]:
        print(f"Incomplete preview · {info['issue']}")
    print(metrics_text(result["metrics"]))
    if name in corrected:
        print("Exit-gap correction (information only) · " + metrics_text(corrected[name]))
    else:
        print("Exit-gap correction unavailable for these preview inputs.")
    if settled:
        print("See the saved checkpoint above for the outcome.\n")
        return
    risks = {}
    if today < jd:
        _, risks = forecast(info["series"], info["calendar"], jd, MIN_DAYS[name])
    for index, line in enumerate(result["lines"], 1):
        key = line["key"]
        if line.get("reason") in ("missing_comparator", "no_candidates"):
            status = "UNAVAILABLE"
        elif line["passed"]:
            status = "ON TRACK"
        elif key == "maxdd":
            status = "DRAWDOWN LIMIT BREACHED"
        elif key in risks:
            status = "AT RISK BY THE SCHEDULED DATE"
        else:
            status = "SHORT"
        print(f"{index}. {criterion(line)} -> {status}")
        if key in risks:
            print(f"   Assuming on-time collection, {risks[key]}. A delayed run can add days.")
    detail = info.get("excluded")
    if detail is not None:
        dates = ", ".join(d.date().isoformat() for d in detail["dates"])
        print(f"excluded dates: {dates or 'none'}")
        if detail["missing_from_returns"] is not None:
            print(f"Diagnostic only · {detail['missing_from_returns']} unscored dates through "
                  f"{result['metrics']['end']}")
        if not detail["from_bars"]:
            print("candidate dates from pos files (no price cache): "
                  "a bar skipped by every symbol would be missed")
        try:
            if (info["dir"] / "decisions.jsonl").is_file():
                ever, _ = _ever_failed(info["dir"], detail)
                print(f"Diagnostic only · {ever} of {detail['den']} candidate days ever had a failed call")
        except (OSError, ValueError):
            print("Decision history diagnostic unavailable.")
    print()


def _caveats() -> None:
    print("== standing caveats ==")
    for line in WARNINGS:
        print(f"- {line}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--state", type=Path, default=Path("."),
                    help="local preview inputs (default working directory)")
    ap.add_argument("--today", type=date.fromisoformat, default=datetime.now(timezone.utc).date(),
                    help="simulate a preview date, YYYY-MM-DD")
    ap.add_argument("--checkpoint-repo", type=Path,
                    help="repository with fetched origin/paper-state history")
    args = ap.parse_args(argv)

    views = checkpoint_views(args.checkpoint_repo, args.today)
    for view in views:
        _print_checkpoint(view)
    settled = {view["date"] for view in views if view["status"] != "pending"}
    try:
        config = yaml.safe_load((ROOT / "config.yaml").read_text())
    except (OSError, ValueError, yaml.YAMLError):
        config = {}  # A broken preview cannot suppress the verified result.
    infos = {}
    errors = {}
    for name in RECORDS:
        directory = args.state / "journal" / "forward" / name
        if not directory.exists():
            continue
        try:
            infos[name] = preview_record(directory, args.state / "data", name, config)
        except EvidenceError as exc:
            errors[name] = str(exc)
        except (TypeError, ValueError, OSError):
            errors[name] = "invalid record"

    if not infos and not errors:
        print("No local preview records found.")
    excluded = {name: (info["excluded"]["num"], info["excluded"]["den"])
                for name, info in infos.items() if "excluded" in info}
    series = {name: info["series"] for name, info in infos.items()}
    try:
        results = judge(series, excluded)
    except EvidenceError:
        print("Incomplete preview · invalid metrics")
        results = {}
    try:
        corrected, _ = _corrected(args.state, {
            name: info for name, info in infos.items() if not info["issue"]})
        corrected = {name: _metrics(s) for name, s in corrected.items()}
    except Exception:  # An optional diagnostic cannot suppress a verdict.
        corrected = {}
    for name in RECORDS:
        if name in errors:
            print(f"{name} · Incomplete preview · {errors[name]}")
        elif name in results:
            _print_preview(name, results[name], infos[name], corrected, args.today,
                           JUDGE_DATES[name].isoformat() in settled)
    if results and not any(v["records"] for v in views):
        _caveats()
    return int(args.checkpoint_repo is not None and any(
        view["status"] in ("blocked", "pending") or
        (view["status"] == "unavailable" and view["date"] <= args.today.isoformat())
        for view in views))


if __name__ == "__main__":
    raise SystemExit(main())
