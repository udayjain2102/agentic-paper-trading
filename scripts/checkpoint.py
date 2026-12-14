#!/usr/bin/env python3
"""Publish paper checkpoints from the first eligible scheduled attempt.

Run after state persistence. This does not refresh, tick or submit orders.
A retry reads the same committed evidence, even after a subsequent backfill.
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, time, timezone
from io import BytesIO
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

import numpy as np
import pandas as pd
import yaml

from rhagent import checkpoints as cp, verdict
from rhagent.bar_lock import EvidenceError, dated_frame
from rhagent.evidence import parse_json, read_json
from rhagent.sessions import latest_completed_session
from rhagent.verdict import RECORDS, RULE

# If these changed after the state push, rerun the original job at its
# original revision. Never import Python from the state branch.
SCORING_FILES = ("src/rhagent", "scripts/verdict.py", "scripts/make_dashboard.py",
                 "scripts/checkpoint.py", "constraints-paper.txt")
SYMBOL = re.compile(r"[A-Z][A-Z0-9.-]{0,14}")


def first_run(runs: list[dict], day: str) -> dict | None:
    candidates = []
    for run in runs:
        if run["event"] != "schedule" or run["head_branch"] != "main":
            continue
        created = datetime.strptime(run["created_at"], "%Y-%m-%dT%H:%M:%SZ")
        if created.date() >= date.fromisoformat(day):
            if type(run["id"]) is not int or run["id"] <= 0 or not cp.SHA.fullmatch(run["head_sha"]):
                raise ValueError("invalid workflow identity")
            candidates.append(run)
    return min(candidates, key=lambda r: (r["created_at"], r["id"]), default=None)


def _api(path, *options):
    result = subprocess.run(["gh", "api", "--method", "GET", path, *options],
                            capture_output=True, check=True, timeout=90)
    return parse_json(result.stdout)


def scheduled_run(repository: str, day: str) -> dict | None:
    path = f"repos/{repository}/actions"
    pages = _api(f"{path}/workflows/daily-paper-run.yml/runs", "--paginate", "--slurp",
                 "-f", "event=schedule", "-f", "branch=main", "-f", f"created=>={day}",
                 "-F", "per_page=100")
    runs = [run for page in pages for run in page["workflow_runs"]]
    if (not pages or len(runs) >= 1000 or any(p["total_count"] != len(runs) for p in pages)
            or len({r["id"] for r in runs}) != len(runs)):
        raise ValueError("incomplete or ambiguous workflow history")
    run = first_run(runs, day)
    if run and run["run_attempt"] != 1:
        original = _api(f"{path}/runs/{run['id']}/attempts/1")
        if original["run_attempt"] != 1 or any(original[k] != run[k] for k in
                ("id", "created_at", "head_branch", "head_sha", "event")):
            raise ValueError("first attempt identity mismatch")
        run = original
    return run


def export_inputs(repo: Path, state: str, dest: Path, names: tuple[str, ...],
                  symbols: list[str]) -> None:
    """Materialize only ordinary price/position/return files from Git blobs."""
    allowed = {f"data/{s}.csv" for s in [*symbols, "SPY"]}
    for name in names:
        files = ["returns.csv", "run.json"]
        if name in verdict.AGENT_RECORDS:
            files += [f"pos_{s}.csv" for s in symbols]
        allowed.update(f"journal/forward/{name}/{f}" for f in files)
    tree = cp.git(repo, "ls-tree", "-rz", state, "--", "data", "journal/forward")
    objects = []
    for entry in tree.split(b"\0"):
        if not entry:
            continue
        meta, filename = entry.split(b"\t", 1)
        path = filename.decode()
        if path in allowed and meta.startswith(b"100644 blob "):
            objects.append((path, meta.split()[-1]))
    stream = BytesIO(cp.git(repo, "cat-file", "--batch",
                            data=b"".join(oid + b"\n" for _, oid in objects)))
    for path, oid in objects:
        header = stream.readline().split()
        if header[:2] != [oid, b"blob"]:
            raise ValueError("could not read committed evidence")
        contents = stream.read(int(header[2]))
        if stream.read(1) != b"\n":
            raise ValueError("incomplete committed evidence")
        target = dest / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(contents)


def _symbols(config: dict) -> list[str]:
    symbols = config["strategy"]["universe"]
    if (not isinstance(symbols, list) or not symbols
            or not all(isinstance(s, str) and SYMBOL.fullmatch(s) for s in symbols)
            or len(set(symbols)) != len(symbols)):
        raise ValueError("invalid strategy universe")
    return symbols


def _check_refresh(state: Path, symbols: list[str], coverage: dict, created: str) -> None:
    if not coverage.get("versions"):
        raise EvidenceError("incomplete refresh coverage")
    try:
        day = date.fromisoformat(coverage["date"])
        expected = latest_completed_session(datetime.combine(day, time.min, timezone.utc)).isoformat()
        if day < date.fromisoformat(created[:10]) or coverage["expected"] != expected:
            raise EvidenceError("invalid refresh date")
        counts, latest = coverage["counts"], coverage["latest"]
        for symbol in symbols:
            n = counts.get(symbol)
            if type(n) is not int or n <= 0:
                raise EvidenceError(f"{symbol}: missing or rejected refresh")
            if latest.get(symbol) != expected or coverage["received"].get(symbol) != expected:
                raise EvidenceError(f"{symbol}: stale refresh, expected {expected}")
            prices = dated_frame(state / "data" / f"{symbol}.csv", ["open", "close"])
            if (len(prices) != n or prices.index[-1].date().isoformat() != expected
                    or not np.isfinite(prices.to_numpy(dtype=float)).all()
                    or (prices.astype(float) <= 0).any().any()):
                raise EvidenceError(f"{symbol}: invalid price cache or refresh mismatch")
    except EvidenceError:
        raise
    except (KeyError, TypeError, AttributeError, ValueError, OverflowError) as exc:
        raise EvidenceError("incomplete refresh coverage") from exc


def _context(state: Path, infos: dict) -> dict:
    from scripts.make_dashboard import _spy_comparison
    from scripts.verdict import _corrected

    spy = ""
    if RULE in infos:
        m = verdict.metrics(infos[RULE]["series"])
        try:
            spy = _spy_comparison(state / "data", {"start": m["start"], "end": m["end"],
                                                 "totalReturn": m["cum"]})
        except (OSError, ValueError, TypeError, KeyError, IndexError):
            pass
    corrected = {}
    reason = None
    if infos:
        try:
            series, reason = _corrected(state, infos)
            corrected = {name: verdict.metrics(s) for name, s in series.items()}
        except (OSError, ValueError, TypeError, KeyError, IndexError, ArithmeticError):
            reason = "Exit-gap correction unavailable for this price window."
    else:
        reason = "Exit-gap correction unavailable without valid records."
    return {"spy": spy or "SPY comparison unavailable for the rule window.",
            "warnings": list(verdict.WARNINGS), "corrected": corrected, "corrected_reason": reason}


def _score(repo: Path, report: dict, state: Path) -> None:
    code, evidence, day = report["code_sha"], report["state_sha"], report["checkpoint"]
    cp.git(repo, "merge-base", "--is-ancestor", code, cp.MAIN)
    if cp.git(repo, "diff", "--name-only", code, "--", *SCORING_FILES):
        raise ValueError("scoring code changed, retry the original workflow revision")
    source = cp.git(repo, "show", f"{code}:config.yaml")
    (state / "config.yaml").write_bytes(source)
    config = yaml.safe_load(source)
    symbols = _symbols(config)
    required = RECORDS[:2] if day == cp.FEB else RECORDS
    export_inputs(repo, evidence, state, required, symbols)
    ticks, coverage = cp.inputs(repo, evidence)
    if coverage.get("versions") and coverage["versions"] != report["versions"]:
        raise ValueError("restore the original scoring dependencies before retrying")
    report.update(ticks=ticks, refresh=coverage)
    infos, excluded = {}, {}
    try:
        _check_refresh(state, symbols, coverage, report["created_at"])
        refresh_issue = None
    except EvidenceError as exc:
        refresh_issue = str(exc)

    issues = {}
    for name in required:
        if ticks[name] != "ok":
            issues[name] = f"{name} tick {ticks[name]}"
            continue
        if refresh_issue:
            issues[name] = refresh_issue
            continue
        try:
            series, detail = verdict.load_record(state, name, config)
            verdict.metrics(series)  # Do not let one invalid record suppress a valid rule.
        except EvidenceError as exc:
            issues[name] = str(exc)
            continue
        directory = state / "journal" / "forward" / name
        infos[name] = {"series": series, "dir": directory,
                       "run": read_json(directory / "run.json")}
        if detail:
            excluded[name] = (detail["num"], detail["den"])

    for name in cp.DUE[day]:
        dependencies = RECORDS[:RECORDS.index(name) + 1]
        problem = next((key for key in dependencies if key in issues), None)
        if problem:
            report["blocked"][name] = f"{problem} · {issues[problem]}"
            continue
        try:
            result = verdict.judge({k: infos[k]["series"] for k in dependencies}, excluded)[name]
        except EvidenceError as exc:
            report["blocked"][name] = str(exc)
            continue
        result["judge_date"] = result["judge_date"].isoformat()
        report["results"][name] = result
    report["context"] = _context(state, infos)


def make_report(repo: Path, day: str, run: dict) -> dict | None:
    if day not in cp.DUE or first_run([run], day) is None or run["run_attempt"] != 1:
        raise ValueError("ineligible checkpoint run")
    state = cp.find_state(repo, run)
    if state is None and run["status"] != "completed":
        return None
    report = {"schema": cp.SCHEMA, "policy": cp.POLICY, "checkpoint": day,
              "status": "reported" if state else "blocked", "run_id": run["id"],
              "attempt": 1, "event": "schedule", "created_at": run["created_at"],
              "code_sha": run["head_sha"], "state_sha": state, "results": {}, "blocked": {},
              "reason": None if state else "no_state_commit"}
    if state is None:
        report["conclusion"] = run["conclusion"]
    else:
        report["versions"] = cp.versions()
        with TemporaryDirectory() as tmp:
            _score(repo, report, Path(tmp))
    return report


def collection_end(repo: Path, effective: str, change: str, today: date) -> dict:
    if date.fromisoformat(effective) > today:
        raise ValueError("collection end cannot be in the future")
    details = cp.stop_details(repo, cp.february(repo), effective, change)
    return {"schema": cp.SCHEMA, "policy": cp.POLICY, "checkpoint": cp.MAR,
            "status": "unavailable", "run_id": None, "code_sha": change, "state_sha": None,
            "results": {}, "blocked": {}, **details}


def capture(repo: Path, repository: str, today: date) -> int:
    """Retry unresolved publications, never silently clear a blocked checkpoint."""
    reports = cp.read_checkpoints(repo)
    failed = False
    for day in cp.DUE:
        if today < date.fromisoformat(day):
            continue
        report = reports.get(day)
        if report is None:
            run = scheduled_run(repository, day)
            report = make_report(repo, day, run) if run else None
            if report is None:
                print(f"{day} pending verified scheduled evidence", file=sys.stderr)
                failed = True
                continue
            cp.publish(repo, report)
        print(f"{day} {report['status']}")
        if report["status"] == "blocked" or report["blocked"]:
            print(f"{day} incomplete evidence", file=sys.stderr)
            failed = True
    return int(failed)


def render_public(repo: Path, output: Path) -> int:
    """A dashboard retry never opens order, memory or private decision logs."""
    from scripts.make_dashboard import main as dashboard

    with TemporaryDirectory() as tmp:
        state = Path(tmp)
        cfg = yaml.safe_load((repo / "config.yaml").read_text())
        export_inputs(repo, cp.rev(repo, cp.REF), state, ("mean_reversion", *RECORDS), _symbols(cfg))
        return dashboard(["--checkpoint-repo", str(repo), "--out", str(output),
                          "--data-dir", str(state / "data"),
                          "--journal-dir", str(state / "journal")])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--render", type=Path, metavar="HTML", help="read from fetched history only")
    mode.add_argument("--publish", action="store_true", help="capture any due checkpoints (CI only)")
    mode.add_argument("--stop-date", help="confirm a completed collection stop (manual CI only)")
    parser.add_argument("--stop-change", help="full SHA of the approved change that stopped collection")
    args = parser.parse_args(argv)
    if bool(args.stop_date) != bool(args.stop_change):
        parser.error("a stop needs both --stop-date and --stop-change")
    today = datetime.now(timezone.utc).date()
    try:
        if args.render:
            return render_public(ROOT, args.render)
        env = os.environ
        event = env.get("GITHUB_EVENT_NAME")
        if (env.get("GITHUB_ACTIONS") != "true" or env.get("GITHUB_REF") != "refs/heads/main"
                or event not in {"schedule", "workflow_dispatch"}
                or env.get("GITHUB_SHA") != cp.rev(ROOT, "HEAD")):
            parser.error("publication is limited to the main-branch workflow")
        cp.git(ROOT, "fetch", "origin", f"refs/heads/paper-state:{cp.REF}",
               f"refs/heads/main:{cp.MAIN}")
        if args.stop_date:
            if event != "workflow_dispatch":
                parser.error("stop confirmation requires a manual dispatch")
            report = collection_end(ROOT, args.stop_date, args.stop_change, today)
            print(f"Confirmed end of collection in {cp.publish(ROOT, report)}")
            return 0
        return capture(ROOT, env["GITHUB_REPOSITORY"], today)
    except (KeyError, TypeError, OSError, ValueError, yaml.YAMLError, subprocess.SubprocessError) as exc:
        # Report a short diagnostic. Never print provider responses, raw Git
        # output, credential-bearing commands or untrusted values from records.
        print(f"Checkpoint operation failed ({type(exc).__name__}). "
              "Verify workflow history, source revision and state before retrying.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
