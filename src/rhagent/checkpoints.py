"""Read and append immutable verdicts on the fetched paper-state branch.

The remote and its writers are trusted. A checksum catches accidents, not a
maintainer who rewrites history. No working-tree file is a published verdict.
"""
from __future__ import annotations

import hashlib
from importlib.metadata import version
import platform
import json
import os
import re
import subprocess
from datetime import date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from .evidence import parse_json
from .verdict import JUDGE_DATES, RECORDS, RULE, WARNINGS, score_record

FEB = JUDGE_DATES[RULE].isoformat()
MAR = JUDGE_DATES["agent_ctx"].isoformat()
DUE = {FEB: (RULE, "agent"), MAR: ("agent_ctx",)}
REF = "refs/remotes/origin/paper-state"
MAIN = "refs/remotes/origin/main"
FILES = {"reported": "report.json", "blocked": "blocked.json",
         "unavailable": "collection-ended.json"}
SHA = re.compile(r"[0-9a-f]{40}")
BOT = ("-c", "user.name=paper-bot", "-c", "user.email=paper-bot@users.noreply.github.com")
SCHEMA = 1
POLICY = "2026-09-03.v1"


def versions() -> dict:
    return {"python": platform.python_version(),
            **{package: version(package) for package in
               ("numpy", "pandas", "PyYAML", "exchange-calendars")}}


def git(repo: Path, *args: str, data: bytes | None = None, index: str | None = None) -> bytes:
    """Never interpolate file contents or Git diagnostics into a public error."""
    env = dict(os.environ, GIT_NO_REPLACE_OBJECTS="1")
    if index:
        env["GIT_INDEX_FILE"] = index
    try:
        return subprocess.run(["git", "-C", str(repo), *args], env=env, input=data,
                              capture_output=True, check=True).stdout
    except (subprocess.CalledProcessError, OSError) as exc:
        raise ValueError(f"could not verify paper history (git {args[0]})") from exc


def rev(repo: Path, ref: str) -> str:
    return git(repo, "rev-parse", "--verify", ref + "^{commit}").decode().strip()


def _require(condition, message: str = "invalid checkpoint metadata") -> None:
    if not condition:
        raise ValueError(message)


def _history(repo: Path) -> str:
    _require(git(repo, "rev-parse", "--is-shallow-repository").strip() == b"false",
             "shallow history cannot certify a checkpoint")
    return rev(repo, REF)


def _trailer(repo: Path, commit: str, name: str) -> str:
    values = git(repo, "show", "-s", "--format=%(trailers:key=" + name + ",valueonly)",
                 commit).decode().strip().splitlines()
    _require(len(values) == 1, f"invalid or missing {name} trailer")
    return values[0]


def find_state(repo: Path, run: dict, *, tip: str | None = None) -> str | None:
    """A rerun can never provide missing evidence for the first attempt."""
    tip = tip or _history(repo)
    _require(type(run["id"]) is int and run["id"] > 0 and SHA.fullmatch(run["head_sha"]))
    identity = f"{run['id']}/1"
    matches = git(repo, "log", "--format=%H", "--grep=^Paper-Run: " + identity + "$",
                  tip).decode().splitlines()
    if not matches:
        return None
    _require(len(matches) == 1, "multiple state commits for one attempt")
    commit = matches[0]
    for field, expected in (("Run", identity), ("Code", run["head_sha"]), ("Event", "schedule")):
        _require(_trailer(repo, commit, "Paper-" + field) == expected, "state run identity mismatch")
    return commit


def inputs(repo: Path, commit: str) -> tuple[dict, dict]:
    ticks = _trailer(repo, commit, "Paper-Ticks").split()
    _require(len(ticks) == len(RECORDS) and set(ticks) <= {"ok", "skipped", "failed"},
             "invalid tick outcomes")
    coverage = parse_json(_trailer(repo, commit, "Paper-Refresh"))
    _require(isinstance(coverage, dict), "invalid refresh coverage")
    return dict(zip(RECORDS, ticks)), coverage


def _encoded(value: dict) -> bytes:
    return (json.dumps(value, allow_nan=False, sort_keys=True, indent=2) + "\n").encode()


def _publication(repo: Path, day: str, tip: str) -> tuple[str, dict] | None:
    directory = f"checkpoints/{day}"
    history = git(repo, "log", "--full-history", "--format=%H", tip, "--",
                  directory).decode().splitlines()
    if not history:
        return None
    _require(len(history) == 1, f"conflicting or modified checkpoint for {day}")
    commit = history[0]
    changed = git(repo, "diff-tree", "--no-commit-id", "--name-only", "-r",
                  commit).decode().splitlines()
    _require(len(changed) == 1 and changed[0] in {f"{directory}/{f}" for f in FILES.values()},
             "checkpoint commit must add only the report")
    path = changed[0]
    _require(git(repo, "ls-tree", commit, "--", path).startswith(b"100644 blob "))
    raw = git(repo, "show", f"{commit}:{path}")
    _require(_trailer(repo, commit, "Paper-Checkpoint-SHA256") == hashlib.sha256(raw).hexdigest(),
             "checkpoint checksum mismatch")
    report = parse_json(raw)
    _require(isinstance(report, dict) and raw == _encoded(report))
    _require(report["checkpoint"] == day and path == f"{directory}/{FILES[report['status']]}")
    return commit, report


def stop_details(repo: Path, feb: tuple[str, dict], effective: str, change: str,
                 *, tip: str = REF) -> dict:
    """Require a cited February decision and a change on the source branch."""
    commit, report = feb
    _require(report["status"] == "reported", "no verified February verdict")
    results = report["results"]
    if RULE in results and not results[RULE]["pass"]:
        code, affected = "rule_failed", list(RECORDS)
    elif RULE in results and "agent" in results and not results["agent"]["pass"]:
        code, affected = "control_failed", ["agent"]
    else:
        raise ValueError("February did not call for stopping collection")
    _require(date.fromisoformat(effective).isoformat() == effective
             and report["created_at"][:10] <= effective < MAR, "invalid collection end date")
    _require(SHA.fullmatch(change) and change != report["code_sha"], "invalid stop change")
    git(repo, "merge-base", "--is-ancestor", report["code_sha"], change)
    git(repo, "merge-base", "--is-ancestor", change, MAIN)
    changed = git(repo, "diff", "--unified=0", "-w", change + "^1", change, "--",
                  ".github/workflows/daily-paper-run.yml", "scripts/paper_cron.sh",
                  "scripts/paper_cron.py")
    _require(any(line.startswith((b"+", b"-")) and not line.startswith((b"+++", b"---"))
                 and line[1:].split(b"#", 1)[0].strip() for line in changed.splitlines()),
             "cited change does not touch daily collection")
    # Confirmation is an owner action. Reject it if the recorded runs contradict it.
    later = git(repo, "log", "--format=%H", "--grep=^Paper-Ticks: ",
                f"{report['state_sha']}..{tip}").decode().splitlines()
    for revision in later:
        ticks, receipt = inputs(repo, revision)
        if effective <= receipt.get("date", "") < MAR:
            _require(all(ticks[k] != "ok" for k in affected), "collection continued after stop")
    return {"effective_date": effective, "affected": affected, "reason_code": code,
            "february_commit": commit, "stop_change": change,
            "reason": f"February {code.replace('_', ' ')}. Collection ended {effective} for "
                      + ", ".join(affected) + "."}


def _window(m: dict) -> None:
    _require(type(m["days"]) is int and m["days"] >= 0)
    if m["days"]:
        start, end = (date.fromisoformat(m[k]) for k in ("start", "end"))
        _require(0 < m["days"] <= (end - start).days + 1)
    else:
        _require(m["start"] is None and m["end"] is None)


def _metrics(m: dict) -> None:
    _window(m)
    _require(set(m) == {"days", "start", "end", "drawdown_date", "maxdd", "cum",
                        "sharpe_lo", "sharpe_hi"})
    _require(m["days"] and m["start"] <= date.fromisoformat(m["drawdown_date"]).isoformat() <= m["end"])
    _require(all(type(m[k]) in (float, int) for k in ("cum", "maxdd")) and m["maxdd"] <= 0)
    _require(all(m[k] is None or type(m[k]) in (float, int) for k in ("sharpe_lo", "sharpe_hi")))


def _verify_result(name: str, result: dict) -> None:
    m = result["metrics"]
    _metrics(m)
    counts = (0, 0)
    shared = {}
    for line in result["lines"]:
        value = line["value"]
        if line["key"] == "excluded":
            counts = (value["excluded"], value["candidate"])
            _require(all(type(v) is int for v in counts) and 0 <= counts[0] < counts[1]
                     and m["days"] <= counts[1] - counts[0])
        if line["key"].endswith("_shared"):
            _window(value)
            _require(value["days"] <= m["days"])
            _require(all((type(value[k]) in (float, int) if value["days"] else value[k] is None)
                         for k in ("left_cum", "right_cum")))
            shared[value["right"]] = {k: value[k] for k in
                                      ("start", "end", "days", "left_cum", "right_cum")}
    expected = score_record(name, m, counts, shared)
    expected["judge_date"] = expected["judge_date"].isoformat()
    _require(_encoded(expected) == _encoded(result), "inconsistent checkpoint criteria")


# Only bounded metadata and the evaluator's known diagnostics can appear publicly.
_ISSUE = re.compile(
    r"(?:(?:mean_reversion_real|agent|agent_ctx) · )?"
    r"(?:(?:mean_reversion_real|agent|agent_ctx) tick (?:failed|skipped)|"
    r"incomplete refresh coverage|invalid refresh date|"
    r"(?:[A-Z][A-Z0-9.-]{0,14}|(?:pos_)?[A-Z][A-Z0-9.-]{0,14}\.csv|"
    r"returns\.csv|run\.json|config\.yaml): (?:"
    r"missing or rejected refresh|stale refresh, expected \d{4}-\d{2}-\d{2}|"
    r"invalid price cache or refresh mismatch|missing or unsafe file|unreadable metadata|"
    r"invalid metadata|incomplete strategy configuration|empty symbols|invalid symbols|"
    r"mismatched (?:run_id|engine|symbols|cost_bps|fill_mode|market_context|start|end)|"
    r"invalid session date|non-session (?:price )?date|duplicate date \d{4}-\d{2}-\d{2}|"
    r"dates out of order|unreadable columns or dates|invalid or non-finite (?:net|pos)|"
    r"no scored days|scored date outside position window|scored date excluded by positions|"
    r"invalid dates or values|non-finite (?:metrics|shared returns)|empty or unknown decision status|"
    r"missing entry or next bar for scored return|eligible bar before first position|"
    r"position outside price calendar))")
_GAIN = r"(?:(?:gained|lost) [0-9]+\.[0-9]{2}%|broke even)"
_SPY = re.compile(r"From \d{4}-\d{2}-\d{2} to \d{4}-\d{2}-\d{2}, the rule " + _GAIN
                  + " after costs and S&P 500 buy-and-hold " + _GAIN + r"\.")


def _verify(repo: Path, tip: str, report: dict, parent: str, feb: tuple[str, dict] | None) -> None:
    day, status = report["checkpoint"], report["status"]
    _require(day in DUE and status in FILES and report["schema"] == SCHEMA
             and report["policy"] == POLICY)
    results, blocked = report["results"], report["blocked"]
    _require(isinstance(results, dict) and isinstance(blocked, dict))
    if status == "unavailable":
        _require(day == MAR and feb and not results and not blocked and report["run_id"] is None
                 and report["state_sha"] is None and report["code_sha"] == report["stop_change"])
        git(repo, "merge-base", "--is-ancestor", feb[0], parent)
        expected = stop_details(repo, feb, report["effective_date"], report["stop_change"], tip=parent)
        _require(all(report[k] == v for k, v in expected.items()), "invalid stop confirmation")
        return
    created = datetime.strptime(report["created_at"], "%Y-%m-%dT%H:%M:%SZ")
    _require(created.date() >= date.fromisoformat(day) and report["attempt"] == 1
             and report["event"] == "schedule")
    identity = {"id": report["run_id"], "head_sha": report["code_sha"]}
    _require(SHA.fullmatch(report["code_sha"]))
    git(repo, "merge-base", "--is-ancestor", report["code_sha"], MAIN)
    state = find_state(repo, identity, tip=tip)
    _require(state == report["state_sha"], "mismatched evidence revision")
    if status == "blocked":
        _require(state is None and not results and not blocked
                 and report["reason"] == "no_state_commit" and report["conclusion"])
        return
    _require(state is not None and report["reason"] is None)
    git(repo, "merge-base", "--is-ancestor", state, parent)
    ticks, coverage = inputs(repo, state)
    _require(ticks == report["ticks"] and coverage == report["refresh"])
    if results:
        _require(coverage.get("versions") and coverage["versions"] == report["versions"],
                 "scoring dependencies differ from the saved run")
    _require(set(results).isdisjoint(blocked) and set(results) | set(blocked) == set(DUE[day]))
    for record, result in results.items():
        deps = RECORDS[:RECORDS.index(record) + 1]
        _require(all(ticks[key] == "ok" for key in deps))
        _verify_result(record, result)
    _require(all(_ISSUE.fullmatch(reason) for reason in blocked.values()), "unsafe diagnostic")
    context = report["context"]
    _require(context["warnings"] == list(WARNINGS))
    _require(context["spy"] == "SPY comparison unavailable for the rule window."
             or _SPY.fullmatch(context["spy"]))
    _require(context["corrected_reason"] in (None,
             "Exit-gap correction unavailable without valid records.",
             "Exit-gap correction unavailable for this price window."))
    for record, m in context["corrected"].items():
        _require(record in RECORDS)
        _metrics(m)


def _verified(repo: Path, tip: str) -> dict[str, tuple[str, dict]]:
    found = {}
    try:
        for day in DUE:
            item = _publication(repo, day, tip)
            if item:
                commit, report = item
                _verify(repo, tip, report, commit + "^1", found.get(FEB))
                found[day] = item
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError("invalid checkpoint structure") from exc
    return found


def read_checkpoints(repo: Path) -> dict[str, dict]:
    return {day: value for day, (_, value) in _verified(repo, _history(repo)).items()}


def february(repo: Path) -> tuple[str, dict]:
    result = _verified(repo, _history(repo)).get(FEB)
    if not result:
        raise ValueError("no verified February report")
    return result


def publish(repo: Path, report: dict) -> str:
    """Append a single file on a private index. A race must fail fast-forward."""
    base = _history(repo)
    existing = _verified(repo, base)
    day = report["checkpoint"]
    raw = _encoded(report)
    if day in existing:
        commit, saved = existing[day]
        _require(_encoded(saved) == raw, f"conflicting report for {day}")
        return commit
    _verify(repo, base, report, base, existing.get(FEB))
    path = f"checkpoints/{day}/{FILES[report['status']]}"
    with TemporaryDirectory() as tmp:
        index = str(Path(tmp) / "index")
        git(repo, "read-tree", base, index=index)
        blob = git(repo, "hash-object", "-w", "--stdin", data=raw).decode().strip()
        git(repo, "update-index", "--add", "--cacheinfo", f"100644,{blob},{path}", index=index)
        tree = git(repo, "write-tree", index=index).decode().strip()
    message = f"Record paper checkpoint {day}\n\nPaper-Checkpoint-SHA256: {hashlib.sha256(raw).hexdigest()}"
    commit = git(repo, *BOT, "commit-tree", tree, "-p", base, "-m", message).decode().strip()
    git(repo, "push", "origin", f"{commit}:refs/heads/paper-state")
    git(repo, "fetch", "origin", f"refs/heads/paper-state:{REF}")
    _require(_verified(repo, _history(repo))[day][0] == commit, "unverified publication")
    return commit
