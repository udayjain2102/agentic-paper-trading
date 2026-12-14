"""Checkpoint persistence uses only disposable Git objects and a local bare remote."""
from datetime import date
import json
from pathlib import Path

import exchange_calendars as xcals
import pandas as pd
import subprocess

import pytest

from rhagent import checkpoints as cp
from scripts import checkpoint as command

FEB = "2027-02-02"
MAR = "2027-03-02"


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    path = tmp_path / "repo"
    remote = tmp_path / "remote"
    git(tmp_path, "init", "-q", "--bare", str(remote))
    git(tmp_path, "init", "-q", "-b", "main", str(path))
    git(path, "config", "user.name", "paper tests")
    git(path, "config", "user.email", "tests@example.invalid")
    git(path, "remote", "add", "origin", str(remote))
    (path / "config.yaml").write_text("strategy: {name: mean_reversion, params: {}, universe: [AAA], cost_bps: 7.0, fill_mode: next_open}\n")
    git(path, "add", "config.yaml")
    git(path, "commit", "-qm", "source")
    git(path, "push", "-q", "origin", "main", "HEAD:paper-state")
    return path


def scheduled(repo, run_id=10, day=FEB, **values):
    return dict({"id": run_id, "run_attempt": 1, "head_sha": git(repo,"rev-parse","main"),
                 "created_at": day + "T11:17:00Z", "status": "completed",
                 "conclusion": "success", "event": "schedule", "head_branch": "main"}, **values)


def state_commit(repo, run, *, attempt=1, statuses="ok ok ok", push=True, coverage=None):
    base = git(repo, "rev-parse", "origin/paper-state")
    day = run['created_at'][:10]
    coverage = coverage or {"date": day, "expected": "2027-02-01" if day == FEB else "2027-03-01",
                "counts": {"AAA": 111}, "latest": {"AAA": "2027-02-01" if day == FEB else "2027-03-01"}}
    git(repo, "read-tree", base)
    for path in ["data", "journal", "checkpoints"]:
        if (repo / path).is_dir():
            git(repo, "add", "-A", path)
    message = (f"paper-state\n\nPaper-Run: {run['id']}/{attempt}\nPaper-Event: schedule\n"
               f"Paper-Code: {run['head_sha']}\nPaper-Ticks: {statuses}\n"
               f"Paper-Refresh: {json.dumps(coverage)}")
    rev = git(repo, "commit-tree", git(repo, "write-tree"), "-p", base, "-m", message)
    git(repo, "read-tree", "HEAD")
    if push:
        git(repo, "push", "-q", "origin", f"{rev}:paper-state")
    return rev


def test_first_run_preserves_failed_attempt_and_ignores_manual_dispatch(repo):
    failed = scheduled(repo, conclusion="cancelled")
    runs = [scheduled(repo, 13, "2027-02-03"), scheduled(repo, 7, event="workflow_dispatch"),
            scheduled(repo, 9, "2027-02-01"), scheduled(repo, 12), failed]
    assert command.first_run(runs, FEB) == failed
    assert command.first_run(runs, MAR) is None


def test_state_commit_identity_is_unique_even_with_no_file_changes(repo):
    run = scheduled(repo)
    original = state_commit(repo, run)
    state_commit(repo, run, attempt=2)
    assert cp.find_state(repo, run) == original
    state_commit(repo, run)
    with pytest.raises(ValueError, match="multiple"):
        cp.find_state(repo, run)


def test_no_evidence_never_uses_later_commit(repo):
    state_commit(repo, scheduled(repo, 11, "2027-02-03"))
    run = scheduled(repo, status="in_progress", conclusion=None)
    assert command.make_report(repo, FEB, run) is None
    run.update(status="completed", conclusion="failure")
    result = command.make_report(repo, FEB, run)
    assert result["status"] == "blocked" and result["state_sha"] is None
    assert result["run_id"] == 10
    cp.publish(repo, result)
    assert cp.read_checkpoints(repo)[FEB] == result


def test_conflicting_content_and_stale_push_cannot_overwrite(repo):
    result = command.make_report(repo, FEB, scheduled(repo, conclusion="failure"))
    original = cp.publish(repo, result)
    assert cp.publish(repo, result) == original
    with pytest.raises(ValueError, match="conflict"):
        cp.publish(repo, {**result, "run_id": 12})
    # An unrelated later commit must preserve the original report.
    assert git(repo, "status", "--porcelain") == ""
    assert git(repo, "rev-parse", "origin/paper-state") == original
    # A committed second version must be refused even if it parses as valid JSON.
    file = repo / "checkpoints" / FEB / "blocked.json"
    file.parent.mkdir(parents=True)
    file.write_text(json.dumps({**result, "run_id": 31}))
    state_commit(repo, scheduled(repo, 12))
    with pytest.raises(ValueError):
        cp.read_checkpoints(repo)


def test_untracked_report_cannot_certify_or_trigger_stop(repo):
    file = repo / "checkpoints" / FEB / "report.json"
    file.parent.mkdir(parents=True)
    file.write_text('{"status":"reported","results":{}}')
    assert cp.read_checkpoints(repo) == {}
    with pytest.raises(ValueError):
        command.collection_end(repo, "2027-02-03", git(repo, "rev-parse", "HEAD"), date(2027,2,4))


def test_skipped_tick_blocks_even_if_old_files_exist(repo):
    run = scheduled(repo)
    original = state_commit(repo, run, statuses="skipped ok ok")
    result = command.make_report(repo, FEB, run)
    assert result["state_sha"] == original
    assert not result["results"] and set(result["blocked"]) == {"mean_reversion_real", "agent"}
    assert "skipped" in result["blocked"]["mean_reversion_real"]


def evidence(repo, day=FEB, *, loss=False, missing=None, gaps=None, statuses="ok ok ok",
             stale=False, agent_loses=False):
    latest = "2027-02-01" if day == FEB else "2027-03-01"
    idx = xcals.get_calendar("XNYS").sessions_in_range("2026-08-04", latest)
    data = repo / "data"
    data.mkdir(exist_ok=True)
    pd.DataFrame({"date": idx, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
                  "volume": 1000}).to_csv(data / "AAA.csv", index=False)
    for name in cp.RECORDS:
        record = repo / "journal" / "forward" / name
        record.mkdir(parents=True, exist_ok=True)
        dates = idx[:-1].delete((gaps or {}).get(name, []))
        values = [0.001 + 0.0001 * (i % 5) for i in range(len(dates))]
        if name == "agent" and agent_loses:
            values = [0.00001] * len(dates)
        if name == "agent_ctx":
            values = [v * 1.5 for v in values]
        if loss and name == cp.RULE:
            values[-1] = -0.04
        pd.DataFrame({"date": dates, "net": values}).to_csv(record / "returns.csv", index=False)
        metadata = {"run_id": name, "symbols": ["AAA"], "engine": "mean_reversion",
                    "cost_bps": 7.0, "fill_mode": "next_open", "start": str(dates[0]),
                    "end": str(dates[-1])}
        if name != cp.RULE:
            metadata.update(engine="agent", market_context=name == "agent_ctx")
            if missing != name:
                pd.DataFrame({"date": idx, "pos": 0, "status": "ok"}).to_csv(
                    record / "pos_AAA.csv", index=False)
        (record / "run.json").write_text(json.dumps(metadata))
        (record / "decisions.jsonl").write_text("PRIVATE_CONTENT")
    coverage = {"date": day, "expected": latest, "counts": {"AAA": len(idx)},
                "latest": {"AAA": "2026-11-30" if stale else latest},
                "received": {"AAA": latest}, "versions": cp.versions()}
    run = scheduled(repo, 10 if day == FEB else 15, day)
    state = state_commit(repo, run, coverage=coverage, statuses=statuses)
    return run, state, len(idx) - 1


def test_pinned_scoring_is_stable_through_backfill_and_march_loss(repo, tmp_path, capsys):
    from scripts import verdict as cli

    run, state, n = evidence(repo, gaps={"agent": [3, 8]})
    # Simulate a failed report push. The next writer already has new records.
    march, latest, n2 = evidence(repo, MAR, loss=True, gaps={"agent": [7], "agent_ctx": [4]})
    feb = command.make_report(repo, FEB, run)
    assert feb["state_sha"] == state
    assert set(feb["results"]) == {cp.RULE, "agent"}
    assert feb["results"][cp.RULE]["pass"]
    assert feb["results"][cp.RULE]["metrics"]["days"] == n
    assert feb["results"]["agent"]["metrics"]["days"] == n - 2
    assert "PRIVATE_CONTENT" not in json.dumps(feb)
    assert feb["context"]["corrected"] and feb["context"]["warnings"]
    assert "unavailable" in feb["context"]["spy"]
    recorded = cp.publish(repo, feb)
    assert git(repo, "rev-parse", f"{recorded}^1") == latest
    assert command.make_report(repo, FEB, run) == feb

    mar = command.make_report(repo, MAR, march)
    assert set(mar["results"]) == {"agent_ctx"}
    ctx = mar["results"]["agent_ctx"]
    assert ctx["pass"]
    shared = {line["key"]: line["value"]["days"] for line in ctx["lines"]
              if line["key"].endswith("_shared")}
    assert shared == {"rule_shared": n2 - 1, "agent_shared": n2 - 2}
    cp.publish(repo, mar)
    assert cp.read_checkpoints(repo) == {FEB: feb, MAR: mar}
    assert git(repo, "show", f"{recorded}:checkpoints/{FEB}/report.json") == git(
        repo, "show", f"origin/paper-state:checkpoints/{FEB}/report.json")
    assert cli.main(["--checkpoint-repo", str(repo), "--state", str(tmp_path / "empty"),
                     "--today", "2027-03-03"]) == 0
    text = capsys.readouterr().out
    page = tmp_path / "public.html"
    assert command.render_public(repo, page) == 0
    for output in (text, page.read_text()):
        assert state in output and latest in output and "PASS" in output
        assert "PRIVATE_CONTENT" not in output


@pytest.mark.parametrize("options, issue", [
    ({"missing": "agent"}, "pos_AAA.csv"),
    ({"statuses": "ok failed ok"}, "failed"),
    ({"statuses": "ok skipped ok"}, "skipped"),
])
def test_partial_results_preserve_valid_rule(repo, options, issue):
    run, _, _ = evidence(repo, **options)
    report = command.make_report(repo, FEB, run)
    assert issue in report["blocked"]["agent"]
    assert list(report["results"]) == [cp.RULE]
    cp.publish(repo, report)
    assert cp.read_checkpoints(repo)[FEB] == report


def test_stale_refresh_and_failed_march_control_do_not_become_performance_verdicts(repo):
    run, _, _ = evidence(repo, stale=True)
    feb = command.make_report(repo, FEB, run)
    assert not feb["results"] and "stale" in feb["blocked"][cp.RULE]
    march, _, _ = evidence(repo, MAR, statuses="ok failed ok")
    mar = command.make_report(repo, MAR, march)
    assert not mar["results"] and "agent tick failed" in mar["blocked"]["agent_ctx"]


def test_missing_runtime_cannot_be_certified_by_the_machine_reading_it(repo):
    _, state, _ = evidence(repo)
    _, coverage = cp.inputs(repo, state)
    del coverage["versions"]
    retry = scheduled(repo, 11)
    state_commit(repo, retry, coverage=coverage)
    report = command.make_report(repo, FEB, retry)
    assert not report["results"]
    assert "incomplete refresh coverage" in report["blocked"][cp.RULE]
    cp.publish(repo, report)


def _stop_change(repo):
    script = repo / "scripts" / "paper_cron.sh"
    script.parent.mkdir(exist_ok=True)
    script.write_text("# Collection ended by the owner\nexit 0\n")
    git(repo, "add", "scripts/paper_cron.sh")
    git(repo, "commit", "-qm", "End collection")
    git(repo, "push", "-q", "origin", "main")
    return git(repo, "rev-parse", "HEAD")


@pytest.mark.parametrize("options, stops", [
    ({"loss": True}, list(cp.RECORDS)), ({"agent_loses": True}, ["agent"])])
def test_confirmed_collection_end_records_unavailable_without_another_tick(repo, options, stops):
    run, _, _ = evidence(repo, **options)
    feb = command.make_report(repo, FEB, run)
    feb_commit = cp.publish(repo, feb)
    assert list(cp.read_checkpoints(repo)) == [FEB]
    change = _stop_change(repo)
    for when in ["2027-01-31", "2027-02-14", MAR]:
        with pytest.raises(ValueError):
            command.collection_end(repo, when, change, date(2027, 2, 6))
    stop = command.collection_end(repo, "2027-02-03", change, date(2027, 2, 6))
    assert stop["february_commit"] == feb_commit and stop["affected"] == stops
    assert stop["status"] == "unavailable" and not stop["results"]
    cp.publish(repo, stop)
    assert cp.read_checkpoints(repo) == {FEB: feb, MAR: stop}
    with pytest.raises(ValueError, match="conflict"):
        cp.publish(repo, {**stop, "effective_date": "2027-02-04"})


def test_passing_february_cannot_be_used_to_claim_a_stop(repo):
    run, _, _ = evidence(repo)
    cp.publish(repo, command.make_report(repo, FEB, run))
    with pytest.raises(ValueError, match="did not call"):
        command.collection_end(repo, "2027-02-04", _stop_change(repo), date(2027, 2, 6))


def test_modified_evaluator_refuses_to_regrade_a_captured_run(repo):
    run, _, _ = evidence(repo)
    (repo / "scripts").mkdir()
    (repo / "scripts" / "verdict.py").write_text("# changed\n")
    git(repo, "add", "scripts/verdict.py")
    with pytest.raises(ValueError, match="scoring code changed"):
        command.make_report(repo, FEB, run)


def test_publication_losing_a_race_preserves_newer_data(repo, monkeypatch):
    run = scheduled(repo, conclusion="failure")
    report = command.make_report(repo, FEB, run)
    other = state_commit(repo, scheduled(repo, 11), push=False)
    old_git = cp.git

    def git_after_race(directory, *args, **kwargs):
        if args[0] == "push":
            git(repo, "push", "-q", "origin", f"{other}:paper-state")
        return old_git(directory, *args, **kwargs)

    monkeypatch.setattr(cp, "git", git_after_race)
    with pytest.raises(ValueError, match="push"):
        cp.publish(repo, report)
    assert git(repo, "rev-parse", "origin/paper-state") == other
    monkeypatch.setattr(cp, "git", old_git)
    revision = cp.publish(repo, report)
    assert git(repo, "rev-parse", f"{revision}^1") == other


def test_history_requires_full_unique_pages_and_first_attempt(repo, monkeypatch):
    run = scheduled(repo, run_attempt=2)
    first = scheduled(repo, conclusion="cancelled")
    pages = [{"workflow_runs": [run], "total_count": 2}]
    monkeypatch.setattr(command, "_api", lambda path, *a: first if "attempts" in path else pages)
    with pytest.raises(ValueError):
        command.scheduled_run("test/test", FEB)
    pages.append({"workflow_runs": [run], "total_count": 2})
    with pytest.raises(ValueError):
        command.scheduled_run("test/test", FEB)
    pages[0]["workflow_runs"] = [scheduled(repo, 14, "2027-02-05")]
    assert command.scheduled_run("test/test", FEB) == first
    first.update(id=19)
    with pytest.raises(ValueError, match="attempt"):
        command.scheduled_run("test/test", FEB)


def test_publish_command_refuses_local_writes(repo, monkeypatch):
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    with pytest.raises(SystemExit):
        command.main(["--publish"])


def test_documentation_edit_and_contradictory_ticks_cannot_confirm_a_stop(repo):
    run, _, _ = evidence(repo, loss=True)
    cp.publish(repo, command.make_report(repo, FEB, run))
    (repo / "scripts").mkdir()
    script = repo / "scripts" / "paper_cron.py"
    script.write_text("# edited the comments only\n")
    git(repo, "add", "scripts/paper_cron.py")
    git(repo, "commit", "-qm", "comment")
    git(repo, "push", "-q", "origin", "main")
    with pytest.raises(ValueError):
        command.collection_end(repo, "2027-02-03", git(repo, "rev-parse", "HEAD"), date(2027, 2, 6))
    script.write_text("raise SystemExit(0)\n")
    git(repo, "commit", "-qam", "stop the collector")
    git(repo, "push", "-q", "origin", "main")
    change = git(repo, "rev-parse", "HEAD")
    assert command.collection_end(repo, "2027-02-03", change, date(2027, 2, 6))["status"] == "unavailable"
    state_commit(repo, scheduled(repo, 18, "2027-02-05"))
    with pytest.raises(ValueError, match="continued"):
        command.collection_end(repo, "2027-02-03", change, date(2027, 2, 6))


def test_invalid_public_results_cannot_be_published(repo):
    import copy
    run, _, _ = evidence(repo, loss=True, missing="agent")
    report = command.make_report(repo, FEB, run)
    assert report["results"][cp.RULE]["pass"] is False
    for field in ("warnings", "spy", "blocked", "grade", "dates", "versions", "inconsistent_days"):
        broken = copy.deepcopy(report)
        rule = broken["results"][cp.RULE]
        if field == "warnings":
            broken["context"]["warnings"].append("PRIVATE_CONTENT")
        elif field == "spy":
            broken["context"]["spy"] = "PRIVATE_CONTENT"
        elif field == "blocked":
            broken["blocked"]["agent"] = "PRIVATE_CONTENT"
        elif field == "grade":
            rule["pass"] = True
            for line in rule["lines"]:
                line.update(passed=True, reason=None)
        elif field == "dates":
            rule["metrics"]["end"] = "PRIVATE_CONTENT"
        elif field == "versions":
            broken["versions"]["python"] = "different"
        else:
            rule["metrics"]["days"] = 10
            rule["lines"][0]["value"] = 10
        with pytest.raises(ValueError):
            cp.publish(repo, broken)
    assert cp.read_checkpoints(repo) == {}
