"""Command and public dashboard consume the same verified, frozen aggregates."""
from datetime import date
import json

import pandas as pd
import pytest

from rhagent import verdict
from scripts import make_dashboard, verdict as command

RULE = verdict.RULE
FEB, MAR = "2027-02-02", "2027-03-02"


def _report(day, *, loss=False):
    index = pd.bdate_range("2026-07-01", periods=121)
    rule = pd.Series([0.002, 0.001] * 60, index=index[:-1])
    if loss:
        rule.iloc[1] = -0.04
    series = {RULE: rule, "agent": pd.Series(0.002, index=index[2:]),
              "agent_ctx": pd.Series(0.003, index=index[3:])}
    results = verdict.judge(series, {"agent": (1, 119), "agent_ctx": (0, 118)})
    due = {name: dict(result, judge_date=day) for name, result in results.items()
           if str(result["judge_date"]) == day}
    return {"status": "reported", "results": due, "checkpoint": day,
            "code_sha": "c" * 40, "state_sha": "a" * 40, "run_id": 19,
            "created_at": day + "T11:17:00Z", "blocked": {}, "reason": None,
            "context": {"spy": "SPY on the rule window", "corrected": {},
                        "warnings": ["Model change"], "corrected_reason": "No corrected figures"}}


def _read(tmp_path, capsys, today=FEB, checkpoint=True):
    args = ["--checkpoint-repo", str(tmp_path)] if checkpoint else []
    code = command.main(["--state", str(tmp_path), "--today", today, *args])
    text = capsys.readouterr().out
    data = make_dashboard._build(tmp_path / "journal", tmp_path / "data",
                                 tmp_path / "bars.yaml", tmp_path / "ledger.jsonl",
                                 date.fromisoformat(today), tmp_path if checkpoint else None)
    return code, text, make_dashboard.render(data, None)


def test_verified_february_is_unchanged_by_loss_and_backfill(tmp_path, monkeypatch, capsys):
    from rhagent import checkpoints
    report = _report(FEB)
    monkeypatch.setattr(checkpoints, "read_checkpoints", lambda repo: {FEB: report})
    code, before, page = _read(tmp_path, capsys)
    assert code == 0
    d = tmp_path / "journal" / "forward" / RULE
    d.mkdir(parents=True)
    (d / "returns.csv").write_text("date,net\n2026-07-01,0.01\n2026-10-19,0.001\n2027-02-03,-0.04\n")
    code, after, later_page = _read(tmp_path, capsys, "2027-02-10")
    assert code == 0
    for output in (before, after, page, later_page):
        for value in ("PASS", "c" * 40, "a" * 40, "SPY on the rule window",
                      "Model change", "No corrected figures", "119 scored days"):
            assert value in output
        assert "No verdict yet" not in output
    assert before.split("No local preview")[0] == after.split(f"== {RULE} (")[0]
    def checkpoint(html):
        return html.split('<section class="panel checkpoint">')[1].split("</section>")[0]
    assert checkpoint(page) == checkpoint(later_page)


def test_partial_failed_rule_preserves_stop_recommendation(tmp_path, monkeypatch, capsys):
    from rhagent import checkpoints
    feb = _report(FEB, loss=True)
    feb["results"].pop("agent")
    feb["blocked"] = {"agent": "agent tick skipped"}
    monkeypatch.setattr(checkpoints, "read_checkpoints", lambda repo: {FEB: feb})
    code, text, page = _read(tmp_path, capsys)
    assert code != 0
    for output in (text, page):
        assert "FAIL" in output and "agent tick skipped" in output
        assert "ending daily collection" in output and "Nothing goes live" in output
        assert "March unavailable" not in output


def test_confirmed_stop_suppresses_march_judgment(tmp_path, monkeypatch, capsys):
    from rhagent import checkpoints
    stop = {"status": "unavailable", "reason": "Control ended 2027-02-04 after the February decision"}
    reports = {FEB: _report(FEB, loss=True), MAR: stop}
    monkeypatch.setattr(checkpoints, "read_checkpoints", lambda repo: reports)
    _, text, page = _read(tmp_path, capsys, "2027-02-05")
    for output in (text, page):
        assert "March unavailable" in output and stop["reason"] in output
        assert "agent_ctx · PASS" not in output


def test_march_comparisons_use_distinct_windows(tmp_path, monkeypatch, capsys):
    from rhagent import checkpoints
    reports = {FEB: _report(FEB), MAR: _report(MAR)}
    monkeypatch.setattr(checkpoints, "read_checkpoints", lambda repo: reports)
    code, text, page = _read(tmp_path, capsys, MAR)
    assert code == 0
    for output in (text, page):
        assert "117 shared days" in output and "118 shared days" in output
        assert "passed all four criteria" in output


@pytest.mark.parametrize("bad_history", [True, False])
def test_unverified_or_late_evidence_cannot_certify(tmp_path, monkeypatch, capsys, bad_history):
    from rhagent import checkpoints
    def read(repo):
        if bad_history:
            raise ValueError("MARKER_PRIVATE")
        return {}
    monkeypatch.setattr(checkpoints, "read_checkpoints", read)
    code, text, page = _read(tmp_path, capsys, MAR)
    assert code != 0
    for output in (text, page):
        assert ("could not be verified" if bad_history else "Pending verified evidence") in output
        assert "MARKER_PRIVATE" not in output and " · PASS" not in output


def test_duplicate_and_missing_symbols_block_previews(tmp_path, capsys):
    d = tmp_path / "journal" / "forward" / RULE
    a = d.parent / "agent"
    d.mkdir(parents=True)
    a.mkdir()
    idx = pd.bdate_range("2026-07-01", periods=109)
    pd.DataFrame({"date": idx.append(idx[-1:]), "net": 0.001}).to_csv(d / "returns.csv", index=False)
    pd.DataFrame({"date": idx, "net": 0.001}).to_csv(a / "returns.csv", index=False)
    pd.DataFrame({"date": idx, "pos": 1, "status": "ok"}).to_csv(a / "pos_AAA.csv", index=False)
    (a / "run.json").write_text(json.dumps({"symbols": ["AAA", "BBB"]}))
    _, text, page = _read(tmp_path, capsys, checkpoint=False)
    for output in (text, page):
        assert "duplicate date" in output and "pos_BBB.csv" in output
        assert "110 scored days" not in output
        assert "Pending verified evidence" in output


def test_saved_failure_succeeds_but_due_unavailable_returns_nonzero(tmp_path, monkeypatch, capsys):
    from rhagent import checkpoints
    reports = {FEB: _report(FEB, loss=True)}
    monkeypatch.setattr(checkpoints, "read_checkpoints", lambda repo: reports)
    code, text, page = _read(tmp_path, capsys)
    assert code == 0 and "FAIL" in text and "FAIL" in page
    reports[MAR] = {"status": "unavailable", "reason": "Collection ended on 2027-02-04"}
    assert _read(tmp_path, capsys, "2027-02-05")[0] == 0
    assert _read(tmp_path, capsys, MAR)[0] != 0


def test_missing_evidence_for_first_attempt_reports_block(tmp_path, monkeypatch, capsys):
    from rhagent import checkpoints
    report = _report(FEB)
    report.update(status="blocked", state_sha=None, results={}, reason="no_state_commit")
    monkeypatch.setattr(checkpoints, "read_checkpoints", lambda path: {FEB: report})
    code, text, page = _read(tmp_path, capsys)
    assert code != 0
    for output in (text, page):
        assert "BLOCKED" in output and "Run 19" in output
        assert "PASS" not in output and "FAIL" not in output


def test_invalid_payload_cannot_certify_or_break_render(tmp_path, monkeypatch, capsys):
    from rhagent import checkpoints
    report = _report(FEB)
    report["results"][RULE]["metrics"].pop("cum")
    monkeypatch.setattr(checkpoints, "read_checkpoints", lambda path: {FEB: report})
    code, text, page = _read(tmp_path, capsys)
    assert code != 0
    for output in (text, page):
        assert "could not be verified" in output and "PASS" not in output
