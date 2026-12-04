import importlib.util
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("verdict", ROOT / "scripts" / "verdict.py")
verdict = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(verdict)


def _series(mean, sd, n, seed=0, start="2026-07-01"):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=n)
    return pd.Series(rng.normal(mean, sd, n), index=idx)


def _line(result, name, key):
    return next(l for l in result[name]["lines"] if l["key"] == key)


def test_mean_reversion_real_pass():
    s = _series(0.002, 0.002, 120, seed=1)
    res = verdict.judge({"mean_reversion_real": s}, {})
    assert res["mean_reversion_real"]["pass"] is True


def test_mean_reversion_real_fail_too_few_days():
    s = _series(0.002, 0.002, 100, seed=1)
    res = verdict.judge({"mean_reversion_real": s}, {})
    assert res["mean_reversion_real"]["pass"] is False
    assert _line(res, "mean_reversion_real", "days")["passed"] is False


def test_agent_pass():
    rule = _series(0.0005, 0.004, 120, seed=2)
    agent = _series(0.002, 0.003, 120, seed=3)
    res = verdict.judge({"mean_reversion_real": rule, "agent": agent},
                        {"agent": (5, 100)})
    assert res["agent"]["pass"] is True


def test_agent_fail_excluded_exactly_ten_percent():
    rule = _series(0.0005, 0.004, 120, seed=2)
    agent = _series(0.002, 0.003, 120, seed=3)
    res = verdict.judge({"mean_reversion_real": rule, "agent": agent},
                        {"agent": (10, 100)})
    assert res["agent"]["pass"] is False
    assert _line(res, "agent", "excluded")["passed"] is False


def test_agent_ctx_pass():
    rule = _series(0.0005, 0.004, 120, seed=2)
    agent = _series(0.0015, 0.003, 120, seed=3)
    ctx = _series(0.0025, 0.003, 120, seed=4)
    res = verdict.judge(
        {"mean_reversion_real": rule, "agent": agent, "agent_ctx": ctx},
        {"agent": (5, 100), "agent_ctx": (5, 100)})
    assert res["agent_ctx"]["pass"] is True


def test_agent_ctx_fail_equal_to_agent_on_shared_days():
    rule = _series(0.0005, 0.004, 120, seed=2)
    agent = _series(0.002, 0.003, 120, seed=3)
    ctx = agent.copy()
    res = verdict.judge(
        {"mean_reversion_real": rule, "agent": agent, "agent_ctx": ctx},
        {"agent": (5, 100), "agent_ctx": (5, 100)})
    assert res["agent_ctx"]["pass"] is False
    assert _line(res, "agent_ctx", "agent_shared")["passed"] is False


def _write_record(base, name, engine, n=5):
    d = base / "journal" / "forward" / name
    d.mkdir(parents=True, exist_ok=True)
    idx = pd.bdate_range("2026-07-01", periods=n)
    pd.DataFrame({"date": idx.strftime("%Y-%m-%d"), "net": [0.001] * n}) \
        .to_csv(d / "returns.csv", index=False)
    (d / "run.json").write_text(json.dumps(
        {"engine": engine, "symbols": ["AAA"], "cost_bps": 7.0,
         "start": "2026-07-01"}))
    if engine == "agent":
        pd.DataFrame({"date": idx.strftime("%Y-%m-%d"), "pos": [0.0] * n,
                      "status": ["ok"] * n}).to_csv(d / "pos_AAA.csv", index=False)
        (d / "decisions.jsonl").write_text("")
    return d


def _block(lines, name):
    start = next(i for i, l in enumerate(lines) if l.startswith(f"== {name} "))
    end = next((i for i in range(start + 1, len(lines))
                if lines[i].startswith("== ")), len(lines))
    return lines[start:end]


def test_date_guard_preview_labels(tmp_path, capsys):
    for name, engine in [("mean_reversion_real", "mean_reversion"),
                         ("agent", "agent"), ("agent_ctx", "agent")]:
        _write_record(tmp_path, name, engine)

    assert verdict.main(["--state", str(tmp_path), "--today", "2027-02-01"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert "PREVIEW" in _block(out, "mean_reversion_real")[1]

    assert verdict.main(["--state", str(tmp_path), "--today", "2027-02-02"]) == 0
    out = capsys.readouterr().out.splitlines()
    rule_block = _block(out, "mean_reversion_real")
    assert "PREVIEW" not in "\n".join(rule_block)
    ctx_block = _block(out, "agent_ctx")
    assert "PREVIEW" in ctx_block[1]


def test_corrected_figures_never_decide():
    assert "corrected" not in inspect.signature(verdict.judge).parameters


def test_maxdd_exactly_minus_three_percent_passes():
    idx = pd.bdate_range("2026-07-01", periods=120)
    s = pd.Series([0.0, -0.03] + [0.001] * 118, index=idx)
    res = verdict.judge({"mean_reversion_real": s}, {})
    assert _line(res, "mean_reversion_real", "maxdd")["passed"] is True


def test_zero_shared_days_fail():
    rule = _series(0.001, 0.003, 120, seed=6, start="2026-01-01")
    agent = _series(0.002, 0.003, 120, seed=7, start="2026-07-15")
    ctx = _series(0.003, 0.003, 120, seed=8, start="2027-02-01")
    res = verdict.judge(
        {"mean_reversion_real": rule, "agent": agent, "agent_ctx": ctx},
        {"agent": (5, 100), "agent_ctx": (5, 100)})
    assert _line(res, "agent", "rule_shared")["passed"] is False
    assert _line(res, "agent_ctx", "rule_shared")["passed"] is False
    assert _line(res, "agent_ctx", "agent_shared")["passed"] is False


def test_days_boundary_mean_reversion_real():
    for n, expected in [(110, True), (109, False)]:
        s = _series(0.002, 0.002, n, seed=1)
        res = verdict.judge({"mean_reversion_real": s}, {})
        assert _line(res, "mean_reversion_real", "days")["passed"] is expected


def test_days_boundary_agent_and_ctx():
    rule = _series(0.0005, 0.004, 120, seed=2)
    for n, expected in [(90, True), (89, False)]:
        agent = _series(0.002, 0.003, n, seed=3)
        ctx = _series(0.0025, 0.003, n, seed=4)
        res = verdict.judge(
            {"mean_reversion_real": rule, "agent": agent,
             "agent_ctx": ctx},
            {"agent": (5, 100), "agent_ctx": (5, 100)})
        assert _line(res, "agent", "days")["passed"] is expected
        assert _line(res, "agent_ctx", "days")["passed"] is expected


def test_cum_exactly_zero_fails_line2():
    idx = pd.bdate_range("2026-07-01", periods=120)
    s = pd.Series(0.0, index=idx)
    res = verdict.judge({"mean_reversion_real": s}, {})
    assert _line(res, "mean_reversion_real", "cum")["passed"] is False


def test_shared_days_ties():
    base = _series(0.001, 0.003, 120, seed=5)
    res = verdict.judge(
        {"mean_reversion_real": base, "agent": base.copy(),
         "agent_ctx": base.copy()},
        {"agent": (5, 100), "agent_ctx": (5, 100)})
    assert _line(res, "agent", "rule_shared")["passed"] is True
    assert _line(res, "agent_ctx", "rule_shared")["passed"] is True
    assert _line(res, "agent_ctx", "agent_shared")["passed"] is False


def test_excluded_detail_counts_cap_skipped_dates(tmp_path):
    d = tmp_path / "journal" / "forward" / "agent"
    d.mkdir(parents=True)
    idx = pd.bdate_range("2026-07-01", periods=10)
    dates = idx.strftime("%Y-%m-%d")
    pd.DataFrame({"date": dates, "pos": [0.0] * 10,
                  "status": ["ok"] * 10}).to_csv(d / "pos_AAA.csv", index=False)
    keep = [x for i, x in enumerate(dates) if i != 4]
    pd.DataFrame({"date": keep, "pos": [0.0] * 9,
                  "status": ["ok"] * 9}).to_csv(d / "pos_BBB.csv", index=False)
    (d / "decisions.jsonl").write_text("")
    returns = pd.Series(0.001, index=idx)
    detail = verdict._excluded_detail(d, {"start": "2026-07-01"}, returns)
    assert detail["num"] == 2
    assert detail["dates"] == [idx[4], idx[5]]


def test_excluded_detail_counts_dates_after_symbol_last_pos(tmp_path):
    d = tmp_path / "journal" / "forward" / "agent"
    d.mkdir(parents=True)
    idx = pd.bdate_range("2026-07-01", periods=5)
    dates = idx.strftime("%Y-%m-%d")
    pd.DataFrame({"date": dates, "pos": [0.0] * 5,
                  "status": ["ok"] * 5}).to_csv(d / "pos_AAA.csv", index=False)
    pd.DataFrame({"date": dates[:4], "pos": [0.0] * 4,
                  "status": ["ok"] * 4}).to_csv(d / "pos_BBB.csv", index=False)
    (d / "decisions.jsonl").write_text("")
    returns = pd.Series(0.001, index=idx)
    detail = verdict._excluded_detail(d, {"start": "2026-07-01"}, returns)
    assert detail["num"] == 1
    assert detail["dates"] == [idx[4]]


def test_overall_rule_consequence_without_agent(capsys):
    jd = verdict.JUDGE_DATES["mean_reversion_real"]
    for passed, needle in [(False, "no evidence of edge"),
                           (True, "rule PASS (agent record absent)")]:
        results = {"mean_reversion_real": {"judge_date": jd, "pass": passed,
                                           "lines": [], "metrics": {}}}
        verdict._print_overall(results, jd)
        assert needle in capsys.readouterr().out


def test_drawdown_locks_only_in_preview(tmp_path, capsys):
    name = "mean_reversion_real"
    d = _write_record(tmp_path, name, "mean_reversion")
    pd.DataFrame({"date": ["2026-07-01", "2026-07-02"],
                  "net": [0.0, -0.04]}).to_csv(d / "returns.csv", index=False)
    args = ["--state", str(tmp_path), "--today"]

    assert verdict.main(args + ["2026-07-03"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == (f"{name} can no longer pass: it fell 4.00% from its peak "
                      "on 2026-07-02, beyond the 3% limit.")
    block = _block(out, name)
    assert "2. cumulative net return: -4.00% > 0 -> SHORT" in block
    assert "4. max drawdown: -4.00% >= -3.00% -> FAILED (locked)" in block
    assert "record: FAILED (locked)" in block

    assert verdict.main(args + ["2027-02-02"]) == 0
    out = capsys.readouterr().out
    assert "4. max drawdown: -4.00% >= -3.00% -> FAIL\n" in out
    assert "record: FAIL\n" in out
    assert "FAILED (locked)" not in out
    assert "can no longer pass" not in out
    assert "PREVIEW" not in out


def test_scored_days_lock_when_too_few_weekdays_remain(tmp_path, capsys):
    name = "mean_reversion_real"
    d = _write_record(tmp_path, name, "mean_reversion")
    for last, today, status in [("2027-01-25", "2027-01-26", "FAILED (locked)"),
                                ("2026-08-01", "2026-08-02", "SHORT")]:
        dates = pd.date_range(end=last, periods=10)
        pd.DataFrame({"date": dates, "net": 0.001}).to_csv(d / "returns.csv",
                                                         index=False)
        assert verdict.main(["--state", str(tmp_path), "--today", today]) == 0
        out = capsys.readouterr().out.splitlines()
        block = _block(out, name)
        assert f"1. scored days: 10 >= 110 -> {status}" in block
        assert f"record: {status}" in block
        if status == "FAILED (locked)":
            assert out[0] == (f"{name} can no longer pass: it has 10 scored days "
                              "and at most 6 sessions left before 2027-02-02, "
                              "short of 110.")
        else:
            assert out[0] == block[0]


def _write_bars(base, symbol, dates):
    data = base / "data"
    data.mkdir(exist_ok=True)
    pd.DataFrame({"date": dates, "open": 100, "high": 100, "low": 100,
                  "close": 100, "volume": 1000}).to_csv(data / f"{symbol}.csv",
                                                       index=False)


def test_excluded_counts_date_skipped_by_every_symbol(tmp_path, capsys):
    d = _write_record(tmp_path, "agent", "agent", n=6)
    run = json.loads((d / "run.json").read_text())
    run["symbols"] = ["AAA", "BBB"]
    (d / "run.json").write_text(json.dumps(run))
    dates = pd.bdate_range("2026-07-01", periods=6)
    for symbol in run["symbols"]:
        _write_bars(tmp_path, symbol, dates)
        pd.DataFrame({"date": dates.delete(2), "pos": 0.0, "status": "ok"}) \
            .to_csv(d / f"pos_{symbol}.csv", index=False)

    assert verdict.main(["--state", str(tmp_path), "--today", "2026-07-10"]) == 0
    out = capsys.readouterr().out
    assert "3. excluded for failed decisions: 2 / 6 candidate days = 33.33% < 10% -> SHORT" in out
    assert f"excluded dates: {dates[2].date()}, {dates[3].date()}\n" in out
    assert "candidate dates from pos files" not in out


def test_excluded_uses_each_symbols_own_bar_successor(tmp_path, capsys):
    d = _write_record(tmp_path, "agent", "agent", n=6)
    run = json.loads((d / "run.json").read_text())
    run["symbols"] = ["AAA", "BBB"]
    (d / "run.json").write_text(json.dumps(run))
    dates = pd.bdate_range("2026-07-01", periods=6)
    _write_bars(tmp_path, "AAA", dates)
    _write_bars(tmp_path, "BBB", dates.delete(3))
    pd.DataFrame({"date": dates.delete([2, 3]), "pos": 0.0, "status": "ok"}) \
        .to_csv(d / "pos_BBB.csv", index=False)

    assert verdict.main(["--state", str(tmp_path), "--today", "2026-07-10"]) == 0
    out = capsys.readouterr().out
    assert f"excluded dates: {dates[2].date()}, {dates[4].date()}\n" in out


def test_excluded_locks_at_ten_percent_of_maximum_candidates(tmp_path, capsys):
    d = _write_record(tmp_path, "agent", "agent")
    dates = pd.bdate_range(end="2027-02-01", periods=9)
    pd.DataFrame({"date": dates, "pos": 0.0, "status": ["legacy"] + ["ok"] * 8}) \
        .to_csv(d / "pos_AAA.csv", index=False)

    assert verdict.main(["--state", str(tmp_path), "--today", "2027-02-01"]) == 0
    out = capsys.readouterr().out
    assert (
        "agent can no longer pass: 1 excluded days already reach 10% of the "
        "most candidate days possible by 2027-02-02 (10).") in out.splitlines()
    assert "3. excluded for failed decisions: 1 / 9 candidate days = 11.11% < 10% -> FAILED (locked)" in out
    assert ("candidate dates from pos files (no price cache): a bar skipped "
            "by every symbol would be missed") in out


def test_excluded_lock_allows_failed_dates_to_retry_as_backlog_drains(tmp_path, capsys):
    d = _write_record(tmp_path, "agent", "agent")
    dates = pd.bdate_range(end="2027-02-01", periods=20)
    pd.DataFrame({"date": dates, "pos": 0.0,
                  "status": ["ok"] + ["failed"] * 6 + ["ok"] * 13}) \
        .to_csv(d / "pos_AAA.csv", index=False)
    _write_bars(tmp_path, "AAA", dates)

    assert verdict.main(["--state", str(tmp_path), "--today", "2027-02-01"]) == 0
    out = capsys.readouterr().out
    assert "7 / 20 candidate days = 35.00% < 10% -> SHORT" in out


def test_scored_days_lock_counts_recoverable_interior_gaps(tmp_path, capsys):
    d = _write_record(tmp_path, "agent", "agent")
    dates = pd.bdate_range(end="2027-02-01", periods=89)
    pd.DataFrame({"date": dates.delete([1, 2]), "net": 0.001}) \
        .to_csv(d / "returns.csv", index=False)
    _write_bars(tmp_path, "AAA", dates)

    for status, expected in [("failed", "SHORT"), ("legacy", "FAILED (locked)")]:
        pd.DataFrame({"date": dates, "pos": 0.0,
                      "status": ["ok", status] + ["ok"] * 87}) \
            .to_csv(d / "pos_AAA.csv", index=False)
        assert verdict.main(["--state", str(tmp_path), "--today", "2027-02-01"]) == 0
        assert f"1. scored days: 87 >= 90 -> {expected}" in capsys.readouterr().out


def test_preview_footer_withholds_unsettled_consequences(capsys):
    rule = _series(0.002, 0.002, 120)
    agent = rule * 0.5
    ctx = rule * 0.75
    results = verdict.judge(
        {"mean_reversion_real": rule, "agent": agent, "agent_ctx": ctx},
        {"agent": (0, 120), "agent_ctx": (0, 120)})

    verdict._print_overall(results, pd.Timestamp("2027-02-01").date())
    preview = capsys.readouterr().out
    assert "outcome is not settled yet" in preview
    assert "gets rung 4" not in preview
    assert "becomes the new control" not in preview

    verdict._print_overall(results, verdict.JUDGE_DATES["agent"])
    mixed = capsys.readouterr().out
    assert "rule gets rung 4" in mixed
    assert "agent_ctx control outcome is not settled yet" in mixed
    assert "becomes the new control" not in mixed

    verdict._print_overall(results, verdict.JUDGE_DATES["agent_ctx"])
    final = capsys.readouterr().out
    assert "rule gets rung 4" in final
    assert "becomes the new control" in final


def test_preview_footer_reports_locked_rule_consequence(tmp_path, capsys):
    rule = _write_record(tmp_path, "mean_reversion_real", "mean_reversion")
    _write_record(tmp_path, "agent", "agent")
    pd.DataFrame({"date": ["2026-07-01", "2026-07-02"],
                  "net": [0.0, -0.04]}).to_csv(rule / "returns.csv", index=False)

    assert verdict.main(["--state", str(tmp_path), "--today", "2026-07-03"]) == 0
    footer = capsys.readouterr().out.split("== overall ==")[1]
    footer = footer.split("== standing caveats ==")[0]
    assert "rule FAIL -> no evidence of edge" in footer
    assert "The agent outcome is not settled yet." in footer
    assert "gets rung 4" not in footer
