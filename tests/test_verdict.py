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
