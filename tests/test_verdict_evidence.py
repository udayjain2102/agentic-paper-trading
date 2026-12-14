"""Checkpoint inputs are local, read-only evidence. No Actions or network calls."""
from datetime import date
import json

import exchange_calendars as xcals
import pandas as pd
import pytest

from rhagent import verdict

RULE = "mean_reversion_real"
CFG = {"strategy": {"universe": ["AAA", "BBB"], "name": "mean_reversion",
                    "fill_mode": "next_open", "cost_bps": 7}}


def _fixture(state, name="agent", n=100):
    d = state / "journal" / "forward" / name
    d.mkdir(parents=True)
    data = state / "data"
    data.mkdir(exist_ok=True)
    idx = xcals.get_calendar("XNYS").sessions_in_range("2026-07-01", "2026-12-31")[:n + 1]
    run = {"run_id": name, "engine": "agent" if name != RULE else "mean_reversion",
           "symbols": ["AAA", "BBB"], "cost_bps": 7, "fill_mode": "next_open",
           "start": str(idx[0]), "end": idx[-2].date().isoformat()}
    if name != RULE:
        run["market_context"] = name == "agent_ctx"
    (d / "run.json").write_text(json.dumps(run))
    pd.DataFrame({"date": idx[:-1], "net": 0.001}).to_csv(d / "returns.csv", index=False)
    for sym in run["symbols"]:
        pd.DataFrame({"date": idx}).to_csv(data / f"{sym}.csv", index=False)
        if name != RULE:
            pd.DataFrame({"date": idx, "pos": 0, "status": "ok"}).to_csv(
                d / f"pos_{sym}.csv", index=False)
    return d


def test_never_score_a_partly_published_record(tmp_path):
    record = _fixture(tmp_path)
    (record / ".pending").mkdir()
    with pytest.raises(verdict.EvidenceError, match="pending"):
        verdict.load_record(tmp_path, "agent", CFG)


@pytest.mark.parametrize("name", [RULE, "agent", "agent_ctx"])
def test_strict_loader_accepts_midnight_metadata_and_unscored_tail(tmp_path, name):
    _fixture(tmp_path, name)
    series, detail = verdict.load_record(tmp_path, name, CFG)
    assert len(series) == 100
    if name == RULE:
        assert detail is None
    else:
        assert (detail["num"], detail["den"]) == (0, 101)


@pytest.mark.parametrize("key,bad", [
    ("run_id", "agent_ctx"), ("engine", "mean_reversion"), ("market_context", True),
    ("market_context", 0), ("cost_bps", 1), ("fill_mode", "close"),
    ("symbols", ["AAA"]), ("symbols", ["AAA", "AAA"]), ("start", ""),
    ("start", "2026-07"), ("start", "2026-07-01 12:00:00"), ("end", "2026-07-02"),
])
def test_strict_loader_rejects_mismatched_metadata(tmp_path, key, bad):
    d = _fixture(tmp_path)
    run = json.loads((d / "run.json").read_text())
    run[key] = bad
    (d / "run.json").write_text(json.dumps(run))
    with pytest.raises(ValueError, match=key):
        verdict.load_record(tmp_path, "agent", CFG)


@pytest.mark.parametrize("filename", ["returns.csv", "pos_AAA.csv", "AAA.csv"])
def test_duplicate_dates_cannot_inflate_coverage(tmp_path, filename):
    d = _fixture(tmp_path, n=109)
    path = (tmp_path / "data" if filename == "AAA.csv" else d) / filename
    df = pd.read_csv(path)
    pd.concat([df, df.tail(1)]).to_csv(path, index=False)
    with pytest.raises(ValueError, match=rf"{filename}.*duplicate date"):
        verdict.load_record(tmp_path, "agent", CFG)


@pytest.mark.parametrize("filename,field,value", [
    ("returns.csv", "net", float("inf")), ("returns.csv", "net", float("nan")),
    ("returns.csv", "date", "2026-07-05"), ("returns.csv", "date", "2026-07"),
    ("pos_AAA.csv", "pos", float("-inf")), ("pos_AAA.csv", "status", "unknown"),
])
def test_invalid_evidence_is_never_silently_dropped(tmp_path, filename, field, value):
    d = _fixture(tmp_path)
    df = pd.read_csv(d / filename)
    if field == "pos":
        df[field] = df[field].astype(float)
    df.loc[0, field] = value
    df.to_csv(d / filename, index=False)
    with pytest.raises(ValueError, match=filename):
        verdict.load_record(tmp_path, "agent", CFG)


@pytest.mark.parametrize("filename", ["pos_BBB.csv", "BBB.csv"])
def test_missing_symbol_blocks_verdict(tmp_path, filename):
    d = _fixture(tmp_path)
    ((tmp_path / "data" if filename == "BBB.csv" else d) / filename).unlink()
    with pytest.raises(ValueError, match=rf"{filename}.*missing"):
        verdict.load_record(tmp_path, "agent", CFG)


def test_truncated_positions_cannot_hide_earlier_exclusions(tmp_path):
    d = _fixture(tmp_path)
    path = d / "pos_BBB.csv"
    pd.read_csv(path).iloc[1:].to_csv(path, index=False)
    with pytest.raises(ValueError, match="pos_BBB.csv.*before"):
        verdict.load_record(tmp_path, "agent", CFG)


def test_interior_gaps_use_each_calendar_and_legacy_only_excludes_own_day(tmp_path):
    d = _fixture(tmp_path)
    path = d / "pos_BBB.csv"
    df = pd.read_csv(path)
    df.loc[1, "status"] = "legacy"
    df.drop([3, 4]).to_csv(path, index=False)
    bars = tmp_path / "data" / "BBB.csv"
    pd.read_csv(bars).drop(4).to_csv(bars, index=False)
    returns = d / "returns.csv"
    pd.read_csv(returns).drop([1, 3, 4, 5]).to_csv(returns, index=False)
    _, detail = verdict.load_record(tmp_path, "agent", CFG)
    assert detail["dates"] == list(pd.to_datetime(df.loc[[1, 3, 5], "date"]))
    assert (detail["num"], detail["den"]) == (3, 101)


@pytest.mark.parametrize("idx", [5, -1])
def test_return_requires_entry_and_next_bar_for_every_leg(tmp_path, idx):
    _fixture(tmp_path, RULE)
    bars = tmp_path / "data" / "BBB.csv"
    df = pd.read_csv(bars)
    df.drop(df.index[idx]).to_csv(bars, index=False)
    with pytest.raises(ValueError, match="BBB.csv"):
        verdict.load_record(tmp_path, RULE, CFG)


def test_judge_retains_separate_intersections_and_exact_thresholds():
    idx = pd.bdate_range("2026-07-01", periods=115)
    series = {RULE: pd.Series(0.001, index=idx[:-3]),
              "agent": pd.Series(0.001, index=idx[4:]),
              "agent_ctx": pd.Series(0.001, index=idx)}
    series["agent"].iloc[0] -= 1e-11
    results = verdict.judge(series, {"agent": (10, 100), "agent_ctx": (9, 100)})
    assert results["agent_ctx"]["judge_date"] == date(2027, 3, 2)
    lines = {line["key"]: line for line in results["agent_ctx"]["lines"]}
    assert lines["rule_shared"]["value"]["days"] == 112
    assert lines["agent_shared"]["value"]["days"] == 111
    assert lines["rule_shared"]["value"]["start"] == "2026-07-01"
    assert lines["agent_shared"]["value"]["start"] == idx[4].date().isoformat()
    assert lines["agent_shared"]["passed"]
    assert not next(l for l in results["agent"]["lines"] if l["key"] == "rule_shared")["passed"]
    assert not next(l for l in results["agent"]["lines"] if l["key"] == "excluded")["passed"]
    assert results[RULE]["metrics"]["drawdown_date"] == "2026-07-01"


def test_holiday_cannot_become_a_scored_session_even_if_present_in_cache(tmp_path):
    d = _fixture(tmp_path, RULE)
    for path in [d / "returns.csv", *(tmp_path / "data").glob("*.csv")]:
        df = pd.read_csv(path)
        df.loc[2, "date"] = "2026-07-03"  # US Independence Day observed
        df.to_csv(path, index=False)
    with pytest.raises(ValueError, match="non-session"):
        verdict.load_record(tmp_path, RULE, CFG)


def test_unexpected_symbol_cannot_change_declared_calendar(tmp_path):
    d = _fixture(tmp_path)
    (d / "pos_ZZZ.csv").write_text("date,pos,status\n2099-10-10,1,failed\n")
    _, detail = verdict.load_record(tmp_path, "agent", CFG)
    assert (detail["num"], detail["den"]) == (0, 101)


def test_excluded_date_in_scored_record_is_incomplete_evidence(tmp_path):
    d = _fixture(tmp_path)
    path = d / "pos_AAA.csv"
    df = pd.read_csv(path)
    df.loc[3, "status"] = "failed"
    df.to_csv(path, index=False)
    with pytest.raises(ValueError, match="excluded by positions"):
        verdict.load_record(tmp_path, "agent", CFG)
    info = verdict.preview_record(d, tmp_path / "data", "agent", CFG)
    assert "excluded by positions" in info["issue"]
    assert info["excluded"]["num"] == 2


@pytest.mark.parametrize(("returns", "loss", "trough"), [
    ([-0.04, 0.10], -0.04, "2026-07-01"),
    ([-0.02, -0.02], -0.0396, "2026-07-02"),
    ([0.25, -0.04], -0.04, "2026-07-02"),
])
def test_backtest_and_rule_measure_drawdown_from_initial_capital(returns, loss, trough):
    from rhagent.backtest import result_from_returns

    net = pd.Series(returns, index=pd.bdate_range("2026-07-01", periods=2))
    result = verdict.judge({RULE: net}, {})[RULE]
    assert result["metrics"]["maxdd"] == pytest.approx(loss)
    assert result["metrics"]["drawdown_date"] == trough
    assert not next(line for line in result["lines"] if line["key"] == "maxdd")["passed"]
    assert result_from_returns(net).max_drawdown == pytest.approx(loss)


def test_drawdown_tolerance_and_display_do_not_hide_failures():
    dates = pd.bdate_range("2026-07-01", periods=2)
    for extra, passed in [(0, True), (5e-13, True), (5e-12, False)]:
        series = pd.Series([0.0, -0.03 - extra], index=dates)
        result = verdict.judge({RULE: series}, {})[RULE]
        line = next(line for line in result["lines"] if line["key"] == "maxdd")
        assert line["passed"] is passed
        if not passed:
            assert verdict.line_value(line) != "-3.00%"
    assert verdict.percent(1e-11) != "+0.00%"
    assert verdict.percent(-1e-11) != "-0.00%"


def test_extra_weekend_cannot_dilute_excluded_day_fraction(tmp_path):
    record = _fixture(tmp_path, n=100)
    for path in (tmp_path / "data" / "AAA.csv", record / "pos_AAA.csv"):
        data = pd.read_csv(path)
        data.loc[len(data)] = {**data.iloc[0].to_dict(), "date": "2026-07-04"}
        data.sort_values("date").to_csv(path, index=False)
    with pytest.raises(ValueError, match="non-session"):
        verdict.load_record(tmp_path, "agent", CFG)
