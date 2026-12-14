"""Offline fault injection at the boundary of an existing forward record."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from rhagent import forward


def _snapshot(directory):
    return {p.name: p.read_bytes() for p in directory.iterdir()}


@pytest.fixture
def fixture(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    cfg = SimpleNamespace(strategy=SimpleNamespace(
        name="mean_reversion", universe=["AAA", "BBB"], params={}, cost_bps=7.0,
        fill_mode="next_open", overlay="none"))
    days = pd.bdate_range("2026-03-02", periods=30)
    prices = list(range(100, 100 + len(days)))
    frame = pd.DataFrame({"open": prices, "close": prices}, index=days)
    calls = []

    def decide(symbols, *args, **kwargs):
        calls.append(symbols)
        return {symbol: SimpleNamespace(target=1.0, status="ok", reason="stub") for symbol in symbols}

    agent = SimpleNamespace(market_context=False, decide_all=decide)

    def seed(n):
        for symbol in cfg.strategy.universe:
            frame.iloc[:n].to_csv(data / f"{symbol}.csv", index_label="date")

    def tick(record="agent", **kw):
        return forward.tick(cfg, tmp_path / record, cache_dir=data, today=days[-1].date(),
                            engine="agent" if record == "agent" else "mean_reversion",
                            fetch=lambda *_: pytest.fail("unexpected market data fetch"),
                            agent=agent if record == "agent" else None, **kw)

    seed(26)
    tick()
    tick("mean_reversion_real")
    seed(27)
    tick()
    tick("mean_reversion_real")
    calls.clear()
    return SimpleNamespace(data=data, record=tmp_path / "agent", rule=tmp_path / "mean_reversion_real",
                           calls=calls, tick=tick, seed=seed, agent=agent)


@pytest.mark.parametrize("field,bad", [
    ("run_id", "agent_ctx"), ("engine", "mean_reversion"), ("symbols", ["BBB", "AAA"]),
    ("cost_bps", 1.0), ("fill_mode", "close"), ("market_context", True),
    ("market_context", 0), ("start", "2026-01-01"), ("end", "2026-03-02"),
])
def test_inconsistent_metadata_cannot_be_laundered_by_another_tick(fixture, field, bad):
    path = fixture.record / "run.json"
    info = json.loads(path.read_text())
    info[field] = bad
    path.write_text(json.dumps(info))
    fixture.seed(28)
    before = _snapshot(fixture.record)
    with pytest.raises(ValueError, match=field):
        fixture.tick()
    assert _snapshot(fixture.record) == before
    assert not fixture.calls


def test_cli_override_cannot_reprice_even_an_unchanged_rule(fixture):
    before = _snapshot(fixture.rule)
    with pytest.raises(ValueError):
        fixture.tick("mean_reversion_real", cost_bps=1, fill="close")
    assert _snapshot(fixture.rule) == before


@pytest.mark.parametrize("bad", [
    "absent_meta", "absent_returns", "empty_returns", "duplicate_return", "invalid_return",
    "absent_position", "empty_position", "duplicate_position", "invalid_status", "invalid_position",
    "missing_frozen_bar", "missing_frozen_position", "invalid_decision_line",
    "missing_decisions", "missing_decision", "missing_newline", "replaced_ok", "boolean_target",
    "rounded_target",
])
def test_corruption_blocks_before_calls_or_writes(fixture, bad):
    path = fixture.record / "returns.csv"
    pos = fixture.record / "pos_BBB.csv"
    log = fixture.record / "decisions.jsonl"
    if bad == "absent_meta":
        (fixture.record / "run.json").unlink()
    elif bad == "absent_returns":
        path.unlink()
    elif bad == "empty_returns":
        path.write_text("date,net\n")
    elif bad == "duplicate_return":
        path.write_text(path.read_text() + path.read_text().splitlines()[-1] + "\n")
    elif bad == "invalid_return":
        path.write_text(path.read_text().rsplit(",", 1)[0] + ",inf\n")
    elif bad == "absent_position":
        pos.unlink()
    elif bad == "empty_position":
        pos.write_text("date,pos,status\n")
    elif bad == "duplicate_position":
        pos.write_text(pos.read_text() + pos.read_text().splitlines()[-1] + "\n")
    elif bad == "invalid_status":
        pos.write_text(pos.read_text().replace(",ok", ",unknown"))
    elif bad == "invalid_position":
        pos.write_text(pos.read_text().replace(",1.0,ok", ",0.9,ok"))
    elif bad == "missing_frozen_position":
        pd.read_csv(pos).iloc[:-1].to_csv(pos, index=False)
    elif bad == "invalid_decision_line":
        with log.open("a") as f:
            f.write('{"date":')
    elif bad == "missing_decisions":
        log.unlink()
    elif bad == "missing_decision":
        log.write_text(log.read_text().split("\n", 1)[1])
    elif bad == "missing_newline":
        log.write_text(log.read_text().rstrip())
    elif bad == "replaced_ok":
        log.write_text(log.read_text() + log.read_text().splitlines()[0] + "\n")
    elif bad == "boolean_target":
        log.write_text(log.read_text().replace('"target": 1.0', '"target": true'))
    elif bad == "rounded_target":
        log.write_text(log.read_text().replace('"target": 1.0', '"target": 1.00000000000000001'))
    fixture.seed(28)
    if bad == "missing_frozen_bar":
        prices = fixture.data / "BBB.csv"
        pd.read_csv(prices).drop(index=26).to_csv(prices, index=False)
    before = _snapshot(fixture.record)
    with pytest.raises(ValueError):
        fixture.tick()
    assert _snapshot(fixture.record) == before
    assert not fixture.calls


@pytest.mark.parametrize("column", ["net", "pos"])
def test_failed_csv_write_preserves_previous_files_and_allows_retry(fixture, monkeypatch, column):
    fixture.seed(28)
    before = _snapshot(fixture.record)
    original = pd.DataFrame.to_csv

    def short_write(self, path, *args, **kwargs):
        if column in self.columns:
            Path(path).write_text("date," + column + "\n")
            raise OSError("disk full")
        return original(self, path, *args, **kwargs)

    with monkeypatch.context() as change:
        change.setattr(pd.DataFrame, "to_csv", short_write)
        with pytest.raises(OSError, match="disk full"):
            fixture.tick()
    assert _snapshot(fixture.record) == before
    assert fixture.tick()["appended"] == 1
    assert fixture.tick()["appended"] == 0


def test_failed_metadata_write_preserves_all_previous_records(fixture, monkeypatch):
    fixture.seed(28)
    before = _snapshot(fixture.record)
    original = Path.write_text

    def short_write(path, content, *args, **kwargs):
        if "run_id" in content:
            original(path, '{"run_id":')
            raise OSError("disk full")
        return original(path, content, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", short_write)
    with pytest.raises(OSError, match="disk full"):
        fixture.tick()
    assert _snapshot(fixture.record) == before


@pytest.mark.parametrize("file", ["decisions.jsonl", "pos_AAA.csv", "returns.csv", "run.json"])
def test_interrupted_publication_finishes_without_redeciding(fixture, monkeypatch, file):
    fixture.seed(28)
    replace = os.replace

    def interrupt(source, dest):
        if Path(dest) == fixture.record / file:
            raise OSError("interrupted")
        replace(source, dest)

    with monkeypatch.context() as change:
        change.setattr(os, "replace", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            fixture.tick()
    assert (fixture.record / ".pending").is_dir()
    assert len(fixture.calls) == 1
    assert fixture.tick()["appended"] == 0
    assert len(fixture.calls) == 1
    assert not (fixture.record / ".pending").exists()
    assert len((fixture.record / "decisions.jsonl").read_text().splitlines()) == 6
    assert len(pd.read_csv(fixture.record / "returns.csv")) == 2


def test_recovery_rejects_unexpected_files_before_replacing_anything(fixture):
    saved = _snapshot(fixture.record)
    pending = fixture.record / ".pending"
    pending.mkdir()
    (pending / "decisions.jsonl").write_text("not a complete update")
    (pending / "unknown").touch()
    with pytest.raises(ValueError, match="pending"):
        fixture.tick()
    assert all((fixture.record / name).read_bytes() == content for name, content in saved.items())
    assert not fixture.calls
