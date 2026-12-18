"""Stage B word-count model -- synthetic data, no network."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")  # experiment-only dep; CI's requirements.txt lacks it
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import ledger  # noqa: E402
import text_signal_b as b  # noqa: E402

from rhagent import text_signal as ts  # noqa: E402


def _frame(n: int, seed: int, planted: bool) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = rng.normal(0, 0.02, n)
    words = np.array(["revenue", "quarter", "board", "director", "agreement", "results"])
    text = [" ".join(rng.choice(words, 8)) + (" raisedguidance" if planted and v > 0 else "")
            for v in y]
    return pd.DataFrame({
        "symbol": "X", "text": text, "items": rng.choice(["2.02 9.01", "5.02", "8.01"], n),
        "label": y,
        "entry": pd.Timestamp("2019-01-02") + pd.to_timedelta(rng.integers(0, 1000, n), "D"),
    })


def test_vocab_fit_on_train_only():
    train = _frame(100, 0, planted=False)
    test = _frame(20, 1, planted=False)
    test["text"] = test["text"] + " zzqtoken"
    tfidf, _ = b.fit_vectorizers(train, max_features=20_000)
    assert "zzqtoken" not in tfidf.vocabulary_
    assert len(b.fit_predict(train, test, C=1.0, max_features=20_000)) == len(test)


def test_learns_planted_word():
    df = _frame(600, 2, planted=True)
    train, val = df.iloc[:400], df.iloc[400:]
    scores = b.fit_predict(train, val, C=1.0, max_features=20_000)
    assert ts.pass_bar(scores, val)["passed"]


def test_positions_window():
    days = pd.bdate_range("2024-01-01", periods=30)
    df = pd.DataFrame({"symbol": ["X"], "entry": [days[10]]}, index=["f1"])
    pos, skipped = b.positions(df, pd.Series({"f1": 0.9}), 0.5,
                               {"X": days, "Y": days})
    assert list(np.flatnonzero(pos["X"].to_numpy())) == [9, 10, 11, 12, 13]
    assert pos["Y"].sum() == 0 and skipped == 0
    # below threshold: never held
    pos, _ = b.positions(df, pd.Series({"f1": 0.1}), 0.5, {"X": days})
    assert pos["X"].sum() == 0


def test_positions_skips_first_bar_never_clips():
    days = pd.bdate_range("2024-01-01", periods=30)
    df = pd.DataFrame({"symbol": ["X"], "entry": [days[0]]}, index=["f1"])
    pos, skipped = b.positions(df, pd.Series({"f1": 0.9}), 0.5, {"X": days})
    assert skipped == 1 and pos["X"].sum() == 0


def test_daily_series_counts_both_fees():
    # One filing, flat prices at 100, 7bp per side: the daily series must show
    # exactly two costs -- entry (day before entry's open fill) and exit at
    # label_end -- i.e. a total of 2 x 7bp = 0.0014 drag, nothing else.
    days = pd.bdate_range("2024-01-01", periods=40)
    bars = {"X": pd.DataFrame({"open": 100.0, "high": 100.0,
                               "low": 100.0, "close": 100.0,
                               "volume": 1.0}, index=days)}
    df = pd.DataFrame({"symbol": ["X"], "entry": [days[10]],
                       "label_end": [days[14]]}, index=["f1"])
    net = b.daily_series(df, pd.Series({"f1": 0.9}), 0.5, bars)
    assert net.sum() == pytest.approx(-0.0014, abs=1e-12)


def _ledger_with_validation(tmp_path, config: dict) -> Path:
    led = tmp_path / "results.jsonl"
    led.write_text(json.dumps({
        "experiment": "text_signal_b", "variant": "b.validation",
        "config": config}) + "\n")
    return led


def _holdout_with_load_spy(monkeypatch, tmp_path, config):
    """Point the ledger at tmp_path and make _load explode if reached."""
    monkeypatch.setattr(ledger, "LEDGER",
                        _ledger_with_validation(tmp_path, config))
    reached = []

    def _boom(*a, **k):
        reached.append(True)
        raise RuntimeError("_load reached")

    monkeypatch.setattr(b, "_load", _boom)
    return reached


def test_holdout_refuses_without_tightened_key(tmp_path, monkeypatch):
    # Old weak-rule rows have no config["tightened"]: must refuse before
    # any holdout label is computed (_load must not run).
    reached = _holdout_with_load_spy(
        monkeypatch, tmp_path, {"C": 1.0, "max_features": 20_000})
    with pytest.raises(SystemExit, match="tightened"):
        b.main(["--holdout"])
    assert not reached


def test_holdout_refuses_on_tightened_fail(tmp_path, monkeypatch):
    reached = _holdout_with_load_spy(
        monkeypatch, tmp_path,
        {"C": 1.0, "max_features": 20_000,
         "tightened": {"passed": False}})
    with pytest.raises(SystemExit, match="tightened"):
        b.main(["--holdout"])
    assert not reached


def test_holdout_gate_passes_only_on_tightened_pass(tmp_path, monkeypatch):
    # With tightened.passed is True the gate lets the run through to _load
    # (which we stub to prove it was reached; the real one is never called).
    reached = _holdout_with_load_spy(
        monkeypatch, tmp_path,
        {"C": 1.0, "max_features": 20_000,
         "tightened": {"passed": True}})
    with pytest.raises(RuntimeError, match="_load reached"):
        b.main(["--holdout"])
    assert reached


def _holdout_with_rows(tmp_path, monkeypatch, configs: list[dict]):
    """Ledger with one b.validation row per config, in order."""
    led = tmp_path / "results.jsonl"
    led.write_text("".join(json.dumps({
        "experiment": "text_signal_b", "variant": "b.validation",
        "config": c}) + "\n" for c in configs))
    monkeypatch.setattr(ledger, "LEDGER", led)
    reached = []

    def _boom(*a, **k):
        reached.append(True)
        raise RuntimeError("_load reached")

    monkeypatch.setattr(b, "_load", _boom)
    return reached


def test_holdout_uses_last_validation_row(tmp_path, monkeypatch):
    # A passing row followed by a failing row must refuse: only the LAST
    # b.validation row counts.
    reached = _holdout_with_rows(monkeypatch=monkeypatch, tmp_path=tmp_path,
                                 configs=[
        {"C": 1.0, "max_features": 20_000,
         "tightened": {"passed": True}},
        {"C": 1.0, "max_features": 20_000,
         "tightened": {"passed": False}}])
    with pytest.raises(SystemExit, match="tightened"):
        b.main(["--holdout"])
    assert not reached


@pytest.mark.parametrize("truthy", [1, "yes"])
def test_holdout_refuses_truthy_nonbool_passed(tmp_path, monkeypatch, truthy):
    # config["tightened"]["passed"] must be the boolean True; 1 and "yes"
    # are truthy but must refuse.
    reached = _holdout_with_load_spy(
        monkeypatch, tmp_path,
        {"C": 1.0, "max_features": 20_000,
         "tightened": {"passed": truthy}})
    with pytest.raises(SystemExit, match="tightened"):
        b.main(["--holdout"])
    assert not reached
