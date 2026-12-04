"""Stage B word-count model -- synthetic data, no network."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")  # experiment-only dep; CI's requirements.txt lacks it
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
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
