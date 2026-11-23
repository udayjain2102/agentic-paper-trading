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
    pos = b.positions(df, pd.Series({"f1": 0.9}), 0.5, {"X": days, "Y": days})
    assert list(np.flatnonzero(pos["X"].to_numpy())) == [9, 10, 11, 12, 13]
    assert pos["Y"].sum() == 0
    # below threshold: never held
    assert b.positions(df, pd.Series({"f1": 0.1}), 0.5, {"X": days})["X"].sum() == 0
