"""Golden replay of the four judged forward records on synthetic bars.

The expected hashes were generated on main before the retirement cleanup. A
mismatch means a judged record's output changed: revert the change, do not
regenerate the fixture.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = Path(__file__).parent / "fixtures" / "golden_replay_hashes.json"
SYMBOLS = ["AAA", "BBB", "CCC", "DDD", "EEE", "SPY"]


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "golden_replay", ROOT / "scripts" / "golden_replay.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_synthetic_bars(data_dir: Path, n_days: int = 300, seed: int = 7) -> str:
    """Seeded random-walk OHLCV, one CSV per symbol. Returns a sha256 over all files."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2025-01-02", periods=n_days, name="date")
    data_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    for s in SYMBOLS:
        rets = rng.normal(0.0003, 0.015, n_days)
        close = 100.0 * np.exp(np.cumsum(rets))
        open_ = close * np.exp(rng.normal(0.0, 0.004, n_days))
        high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0.0, 0.003, n_days)))
        low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0.0, 0.003, n_days)))
        volume = rng.integers(1_000_000, 5_000_000, n_days).astype(float)
        df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                           "volume": volume}, index=idx)
        path = data_dir / f"{s}.csv"
        df.to_csv(path, float_format="%.4f")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def test_golden_replay_matches_fixture(tmp_path):
    data_hash = make_synthetic_bars(tmp_path / "data")
    got = _load_script().replay(tmp_path / "data", tmp_path / "out", ticks=20)
    want = json.loads(FIXTURE.read_text())
    assert data_hash == want["_synthetic_data"], "synthetic bar generator drifted"
    # pandas 3 writes CSV floats at full repr precision and pandas 2 at fewer digits, so
    # the same numbers hash differently; both sets were generated on main's code.
    expected = want["outputs_pandas3"] if pd.__version__.split(".")[0] == "3" else want["outputs"]
    assert set(got) == set(expected)
    assert got == expected
