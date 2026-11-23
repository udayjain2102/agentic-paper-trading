"""Text-signal timing, labels, splits and pass bar -- synthetic data, no network."""

import json

import numpy as np
import pandas as pd
import pytest

from rhagent import text_signal as ts

DAYS = pd.bdate_range("2024-01-01", "2024-03-29")  # Mon..Fri


def _ny(s: str) -> str:
    """An acceptance string in whatever zone ACCEPTED_TZ says EDGAR uses."""
    t = pd.Timestamp(s, tz="America/New_York").tz_convert(ts.ACCEPTED_TZ)
    return t.tz_localize(None).isoformat(timespec="milliseconds") + "Z"


def test_entry_after_close_is_next_day():
    # 2024-01-04 is a Thursday
    assert ts.entry_date(_ny("2024-01-04 16:30"), DAYS) == pd.Timestamp("2024-01-05")


def test_entry_premarket_is_same_day():
    assert ts.entry_date(_ny("2024-01-02 07:00"), DAYS) == pd.Timestamp("2024-01-02")


def test_entry_weekend_is_monday():
    assert ts.entry_date(_ny("2024-01-06 11:00"), DAYS) == pd.Timestamp("2024-01-08")
    holiday = DAYS.drop(pd.Timestamp("2024-01-15"))  # MLK day missing
    assert ts.entry_date(_ny("2024-01-13 11:00"), holiday) == pd.Timestamp("2024-01-16")


def test_entry_exactly_at_open_is_next_day():
    assert ts.entry_date(_ny("2024-01-02 09:30"), DAYS) == pd.Timestamp("2024-01-03")


def test_entry_past_calendar_is_none():
    assert ts.entry_date(_ny("2024-03-29 17:00"), DAYS) is None


def _bars(path: dict[str, tuple[float, float]], entry: pd.Timestamp) -> dict:
    """Flat 100 everywhere; each symbol's close at entry+4 set to its target."""
    out = {}
    for sym, (open_entry, close_end) in path.items():
        df = pd.DataFrame({"open": 100.0, "close": 100.0}, index=DAYS)
        i = DAYS.get_loc(entry)
        df.loc[DAYS[i], "open"] = open_entry
        df.loc[DAYS[i + 4], "close"] = close_end
        out[sym] = df
    return out


def test_label_value():
    e = pd.Timestamp("2024-01-08")
    bars = _bars({"X": (100.0, 110.0), "Y": (100.0, 100.0)}, e)
    assert ts.label("X", e, bars) == pytest.approx(0.10 - 0.05 - 0.0014, abs=1e-12)


def test_label_past_end_is_none(tmp_path):
    e = DAYS[-3]
    bars = {"X": pd.DataFrame({"open": 100.0, "close": 100.0}, index=DAYS)}
    assert ts.label("X", e, bars) is None

    d = tmp_path / "X"
    d.mkdir()
    for acc, when in [("late", DAYS[-4]), ("ok", DAYS[10])]:
        (d / f"{acc}.json").write_text(json.dumps({
            "symbol": "X", "cik": 1, "accession": acc,
            "accepted": _ny(f"{when.date()} 16:30"), "items": ["2.02"],
            "main": "body", "ex99": "release"}))
    df = ts.build_dataset(tmp_path, bars)
    assert list(df["accession"]) == ["ok"]
    row = df.iloc[0]
    assert row["text"] == "release\nbody" and row["items"] == "2.02"
    assert row["label_end"] == DAYS[DAYS.get_loc(row["entry"]) + 4]


def test_split_respects_label_end():
    df = pd.DataFrame({
        "accepted": pd.to_datetime(["2018-12-28", "2018-12-10", "2019-01-07"]),
        "label_end": pd.to_datetime(["2019-01-04", "2018-12-17", "2019-01-14"]),
        "label": [0.0, 0.0, 0.0]}, index=["straddle", "train", "val"])
    assert list(ts.split(df, "train").index) == ["train"]
    assert list(ts.split(df, "validation").index) == ["val"]


def test_pass_bar_perfect_and_null():
    rng = np.random.default_rng(0)
    n = 2000
    df = pd.DataFrame({"label": rng.normal(0, 0.02, n),
                       "entry": pd.Timestamp("2022-01-03")
                       + pd.to_timedelta(rng.integers(0, 1200, n), "D")})
    perfect = ts.pass_bar(df["label"], df)
    assert perfect["ic"] == pytest.approx(1.0) and perfect["passed"]
    null = ts.pass_bar(pd.Series(rng.permutation(df["label"].to_numpy()), index=df.index), df)
    assert null["ic_lo"] < 0 < null["ic_hi"] and not null["passed"]
    assert null["n"] == n
