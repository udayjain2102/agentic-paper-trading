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


def test_demean_within_removes_symbol_mean():
    df = pd.DataFrame({"symbol": ["A", "A", "B", "B"]},
                      index=["f1", "f2", "f3", "f4"])
    scores = pd.Series([1.0, 3.0, 10.0, 20.0], index=df.index)
    out = ts.demean_within(scores, df)
    assert list(out) == pytest.approx([-1.0, 1.0, -5.0, 5.0])
    assert np.allclose(out.groupby(df["symbol"]).mean(), 0.0)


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


def test_accepted_tz_known_filing():
    # AAPL FY2024 Q4 results 8-K, accession 0000320193-24-000120 -- the real
    # cached value. Released 16:30 ET after the close, accepted 20:30:25Z.
    accepted = "2024-10-31T20:30:25.000Z"
    t = ts._accepted_ny(accepted)
    assert t == pd.Timestamp("2024-10-31 16:30:25", tz="America/New_York")
    cal = pd.bdate_range("2024-10-28", "2024-11-05")
    assert ts.entry_date(accepted, cal) == pd.Timestamp("2024-11-01")


def test_accepted_tz_separates_et_from_utc():
    # "2024-05-02T12:00:00.000Z": read as New York it is 12:00 ET -- after the
    # 09:30 open, so entry is the NEXT session (05-03). Read as UTC it is
    # 08:00 ET -- before the open, entry 05-02. Only the UTC reading is right.
    cal = pd.bdate_range("2024-04-29", "2024-05-08")
    assert ts.entry_date("2024-05-02T12:00:00.000Z", cal) == pd.Timestamp("2024-05-02")


def test_build_dataset_drops_precache_and_gapped(tmp_path, capsys):
    days = pd.bdate_range("2024-01-02", periods=20)
    gapped = days.drop([pd.Timestamp("2024-01-15"), pd.Timestamp("2024-01-16"),
                        pd.Timestamp("2024-01-17")])
    bars = {"X": pd.DataFrame({"open": 100.0, "close": 100.0}, index=gapped)}
    d = tmp_path / "X"
    d.mkdir()
    filings = [
        # accepted before the first cached bar: must not clip to bar 0
        ("precache", "2023-12-29T21:00:00.000Z"),
        # clean filing: entry 2024-01-04, window 01-04..01-10 intact
        ("ok", "2024-01-03T21:00:00.000Z"),
        # entry 2024-01-11; window jumps 01-12 -> 01-18 (6 days): missing bars
        ("gapped", "2024-01-10T21:00:00.000Z"),
    ]
    for acc, when in filings:
        (d / f"{acc}.json").write_text(json.dumps({
            "symbol": "X", "cik": 1, "accession": acc, "accepted": when,
            "items": ["2.02"], "main": "body", "ex99": "release"}))
    df = ts.build_dataset(tmp_path, bars)
    assert list(df["accession"]) == ["ok"]
    out = capsys.readouterr().out
    assert "dropped 1 filings accepted before the first bar" in out
    assert "1 with gapped label windows" in out


def test_pass_bar_constant_scores_and_short_span():
    rng = np.random.default_rng(1)
    n = 300
    df = pd.DataFrame({
        "label": rng.normal(0, 0.02, n),
        "entry": pd.Timestamp("2022-01-03")
        + pd.to_timedelta(rng.integers(0, 300, n), "D"),
        "accession": [f"a{i}" for i in range(n)]})
    const_scores = ts.pass_bar(pd.Series(np.full(n, 0.5), index=df.index), df,
                               n_boot=10)
    assert not const_scores["passed"] and np.isnan(const_scores["ic"])
    assert "constant" in const_scores["note"]

    const_labels = df.copy()
    const_labels["label"] = 1.0
    r = ts.pass_bar(pd.Series(rng.normal(size=n), index=df.index), const_labels,
                    n_boot=10)
    assert not r["passed"] and np.isnan(r["ic"])

    two_months = df[df["entry"].dt.to_period("M")
                    .isin([pd.Period("2022-01"), pd.Period("2022-02")])]
    r = ts.pass_bar(pd.Series(rng.normal(size=len(two_months)),
                              index=two_months.index), two_months, n_boot=10)
    assert not r["passed"] and "calendar months" in r["note"]
