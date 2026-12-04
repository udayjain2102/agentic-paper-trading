"""Offline regression tests for cache refreshes across a share-basis change."""

import json
from datetime import date
from io import StringIO

import pandas as pd
import pytest

from rhagent import refresh


FIRST = "2026-05-01"
WINDOW_FIRST = "2026-06-24"
OVERLAP = [(WINDOW_FIRST, 100), ("2026-06-25", 100), ("2026-06-26", 100)]
SPLIT_DAY = "2026-06-29"
TODAY = date(2026, 7, 1)
RATIO = 1907 / 2000


def _result(symbol, prices):
    return {"symbol": symbol, "bars": [
        {"begins_at": f"{day}T00:00:00Z", "open_price": close, "high_price": close,
         "low_price": close, "close_price": close, "volume": volume[0] if volume else 1000}
        for day, close, *volume in prices
    ]}


def _payload(*results):
    return {"data": {"results": list(results)}}


def _seed(tmp_path, *symbols):
    refresh.update_cache(
        _payload(*(_result(sym, [(FIRST, 100), *OVERLAP]) for sym in symbols)),
        tmp_path, today=TODAY,
    )
    return tmp_path / f"{symbols[0]}.csv"


def test_split_refetches_only_the_affected_symbol_and_filters_replacement(tmp_path, capsys):
    path = _seed(tmp_path, "HON", "OTHER")
    adjusted = [(day, close * RATIO) for day, close in OVERLAP]
    window = [*adjusted, (SPLIT_DAY, 100 * RATIO)]
    calls = []

    def fetch(batch, start, end):
        calls.append((batch, start, end))
        if len(calls) == 1:
            return _payload(_result("HON", window), _result("OTHER", OVERLAP))
        return _payload(_result("HON", [
            (FIRST, 100 * RATIO), *window,
            ("2026-06-30", 100 * RATIO, 0), (TODAY.isoformat(), 5),
        ]), _result("OTHER", [(FIRST, 1)]))

    assert refresh.fetch_and_update(tmp_path, ["HON", "OTHER"], days=7, today=TODAY,
                                    fetch_raw=fetch) == {"HON": 5, "OTHER": 4}
    assert calls == [(["HON", "OTHER"], WINDOW_FIRST, TODAY.isoformat()),
                     (["HON"], FIRST, TODAY.isoformat())]
    bars = pd.read_csv(path)
    assert list(bars["date"]) == [FIRST, *(day for day, _ in window)]
    assert list(bars["close"]) == [100 * RATIO] * 5
    assert list(pd.read_csv(tmp_path / "OTHER.csv")["close"]) == [100] * 4
    err = capsys.readouterr().err
    assert err.count("refresh: HON basis changed") == 1
    assert f"refetched full history from {FIRST}, 5 rows" in err
    assert f"dropping unsettled HON bar dated {TODAY}" in err


@pytest.mark.parametrize("first_close", [100, 101], ids=["unchanged", "one-outlier"])
def test_matching_basis_keeps_merge_bytes(tmp_path, first_close):
    path = _seed(tmp_path, "HON")
    cached = pd.read_csv(path, parse_dates=["date"]).set_index("date")
    prices = [(WINDOW_FIRST, first_close), *OVERLAP[1:], (SPLIT_DAY, 103)]
    calls = []

    def fetch(batch, start, end):
        calls.append(batch)
        return _payload(_result("HON", prices))

    # Reproduce the existing CSV merge and serialization.
    fresh = pd.DataFrame(
        [(close, close, close, close, 1000.0) for _, close in prices],
        index=pd.to_datetime([day for day, _ in prices]),
        columns=["open", "high", "low", "close", "volume"],
        dtype=float,
    )
    fresh.index.name = "date"
    merged = pd.concat([cached, fresh])
    expected = merged[~merged.index.duplicated(keep="last")].sort_index().to_csv().encode()

    assert refresh.fetch_and_update(tmp_path, ["HON"], today=TODAY,
                                    fetch_raw=fetch) == {"HON": 5}
    assert calls == [["HON"]]
    assert path.read_bytes() == expected


def test_zero_overlap_refetches_and_allows_five_day_start_pad(tmp_path):
    path = _seed(tmp_path, "HON")
    calls = []

    def fetch(batch, start, end):
        calls.append((batch, start, end))
        if len(calls) == 1:
            return _payload(_result("HON", [(SPLIT_DAY, 100)]))
        return _payload(_result("HON", [("2026-05-06", 100), *OVERLAP, (SPLIT_DAY, 100)]))

    assert refresh.fetch_and_update(tmp_path, ["HON"], today=TODAY,
                                    fetch_raw=fetch) == {"HON": 5}
    assert calls[-1] == (["HON"], FIRST, TODAY.isoformat())
    assert len(calls) == 2
    assert pd.read_csv(path)["date"].iloc[0] == "2026-05-06"


@pytest.mark.parametrize(("failure", "reason"), [
    ("raises", "offline"),
    ("missing", "no settled bars"),
    ("starts late", "starts"),
    ("malformed", "refetch failed"),
    ("non-string date", "refetch failed"),
    ("ends early", "ends"),
])
def test_failed_refetch_preserves_cache_bytes(tmp_path, capsys, failure, reason):
    path = _seed(tmp_path, "HON")
    before = path.read_bytes()
    calls = []

    def fetch(batch, start, end):
        calls.append(batch)
        if len(calls) == 1:
            return _payload(_result("HON", [(SPLIT_DAY, 100)]))
        if failure == "raises":
            raise OSError("offline")
        if failure == "missing":
            return _payload(_result("OTHER", [(FIRST, 100)]))
        if failure == "malformed":
            return _payload({"symbol": "HON", "bars": [{}]})
        if failure == "non-string date":
            result = _result("HON", [(FIRST, 100)])
            result["bars"][0]["begins_at"] = []
            return _payload(result)
        if failure == "ends early":
            return _payload(_result("HON", [(FIRST, 100)]))
        return _payload(_result("HON", [(FIRST, 100, 0), ("2026-05-07", 100),
                                        (SPLIT_DAY, 100)]))

    assert refresh.fetch_and_update(tmp_path, ["HON"], today=TODAY,
                                    fetch_raw=fetch) == {"HON": 0}
    assert calls == [["HON"], ["HON"]]
    assert path.read_bytes() == before
    assert any(line.startswith("!! refresh:") and "HON" in line and reason in line
               for line in capsys.readouterr().err.splitlines())


@pytest.mark.parametrize(("failure", "reason"), [
    ("short", "too few rows"),
    ("nan", "invalid close"),
    ("zero", "invalid close"),
])
def test_invalid_replacement_preserves_cache_bytes(tmp_path, capsys, failure, reason):
    prices = [(day.date().isoformat(), 100) for day in pd.date_range(FIRST, periods=55)]
    refresh.update_cache(_payload(_result("HON", prices)), tmp_path, today=TODAY)
    path = tmp_path / "HON.csv"
    before = path.read_bytes()
    replacement = [(day, close * RATIO) for day, close in prices]
    if failure == "short":
        replacement = [replacement[0], replacement[-1]]
    else:
        replacement[1] = (replacement[1][0], float("nan") if failure == "nan" else 0)

    assert refresh.update_cache(
        _payload(_result("HON", [replacement[-1]])), tmp_path, today=TODAY,
        refetch=lambda sym, start, end: _payload(_result(sym, replacement)),
    ) == {"HON": 0}
    assert path.read_bytes() == before
    assert any(line.startswith("!! refresh: HON") and reason in line
               for line in capsys.readouterr().err.splitlines())


@pytest.mark.parametrize("contents", [b"", b"date,open,high,low,close,volume\n"],
                         ids=["empty", "header-only"])
def test_cache_without_rows_is_rebuilt(tmp_path, contents):
    path = tmp_path / "HON.csv"
    path.write_bytes(contents)

    assert refresh.update_cache(_payload(_result("HON", [(FIRST, 100)])),
                                tmp_path, today=TODAY) == {"HON": 1}
    assert path.read_bytes() == b"date,open,high,low,close,volume\n2026-05-01,100.0,100.0,100.0,100.0,1000.0\n"


def test_empty_symbol_payload_leaves_cache_untouched(tmp_path):
    path = _seed(tmp_path, "HON")
    before = path.read_bytes()
    calls = []

    def fetch(batch, start, end):
        calls.append(batch)
        return _payload(_result("HON", []))

    assert refresh.fetch_and_update(tmp_path, ["HON"], today=TODAY,
                                    fetch_raw=fetch) == {"HON": 0}
    assert calls == [["HON"]]
    assert path.read_bytes() == before


def test_stdin_merges_disjoint_bars(tmp_path, capsys, monkeypatch):
    path = _seed(tmp_path, "HON")
    payload = _payload(_result("HON", [(SPLIT_DAY, 101), (SPLIT_DAY, 103)]))
    monkeypatch.setattr("sys.stdin", StringIO(json.dumps(payload)))

    assert refresh.main(["--cache-dir", str(tmp_path)]) == 0
    bars = pd.read_csv(path)
    assert list(bars["date"]) == [FIRST, *(day for day, _ in OVERLAP), SPLIT_DAY]
    assert list(bars["close"]) == [100, 100, 100, 100, 103]
    assert capsys.readouterr().err == ""


def test_stdin_warns_and_leaves_cache_untouched_on_basis_change(tmp_path, capsys, monkeypatch):
    path = _seed(tmp_path, "HON")
    before = path.read_bytes()
    payload = _payload(_result("HON", [(day, close * RATIO) for day, close in OVERLAP]))
    monkeypatch.setattr("sys.stdin", StringIO(json.dumps(payload)))

    assert refresh.main(["--cache-dir", str(tmp_path)]) == 0
    assert path.read_bytes() == before
    assert "!! refresh: HON" in capsys.readouterr().err
