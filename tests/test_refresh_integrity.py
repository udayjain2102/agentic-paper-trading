"""Data-feed fault injection. A bad refresh must never turn into a fresh tick."""
from datetime import date
import json
from pathlib import Path

import pandas as pd
import pytest

from rhagent import refresh

DAY = date(2026, 12, 14)
LATEST = "2026-12-11"


def result(symbol="AAA", day=LATEST, **change):
    bar = {"begins_at": day + "T00:00:00Z", "open_price": 100, "high_price": 102,
           "low_price": 99, "close_price": 101, "volume": 123}
    return {"symbol": symbol, "bars": [{**bar, **change}]}


@pytest.mark.parametrize("fault", [
    {"close_price": 0}, {"open_price": float("nan")}, {"low_price": -1},
    {"high_price": float("inf")}, {"low_price": 103}, {"volume": -5},
    {"volume": float("nan")}, {"begins_at": "2026-11-31"}, {"close_price": None},
    {"volume": True}, {"begins_at": "2026-12-11Tbad"},
])
def test_bad_bar_cannot_overwrite_cache_or_discard_other_symbols(tmp_path, fault):
    refresh.update_cache({"results": [result()]}, tmp_path, today=DAY)
    path = tmp_path / "AAA.csv"
    before = path.read_bytes()
    counts = refresh.update_cache({"results": [result(**fault), result("BBB")]},
                                  tmp_path, today=DAY)
    assert counts == {"AAA": 0, "BBB": 1}
    assert path.read_bytes() == before


def test_unrequested_and_unsafe_symbols_never_write_files(tmp_path):
    cache = tmp_path / "data"
    payload = {"results": [result("../outside"), result("OTHER"), result()]}
    assert refresh.fetch_and_update(cache, ["AAA"], today=DAY, fetch_raw=lambda *a: payload) == {"AAA": 1}
    assert not (cache / "OTHER.csv").exists()
    refresh.update_cache({"results": [result("../outside")]}, cache, today=DAY)
    assert not (tmp_path / "outside.csv").exists()


@pytest.mark.parametrize("defect", ["headers", "duplicate", "order", "boolean", "empty", "link"])
def test_refresh_cannot_rewrite_ambiguous_history(tmp_path, defect):
    path = tmp_path / "AAA.csv"
    header = "date,open,high,low,close,volume\n"
    rows = [f"2026-12-{day:02d},100,102,99,101,123\n" for day in (9, 10)]
    if defect == "headers":
        header = header.replace("volume", "volume,close")
        rows = [s.replace("123\n", "123,999\n") for s in rows]
    elif defect == "duplicate":
        rows.append(rows[-1])
    elif defect == "order":
        rows.reverse()
    elif defect == "boolean":
        rows = [s.replace("123", "True") for s in rows]
    elif defect == "empty":
        header, rows = "", []
    elif defect == "link":
        path.symlink_to(tmp_path / "other")
    path.write_text(header + "".join(rows))
    before = path.read_bytes()
    counts = refresh.fetch_and_update(
        tmp_path, ["AAA", "BBB"], today=DAY, received={},
        fetch_raw=lambda *a: {"results": [result(day="2026-12-10"), result(), result("BBB")]})
    assert counts == {"AAA": 0, "BBB": 1}
    assert path.read_bytes() == before


@pytest.mark.parametrize("fault", ["symbol", "short", "multiple"])
def test_yahoo_rejects_misidentified_or_incomplete_quotes_per_symbol(fault):
    def provider(url):
        quote = {"open": [100], "high": [102], "low": [99], "close": [101], "volume": [123]}
        name = "AAA" if "/AAA?" in url else "BBB"
        row = {"timestamp": [1796999400], "indicators": {"quote": [quote]}, "meta": {"symbol": name}}
        results = [row]
        if name == "AAA":
            if fault == "symbol":
                row["meta"]["symbol"] = "OTHER"
            elif fault == "short":
                quote["high"] = []
            else:
                results.append(row)
        return json.dumps({"chart": {"result": results}}).encode()

    feed = refresh._fetch_yahoo(["AAA", "BBB"], "2026-12-01", LATEST, urlopen=provider)
    assert [row["symbol"] for row in feed["data"]["results"]] == ["BBB"]


def test_stale_received_data_cannot_borrow_fresh_cached_timestamp(tmp_path):
    refresh.update_cache({"results": [result(), result(day="2026-12-10")]}, tmp_path, today=DAY)
    received = {}
    counts = refresh.fetch_and_update(tmp_path, ["AAA"], today=DAY, received=received,
                                      fetch_raw=lambda *a: {"results": [result(day="2026-12-10")]})
    assert counts == {"AAA": 2}
    report, ok = refresh.coverage(tmp_path, ["AAA"], DAY, counts, received)
    assert not ok
    assert report["latest"]["AAA"] == LATEST
    assert report["received"]["AAA"] == "2026-12-10"


@pytest.mark.parametrize("included,count,expected", [
    (["AAA", "BBB"], 1, True), (["AAA"], 1, False), (["AAA", "BBB"], 0, False),
])
def test_refresh_coverage_requires_all_symbols_and_fresh_counts(tmp_path, included, count, expected):
    refresh.update_cache({"results": [result(s) for s in included]}, tmp_path, today=DAY)
    report, ok = refresh.coverage(tmp_path, ["AAA", "BBB"], DAY, {s: count for s in included},
                                  {s: LATEST for s in included})
    assert ok is expected and report["expected"] == LATEST
    assert report["date"] == DAY.isoformat()
    assert json.loads(json.dumps(report, allow_nan=False)) == report


def test_interrupted_csv_write_keeps_old_file(tmp_path, monkeypatch):
    refresh.update_cache({"results": [result()]}, tmp_path, today=DAY)
    before = (tmp_path / "AAA.csv").read_bytes()

    def partial_write(self, target, *args, **kwargs):
        with open(target, "w") as f:
            f.write("date,open,close")
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_csv", partial_write)
    with pytest.raises(OSError):
        refresh.update_cache({"results": [result()]}, tmp_path, today=DAY)
    assert (tmp_path / "AAA.csv").read_bytes() == before
    assert list(tmp_path.iterdir()) == [tmp_path / "AAA.csv"]


def test_non_session_bar_cannot_pad_a_window_of_settled_prices(tmp_path):
    payload = {"results": [result(day="2026-12-05"), result()]}
    counts = refresh.fetch_and_update(tmp_path, ["AAA"], today=DAY, received={},
                                      fetch_raw=lambda *a: payload)
    assert counts == {"AAA": 0}
    assert not (tmp_path / "AAA.csv").exists()


def test_scheduled_refetch_cannot_remove_a_previously_settled_date(tmp_path):
    original = [result(day=d)["bars"][0] for d in ["2026-12-08", "2026-12-09", "2026-12-10"]]
    refresh.update_cache({"results": [{"symbol": "AAA", "bars": original}]}, tmp_path, today=DAY)
    path = tmp_path / "AAA.csv"
    prior = path.read_bytes()
    revised = [result(day=d, open_price=50, high_price=51, low_price=49, close_price=50)["bars"][0]
               for d in ["2026-12-08", "2026-12-10", LATEST]]
    payload = {"results": [{"symbol": "AAA", "bars": revised}]}
    assert refresh.fetch_and_update(tmp_path, ["AAA"], today=DAY, received={},
                                    fetch_raw=lambda *a: payload) == {"AAA": 0}
    assert path.read_bytes() == prior


def test_receipt_interrupted_mid_write_is_never_visible(tmp_path, monkeypatch):
    receipt = tmp_path / "coverage.json"
    monkeypatch.setattr(refresh, "fetch_and_update", lambda *a, **k: {})
    monkeypatch.setattr(refresh, "coverage", lambda *a: ({"date": LATEST}, True))
    args = ["--fetch", "--cache-dir", str(tmp_path), "--coverage-out", str(receipt)]
    write = Path.write_text

    def killed(path, text, *a, **k):
        write(path, text[:5])
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_text", killed)
        with pytest.raises(KeyboardInterrupt):
            refresh.main(args)
    assert not receipt.exists()
    assert refresh.main(args) == 0
    assert json.loads(receipt.read_text()) == {"date": LATEST}
