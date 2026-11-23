"""EDGAR 8-K fetch + cache: offline, against a fake urlopen keyed by URL."""

import json

import pytest

from rhagent import edgar


class _Resp:
    def __init__(self, body: bytes):
        self._b = body

    def read(self):
        return self._b

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def fake(routes: dict, seen: list | None = None):
    def urlopen(req, timeout=None):
        if seen is not None:
            seen.append(req)
        body = routes[req.full_url]
        return _Resp(body if isinstance(body, bytes) else json.dumps(body).encode())
    return urlopen


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("SEC_USER_AGENT", "test-agent test@example.invalid")
    monkeypatch.setattr(edgar, "MIN_INTERVAL", 0.0)


def _cols(forms, dates, accs=None, items=None):
    n = len(forms)
    accs = accs or [f"0000000000-00-00000{i}" for i in range(n)]
    return {"accessionNumber": accs, "filingDate": dates, "form": forms,
            "acceptanceDateTime": [d + "T16:30:00.000Z" for d in dates],
            "items": items or ["2.02,9.01"] * n,
            "primaryDocument": [f"d{i}.htm" for i in range(n)]}


def _subs(cik, cols, files=()):
    return {"cik": str(cik), "tickers": ["X"],
            "filings": {"recent": cols, "files": [{"name": f} for f in files]}}


def test_missing_user_agent_raises(monkeypatch):
    monkeypatch.delenv("SEC_USER_AGENT")
    with pytest.raises(RuntimeError, match="SEC_USER_AGENT"):
        edgar.cik_map(fake({}))


def test_user_agent_header_sent():
    seen = []
    routes = {edgar.TICKERS_URL: {"0": {"cik_str": 320193, "ticker": "AAPL"}}}
    assert edgar.cik_map(fake(routes, seen)) == {"AAPL": 320193}
    assert seen[0].get_header("User-agent") == "test-agent test@example.invalid"


def test_list_8k_filters_form_and_date():
    cols = _cols(["8-K", "8-K/A", "10-Q", "8-K"],
                 ["2004-12-30", "2010-01-05", "2010-02-01", "2019-03-01"])
    routes = {edgar.SUBMISSIONS_URL.format(cik=1): _subs(1, cols)}
    out = edgar.list_8k(1, "2005-01-01", fake(routes))
    assert [r["accession"] for r in out] == [cols["accessionNumber"][3]]
    assert out[0]["items"] == ["2.02", "9.01"]
    assert out[0]["accepted"] == "2019-03-01T16:30:00.000Z"


def test_list_8k_reads_older_pages():
    recent = _cols(["8-K"], ["2020-01-02"], accs=["a-new"])
    older = _cols(["8-K"], ["2008-05-01"], accs=["a-old"])
    routes = {edgar.SUBMISSIONS_URL.format(cik=7): _subs(7, recent, ["page1.json"]),
              edgar.PAGE_URL.format(name="page1.json"): older}
    out = edgar.list_8k(7, "2005-01-01", fake(routes))
    assert {r["accession"] for r in out} == {"a-new", "a-old"}


def test_cik_keeps_prerename_history():
    cols = _cols(["8-K"], ["2015-04-22"], accs=["fb-era"])
    subs = _subs(1326801, cols)
    subs["tickers"] = ["META"]
    routes = {edgar.SUBMISSIONS_URL.format(cik=1326801): subs}
    assert [r["accession"] for r in edgar.list_8k(1326801, "2005-01-01", fake(routes))] == ["fb-era"]


def test_html_to_text():
    assert edgar.html_to_text("<p>Revenue&nbsp;<b>up</b></p><script>x()</script>") == "Revenue up"


def _submission(main_html: str, ex99_html: str | None) -> bytes:
    docs = [f"<DOCUMENT>\n<TYPE>8-K\n<SEQUENCE>1\n<TEXT>\n{main_html}\n</TEXT>\n</DOCUMENT>"]
    if ex99_html is not None:
        docs.append(f"<DOCUMENT>\n<TYPE>EX-99.1\n<SEQUENCE>2\n<TEXT>\n{ex99_html}\n</TEXT>\n</DOCUMENT>")
    docs.append("<DOCUMENT>\n<TYPE>GRAPHIC\n<TEXT>\nbegin 644 x.jpg\nM____\n</TEXT>\n</DOCUMENT>")
    return ("<SEC-DOCUMENT>\n" + "\n".join(docs) + "\n</SEC-DOCUMENT>").encode()


def test_filing_text_splits_main_and_exhibit():
    url = edgar.FILING_URL.format(cik=5, acc_nodash="000000000000000001", acc="0000000000-00-000001")
    routes = {url: _submission("<p>Item 2.02</p>", "<p>Net sales rose</p>")}
    out = edgar.filing_text(5, "0000000000-00-000001", fake(routes))
    assert out == {"main": "Item 2.02", "ex99": "Net sales rose"}


def test_cache_skips_empty_and_existing(tmp_path):
    cols = _cols(["8-K", "8-K"], ["2019-01-02", "2019-02-02"],
                 accs=["0000000000-00-000001", "0000000000-00-000002"])
    sub_url = edgar.SUBMISSIONS_URL.format(cik=5)
    f = lambda a: edgar.FILING_URL.format(cik=5, acc_nodash=a.replace("-", ""), acc=a)  # noqa: E731
    routes = {sub_url: _subs(5, cols),
              f("0000000000-00-000001"): _submission("<p>Real text</p>", None),
              f("0000000000-00-000002"): _submission("<img src=a.png>", None)}
    seen = []
    assert edgar.cache_filings("X", 5, "2005-01-01", tmp_path, fake(routes, seen)) == (1, 1)
    row = json.loads((tmp_path / "X" / "0000000000-00-000001.json").read_text())
    assert row["main"] == "Real text" and row["symbol"] == "X" and row["cik"] == 5
    assert not (tmp_path / "X" / "0000000000-00-000002.json").exists()

    seen.clear()
    # second run: the cached filing is not re-fetched. (The empty one is retried:
    # nothing marks it, and a retry is one cheap request.)
    assert edgar.cache_filings("X", 5, "2005-01-01", tmp_path, fake(routes, seen)) == (0, 1)
    assert f("0000000000-00-000001") not in {r.full_url for r in seen}
