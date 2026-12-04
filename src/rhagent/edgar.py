"""SEC EDGAR 8-K fetch + cache for the text-signal model (keyless).

EDGAR asks every client to name itself in the User-Agent; that string comes
from the SEC_USER_AGENT env var and is never hard-coded. Requests are paced
under SEC's 10/second limit.

History is fetched by CIK, not ticker, so a renamed company (FB -> META)
keeps its pre-rename filings. Each filing is read from its full-submission
.txt, which tags every document with <TYPE> -- one request gives both the
8-K body and its EX-99.1 press release.

    data/filings/<SYM>/<accession>.json
        {symbol, cik, accession, accepted, items, main, ex99}
"""

from __future__ import annotations

import html
import json
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
PAGE_URL = "https://data.sec.gov/submissions/{name}"
FILING_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc_nodash}/{acc}.txt"

MIN_INTERVAL = 0.11  # seconds between requests: SEC allows 10/s
_lock = threading.Lock()
_last = 0.0


_RETRY_CODES = {429, 500, 502, 503, 504}
_RETRY_BACKOFF = (2, 4, 8)


def _retryable(exc: BaseException) -> bool:
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in _RETRY_CODES
    if isinstance(exc, urllib.error.URLError):
        return True
    return isinstance(exc, (TimeoutError, socket.timeout))


def _get(url: str, urlopen=None) -> bytes:
    global _last
    ua = os.environ.get("SEC_USER_AGENT", "").strip()
    if not ua:
        raise RuntimeError("SEC_USER_AGENT not set -- EDGAR requires a contact "
                           "string, e.g. 'Name email@example.com' (set it in .env)")
    opener = urlopen or urllib.request.urlopen
    for attempt in range(len(_RETRY_BACKOFF) + 1):
        with _lock:
            wait = _last + MIN_INTERVAL - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            _last = time.monotonic()
        req = urllib.request.Request(url, headers={"User-Agent": ua})
        try:
            with opener(req, timeout=60) as r:
                return r.read()
        except Exception as exc:
            if attempt == len(_RETRY_BACKOFF) or not _retryable(exc):
                raise
            time.sleep(_RETRY_BACKOFF[attempt])


def _json(url: str, urlopen=None):
    return json.loads(_get(url, urlopen))


def cik_map(urlopen=None) -> dict[str, int]:
    return {r["ticker"]: int(r["cik_str"]) for r in _json(TICKERS_URL, urlopen).values()}


def _rows(cols: dict, since: str) -> list[dict]:
    out = []
    for i, form in enumerate(cols.get("form", [])):
        if form != "8-K" or cols["filingDate"][i] < since:
            continue
        items = cols.get("items", [""] * (i + 1))[i] or ""
        out.append({"accession": cols["accessionNumber"][i],
                    "accepted": cols["acceptanceDateTime"][i],
                    "items": [x for x in items.split(",") if x],
                    "primary_doc": cols["primaryDocument"][i]})
    return out


def list_8k(cik: int, since: str, urlopen=None) -> list[dict]:
    subs = _json(SUBMISSIONS_URL.format(cik=cik), urlopen)
    out = _rows(subs["filings"]["recent"], since)
    for f in subs["filings"].get("files", []):
        out += _rows(_json(PAGE_URL.format(name=f["name"]), urlopen), since)
    return out


class _Text(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._skip += 1

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def html_to_text(s: str) -> str:
    p = _Text()
    p.feed(s)
    p.close()
    return re.sub(r"\s+", " ", html.unescape(" ".join(p.parts))).strip()


_DOC = re.compile(r"<DOCUMENT>(.*?)</DOCUMENT>", re.S | re.I)
_TYPE = re.compile(r"<TYPE>\s*([^\s<]+)", re.I)
_FILENAME = re.compile(r"<FILENAME>\s*([^\s<]+)", re.I)
_BODY = re.compile(r"<TEXT>(.*?)</TEXT>", re.S | re.I)

# Only HTML/text documents carry readable filing text; anything else
# (PDFs, images, spreadsheets) cleans to garbage.
_TEXT_EXTS = {"", ".htm", ".html", ".txt"}


def _readable_doc(filename: str) -> bool:
    return Path(filename).suffix.lower() in _TEXT_EXTS


def filing_text(cik: int, accession: str, urlopen=None) -> dict:
    raw = _get(FILING_URL.format(cik=cik, acc_nodash=accession.replace("-", ""),
                                 acc=accession), urlopen).decode("utf-8", "replace")
    docs = []
    for doc in _DOC.findall(raw):
        t = _TYPE.search(doc)
        body = _BODY.search(doc)
        if not t or not body:
            continue
        fn = _FILENAME.search(doc)
        docs.append((t.group(1).upper(), fn.group(1) if fn else "",
                     body.group(1)))

    def text_of(kind_pred) -> str:
        for kind, filename, body in docs:
            if kind_pred(kind) and _readable_doc(filename):
                return html_to_text(body)
        return ""

    # EX-99.1 exactly wins; otherwise the first EX-99.1* variant. EX-99.2 and
    # later exhibits are never the press release.
    main = text_of(lambda k: k == "8-K")
    ex99 = text_of(lambda k: k == "EX-99.1") or text_of(
        lambda k: k.startswith("EX-99.1"))
    return {"main": main, "ex99": ex99}


def cache_filings(symbol: str, cik: int, since: str, cache_dir="data/filings",
                  urlopen=None) -> tuple[int, int]:
    d = Path(cache_dir) / symbol
    d.mkdir(parents=True, exist_ok=True)
    written = empty = 0
    for f in list_8k(cik, since, urlopen):
        path = d / f"{f['accession']}.json"
        if path.exists():
            continue
        text = filing_text(cik, f["accession"], urlopen)
        if not (text["main"] or text["ex99"]):
            empty += 1
            continue
        path.write_text(json.dumps({"symbol": symbol, "cik": cik,
                                    "accession": f["accession"],
                                    "accepted": f["accepted"], "items": f["items"],
                                    **text}))
        written += 1
    return written, empty
