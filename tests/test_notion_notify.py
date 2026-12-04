"""Tests for scripts/notion_notify.py -- the paper-run -> Notion bridge.

No network: the Notion API layer (`api`) is replaced by a recorder for the
flow tests, and `urllib.request.urlopen` is faked for the retry tests.
The script must mirror the issue semantics exactly and must never raise.
"""

import copy
import importlib.util
import io
import math
import urllib.error
from pathlib import Path

import pytest

_SOURCE = Path(__file__).resolve().parents[1] / "scripts" / "notion_notify.py"

DS = "ds-id"
RUN_THREAD = "run-thread-id"
ALERT_ID = "alert-page-id"
ALERT_ID2 = "alert-page-id-2"
OWNER = "owner-id"
RUN_URL = "https://github.com/o/r/actions/runs/1"


def _mod():
    spec = importlib.util.spec_from_file_location("notion_notify", _SOURCE)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def nn(monkeypatch):
    module = _mod()
    calls = []

    def fake_api(method, path, payload=None):
        calls.append({"method": method, "path": path,
                      "payload": copy.deepcopy(payload)})
        if path.startswith("/data_sources/") or path == "/pages":
            return fake_api.responses.pop(0) if fake_api.responses else {}
        return {}

    fake_api.responses = []
    fake_api.calls = calls
    monkeypatch.setattr(module, "api", fake_api)
    monkeypatch.setattr(module, "load_metrics", lambda: None)
    for k, v in {
        "NOTION_TOKEN": "tok",
        "NOTION_THREADS_DS": DS,
        "NOTION_RUN_THREAD": RUN_THREAD,
        "NOTION_PROJECT_PAGE": "proj-id",
        "NOTION_OWNER": OWNER,
        "NOTION_TEST": "none",
    }.items():
        monkeypatch.setenv(k, v)
    return module, fake_api


def _env(monkeypatch, **kw):
    for k in ("EVENT_NAME", "CONCLUSION", "RUN_URL", "DEADMAN_RESULT",
              "GITHUB_SERVER_URL", "GITHUB_REPOSITORY", "GITHUB_RUN_ID"):
        monkeypatch.delenv(k, raising=False)
    for k, v in kw.items():
        monkeypatch.setenv(k, v)


def _paths(api):
    return [(c["method"], c["path"]) for c in api.calls]


def _query_response(*page_ids):
    return {"results": [{"id": p} for p in page_ids]}


def _comment_text(call):
    """Text content of a comment payload (after the optional mention)."""
    rt = call["payload"]["rich_text"]
    return rt[-1]["text"]["content"]


# ---------------------------------------------------------------------------
# success path (workflow_run, conclusion=success)
# ---------------------------------------------------------------------------

def test_success_no_open_alert(nn, monkeypatch):
    module, api = nn
    _env(monkeypatch, EVENT_NAME="workflow_run", CONCLUSION="success",
         RUN_URL=RUN_URL)
    api.responses = [_query_response()]

    assert module.main() == 0
    assert _paths(api) == [
        ("POST", "/comments"),                 # status comment on run thread
        ("PATCH", f"/pages/{RUN_THREAD}"),     # Latest update + Last update
        ("POST", f"/data_sources/{DS}/query"),  # look for open alerts
    ]
    comment = api.calls[0]["payload"]
    assert comment["parent"] == {"page_id": RUN_THREAD}
    text = _comment_text(api.calls[0])
    assert "daily run" in text and "success" in text and RUN_URL in text
    assert "metrics unavailable" in text
    patch = api.calls[1]["payload"]["properties"]
    assert "Latest update" in patch and "Last update" in patch


def test_success_with_open_alert_recovers(nn, monkeypatch):
    module, api = nn
    _env(monkeypatch, EVENT_NAME="workflow_run", CONCLUSION="success",
         RUN_URL=RUN_URL)
    api.responses = [_query_response(ALERT_ID)]

    assert module.main() == 0
    assert _paths(api) == [
        ("POST", "/comments"),
        ("PATCH", f"/pages/{RUN_THREAD}"),
        ("POST", f"/data_sources/{DS}/query"),
        ("POST", "/comments"),                  # ✅ Recovered on the alert
        ("PATCH", f"/pages/{ALERT_ID}"),        # Status -> Done
    ]
    recovered_call = api.calls[3]
    rt = recovered_call["payload"]["rich_text"]
    assert rt[0]["type"] == "mention"
    assert rt[0]["mention"]["user"]["id"] == OWNER
    recovered = rt[-1]["text"]["content"].lstrip()
    assert recovered.startswith("✅ Recovered:") and RUN_URL in recovered
    assert api.calls[4]["payload"]["properties"]["Status"] == \
        {"status": {"name": "Done"}}


def test_success_recovers_every_open_alert(nn, monkeypatch):
    module, api = nn
    _env(monkeypatch, EVENT_NAME="workflow_run", CONCLUSION="success",
         RUN_URL=RUN_URL)
    api.responses = [_query_response(ALERT_ID, ALERT_ID2)]

    assert module.main() == 0
    assert _paths(api) == [
        ("POST", "/comments"),
        ("PATCH", f"/pages/{RUN_THREAD}"),
        ("POST", f"/data_sources/{DS}/query"),
        ("POST", "/comments"), ("PATCH", f"/pages/{ALERT_ID}"),
        ("POST", "/comments"), ("PATCH", f"/pages/{ALERT_ID2}"),
    ]
    for i in (3, 5):
        assert api.calls[i]["payload"]["rich_text"][0]["type"] == "mention"


def test_success_with_metrics(nn, monkeypatch):
    module, api = nn
    monkeypatch.setattr(module, "load_metrics", lambda: {
        rec: {"days": 3, "cum": 0.0123, "last": "2026-12-02"}
        for rec in module.RECORDS})
    _env(monkeypatch, EVENT_NAME="workflow_run", CONCLUSION="success",
         RUN_URL=RUN_URL)
    api.responses = [_query_response()]

    assert module.main() == 0
    text = _comment_text(api.calls[0])
    for rec in module.RECORDS:
        assert f"{rec}: 3 scored days" in text
        assert "+1.23% cumulative" in text
        assert "last 2026-12-02" in text
    assert "metrics unavailable" not in text


def test_success_metrics_unavailable_per_record(nn, monkeypatch):
    module, api = nn
    monkeypatch.setattr(module, "load_metrics", lambda: {
        rec: ({"days": 3, "cum": 0.01, "last": "2026-12-02"}
              if rec == "agent" else None)
        for rec in module.RECORDS})
    _env(monkeypatch, EVENT_NAME="workflow_run", CONCLUSION="success",
         RUN_URL=RUN_URL)
    api.responses = [_query_response()]

    assert module.main() == 0
    text = _comment_text(api.calls[0])
    assert "agent: 3 scored days" in text
    for rec in ("mean_reversion_real", "agent_ctx", "mean_reversion"):
        assert f"{rec}: metrics unavailable" in text


# ---------------------------------------------------------------------------
# failure paths (workflow_run non-success, dead-man alert)
# ---------------------------------------------------------------------------

def test_non_success_no_open_alert_creates_row(nn, monkeypatch):
    module, api = nn
    _env(monkeypatch, EVENT_NAME="workflow_run", CONCLUSION="failure",
         RUN_URL=RUN_URL)
    api.responses = [_query_response(), {"id": "new-alert-id"}]

    assert module.main() == 0
    assert _paths(api) == [
        ("POST", f"/data_sources/{DS}/query"),
        ("POST", "/pages"),                     # create the alert row
        ("POST", "/comments"),                  # owner-mention comment
    ]
    props = api.calls[1]["payload"]["properties"]
    assert props["Kind"] == {"select": {"name": "Alert"}}
    assert props["Status"] == {"status": {"name": "Needs you"}}
    assert props["Project"] == {"relation": [{"id": "proj-id"}]}
    assert props["CI event key"]["rich_text"][0]["text"]["content"] == \
        "daily-paper-run"
    assert "Ask Claude to diagnose" in \
        props["Next action"]["rich_text"][0]["text"]["content"]
    assert "Daily run failing (since" in \
        props["Thread"]["title"][0]["text"]["content"]

    comment_call = api.calls[2]
    assert comment_call["payload"]["parent"] == {"page_id": "new-alert-id"}
    rt = comment_call["payload"]["rich_text"]
    assert rt[0]["type"] == "mention"
    assert rt[0]["mention"]["user"]["id"] == OWNER
    assert "🚨" in rt[-1]["text"]["content"]
    assert RUN_URL in rt[-1]["text"]["content"]


def test_non_success_with_open_alert_comments_and_mentions(nn, monkeypatch):
    module, api = nn
    _env(monkeypatch, EVENT_NAME="workflow_run", CONCLUSION="cancelled",
         RUN_URL=RUN_URL)
    api.responses = [_query_response(ALERT_ID)]

    assert module.main() == 0
    assert _paths(api) == [
        ("POST", f"/data_sources/{DS}/query"),
        ("POST", "/comments"),
        ("PATCH", f"/pages/{ALERT_ID}"),
    ]
    comment_call = api.calls[1]
    rt = comment_call["payload"]["rich_text"]
    assert rt[0]["type"] == "mention"
    assert rt[0]["mention"]["user"]["id"] == OWNER
    text = rt[-1]["text"]["content"].lstrip()
    assert text.startswith("🚨") and "cancelled" in text and RUN_URL in text
    patch = api.calls[2]["payload"]["properties"]
    assert "Latest update" in patch and "Last update" in patch


def test_deadman_alert(nn, monkeypatch):
    module, api = nn
    _env(monkeypatch, EVENT_NAME="schedule",
         DEADMAN_RESULT="alert: No successful daily-paper-run since 2026-12-01")
    api.responses = [_query_response(ALERT_ID)]

    assert module.main() == 0
    assert _paths(api) == [
        ("POST", f"/data_sources/{DS}/query"),
        ("POST", "/comments"),
        ("PATCH", f"/pages/{ALERT_ID}"),
    ]
    text = _comment_text(api.calls[1])
    assert "No successful daily-paper-run since 2026-12-01" in text


def test_deadman_ok_does_nothing(nn, monkeypatch):
    module, api = nn
    _env(monkeypatch, EVENT_NAME="schedule", DEADMAN_RESULT="ok")

    assert module.main() == 0
    assert api.calls == []


def test_deadman_empty_result_does_nothing(nn, monkeypatch):
    module, api = nn
    _env(monkeypatch, EVENT_NAME="schedule", DEADMAN_RESULT="")

    assert module.main() == 0
    assert api.calls == []


# ---------------------------------------------------------------------------
# notion_test dispatch override
# ---------------------------------------------------------------------------

def test_notion_test_success_prefixes_every_text(nn, monkeypatch):
    module, api = nn
    _env(monkeypatch, EVENT_NAME="workflow_dispatch",
         NOTION_TEST="success", RUN_URL=RUN_URL)
    api.responses = [_query_response(ALERT_ID)]

    assert module.main() == 0
    assert _comment_text(api.calls[0]).startswith("[test] 🔄 Status")
    latest = api.calls[1]["payload"]["properties"]["Latest update"]
    assert latest["rich_text"][0]["text"]["content"].startswith("[test] ")
    recovered = _comment_text(api.calls[3]).lstrip()
    assert recovered.startswith("[test] ✅ Recovered:")


def test_notion_test_failure_prefixes_every_text(nn, monkeypatch):
    module, api = nn
    _env(monkeypatch, EVENT_NAME="workflow_dispatch",
         NOTION_TEST="failure", RUN_URL=RUN_URL)
    api.responses = [_query_response(), {"id": "new-alert-id"}]

    assert module.main() == 0
    props = api.calls[1]["payload"]["properties"]
    assert props["Thread"]["title"][0]["text"]["content"].startswith("[test] ")
    assert props["Next action"]["rich_text"][0]["text"]["content"].startswith(
        "[test] ")
    assert props["Latest update"]["rich_text"][0]["text"]["content"].startswith(
        "[test] ")
    assert _comment_text(api.calls[2]).lstrip().startswith("[test] 🚨")


def test_notion_test_success_never_touches_real_alerts(nn, monkeypatch):
    """A success smoke test must not close a REAL open alert row."""
    module, api = nn
    _env(monkeypatch, EVENT_NAME="workflow_dispatch",
         NOTION_TEST="success", RUN_URL=RUN_URL)
    real_calls = api.calls

    def fake_api(method, path, payload=None):
        real_calls.append({"method": method, "path": path,
                           "payload": copy.deepcopy(payload)})
        if path.startswith("/data_sources/"):
            key = payload["filter"]["and"][0]["rich_text"]["equals"]
            # Only the real key would return the real open alert.
            return {"results": [{"id": "real-alert-id"}]
                    if key == "daily-paper-run" else []}
        return {}

    monkeypatch.setattr(module, "api", fake_api)
    assert module.main() == 0
    query = [c for c in real_calls
             if c["path"].startswith("/data_sources/")][0]
    assert query["payload"]["filter"]["and"][0]["rich_text"]["equals"] == \
        "daily-paper-run-test"
    # No Done-patch (or any write) against the real alert row; the pinned
    # run-thread Latest-update PATCH is expected and unrelated.
    assert not [c for c in real_calls
                if c["method"] == "PATCH"
                and c["path"] == "/pages/real-alert-id"]
    assert not [c for c in real_calls
                if c["method"] == "POST" and c["path"] == "/comments"
                and c["payload"]["parent"]["page_id"] == "real-alert-id"]


def test_notion_test_failure_uses_test_key(nn, monkeypatch):
    module, api = nn
    _env(monkeypatch, EVENT_NAME="workflow_dispatch",
         NOTION_TEST="failure", RUN_URL=RUN_URL)
    api.responses = [_query_response(), {"id": "test-alert-id"}]

    assert module.main() == 0
    query = [c for c in api.calls
             if c["path"].startswith("/data_sources/")][0]
    assert query["payload"]["filter"]["and"][0]["rich_text"]["equals"] == \
        "daily-paper-run-test"
    props = api.calls[1]["payload"]["properties"]
    assert props["CI event key"]["rich_text"][0]["text"]["content"] == \
        "daily-paper-run-test"


# ---------------------------------------------------------------------------
# run url fallback (item 6)
# ---------------------------------------------------------------------------

def test_run_url_falls_back_to_github_env(nn, monkeypatch):
    module, api = nn
    _env(monkeypatch, EVENT_NAME="workflow_run", CONCLUSION="failure",
         GITHUB_SERVER_URL="https://github.com",
         GITHUB_REPOSITORY="o/r", GITHUB_RUN_ID="42")
    api.responses = [_query_response(ALERT_ID)]

    assert module.main() == 0
    text = _comment_text(api.calls[1])
    assert "https://github.com/o/r/actions/runs/42" in text


# ---------------------------------------------------------------------------
# independent steps (item 5)
# ---------------------------------------------------------------------------

def test_thread_failure_does_not_block_recovery(nn, monkeypatch):
    module, api = nn
    _env(monkeypatch, EVENT_NAME="workflow_run", CONCLUSION="success",
         RUN_URL=RUN_URL)
    api.responses = [_query_response(ALERT_ID)]
    real_api = api

    def flaky(method, path, payload=None):
        if path == "/comments" and payload["parent"]["page_id"] == RUN_THREAD:
            raise module.ApiError(500)
        return real_api(method, path, payload)

    monkeypatch.setattr(module, "api", flaky)
    assert module.main() == 0
    # Recovery still ran: query + recovered comment + Done patch.
    assert ("POST", f"/data_sources/{DS}/query") in _paths(real_api)
    done = [c for c in real_api.calls
            if c["method"] == "PATCH" and c["path"] == f"/pages/{ALERT_ID}"]
    assert done and done[0]["payload"]["properties"]["Status"] == \
        {"status": {"name": "Done"}}


def test_recovery_comment_failure_still_closes(nn, monkeypatch):
    module, api = nn
    _env(monkeypatch, EVENT_NAME="workflow_run", CONCLUSION="success",
         RUN_URL=RUN_URL)
    api.responses = [_query_response(ALERT_ID)]
    real_api = api

    def flaky(method, path, payload=None):
        if path == "/comments" and \
                payload["parent"]["page_id"] == ALERT_ID:
            raise module.ApiError(500)
        return real_api(method, path, payload)

    monkeypatch.setattr(module, "api", flaky)
    assert module.main() == 0
    done = [c for c in real_api.calls
            if c["method"] == "PATCH" and c["path"] == f"/pages/{ALERT_ID}"]
    assert done and done[0]["payload"]["properties"]["Status"] == \
        {"status": {"name": "Done"}}


# ---------------------------------------------------------------------------
# retry policy and Retry-After (items 4, 7) -- fake urlopen, no network
# ---------------------------------------------------------------------------

class _Resp:
    def __init__(self, body=b"{}"):
        self._body = body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return self._body


def _http_error(code, retry_after=None):
    hdrs = {"Retry-After": str(retry_after)} if retry_after is not None else {}
    return urllib.error.HTTPError("https://api.notion.com/v1/x", code,
                                  "err", hdrs, io.BytesIO(b"{}"))


@pytest.fixture()
def http(monkeypatch):
    module = _mod()
    monkeypatch.setenv("NOTION_TOKEN", "tok")
    state = {"calls": 0, "errors": [], "sleep_args": [], "bodies": []}

    def fake_sleep(s):
        state["sleep_args"].append(s)

    monkeypatch.setattr(module.time, "sleep", fake_sleep)

    def fake_urlopen(req, timeout=None):
        state["calls"] += 1
        state["bodies"].append(req.data)
        if state["errors"]:
            raise state["errors"].pop(0)
        return _Resp()

    monkeypatch.setattr(module.urllib.request, "urlopen", fake_urlopen)
    return module, state


def test_pages_post_never_retries_on_5xx(http):
    module, state = http
    state["errors"] = [_http_error(500)]
    with pytest.raises(module.ApiError):
        module.api("POST", "/pages", {})
    assert state["calls"] == 1


def test_comments_post_never_retries_on_5xx(http):
    module, state = http
    state["errors"] = [_http_error(503)]
    with pytest.raises(module.ApiError):
        module.api("POST", "/comments", {})
    assert state["calls"] == 1


def test_pages_post_retries_once_on_429(http):
    module, state = http
    state["errors"] = [_http_error(429, retry_after=0), _http_error(429, 0)]
    with pytest.raises(module.ApiError):
        module.api("POST", "/pages", {})
    assert state["calls"] == 2  # one retry budget per request


def test_pages_post_retries_once_on_529(http):
    module, state = http
    state["errors"] = [_http_error(529, retry_after=0), _http_error(529, 0)]
    with pytest.raises(module.ApiError):
        module.api("POST", "/pages", {})
    assert state["calls"] == 2


def test_comments_post_retries_once_on_529(http):
    module, state = http
    state["errors"] = [_http_error(529, 0)]
    assert module.api("POST", "/comments", {}) == {}
    assert state["calls"] == 2


def test_529_honours_retry_after(http):
    module, state = http
    state["errors"] = [_http_error(529, retry_after=7)]
    module.api("POST", "/pages", {})
    assert state["sleep_args"] == [7.0]


def test_pages_post_no_retry_on_transport_error(http):
    module, state = http
    state["errors"] = [urllib.error.URLError("conn reset")]
    with pytest.raises(module.ApiError):
        module.api("POST", "/pages", {})
    assert state["calls"] == 1


def test_comments_post_no_retry_on_timeout(http):
    module, state = http
    state["errors"] = [TimeoutError("timed out")]
    with pytest.raises(module.ApiError):
        module.api("POST", "/comments", {})
    assert state["calls"] == 1


def test_patch_still_retries_on_transport_error(http):
    module, state = http
    state["errors"] = [urllib.error.URLError("conn reset")]
    assert module.api("PATCH", "/pages/x", {}) == {}
    assert state["calls"] == 2


def test_query_still_retries_on_timeout(http):
    module, state = http
    state["errors"] = [TimeoutError("timed out")]
    assert module.api("POST", "/data_sources/ds/query", {}) == {}
    assert state["calls"] == 2


def test_patch_retries_once_on_5xx(http):
    module, state = http
    state["errors"] = [_http_error(500), _http_error(502)]
    with pytest.raises(module.ApiError):
        module.api("PATCH", "/pages/x", {})
    assert state["calls"] == 2


def test_query_retries_once_on_5xx(http):
    module, state = http
    state["errors"] = [_http_error(500)]
    assert module.api("POST", "/data_sources/ds/query", {}) == {}
    assert state["calls"] == 2


def test_retry_after_is_honoured(http):
    module, state = http
    state["errors"] = [_http_error(429, retry_after=5)]
    module.api("PATCH", "/pages/x", {})
    assert state["sleep_args"] == [5.0]


def test_retry_after_over_60_gives_up(http):
    module, state = http
    state["errors"] = [_http_error(429, retry_after=120)]
    with pytest.raises(module.ApiError):
        module.api("PATCH", "/pages/x", {})
    assert state["calls"] == 1
    assert state["sleep_args"] == []


def test_create_fallback_never_on_429_or_5xx(http, monkeypatch):
    module, state = http
    monkeypatch.setenv("NOTION_THREADS_DS", DS)
    monkeypatch.setenv("NOTION_PROJECT_PAGE", "proj-id")

    # Persistent 429: one retry inside _http, then ApiError(429) must NOT
    # trigger the relation-free fallback.
    state["errors"] = [_http_error(429, 0), _http_error(429, 0)]
    with pytest.raises(module.ApiError):
        module.create_alert("t", "u")
    assert state["calls"] == 2

    # 5xx is not even retried for POST /pages, and never falls back.
    state["errors"] = [_http_error(500)]
    with pytest.raises(module.ApiError):
        module.create_alert("t", "u")
    assert state["calls"] == 3
    assert len(state["bodies"]) == 3
    for body in state["bodies"]:
        assert b'"Project"' in body  # no fallback create ever went out


def test_create_fallback_on_400(http, monkeypatch):
    module, state = http
    monkeypatch.setenv("NOTION_THREADS_DS", DS)
    monkeypatch.setenv("NOTION_PROJECT_PAGE", "proj-id")
    state["errors"] = [_http_error(400)]
    module.create_alert("t", "u")
    assert state["calls"] == 2
    import json
    first = json.loads(state["bodies"][0])
    second = json.loads(state["bodies"][1])
    assert "Project" in first["properties"]
    assert "Project" not in second["properties"]


# ---------------------------------------------------------------------------
# no raw exception text in logs (item 3)
# ---------------------------------------------------------------------------

def test_api_error_logs_only_class_and_status(nn, monkeypatch, capsys):
    module, api = nn

    def boom(method, path, payload=None):
        raise module.ApiError(500)

    monkeypatch.setattr(module, "api", boom)
    _env(monkeypatch, EVENT_NAME="workflow_run", CONCLUSION="failure",
         RUN_URL=RUN_URL)
    assert module.main() == 0
    out = capsys.readouterr().out
    assert out.strip() == "notion mirror failed: ApiError HTTP 500"


def test_exception_message_never_logged(nn, monkeypatch, capsys):
    module, api = nn
    secret = "sekrit-token-value"

    def boom(method, path, payload=None):
        raise RuntimeError(f"failure for {secret}")

    monkeypatch.setattr(module, "api", boom)
    _env(monkeypatch, EVENT_NAME="workflow_run", CONCLUSION="failure",
         RUN_URL=RUN_URL)
    assert module.main() == 0
    out = capsys.readouterr().out
    assert out.strip() == "notion mirror failed: RuntimeError"
    assert secret not in out


def test_missing_token_no_requests(nn, monkeypatch):
    module, api = nn
    monkeypatch.delenv("NOTION_TOKEN")
    _env(monkeypatch, EVENT_NAME="workflow_run", CONCLUSION="failure",
         RUN_URL=RUN_URL)

    assert module.main() == 0
    assert api.calls == []


def test_http_exception_exits_zero(nn, monkeypatch):
    module, api = nn

    def boom(method, path, payload=None):
        raise RuntimeError("connection reset")

    monkeypatch.setattr(module, "api", boom)
    _env(monkeypatch, EVENT_NAME="workflow_run", CONCLUSION="success",
         RUN_URL=RUN_URL)

    assert module.main() == 0


def test_create_retries_without_project_on_400(nn, monkeypatch):
    module, api = nn
    _env(monkeypatch, EVENT_NAME="workflow_run", CONCLUSION="failure",
         RUN_URL=RUN_URL)

    real_calls = api.calls

    def fake_api(method, path, payload=None):
        real_calls.append({"method": method, "path": path,
                           "payload": copy.deepcopy(payload)})
        if path == "/pages" and "Project" in payload["properties"]:
            raise module.ApiError(400)
        if path == f"/data_sources/{DS}/query":
            return _query_response()
        return {"id": "new-alert-id"} if path == "/pages" else {}

    monkeypatch.setattr(module, "api", fake_api)
    assert module.main() == 0
    creates = [c for c in real_calls if c["path"] == "/pages"]
    assert len(creates) == 2
    assert "Project" in creates[0]["payload"]["properties"]
    assert "Project" not in creates[1]["payload"]["properties"]


# ---------------------------------------------------------------------------
# metrics reader (item 8)
# ---------------------------------------------------------------------------

def test_summarize_returns_fixture(nn):
    module, _ = nn
    text = "date,net\n2026-01-02,0.01\n2026-01-03,-0.02\n" \
           "2026-01-06,0.03\n2026-01-07,not-a-number\n"
    m = module.summarize_returns(text)
    assert m["days"] == 3
    assert m["cum"] == pytest.approx(math.prod([1.01, 0.98, 1.03]) - 1)
    assert m["last"] == "2026-01-06"


def test_summarize_returns_header_only_is_zero_days(nn):
    module, _ = nn
    assert module.summarize_returns("date,net\n") == \
        {"days": 0, "cum": None, "last": None}


def test_summarize_returns_missing_headers_is_none(nn):
    module, _ = nn
    assert module.summarize_returns("day,value\n2026-01-02,0.01\n") is None
    assert module.summarize_returns("") is None


def test_summarize_returns_skips_bad_rows(nn):
    module, _ = nn
    text = ("date,net\n"
            "2026-13-40,0.5\n"          # invalid date
            "not-a-date,0.5\n"          # invalid date
            "2026-01-02,abc\n"          # invalid net
            "2026-01-03,inf\n"          # non-finite
            "2026-01-04,0.02\n")
    m = module.summarize_returns(text)
    assert m == {"days": 1, "cum": pytest.approx(0.02),
                 "last": "2026-01-04"}
