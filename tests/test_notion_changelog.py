"""Tests for scripts/notion_changelog.py -- merged-PR -> Notion Change Log.

No network: `api` is replaced by a recorder and the pull_request event
JSON is written to tmp_path, pointed to by GITHUB_EVENT_PATH.
"""

import copy
import importlib.util
import json
from pathlib import Path

import pytest

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
_SOURCE = _SCRIPTS / "notion_changelog.py"

CL_DS = "cl-ds"
TH_DS = "th-ds"
PROJECT = "proj-id"
PR_URL = "https://github.com/udayjain2102/agentic-paper-trading/pull/42"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def cl(monkeypatch, tmp_path):
    module = _load("notion_changelog", _SOURCE)
    calls = []

    def fake_api(method, path, payload=None):
        calls.append({"method": method, "path": path,
                      "payload": copy.deepcopy(payload)})
        item = fake_api.responses.pop(0) if fake_api.responses else {}
        if isinstance(item, Exception):
            raise item
        return item

    fake_api.responses = []
    fake_api.calls = calls
    monkeypatch.setattr(module, "api", fake_api)
    for k, v in {
        "NOTION_TOKEN": "tok",
        "NOTION_CHANGELOG_DS": CL_DS,
        "NOTION_THREADS_DS": TH_DS,
        "NOTION_PROJECT_PAGE": PROJECT,
    }.items():
        monkeypatch.setenv(k, v)

    def write_event(**pr_over):
        pr = {"title": "feat: add thing", "body": "", "number": 42,
              "html_url": PR_URL, "merged": True,
              "merged_at": "2026-12-03T01:02:03Z",
              "merge_commit_sha": "abc123def",
              "base": {"ref": "main"},
              "changed_files": 3, "additions": 10, "deletions": 4,
              "user": {"login": "devin-ai-integration[bot]"}}
        pr.update(pr_over)
        event = tmp_path / "event.json"
        event.write_text(json.dumps({"pull_request": pr}))
        monkeypatch.setenv("GITHUB_EVENT_PATH", str(event))
        return pr

    return module, fake_api, write_event


def _creates(api):
    return [c for c in api.calls
            if c["method"] == "POST" and c["path"] == "/pages"]


def _props(api):
    creates = _creates(api)
    assert len(creates) == 1
    return creates[0]["payload"]["properties"]


# ---------------------------------------------------------------------------
# imports reused from notion_notify
# ---------------------------------------------------------------------------

def test_reuses_notion_notify_helpers():
    module = _load("notion_changelog", _SOURCE)
    import notion_notify
    assert module.api is notion_notify.api
    assert module.ApiError is notion_notify.ApiError
    assert module._text is notion_notify._text
    assert module._trunc is notion_notify._trunc
    assert module._note is notion_notify._note


# ---------------------------------------------------------------------------
# Type mapping from the PR title prefix
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("title,expected", [
    ("feat: add x", "feat"),
    ("feat(scope)!: add x", "feat"),
    ("fix: bug", "fix"),
    ("docs: readme", "docs"),
    ("ops: deploy", "ops"),
    ("data: backfill", "data"),
    ("research: paper", "research"),
    ("decision: chose A", "decision"),
    ("exp: try thing", "research"),
    ("chore: tidy", "ops"),
    ("refactor: split", "ops"),
    ("test: more", "ops"),
    ("ci: lint", "ops"),
    ("build: wheel", "ops"),
    ("perf: faster", "ops"),
    ("README: typo", None),
    ("wip: thing", None),
    ("just a title", None),
    ("feat", None),
    ("chore", None),
    ("Retire old code", None),
])
def test_type_mapping(cl, title, expected):
    module, api, write_event = cl
    write_event(title=title)
    api.responses = [{}, {}, {}]  # dedupe query, threads query, create

    assert module.main() == 0
    props = _props(api)
    if expected is None:
        assert "Type" not in props
    else:
        assert props["Type"] == {"select": {"name": expected}}


# ---------------------------------------------------------------------------
# Agent parsing from an explicit 'Agent:' line in the body
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("body,expected", [
    ("Agent: Devin", "Devin"),
    ("agent: claude", "Claude"),
    ("notes\nAGENT:   github actions  \nmore", "GitHub Actions"),
    ("Agent: Subagent", "Subagent"),
    ("Agent: You", "You"),
    ("Agent: Codex", "Codex"),
    ("Agent: Opus", "Opus"),
    ("Agent: nobody", None),
    ("", None),
    ("Agent:", None),
    ("Agent:\nCodex", None),
])
def test_agent_parsing(cl, body, expected):
    module, api, write_event = cl
    write_event(body=body)
    api.responses = [{}, {}, {}]

    assert module.main() == 0
    props = _props(api)
    if expected is None:
        assert "Agent" not in props
    else:
        assert props["Agent"] == {"select": {"name": expected}}


def test_agent_not_inferred_from_author(cl):
    module, api, write_event = cl
    write_event(body="no agent line here",
                user={"login": "devin-ai-integration[bot]"})
    api.responses = [{}, {}, {}]

    assert module.main() == 0
    assert "Agent" not in _props(api)


# ---------------------------------------------------------------------------
# dedupe on Link
# ---------------------------------------------------------------------------

def test_existing_link_skips_create(cl):
    module, api, write_event = cl
    write_event()
    api.responses = [{"results": [{"id": "existing-row"}]}]

    assert module.main() == 0
    assert len(api.calls) == 1
    call = api.calls[0]
    assert call["method"] == "POST"
    assert call["path"] == f"/data_sources/{CL_DS}/query"
    assert call["payload"]["filter"] == {
        "property": "Link", "url": {"equals": PR_URL}}


# ---------------------------------------------------------------------------
# Thread relation (read-only lookup on the Threads data source)
# ---------------------------------------------------------------------------

def test_thread_single_match_relates(cl):
    module, api, write_event = cl
    write_event()
    api.responses = [{"results": []},
                     {"results": [{"id": "thread-1"}]},
                     {"id": "new-page"}]

    assert module.main() == 0
    thread_query = api.calls[1]
    assert thread_query["path"] == f"/data_sources/{TH_DS}/query"
    assert thread_query["payload"]["filter"] == {
        "property": "PR", "url": {"equals": PR_URL}}
    props = _props(api)
    assert props["Thread"] == {"relation": [{"id": "thread-1"}]}
    assert props["Project"] == {"relation": [{"id": PROJECT}]}


@pytest.mark.parametrize("results", [
    {"results": []},
    {"results": [{"id": "t1"}, {"id": "t2"}]},
    {"results": [{"id": "t1"}], "has_more": True},
])
def test_thread_zero_or_many_omits(cl, results):
    module, api, write_event = cl
    write_event()
    api.responses = [{"results": []}, results, {"id": "new-page"}]

    assert module.main() == 0
    assert "Thread" not in _props(api)


def test_thread_query_error_still_creates(cl):
    module, api, write_event = cl
    write_event()
    api.responses = [{"results": []}, module.ApiError(500), {"id": "new"}]

    assert module.main() == 0
    props = _props(api)
    assert "Thread" not in props
    assert props["Link"] == {"url": PR_URL}


# ---------------------------------------------------------------------------
# create retry policy
# ---------------------------------------------------------------------------

def test_create_400_retries_once_without_relations(cl):
    module, api, write_event = cl
    write_event()
    api.responses = [{"results": []},
                     {"results": [{"id": "thread-1"}]},
                     module.ApiError(400),
                     {"id": "new-page"}]

    assert module.main() == 0
    creates = _creates(api)
    assert len(creates) == 2
    retry_props = creates[1]["payload"]["properties"]
    assert "Project" not in retry_props
    assert "Thread" not in retry_props
    assert retry_props["Link"] == {"url": PR_URL}
    assert retry_props["Change"]["title"][0]["text"]["content"] == \
        "feat: add thing"


def test_create_500_does_not_retry_and_exits_1(cl, capsys):
    module, api, write_event = cl
    write_event()
    api.responses = [{"results": []}, {"results": []}, module.ApiError(500)]

    assert module.main() == 1
    assert len(_creates(api)) == 1
    out = capsys.readouterr().out
    assert "ApiError" in out and "500" in out


# ---------------------------------------------------------------------------
# exit behaviour
# ---------------------------------------------------------------------------

def test_no_token_exits_zero_without_api(cl, monkeypatch):
    module, api, write_event = cl
    monkeypatch.delenv("NOTION_TOKEN")
    write_event()

    assert module.main() == 0
    assert api.calls == []


def test_not_merged_exits_zero_without_api(cl):
    module, api, write_event = cl
    write_event(merged=False)

    assert module.main() == 0
    assert api.calls == []


def test_base_not_main_exits_zero_without_api(cl):
    module, api, write_event = cl
    write_event(base={"ref": "dev"})

    assert module.main() == 0
    assert api.calls == []


# ---------------------------------------------------------------------------
# exact payload shape
# ---------------------------------------------------------------------------

def test_payload_exact_properties(cl):
    module, api, write_event = cl
    write_event(title="fix(parser): crash",
                body="Agent: Devin\nsome notes",
                number=7,
                html_url="https://github.com/udayjain2102/"
                         "agentic-paper-trading/pull/7",
                merge_commit_sha="deadbeef",
                changed_files=2, additions=5, deletions=1,
                merged_at="2026-12-03T04:05:06Z")
    api.responses = [{"results": []}, {"results": []}, {"id": "new"}]

    assert module.main() == 0
    creates = _creates(api)
    assert len(creates) == 1
    body = creates[0]["payload"]
    assert body["parent"] == {"data_source_id": CL_DS}
    props = body["properties"]
    assert set(props) == {"Change", "Type", "Agent", "When", "Project",
                          "Link", "Undo", "Touched"}
    assert "ID" not in props and "Logged" not in props
    assert props["Change"] == {"title": [
        {"type": "text",
         "text": {"content": "fix(parser): crash"}}]}
    assert props["Type"] == {"select": {"name": "fix"}}
    assert props["Agent"] == {"select": {"name": "Devin"}}
    assert props["When"] == {"date": {"start": "2026-12-03T04:05:06Z"}}
    assert props["Project"] == {"relation": [{"id": PROJECT}]}
    assert props["Link"] == {
        "url": "https://github.com/udayjain2102/"
               "agentic-paper-trading/pull/7"}
    undo = props["Undo"]["rich_text"][0]["text"]["content"]
    assert undo == ("Revert PR #7: use the Revert button on "
                    "https://github.com/udayjain2102/"
                    "agentic-paper-trading/pull/7 "
                    "(or, for a squash merge, git revert deadbeef)")
    touched = props["Touched"]["rich_text"][0]["text"]["content"]
    assert touched == "2 files, +5/-1"
