#!/usr/bin/env python3
"""Log every PR merged into main to the Notion "Change Log" data source.

Runs standalone from notion-changelog.yml on pull_request.closed. Exactly
one row per merged PR: the Link url is queried before writing and any
existing row skips the create, so workflow reruns cannot duplicate
entries (rows for PRs #75-#81 were already logged by hand with the same
url format).

Stdlib only; reuses notion_notify's API helpers. Unlike notion_notify
this job is allowed to fail visibly: a write error prints the exception
class name and HTTP status (never messages or bodies, which could
contain the token or page content) and exits 1.

Env:
  NOTION_TOKEN            integration token; unset -> note, exit 0
  GITHUB_EVENT_PATH       pull_request event JSON (read by the script,
                          never passed through env vars)
  NOTION_CHANGELOG_DS     Change Log data source (default below)
  NOTION_THREADS_DS       Threads data source (read-only lookups)
  NOTION_PROJECT_PAGE     project page id for the Project relation
"""

import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from notion_notify import ApiError, _note, _text, _trunc, api  # noqa: E402

DEFAULT_CHANGELOG_DS = "42cd2b7a-8bb0-81a5-b641-000bb589f137"
DEFAULT_THREADS_DS = "42bd2b7a-8bb0-81f3-8b9f-000bd0132466"
DEFAULT_PROJECT_PAGE = "3a6d2b7a-8bb0-81c7-84a2-c30aee5e51ff"

# The only select options the Change Log schema allows. Anything else is
# omitted: the Notion API auto-creates unknown options, which would
# silently change the schema.
TYPES = {"feat", "fix", "docs", "ops", "data", "research", "decision"}
_TYPE_ALIASES = {
    "exp": "research",
    "chore": "ops", "refactor": "ops", "test": "ops",
    "ci": "ops", "build": "ops", "perf": "ops",
}
_AGENTS = ["Claude", "Devin", "Codex", "Opus", "GitHub Actions",
           "Subagent", "You"]
_AGENT_LOOKUP = {a.lower(): a for a in _AGENTS}
_AGENT_RE = re.compile(r"^Agent:[ \t]*(.+)$", re.IGNORECASE | re.MULTILINE)


def _env(name, default):
    return os.environ.get(name) or default


def _changelog_type(title):
    """Conventional-commit prefix -> allowed Type, or None to omit."""
    if ":" not in title:
        return None
    prefix = title.split(":", 1)[0]
    prefix = re.sub(r"\([^)]*\)", "", prefix).replace("!", "")
    prefix = prefix.strip().lower()
    if prefix in TYPES:
        return prefix
    return _TYPE_ALIASES.get(prefix)


def _agent(body):
    """Explicit 'Agent: <name>' line in the PR body -> canonical name."""
    m = _AGENT_RE.search(body or "")
    if not m:
        return None
    return _AGENT_LOOKUP.get(m.group(1).strip().lower())


def _query_url(ds, prop, value):
    return api("POST", f"/data_sources/{ds}/query",
               {"filter": {"property": prop, "url": {"equals": value}}})


def _properties(pr):
    number = pr["number"]
    props = {
        "Change": {"title": [_text(pr["title"])]},
        "When": {"date": {"start": pr["merged_at"]}},
        "Project": {"relation": [{"id": _env("NOTION_PROJECT_PAGE",
                                             DEFAULT_PROJECT_PAGE)}]},
        "Link": {"url": pr["html_url"]},
        "Undo": {"rich_text": [_text(
            f"Revert PR #{number}: use the Revert button on "
            f"{pr['html_url']} (or, for a squash merge, "
            f"git revert {pr['merge_commit_sha']})")]},
        "Touched": {"rich_text": [_text(
            f"{pr['changed_files']} files, "
            f"+{pr['additions']}/-{pr['deletions']}")]},
    }
    change_type = _changelog_type(pr["title"])
    if change_type:
        props["Type"] = {"select": {"name": change_type}}
    agent = _agent(pr.get("body"))
    if agent:
        props["Agent"] = {"select": {"name": agent}}
    return props


def _thread_relation(pr_url):
    """Threads row id for this PR url, or None. Best-effort, read-only."""
    try:
        resp = _query_url(_env("NOTION_THREADS_DS", DEFAULT_THREADS_DS),
                          "PR", pr_url)
    except Exception as e:  # noqa: BLE001 -- relations are optional
        _note(e)
        return None
    results = resp.get("results") or []
    if len(results) == 1 and results[0].get("id") \
            and not resp.get("has_more"):
        return results[0]["id"]
    return None


def run():
    if not os.environ.get("NOTION_TOKEN"):
        print("NOTION_TOKEN not set -- skipping changelog")
        return 0

    with open(os.environ["GITHUB_EVENT_PATH"]) as f:
        pr = (json.load(f).get("pull_request") or {})
    if not pr.get("merged"):
        print("PR not merged -- skipping changelog")
        return 0
    if (pr.get("base") or {}).get("ref") != "main":
        print("PR base is not main -- skipping changelog")
        return 0

    pr_url = pr["html_url"]
    ds = _env("NOTION_CHANGELOG_DS", DEFAULT_CHANGELOG_DS)
    existing = _query_url(ds, "Link", pr_url)
    if existing.get("results"):
        print(f"PR #{pr.get('number')} already in Change Log -- skipping")
        return 0

    props = _properties(pr)
    thread_id = _thread_relation(pr_url)
    if thread_id:
        props["Thread"] = {"relation": [{"id": thread_id}]}

    body = {"parent": {"data_source_id": ds}, "properties": props}
    try:
        api("POST", "/pages", body)
    except ApiError as e:
        # Only a genuine 400/404 may drop the relations; any other status
        # must propagate so the job fails visibly. Mirrors create_alert.
        if e.status not in (400, 404):
            raise
        body["properties"].pop("Project", None)
        body["properties"].pop("Thread", None)
        api("POST", "/pages", body)

    print(f"logged PR #{pr.get('number')} to Change Log")
    return 0


def main():
    try:
        return run()
    except Exception as e:  # noqa: BLE001 -- report class + status only
        suffix = f" HTTP {e.status}" if isinstance(e, ApiError) else ""
        print(f"changelog write failed: {type(e).__name__}{suffix}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
