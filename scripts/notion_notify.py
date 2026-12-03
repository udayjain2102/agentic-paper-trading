#!/usr/bin/env python3
"""Mirror daily-paper-run outcomes to Agent HQ in Notion.

Runs as its own job (paper-run-alert.yml -> job `notion`) after the issue
alert job. Best-effort by design: it must never affect the forward record
and must never fail its job, so main() catches everything and exits 0.
Stdlib only (urllib); no new dependencies. Exception text and response
bodies are never logged -- they could contain the token or page content.

Env (all set by the workflow):
  NOTION_TOKEN        integration token; unset -> print a note, exit 0
  EVENT_NAME          github.event_name (workflow_run | schedule | workflow_dispatch)
  CONCLUSION          workflow_run conclusion (empty otherwise)
  RUN_URL             html_url of the run (falls back to GITHUB_* env vars)
  DEADMAN_RESULT      needs.alert.outputs.deadman: "ok" | "alert: <msg>" | ""
  NOTION_TEST         workflow_dispatch input: none | success | failure
  NOTION_THREADS_DS / NOTION_RUN_THREAD / NOTION_PROJECT_PAGE / NOTION_OWNER
"""

import csv
import io
import json
import math
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timezone
from email.utils import parsedate_to_datetime

API = "https://api.notion.com/v1"
NOTION_VERSION = "2026-03-11"
TIMEOUT = 20
MAX_RETRY_AFTER = 60
MAX_RICH_TEXT = 2000

RECORDS = ["mean_reversion_real", "agent", "agent_ctx", "mean_reversion"]
CI_EVENT_KEY = "daily-paper-run"

# POSTs that create side effects: never retried on 5xx (a lost response could
# mean the write already landed -> duplicate alert). They may still retry once
# on 429. Everything else (GET/query/PATCH) retries once on 429 or 5xx.
_NO_5XX_RETRY_POSTS = {"/pages", "/comments"}

DEFAULTS = {
    "NOTION_THREADS_DS": "42bd2b7a-8bb0-81f3-8b9f-000bd0132466",
    "NOTION_RUN_THREAD": "42bd2b7a-8bb0-81d4-a99f-ecd06fee6eae",
    "NOTION_PROJECT_PAGE": "3a6d2b7a-8bb0-81c7-84a2-c30aee5e51ff",
    "NOTION_OWNER": "280d872b-594c-813c-95c6-000248435e70",
}


class ApiError(Exception):
    def __init__(self, status):
        super().__init__(f"Notion API HTTP {status}")
        self.status = status


def _env(name):
    return os.environ.get(name) or DEFAULTS.get(name, "")


def _retry_after(headers):
    """Retry-After in seconds (delta-seconds or HTTP-date); 1.0 if absent."""
    raw = headers.get("Retry-After") if headers else None
    if not raw:
        return 1.0
    try:
        return float(raw)
    except (TypeError, ValueError):
        pass
    try:
        dt = parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0.0, (dt - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError):
        return 1.0


def _http(method, url, token, payload, retry_5xx):
    """One request, at most one retry: 429 always, 5xx only when retry_5xx."""
    data = json.dumps(payload).encode() if payload is not None else None
    for attempt in range(2):
        req = urllib.request.Request(url, data=data, method=method)
        req.add_header("Authorization", f"Bearer {token}")
        req.add_header("Notion-Version", NOTION_VERSION)
        req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
                raw = resp.read()
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as e:
            # 429 and 529 (Notion overload) retry for every request; 5xx only
            # for retry_5xx paths. One retry budget per request either way.
            retryable = e.code in (429, 529) or \
                (retry_5xx and 500 <= e.code < 600)
            if retryable and attempt == 0:
                delay = _retry_after(e.headers)
                if delay <= MAX_RETRY_AFTER:
                    time.sleep(delay)
                    continue
            raise ApiError(e.code)
        except (urllib.error.URLError, TimeoutError):
            # Non-idempotent POSTs (/pages, /comments) never retry transport
            # errors: a lost response may mean the write already landed.
            if attempt == 0 and retry_5xx:
                time.sleep(1.0)
                continue
            raise ApiError(0)
    raise ApiError(0)


def api(method, path, payload=None):
    """Notion API call; path is '/v1/...' style relative to API."""
    retry_5xx = not (method == "POST" and path in _NO_5XX_RETRY_POSTS)
    return _http(method, API + path, os.environ["NOTION_TOKEN"], payload,
                 retry_5xx)


def _trunc(text):
    return text[:MAX_RICH_TEXT]


def _now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _text(content):
    return {"type": "text", "text": {"content": _trunc(content)}}


def _note(exc):
    """Log a step failure without exception text or response bodies."""
    suffix = f" HTTP {exc.status}" if isinstance(exc, ApiError) else ""
    print(f"notion mirror step failed: {type(exc).__name__}{suffix}")


# ---------------------------------------------------------------------------
# paper-state metrics (read-only; the forward record is never touched)
# ---------------------------------------------------------------------------

_fetched = False


def _git_fetch_paper_state():
    global _fetched
    if _fetched:
        return
    subprocess.run(["git", "fetch", "--depth", "1", "origin", "paper-state"],
                   check=True, timeout=60,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    _fetched = True


def _git_show(path):
    out = subprocess.run(["git", "show", f"origin/paper-state:{path}"],
                         check=True, timeout=30, capture_output=True, text=True)
    return out.stdout


def summarize_returns(text):
    """Mirror make_dashboard._record_stats: valid rows only, sorted by date.

    Returns {"days": int, "cum": float|None, "last": "YYYY-MM-DD"|None},
    or None when the required date/net headers are missing.
    """
    reader = csv.DictReader(io.StringIO(text))
    fields = reader.fieldnames or []
    if "date" not in fields or "net" not in fields:
        return None
    rows = []
    for row in reader:
        try:
            day = date.fromisoformat((row.get("date") or "").strip())
            net = float(row.get("net"))
        except (ValueError, TypeError):
            continue
        if not math.isfinite(net):
            continue
        rows.append((day, net))
    rows.sort()
    cum = None
    if rows:
        prod = 1.0
        for _, net in rows:
            prod *= 1.0 + net
        cum = prod - 1.0
    return {"days": len(rows),
            "cum": cum,
            "last": rows[-1][0].isoformat() if rows else None}


def load_metrics():
    """{record: summarize_returns(...)} for every judged record, or None."""
    try:
        _git_fetch_paper_state()
        return {rec: summarize_returns(
            _git_show(f"journal/forward/{rec}/returns.csv"))
            for rec in RECORDS}
    except Exception:
        return None


def _pct(x):
    return f"{x * 100:+.2f}%"


# ---------------------------------------------------------------------------
# Notion operations
# ---------------------------------------------------------------------------

def find_open_alerts():
    """Ids of all open Threads rows for daily-paper-run."""
    resp = api("POST", f"/data_sources/{_env('NOTION_THREADS_DS')}/query", {
        "filter": {"and": [
            {"property": "CI event key",
             "rich_text": {"equals": CI_EVENT_KEY}},
            {"property": "Status",
             "status": {"does_not_equal": "Done"}}]}})
    return [r["id"] for r in resp.get("results") or [] if r.get("id")]


def comment(page_id, text, mention_owner=False):
    rich_text = []
    if mention_owner:
        rich_text.append({
            "type": "mention",
            "mention": {"type": "user",
                        "user": {"object": "user",
                                 "id": _env("NOTION_OWNER")}}})
        rich_text.append(_text(" " + text))
    else:
        rich_text.append(_text(text))
    api("POST", "/comments",
        {"parent": {"page_id": page_id}, "rich_text": rich_text})


def update_page(page_id, latest_update=None, status=None):
    props = {}
    if status is not None:
        props["Status"] = {"status": {"name": status}}
    if latest_update is not None:
        props["Latest update"] = {"rich_text": [_text(latest_update)]}
        props["Last update"] = {"date": {"start": _now_iso()}}
    if not props:
        return
    api("PATCH", f"/pages/{page_id}", {"properties": props})


def _alert_properties(title, latest_update, next_action=None):
    rt = lambda s: {"rich_text": [_text(s)]}
    props = {
        "Thread": {"title": [{"type": "text",
                              "text": {"content": _trunc(title)}}]},
        "Kind": {"select": {"name": "Alert"}},
        "Status": {"status": {"name": "Needs you"}},
        "Project": {"relation": [{"id": _env("NOTION_PROJECT_PAGE")}]},
        "CI event key": rt(CI_EVENT_KEY),
        "Latest update": rt(latest_update),
        "Last update": {"date": {"start": _now_iso()}},
    }
    if next_action is not None:
        props["Next action"] = rt(next_action)
    return props


def create_alert(title, latest_update, next_action=None):
    ds = _env("NOTION_THREADS_DS")
    body = {"parent": {"data_source_id": ds},
            "properties": _alert_properties(title, latest_update, next_action)}
    try:
        resp = api("POST", "/pages", body)
    except ApiError as e:
        # Only a genuine 400/404 may drop the Project relation; a 429 or 5xx
        # must never trigger the fallback (it would mask a real failure).
        if e.status not in (400, 404):
            raise
        body["properties"].pop("Project", None)
        resp = api("POST", "/pages", body)
    return resp.get("id")


# ---------------------------------------------------------------------------
# flows
# ---------------------------------------------------------------------------

def _success(run_url, prefix):
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    header = f"🔄 Status · GitHub Actions · daily run {today}: success"
    metrics = load_metrics()
    lines = [header]
    if metrics is None:
        lines.append("metrics unavailable")
    else:
        for rec in RECORDS:
            m = metrics.get(rec)
            if m is None:
                lines.append(f"{rec}: metrics unavailable")
                continue
            cum = _pct(m["cum"]) if m["cum"] is not None else "n/a"
            last = m["last"] or "n/a"
            lines.append(f"{rec}: {m['days']} scored days, "
                         f"{cum} cumulative, last {last}")
    lines.append(run_url or "(no run url)")
    text = "\n".join(lines)

    thread = _env("NOTION_RUN_THREAD")
    try:
        comment(thread, prefix + text)
        if metrics is None:
            one_line = header + " · metrics unavailable"
        else:
            parts = []
            for rec in RECORDS:
                m = metrics.get(rec)
                parts.append(
                    f"{rec} {_pct(m['cum'])}"
                    if m and m["cum"] is not None else f"{rec} n/a")
            one_line = header + " · " + "; ".join(parts)
        update_page(thread, latest_update=_trunc(prefix + one_line))
    except Exception as e:  # noqa: BLE001 -- recovery must still run
        _note(e)

    # Recovery is independent of the pinned-thread update above, and the
    # Status=Done patch is independent of the recovery comment: EVERY open
    # matching alert row is closed.
    try:
        open_ids = find_open_alerts()
    except Exception as e:  # noqa: BLE001
        _note(e)
        open_ids = []
    for aid in open_ids:
        try:
            comment(aid, prefix + f"✅ Recovered: {run_url}".rstrip(),
                    mention_owner=True)
        except Exception as e:  # noqa: BLE001
            _note(e)
        try:
            update_page(aid, status="Done")
        except Exception as e:  # noqa: BLE001
            _note(e)


def _failure(message, run_url, prefix):
    line = f"🚨 {message}"
    if run_url:
        line += f" {run_url}"
    line = line.strip()
    open_ids = find_open_alerts()
    if open_ids:
        # Mirror the issue semantics: one open row is reused. Every alert
        # comment mentions the owner so a lost first mention cannot silence
        # later ones.
        aid = open_ids[0]
        comment(aid, prefix + line, mention_owner=True)
        update_page(aid, latest_update=_trunc(prefix + line))
        return
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    new_id = create_alert(
        title=prefix + f"Daily run failing (since {today})",
        latest_update=_trunc(prefix + line),
        next_action=prefix + f"Ask Claude to diagnose {run_url}".rstrip())
    if new_id:
        comment(new_id, prefix + line, mention_owner=True)


def _run_url():
    url = os.environ.get("RUN_URL") or ""
    if url:
        return url
    parts = [os.environ.get("GITHUB_SERVER_URL"),
             os.environ.get("GITHUB_REPOSITORY"),
             os.environ.get("GITHUB_RUN_ID")]
    if all(parts):
        return f"{parts[0]}/{parts[1]}/actions/runs/{parts[2]}"
    return ""


def run():
    global CI_EVENT_KEY
    token = os.environ.get("NOTION_TOKEN")
    if not token:
        print("NOTION_TOKEN not set -- skipping Notion mirror")
        return

    test = os.environ.get("NOTION_TEST") or "none"
    prefix = "[test] " if test != "none" else ""
    if test != "none":
        # Test runs get their own CI event key so they can never open,
        # comment on, or close a real daily-paper-run alert row.
        CI_EVENT_KEY = "daily-paper-run-test"
    event = os.environ.get("EVENT_NAME") or ""
    conclusion = os.environ.get("CONCLUSION") or ""
    run_url = _run_url()
    deadman = os.environ.get("DEADMAN_RESULT") or ""

    if test == "success":
        _success(run_url, prefix)
        return
    if test == "failure":
        _failure("manual test: notion_test=failure", run_url, prefix)
        return

    if event == "workflow_run":
        if conclusion == "success":
            _success(run_url, prefix)
        else:
            _failure(f"daily-paper-run concluded '{conclusion}'",
                     run_url, prefix)
        return

    # schedule / workflow_dispatch dead-man path
    if not deadman:
        print("no dead-man result (health step produced no output) -- "
              "skipping Notion mirror")
        return
    if deadman.startswith("alert:"):
        _failure(deadman[len("alert:"):].strip(), run_url, prefix)
    elif deadman.strip() == "ok":
        pass  # dead-man ok with notion_test=none: nothing to post
    else:
        print(f"unrecognised DEADMAN_RESULT -- skipping")


def main():
    try:
        run()
    except Exception as e:  # noqa: BLE001 -- reporting must never raise
        # Only the exception class (and HTTP status) is logged: messages and
        # bodies could contain the token or workspace content.
        suffix = f" HTTP {e.status}" if isinstance(e, ApiError) else ""
        print(f"notion mirror failed: {type(e).__name__}{suffix}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
