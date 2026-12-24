"""Run each paper tick in an isolated state directory, then persist exactly once."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from shutil import copyfile
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rhagent import checkpoints as cp
from rhagent.evidence import directory_writer
from rhagent.forward import finish_pending

# Keep the original close-cost record separate forever.
FORWARD = {
    "mean_reversion": ("--cost-bps", "1", "--fill-mode", "close"),
    cp.RULE: ("--eval-id", cp.RULE, "--cost-bps", "7", "--fill-mode", "next_open"),
    "agent": ("--engine", "agent", "--eval-id", "agent"),
    "agent_ctx": ("--engine", "agent", "--eval-id", "agent_ctx", "--market-context"),
}
# Yahoo can serve a settled session with an empty close (2026-12-16 and
# 2026-12-23, every symbol). A rerun is never checkpoint evidence, so wait
# inside the first attempt. All refreshing ends within 75 minutes, which leaves
# the 6h job its worst model catch-up (about 270 minutes) and time to persist.
REFRESH_BUDGET = 75 * 60
PERSIST = re.compile(
    r"data/[A-Z][A-Z0-9.-]{0,14}\.csv|journal/(?:paper_account\.json|paper_orders\.jsonl|"
    r"agent_memory(?:_archive)?\.md|forward/(?:mean_reversion(?:_real)?|agent(?:_ctx)?)/"
    r"(?:returns\.csv|run\.json|(?:decisions|trades)\.jsonl|pos_[A-Z][A-Z0-9.-]{0,14}\.csv))"
)


def _restore(repo: Path, base: str, state: Path, index: str) -> None:
    cp.git(repo, "read-tree", base, index=index)
    files = cp.git(repo, "ls-tree", "-rz", base, "--", "data", "journal")
    paths = []
    for entry in files.split(b"\0"):
        if not entry:
            continue
        if not entry.startswith(b"100644 blob "):
            raise ValueError("unsafe file in paper state")
        path = entry.split(b"\t", 1)[1]
        if PERSIST.fullmatch(path.decode()):
            paths.append(path)
    cp.git(repo, "checkout-index", "--prefix=" + str(state) + "/", "-z", "--stdin",
           data=b"".join(p + b"\0" for p in paths), index=index)
    if not (state / "data").is_dir() or not (state / "journal").is_dir():
        raise ValueError("seeded paper state is required")
    copyfile(repo / "config.yaml", state / "config.yaml")
    # A HALT created during the run must still reach the paper account.
    (state / "HALT").symlink_to(repo / "HALT")


def _invoke(repo: Path, state: Path, module: str, *args: str,
            timeout: float | None = None) -> bool:
    env = {k: v for k, v in os.environ.items()
           if k not in {"GH_TOKEN", "GITHUB_TOKEN", "NVIDIA_API_KEY", "ROBINHOOD_MCP_TOKEN",
                        "ROBINHOOD_MCP_URL", "VERCEL_TOKEN"}}
    env.update(PYTHONPATH=str(repo / "src"), PYTHON_DOTENV_DISABLED="1", LIVE="false")
    if module == "refresh":
        for key in ("ROBINHOOD_MCP_TOKEN", "ROBINHOOD_MCP_URL"):
            if key in os.environ:
                env[key] = os.environ[key]
    if "--engine" in args:
        env["NVIDIA_API_KEY"] = os.environ["NVIDIA_API_KEY"]
    print(f"== {module} {' '.join(args)} ==", flush=True)
    try:
        ok = not subprocess.run([sys.executable, "-m", f"rhagent.{module}", *args],
                                cwd=state, env=env, timeout=timeout).returncode
    except subprocess.TimeoutExpired:
        ok = False
    if not ok:
        print(f"!! {module} failed, preserving other progress", file=sys.stderr)
    return ok


def _tick(repo: Path, state: Path, days: int) -> tuple[dict, dict, bool]:
    ticks = dict.fromkeys(cp.RECORDS, "skipped")
    receipt = state / "coverage.json"
    wait = float(os.getenv("REFRESH_WAIT", "900"))
    deadline = time.monotonic() + float(os.getenv("REFRESH_BUDGET", REFRESH_BUDGET))
    today = datetime.now(timezone.utc).date().isoformat()
    while True:
        receipt.unlink(missing_ok=True)
        ok = _invoke(repo, state, "refresh", "--fetch", "--cache-dir", "data",
                     "--days", str(days), "--coverage-out", str(receipt),
                     timeout=deadline - time.monotonic())
        if ok or time.monotonic() + wait >= deadline:
            break
        print(f"Incomplete refresh. Trying again in {wait:.0f}s.", file=sys.stderr, flush=True)
        time.sleep(wait)
    coverage = json.loads(receipt.read_text()) if receipt.exists() else {}
    # A wait past midnight UTC would settle, and judge, a later session.
    if not ok or not coverage.get("expected") or coverage.get("date") != today:
        print("Incomplete refresh. All ticks skipped.", file=sys.stderr)
        return ticks, coverage, False

    for name, args in FORWARD.items():
        if "--engine" in args and not os.getenv("NVIDIA_API_KEY"):
            print(f"Model key unavailable. Skipping {name}.")
            continue
        success = _invoke(repo, state, "forward", *args)
        record = state / "journal" / "forward" / name
        if (record / ".pending").exists():
            # A killed child may have finished staging all of its decisions.
            success = False
            try:
                with directory_writer(record) as directory:
                    finish_pending(record, directory)
            except (OSError, RuntimeError, ValueError):
                print(f"!! {name} update incomplete, keeping prior record", file=sys.stderr)
        if name in ticks:
            ticks[name] = "ok" if success else "failed"
        ok &= success
    ok &= _invoke(repo, state, "paper_run", "--session", coverage["expected"])
    return ticks, coverage, ok


def run(repo: Path, *, local_push: bool = False) -> int:
    source = cp.rev(repo, "HEAD")
    event = os.getenv("GITHUB_EVENT_NAME", "local")
    if os.getenv("GITHUB_ACTIONS") == "true":
        identity = f"{os.getenv('GITHUB_RUN_ID')}/{os.getenv('GITHUB_RUN_ATTEMPT')}"
        if (event not in {"schedule", "workflow_dispatch"} or os.getenv("GITHUB_SHA") != source
                or os.getenv("GITHUB_REF") != "refs/heads/main"
                or not re.fullmatch(r"[1-9][0-9]*/[1-9][0-9]*", identity)):
            raise ValueError("expected an identified main-branch run")
    elif local_push:
        identity, event = "local", "local"
    else:
        raise ValueError("local state pushes require an explicit --push")
    branch = os.getenv("STATE_BRANCH", "paper-state")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", branch) or branch == "main":
        raise ValueError("invalid paper state branch")
    ref = f"refs/remotes/origin/{branch}"
    cp.git(repo, "fetch", "origin", f"refs/heads/{branch}:{ref}")
    base = cp.rev(repo, ref)
    if event == "schedule" and identity.endswith("/1"):
        existing = cp.find_state(repo, {"id": int(identity.split("/")[0]), "head_sha": source},
                                 tip=base)
        if existing:
            raise ValueError("scheduled attempt has already been persisted")

    with TemporaryDirectory(prefix="paper-run-") as tmp:
        index = str(Path(tmp) / "index")
        state = Path(tmp) / "state"
        state.mkdir()
        _restore(repo, base, state, index)
        ticks, coverage, ok = _tick(repo, state, int(os.getenv("REFRESH_DAYS", "30")))
        outputs = [str(p.relative_to(state)) for p in state.rglob("*")
                   if PERSIST.fullmatch(str(p.relative_to(state))) and p.is_file()
                   and not p.is_symlink() and not (p.parent / ".pending").exists()]
        if outputs:
            cp.git(repo, "--work-tree=" + str(state), "add", "-f", "--", *outputs, index=index)
        tree = cp.git(repo, "write-tree", index=index).decode().strip()
    if event != "schedule" and tree == cp.git(repo, "rev-parse", base + "^{tree}").decode().strip():
        print("No state change to commit.")
        return int(not ok)
    receipt = json.dumps(coverage, allow_nan=False, sort_keys=True, separators=(",", ":"))
    message = (f"Persist daily paper state\n\nPaper-Run: {identity}\nPaper-Event: {event}\n"
               f"Paper-Code: {source}\nPaper-Ticks: {' '.join(ticks.values())}\n"
               f"Paper-Refresh: {receipt}")
    revision = cp.git(repo, *cp.BOT, "commit-tree", tree, "-p", base, "-m", message).decode().strip()
    # Never rebase or force a stale calculation over another writer's results.
    cp.git(repo, "push", "origin", f"{revision}:refs/heads/{branch}")
    print(f"Persisted paper evidence {revision}")
    return int(not ok)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--push", action="store_true", help="allow a local cron host to write paper-state")
    options = parser.parse_args()
    try:
        sys.exit(run(Path.cwd(), local_push=options.push))
    except (OSError, ValueError) as exc:
        print(f"Paper collection stopped: {exc}", file=sys.stderr)
        sys.exit(1)
