"""Run the actual paper cron entrypoint with fake models and a local bare remote."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest
import yaml

from rhagent import checkpoints as cp

ROOT = Path(__file__).resolve().parents[1]


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


@pytest.fixture
def job(tmp_path, monkeypatch):
    repo = tmp_path / "checkout"
    remote = tmp_path / "bare"
    for name in ("GH_TOKEN", "GITHUB_TOKEN", "NVIDIA_API_KEY", "ROBINHOOD_MCP_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    git(tmp_path, "init", "-q", "--bare", str(remote))
    git(tmp_path, "init", "-q", "-b", "main", str(repo))
    git(repo, "config", "user.name", "paper tests")
    git(repo, "config", "user.email", "tests@example.invalid")
    git(repo, "remote", "add", "origin", str(remote))
    (repo / "config.yaml").write_text("strategy: {universe: [AAA]}\n")
    (repo / ".gitignore").write_text("data/\njournal/\n")
    git(repo, "add", "config.yaml", ".gitignore")
    git(repo, "commit", "-qm", "source")
    git(repo, "push", "-q", "origin", "main")
    code = git(repo, "rev-parse", "HEAD")
    (repo / "data").mkdir()
    (repo / "data" / "AAA.csv").write_text("date,open,close\n2027-02-01,100,100\n")
    (repo / "journal").mkdir()
    (repo / "journal" / "paper_account.json").write_text("seed")
    (repo / "journal" / "forward").mkdir()
    git(repo, "add", "-f", "data", "journal")
    commit = git(repo, "commit-tree", git(repo, "write-tree"), "-p", code, "-m", "state")
    git(repo, "push", "-q", "origin", f"{commit}:refs/heads/paper-state")
    git(repo, "read-tree", "HEAD")
    (repo / "journal" / "paper_account.json").write_text("real local account must survive")
    (repo / "journal" / "swing.sqlite").write_text("local private file")
    (repo / "data" / "AAA.csv").write_text("local cache")
    modules = repo / "src" / "rhagent"
    modules.mkdir(parents=True)
    (modules / "__init__.py").touch()
    common = '''
import json, os, sys, time
from datetime import datetime, timezone
from pathlib import Path
with Path(os.environ["LOG"]).open("a") as f:
    print(Path(__file__).stem, *sys.argv[1:], file=f)
assert Path("journal/paper_account.json").read_text() == "seed"
assert not Path("journal/swing.sqlite").exists()
assert "GITHUB_TOKEN" not in os.environ
assert os.getenv("LIVE") != "true"
'''
    (modules / "refresh.py").write_text(common + '''
assert "NVIDIA_API_KEY" not in os.environ
assert "ROBINHOOD_MCP_TOKEN" not in os.environ
assert sys.argv[sys.argv.index("--source") + 1] == "yahoo"
assert "2027-02-01" in Path("data/AAA.csv").read_text()
p = Path(sys.argv[sys.argv.index("--coverage-out") + 1])
assert not p.exists(), "receipt left by an earlier attempt"
today = datetime.now(timezone.utc).date().isoformat()
p.write_text(json.dumps({"date":os.getenv("RECEIPT_DATE", today),"expected":"2027-02-01",
             "counts":{"AAA":1}, "latest":{"AAA":"2027-02-01"},
             "received":{"AAA":"2027-02-01"}}))
time.sleep(float(os.getenv("HANG", "0")))
calls = [line.split()[0] for line in Path(os.environ["LOG"]).read_text().splitlines()]
if calls.count("refresh") <= int(os.getenv("STALE", "0")):
    raise SystemExit(1)
''')
    (modules / "forward.py").write_text(common + '''
if "--engine" in sys.argv:
    assert os.environ["NVIDIA_API_KEY"] == "fake"
else:
    assert "NVIDIA_API_KEY" not in os.environ
if os.getenv("FAIL_AGENT") and "--eval-id" in sys.argv and sys.argv[sys.argv.index("--eval-id")+1] == "agent":
    d=Path("journal/forward/agent")
    d.mkdir(parents=True, exist_ok=True)
    (d/"decisions.jsonl").write_text("partial")
    (d/"stray.txt").write_text("do not publish")
    if os.getenv("INTERRUPT"):
        pending = d / ".pending"
        pending.mkdir()
        (pending / "run.json").write_text("{}")
        if os.environ["INTERRUPT"] == "corrupt":
            (pending / "stray").touch()
    raise SystemExit(1)
''')
    (modules / "paper_run.py").write_text(common + '''
assert sys.argv[1:] == ["--session", "2027-02-01"]
assert "NVIDIA_API_KEY" not in os.environ
if os.getenv("FAIL_PAPER"):
    raise SystemExit(1)
''')
    log = tmp_path / "calls"
    def execute(**overrides):
        env = {**os.environ, "GITHUB_ACTIONS": "true", "GITHUB_RUN_ID": "42",
               "GITHUB_RUN_ATTEMPT": "1", "GITHUB_REF": "refs/heads/main", "GITHUB_SHA": code,
               "GITHUB_EVENT_NAME": "schedule", "LOG": str(log), "GITHUB_TOKEN": "test-token",
               "REFRESH_WAIT": "0", "LIVE": "true", "PYTHONPATH": str(repo / "src"),
               "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
               "TMPDIR": str(tmp_path), **overrides}
        return subprocess.run(["bash", str(ROOT / "scripts" / "paper_cron.sh")], cwd=repo, env=env,
                              capture_output=True, text=True, timeout=45)

    return repo, log, execute, code, commit


@pytest.mark.parametrize("env,expected_exit,ticks,calls", [
    ({}, 0, "ok skipped skipped", 4),
    ({"NVIDIA_API_KEY": "fake", "ROBINHOOD_MCP_TOKEN": "fake"}, 0, "ok ok ok", 6),
    ({"NVIDIA_API_KEY": "fake", "FAIL_AGENT": "1"}, 1, "ok failed ok", 6),
    ({"NVIDIA_API_KEY": "fake", "FAIL_PAPER": "1"}, 1, "ok ok ok", 6),
    # Yahoo can publish a settled session late. Wait for it within the budget.
    ({"STALE": "2", "NVIDIA_API_KEY": "fake"}, 0, "ok ok ok", 8),
    ({"STALE": "1", "REFRESH_WAIT": "9000"}, 1, "skipped skipped skipped", 1),
    ({"HANG": "30", "REFRESH_BUDGET": "5"}, 1, "skipped skipped skipped", 1),
    # A wait past midnight UTC settles a different session. Never tick on it.
    ({"RECEIPT_DATE": "2999-01-01"}, 1, "skipped skipped skipped", 1),
])
def test_scheduled_run_persists_even_without_changes(job, env, expected_exit, ticks, calls):
    repo, log, execute, code, base = job
    result = execute(**env)
    assert result.returncode == expected_exit, (result.stdout, result.stderr)
    run = {"id": 42, "head_sha": code}
    rev = cp.find_state(repo, run)
    assert rev and git(repo, "rev-parse", f"{rev}^1") == base
    recorded, coverage = cp.inputs(repo, rev)
    assert list(recorded.values()) == ticks.split() and coverage["counts"] == {"AAA": 1}
    lines = log.read_text().splitlines()
    assert len(lines) == calls
    ran = [line for line in lines if not line.startswith("refresh ")]
    if ran:
        assert "--cost-bps 1 --fill-mode close" in ran[0]
        assert "--eval-id mean_reversion_real --cost-bps 7 --fill-mode next_open" in ran[1]
    assert (repo / "journal" / "paper_account.json").read_text() == "real local account must survive"
    assert (repo / "data" / "AAA.csv").read_text() == "local cache"
    assert git(repo, "status", "--porcelain", "--untracked-files=no") == ""
    changed = git(repo, "diff", "--name-only", base, rev)
    assert changed == ("journal/forward/agent/decisions.jsonl" if env.get("FAIL_AGENT") else "")
    assert len(git(repo, "worktree", "list").splitlines()) == 1
    assert not list(repo.parent.glob("paper-run-*"))


def test_wrong_source_branch_is_refused_before_restore_or_tick(job):
    repo, log, execute, code, base = job
    result = execute(GITHUB_REF="refs/heads/other")
    assert result.returncode and not log.exists()
    assert git(repo, "rev-parse", "origin/paper-state") == base


@pytest.mark.parametrize("interrupt", ["valid", "corrupt"])
def test_cron_never_pushes_half_a_forward_update(job, interrupt):
    repo, log, execute, code, base = job
    result = execute(NVIDIA_API_KEY="fake", FAIL_AGENT="1", INTERRUPT=interrupt)
    assert result.returncode == 1
    rev = cp.find_state(repo, {"id": 42, "head_sha": code})
    assert cp.inputs(repo, rev)[0]["agent"] == "failed"
    assert git(repo, "diff", "--name-only", base, rev).splitlines() == (
        ["journal/forward/agent/decisions.jsonl", "journal/forward/agent/run.json"]
        if interrupt == "valid" else [])
    assert "paper_run" in log.read_text()


def test_every_requirement_is_pinned_for_the_daily_run():
    # An overnight release must not be able to fail the run a verdict needs.
    pins = {line.split("==")[0].lower() for line in (ROOT / "constraints-paper.txt").read_text().splitlines()
            if "==" in line}
    needed = {re.split(r"[<>=]", line)[0].lower() for line in (ROOT / "requirements.txt").read_text().splitlines()
              if line and not line.startswith("#")}
    assert needed and needed <= pins


def test_one_daily_schedule_and_a_serialized_manual_recovery():
    workflows = ROOT / ".github" / "workflows"
    daily, recovery = (yaml.load((workflows / name).read_text(), Loader=yaml.BaseLoader)
                       for name in ("daily-paper-run.yml", "paper-checkpoints.yml"))
    assert daily["on"]["schedule"] == [{"cron": "17 11 * * 1-5"}]
    assert set(recovery["on"]) == {"workflow_dispatch"}
    for workflow in (daily, recovery):
        assert workflow["concurrency"] == {"group": "paper-run", "queue": "max"}
        job, = workflow["jobs"].values()
        assert job["if"] == "github.ref == 'refs/heads/main'"
        steps = job["steps"]
        assert steps[0]["with"]["fetch-depth"] == "0"
        assert steps[1]["with"]["python-version"] == "3.12.13"
        assert "-c constraints-paper.txt" in steps[2]["run"]
        assert any("paper_cron.sh" in s.get("run", "") for s in steps) == (workflow is daily)


@pytest.mark.parametrize("case", ["page", "no_token", "hidden", "symlink", "linked_dir", "empty",
                                  "private", "unmarked", "mixed", "rendered", "relabeled", "spliced",
                                  "scan_error"])
def test_deployment_accepts_only_the_standalone_public_page(tmp_path, case):
    site = tmp_path / "paper-site"
    if case == "linked_dir":
        (tmp_path / "private").mkdir()
        site.symlink_to(tmp_path / "private", target_is_directory=True)
    else:
        site.mkdir()
    page = site / "index.html"
    if case == "symlink":
        (tmp_path / "private").write_text("private")
        page.symlink_to(tmp_path / "private")
    else:
        public = '<span class="badge">PUBLIC · PAPER ONLY</span>'
        private = '<span class="badge priv">PRIVATE · LOCAL BUILD</span>'
        if case in {"rendered", "relabeled", "spliced"}:
            # Exercise the real template against a fake deploy, including a
            # private page whose badge has been replaced or removed.
            build = [sys.executable, str(ROOT / "scripts" / "make_dashboard.py"),
                     "--journal-dir", "journal", "--data-dir", "data"]
            subprocess.run([*build, "--out", str(page)], cwd=tmp_path, check=True)
            if case != "rendered":
                local = tmp_path / "private.html"
                subprocess.run([*build, "--private", "--out", str(local)], cwd=tmp_path, check=True)
                assert private in local.read_text()
                prefix = public if case == "relabeled" else page.read_text()
                page.write_text(prefix + local.read_text().replace(private, ""))
        else:
            page.write_text({"empty": "", "unmarked": "unverified", "private": private,
                             "mixed": public + private}.get(case, public))
    if case == "hidden":
        (site / ".private").write_text("private")
    if case == "scan_error":
        grep = tmp_path / "grep"
        grep.write_text('#!/bin/sh\nif [ "$2" = "-e" ]; then exit 2; fi\nexit 0\n')
        grep.chmod(0o700)
    fake = tmp_path / "npx"
    fake.write_text('#!/bin/sh\nprintf "%s" "$4" > "$RUNNER_TEMP/deployed"\n')
    fake.chmod(0o700)
    env = dict(PATH=str(tmp_path) + os.pathsep + os.defpath, RUNNER_TEMP=str(tmp_path),
               VERCEL_TOKEN="" if case == "no_token" else "dummy")
    result = subprocess.run(["bash", str(ROOT / "scripts" / "deploy_paper_dashboard.sh")],
                            cwd=tmp_path, env=env, capture_output=True, timeout=10)
    assert (result.returncode == 0) == (case in {"page", "rendered", "no_token"})
    deployed = tmp_path / "deployed"
    if case in {"page", "rendered"}:
        assert deployed.read_text() == str(site)
    else:
        assert not deployed.exists()
