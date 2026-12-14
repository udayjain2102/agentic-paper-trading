"""The checked-in rules must protect a fresh checkout without local excludes."""

import os
import subprocess
from pathlib import Path

import pytest
from rhagent.evidence import private_destination
from rhagent.swing_orders import check_journal


def test_git_hides_runtime_data_and_preserves_source_and_fixtures(tmp_path, monkeypatch):
    def git(*args, stdin=None):
        return subprocess.run(["git", "-c", "core.excludesFile=" + os.devnull, *args],
                              cwd=tmp_path, input=stdin, text=True, capture_output=True,
                              check=True).stdout.splitlines()

    git("init", "-q", "--template=")
    (tmp_path / ".gitignore").write_bytes((Path(__file__).parents[1] / ".gitignore").read_bytes())
    private = {".env", ".env.production", ".env.local", "local.env", ".mcp.json",
               "credentials.json", "token.pem", "private.env.bak", ".tmp/private.html", "site/index.html",
               ".paper_account.json.tmp", ".swing-audit-123", ".orders.jsonl.tmp",
               "export/paper_orders.csv", "positions.csv", "backup/decisions.json",
               "backup/paper_account.backup.json", "backup/swing_orders.sqlite3.bak",
               "tests/fixtures/orders.csv", "tests/fixtures/real/paper_orders.jsonl",
               "custom/Tickets.HTML", "custom/.tickets.html.abcd", "state/private.html",
               "journal/forward/agent/decisions.jsonl", "journal/paper_account.json",
               "data/AAA.csv", "data_long/BBB.csv", "HALT", "backup/swing_orders.sqlite3",
               "swing_orders.sqlite3-wal", "swing_orders.sqlite3-shm", "swing_orders.lock",
               "backup/agent_memory.md", "export/orders.jsonl", ".claude/worktrees/a/main.py",
               ".superpowers/tmp/snapshot.git/HEAD", ".venv/bin/python", "run.log"}
    public = {".env.example", "config.yaml", "bars.yaml", "uv.lock", "src/rhagent/journal.py",
              "scripts/make_dashboard.py", "tests/fixtures/golden_replay_hashes.json",
              "tests/fixtures/report.html", "tests/fixtures/synthetic.jsonl", "tests/fixtures/bars.csv",
              "experiments/runs/example/returns.csv", "experiments/results.jsonl",
              ".github/workflows/paper-checkpoints.yml", ".agents/skills/paper-run/SKILL.md"}
    assert set(git("check-ignore", "--stdin", stdin="\n".join(private | public))) == private

    assert private_destination(tmp_path / "state/private.html")
    assert not private_destination(tmp_path / "tests/fixtures/report.html")
    with pytest.raises(ValueError, match="ignored"):
        check_journal(tmp_path / "experiments/results.jsonl")
    for name in ("custom.html", "custom.jsonl"):
        target = tmp_path / name
        target.touch()
        assert private_destination(target)
        git("add", "-f", "--", name)
        assert not private_destination(target)
        with monkeypatch.context() as env:
            env.setenv("GIT_INDEX_FILE", str(tmp_path / "different-index"))
            assert not private_destination(target)
