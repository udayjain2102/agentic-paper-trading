"""Tests for scripts/make_dashboard.py (dashboard v2).

The public build is an allowlist: it must never emit agent memory, decision
reasons, paper orders or the paper account. The private (--private) build adds
the Tickets tab and is local-only.
"""

import importlib.util
import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

_SOURCE = Path(__file__).resolve().parents[1] / "scripts" / "make_dashboard.py"


def _mod():
    spec = importlib.util.spec_from_file_location("make_dashboard", _SOURCE)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _write_returns(eval_dir: Path, rows):
    eval_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["date", "net"]).to_csv(
        eval_dir / "returns.csv", index=False)


def _write_pos(eval_dir: Path, sym: str, rows):
    eval_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["date", "pos", "status"]).to_csv(
        eval_dir / f"pos_{sym}.csv", index=False)


# ---------------------------------------------------------------------------
# privacy: the public page is an allowlist
# ---------------------------------------------------------------------------

def _privacy_fixture(tmp_path: Path) -> Path:
    journal = tmp_path / "journal"
    fwd = journal / "forward" / "agent"
    _write_returns(fwd, [("2026-01-05", 0.01), ("2026-01-06", -0.005)])
    _write_pos(fwd, "AAA", [
        ("2026-01-02", 0.0, "legacy"),
        ("2026-01-05", 0.0, "ok"),
        ("2026-01-06", 1.0, "ok"),
    ])
    (journal / "agent_memory.md").write_text(
        "\n## 2026-01-06\n- MARKER_MEMORY_XYZ lesson\n")
    (fwd / "decisions.jsonl").write_text(
        json.dumps({"date": "2026-01-06", "symbol": "AAA", "target": 1.0,
                    "reason": "MARKER_REASON_QRS because reasons", "status": "ok"})
        + "\n")
    (journal / "paper_orders.jsonl").write_text(
        json.dumps({"event": "order_rejected", "symbol": "BBB",
                    "reason": "MARKER_ORDER_TUV guardrail", "side": "buy",
                    "notional_usd": 100.0, "ts": "2026-01-06T10:00:00+00:00"})
        + "\n")
    (journal / "paper_account.json").write_text(
        json.dumps({"cash_usd": 1.0, "positions": {"MARKER_ACCT_WXY": {}}}))
    return journal


def test_public_build_contains_no_private_markers(tmp_path, monkeypatch):
    mod = _mod()
    journal = _privacy_fixture(tmp_path)
    path_open = Path.open
    private_reads = []

    def public_open(path, *args, **kwargs):
        if path.name in {"decisions.jsonl", "agent_memory.md",
                         "paper_orders.jsonl", "paper_account.json"}:
            private_reads.append(path.name)
            raise AssertionError(path.name)
        return path_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", public_open)
    out = tmp_path / "public.html"
    assert mod.main(["--journal-dir", str(journal),
                     "--data-dir", str(tmp_path / "no-data"),
                     "--bars-yaml", str(tmp_path / "no-bars.yaml"),
                     "--experiments", str(tmp_path / "no-ledger.jsonl"),
                     "--out", str(out)]) == 0
    assert not private_reads
    html = out.read_text()
    for marker in ("MARKER_MEMORY_XYZ", "MARKER_REASON_QRS",
                   "MARKER_ORDER_TUV", "MARKER_ACCT_WXY"):
        assert marker not in html, marker
    assert "PUBLIC · PAPER ONLY" in html
    assert "Tickets" not in html           # no private tab in the nav
    assert "Agent memory" not in html


def test_private_build_adds_tickets_memory_and_markers(tmp_path):
    mod = _mod()
    journal = _privacy_fixture(tmp_path)
    out = tmp_path / "private.html"
    assert mod.main(["--journal-dir", str(journal),
                     "--data-dir", str(tmp_path / "no-data"),
                     "--bars-yaml", str(tmp_path / "no-bars.yaml"),
                     "--experiments", str(tmp_path / "no-ledger.jsonl"),
                     "--private", "--out", str(out)]) == 0
    html = out.read_text()
    assert "PRIVATE · LOCAL BUILD" in html
    for marker in ("MARKER_MEMORY_XYZ", "MARKER_REASON_QRS",
                   "MARKER_ORDER_TUV"):
        assert marker in html, marker
    assert "Decision tickets" in html and "Order tickets" in html


# ---------------------------------------------------------------------------
# criteria math on a synthetic fixture with known answers
# ---------------------------------------------------------------------------

def test_record_stats_days_cum_maxdd(tmp_path):
    mod = _mod()
    d = tmp_path / "rec"
    _write_returns(d, [("2026-01-05", 0.10), ("2026-01-06", -0.05),
                       ("2026-01-07", 0.02), ("2026-01-08", 0.01)])
    st = mod._record_stats(d)
    assert st["days"] == 4
    assert st["totalReturn"] == pytest.approx(1.10 * 0.95 * 1.02 * 1.01 - 1)
    # equity: 1.10 -> 1.045 -> 1.0659 -> 1.076559 ; max dd at 1.045/1.10-1
    assert st["maxDrawdown"] == pytest.approx(1.045 / 1.10 - 1)
    assert st["drawdownTrough"] == "2026-01-06"
    assert st["sharpeCi"] is None          # < 20 days: no CI
    assert (st["start"], st["end"]) == ("2026-01-05", "2026-01-08")


def test_shared_compounds_on_partial_overlap(tmp_path):
    mod = _mod()
    a = pd.Series([0.10, 0.0, 0.05],
                  index=pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07"]))
    b = pd.Series([0.20, -0.10, 0.0],
                  index=pd.to_datetime(["2026-01-06", "2026-01-07", "2026-01-08"]))
    s = mod._shared(a, b)
    assert s["days"] == 2                  # 01-06 and 01-07 overlap; 01-08 dropped
    assert s["a"] == pytest.approx(1.00 * 1.05 - 1)   # compounded, not summed
    assert s["b"] == pytest.approx(1.20 * 0.90 - 1)


def test_excluded_rate_window_and_failed_day(tmp_path):
    mod = _mod()
    d = tmp_path / "agent"
    _write_returns(d, [("2026-01-05", 0.01), ("2026-01-06", 0.0),
                       ("2026-01-07", 0.0), ("2026-01-09", 0.0)])
    rows_a = [("2026-01-02", 0.0, "legacy"), ("2026-01-03", 0.0, "legacy")]
    rows_a += [(f"2026-01-0{d_}", 0.0, "ok") for d_ in (5, 6, 7)]
    rows_a += [("2026-01-08", 0.0, "failed"), ("2026-01-09", 0.0, "ok")]
    rows_b = [(f"2026-01-0{d_}", 0.0, "ok") for d_ in (5, 6, 7, 8, 9)]
    _write_pos(d, "AAA", rows_a)
    _write_pos(d, "BBB", rows_b)
    detail = mod._record_dates(d, mod._record_stats(d), tmp_path / "data", True)
    ex = mod._excluded_rate(detail)
    # window 01-05..01-09: 5 candidate days. 01-08 is failed AND its successor
    # 01-09 is held out (the scorer's successor rule), even though AAA's row
    # there is ok -> 2/5 excluded, not 1/5.
    assert ex == {"candidate": 5, "excluded": 2, "rate": pytest.approx(0.4),
                  "lastPos": "2026-01-09"}


def test_excluded_rate_counts_trailing_failures(tmp_path):
    mod = _mod()
    journal = tmp_path / "journal"
    d = journal / "forward" / "agent"
    _write_returns(d, [(f"2026-01-0{n}", 0.0) for n in (5, 6, 7)])
    _write_pos(d, "AAA",
               [(f"2026-01-0{n}", 0.0, "ok") for n in (5, 6, 7)]
               + [("2026-01-08", 0.0, "failed"), ("2026-01-09", 0.0, "failed")])
    _write_pos(d, "BBB",
               [(f"2026-01-0{n}", 0.0, "ok") for n in (5, 6, 7, 8, 9)])
    spec = next(r for r in mod.RECORDS if r["id"] == "agent")
    spec.update(judge=date(2026, 1, 30), required_days=20)
    payload = mod._build(journal, tmp_path / "data", tmp_path / "bars.yaml",
                         tmp_path / "ledger.jsonl", date(2026, 1, 12))
    record = next(r for r in payload["records"] if r["id"] == "agent")
    ex = record["excluded"]
    # Both failures count in the current rate. Both can still be retried.
    assert ex == {"candidate": 5, "excluded": 2, "rate": pytest.approx(0.4),
                  "lastPos": "2026-01-09"}
    criteria = {c["key"]: c for c in record["criteria"]}
    assert not criteria["excluded"]["locked"]
    assert not criteria["days"]["locked"]
    assert record["projectedDays"] == 20


def test_excluded_rate_counts_session_skipped_by_every_symbol(tmp_path):
    mod = _mod()
    journal, data = tmp_path / "journal", tmp_path / "data"
    d = journal / "forward" / "agent"
    _write_returns(d, [("2026-01-05", 0.0)])
    rows = [("2026-01-05", 0.0, "ok"), ("2026-01-07", 0.0, "ok")]
    _write_pos(d, "AAA", rows)
    _write_pos(d, "BBB", rows)
    (d / "run.json").write_text(json.dumps({"start": "2026-01-05",
                                            "symbols": ["AAA", "BBB"]}))
    data.mkdir()
    for sym in ("AAA", "BBB"):
        (data / f"{sym}.csv").write_text(
            "date\n2026-01-05\n2026-01-06\n2026-01-07\n2026-01-08\n")

    payload = mod._build(journal, data, tmp_path / "bars.yaml",
                         tmp_path / "ledger.jsonl", date(2026, 1, 8))
    record = next(r for r in payload["records"] if r["id"] == "agent")

    assert record["excluded"] == {"candidate": 3, "excluded": 2,
                                  "rate": pytest.approx(2 / 3),
                                  "lastPos": "2026-01-07"}


def test_excluded_rate_none_without_candidates(tmp_path):
    mod = _mod()
    d = tmp_path / "agent"
    _write_returns(d, [])
    _write_pos(d, "AAA", [("2026-01-05", 0.0, "legacy")])
    def excluded():
        return mod._excluded_rate(
            mod._record_dates(d, mod._record_stats(d), tmp_path / "data", True))

    assert excluded() is None
    _write_pos(d, "BBB", [("2026-01-05", 0.0, "ok")])
    # AAA's legacy row shares the day -> status != ok -> the day is excluded,
    # same as the scorer's st != "ok" rule.
    assert excluded() == {"candidate": 1, "excluded": 1,
                          "rate": pytest.approx(1.0), "lastPos": "2026-01-05"}
    _write_pos(d, "AAA", [("2026-01-05", 0.0, "ok")])
    assert excluded() == {"candidate": 1, "excluded": 0,
                          "rate": pytest.approx(0.0), "lastPos": "2026-01-05"}


def test_criteria_verdicts_on_synthetic(tmp_path):
    mod = _mod()
    d = tmp_path / "agent"
    _write_returns(d, [("2026-01-05", 0.01), ("2026-01-06", 0.01)])
    _write_pos(d, "AAA", [("2026-01-05", 0.0, "ok"), ("2026-01-06", 0.0, "ok")])
    spec = next(r for r in mod.RECORDS if r["id"] == "agent")
    st = mod._record_stats(d)
    shared = {("agent", "mean_reversion_real"): {"days": 0, "a": None, "b": None}}
    crit = {c["key"]: c for c in mod._criteria(spec, st, None, shared, 0, 0)}
    assert crit["days"]["ok"] is False                    # 2 < 90
    assert crit["excluded"]["ok"] is None                 # no pos-based rate -> n/a
    assert "sharedRule" not in crit                        # no shared days -> no chip


@pytest.mark.parametrize("key,expected", [
    ("maxdd", True), ("days", True), ("excluded", True),
    ("cum", False), ("sharpeCi", False), ("sharedRule", False),
    ("sharedAgent", False),
])
def test_only_three_criteria_can_lock(key, expected):
    from rhagent.bar_lock import locked

    assert locked(key, max_drawdown=-0.0311, days=89, required_days=91,
                  excluded=10, candidate=99, remaining_bdays=1) is expected


def test_lock_boundaries():
    from rhagent.bar_lock import locked

    assert not locked("maxdd", max_drawdown=0.97 - 1)
    assert not locked("days", days=89, required_days=90, remaining_bdays=1)
    assert not locked("excluded", excluded=10, candidate=100, remaining_bdays=1)


@pytest.mark.parametrize("second_net", [-0.0311, 0.02])
def test_overview_answer_uses_last_scored_date_and_cached_spy(tmp_path, second_net):
    mod = _mod()
    journal, data = tmp_path / "journal", tmp_path / "data"
    fwd = journal / "forward"
    _write_returns(fwd / "mean_reversion_real",
                   [("2026-11-18", 0.0), ("2026-11-19", second_net)])
    _write_returns(fwd / "agent",
                   [("2026-11-18", 0.0), ("2026-11-19", -0.01)])
    rule = next(r for r in mod.RECORDS if r["id"] == "mean_reversion_real")
    rule.update(judge=date(2026, 11, 25), required_days=6)
    today = date(2026, 11, 24)

    def build():
        return mod._build(journal, data, tmp_path / "bars.yaml",
                          tmp_path / "results.jsonl", today)

    d = build()
    record = next(r for r in d["records"] if r["id"] == rule["id"])
    crit = {c["key"]: c for c in record["criteria"]}
    # Two scored days plus four weekdays after November 19 can still make six,
    # though the cache and journal are several days behind the build date.
    assert not crit["days"]["locked"]
    html = mod.render(d, None)
    assert "S&amp;P 500 buy-and-hold" not in html

    data.mkdir()
    (data / "SPY.csv").write_text(
        "date,close\n2026-11-17,100\n2026-11-18,102\n2026-11-19,103\n2026-11-20,108\n")
    d = build()
    html = mod.render(d, None)
    assert "S&amp;P 500 buy-and-hold gained 3.00%" in html
    assert "AI agent lost 1.00% and the rule" in html
    assert html.index('id="page-overview"') < html.index('class="panel answer"')
    assert html.index('class="panel answer"') < html.index("Paper-trading records")
    visible, behind = html.split("<details", 1)
    for label in ("Hypothesis pipeline", "Ledger", "Activity",
                  "Excluded-day rate", "GitHub Actions"):
        assert label not in visible and label in behind.split("</details>", 1)[0]
    assert "AI agent vs Mean-reversion rule" in html
    if second_net < 0:
        assert record["locked"] and crit["maxdd"]["locked"]
        assert "The mean-reversion rule can no longer pass" in html
        assert "fell 3.11% from its peak on November 19, beyond the 3% limit" in html
        assert "Real money stays off the table." in html
        assert 'class="chip locked">CAN NO LONGER PASS' in html
        assert "can&#x27;t pass" in html
    else:
        assert not record["locked"]
        assert "No verdict yet." in html
        assert "The rule is judged on November 25 and so far it gained 2.00% after costs." in html
        rule_card = html.split('<div class="rec">')[1]
        assert "AWAITING JUDGMENT" in rule_card and "CAN NO LONGER PASS" not in rule_card
        assert "on track" in html and "behind" in html


def test_market_summary_appears_in_answer_only_when_locked(tmp_path):
    mod = _mod()
    journal = tmp_path / "journal"
    ctx = journal / "forward" / "agent_ctx"
    _write_returns(ctx, [("2026-11-18", 0.0), ("2026-11-19", 0.0)])
    _write_pos(ctx, "AAA", [("2026-11-18", 0.0, "ok"), ("2026-11-19", 0.0, "ok"),
                           ("2026-11-20", 0.0, "failed")])
    spec = next(r for r in mod.RECORDS if r["id"] == "agent_ctx")
    spec.update(judge=date(2026, 12, 2), required_days=12)

    def build():
        return mod._build(journal, tmp_path / "data", tmp_path / "bars.yaml",
                          tmp_path / "ledger.jsonl", date(2026, 11, 30))

    # Two scored days, the recoverable failure and eight weekdays cannot reach 12.
    d = build()
    record = next(r for r in d["records"] if r["id"] == "agent_ctx")
    assert {c["key"] for c in record["criteria"] if c["locked"]} == {"days"}
    assert "The AI agent with market summary can no longer pass." in d["answer"]
    # A legacy row never heals, so by December 1 its 1 / 10 exclusion locks.
    _write_pos(ctx, "AAA", [("2026-11-18", 0.0, "ok"), ("2026-11-19", 0.0, "ok"),
                           ("2026-11-20", 0.0, "legacy")])
    spec.update(judge=date(2026, 12, 1), required_days=9)
    d = build()
    record = next(r for r in d["records"] if r["id"] == "agent_ctx")
    assert {c["key"] for c in record["criteria"] if c["locked"]} == {"excluded"}
    spec["judge"] = date(2026, 12, 2)
    assert "market summary" not in build()["answer"]


@pytest.mark.parametrize("has_returns", [True, False])
def test_agent_lock_appears_in_overview_answer(tmp_path, has_returns):
    mod = _mod()
    journal = tmp_path / "journal"
    agent_dir = journal / "forward" / "agent"
    _write_returns(agent_dir, [("2026-11-30", 0.0)] if has_returns else [])
    if not has_returns:
        _write_pos(agent_dir, "AAA", [("2026-11-30", 0.0, "legacy")])
        (agent_dir / "run.json").write_text(json.dumps({"start": "2026-11-30"}))
    spec = next(r for r in mod.RECORDS if r["id"] == "agent")
    spec.update(judge=date(2026, 12, 2), required_days=4)

    d = mod._build(journal, tmp_path / "data", tmp_path / "bars.yaml",
                   tmp_path / "ledger.jsonl", date(2026, 11, 30))

    agent = next(r for r in d["records"] if r["id"] == "agent")
    assert agent["locked"]
    assert "The AI agent can no longer pass." in d["answer"]


# ---------------------------------------------------------------------------
# robustness: never raises on empty/missing inputs
# ---------------------------------------------------------------------------

def test_builds_on_empty_journal_missing_bars_and_data(tmp_path):
    mod = _mod()
    out = tmp_path / "site" / "index.html"
    assert mod.main([
        "--journal-dir", str(tmp_path / "empty-journal"),
        "--data-dir", str(tmp_path / "no-such-data"),
        "--bars-yaml", str(tmp_path / "no-bars.yaml"),
        "--experiments", str(tmp_path / "no-results.jsonl"),
        "--out", str(out)]) == 0
    html = out.read_text()
    assert "PUBLIC · PAPER ONLY" in html
    assert "Paper-trading records" in html and "Hypothesis pipeline" in html


def test_bars_yaml_missing_and_malformed(tmp_path):
    mod = _mod()
    assert mod._load_bars_yaml(tmp_path / "none.yaml") == []
    bad = tmp_path / "bad.yaml"
    bad.write_text("entries: [unclosed")
    assert mod._load_bars_yaml(bad) == []
    good = tmp_path / "good.yaml"
    good.write_text("entries:\n  - id: x\n    stage: spec\n    spec: nope/missing.md\n")
    entries = mod._load_bars_yaml(good)
    assert entries[0]["id"] == "x" and entries[0]["stage"] == "spec"


def test_pipeline_renders_missing_spec_path(tmp_path):
    mod = _mod()
    bars = tmp_path / "bars.yaml"
    bars.write_text("entries:\n  - id: ghost\n    stage: spec\n"
                    "    spec: docs/does/not/exist.md\n")
    journal = tmp_path / "journal"
    out = tmp_path / "o.html"
    assert mod.main(["--journal-dir", str(journal),
                     "--data-dir", str(tmp_path / "d"),
                     "--bars-yaml", str(bars),
                     "--experiments", str(tmp_path / "e.jsonl"),
                     "--out", str(out)]) == 0
    html = out.read_text()
    assert "ghost" in html and "not in this checkout" in html


# ---------------------------------------------------------------------------
# ticket side derivation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("f,t,side", [
    (0.0, 1.0, "BUY"), (0.0, -1.0, "SHORT"),
    (1.0, 0.0, "SELL"), (-1.0, 0.0, "COVER"),
    (1.0, -1.0, "REVERSE"), (-1.0, 1.0, "REVERSE"),
    (1.0, 0.5, "ADJUST"),
])
def test_ticket_side(f, t, side):
    mod = _mod()
    assert mod._ticket_side(f, t) == side


def _bars_fixture(tmp_path: Path):
    """4 sessions; returns (journal, data_dir) with AAA.csv populated."""
    journal = tmp_path / "journal"
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    pd.DataFrame({
        "date": ["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"],
        "open": [10.0, 11.0, 12.0, 13.0],
        "close": [10.5, 11.5, 12.5, 13.5],
    }).to_csv(data / "AAA.csv", index=False)
    return journal, data


def test_decision_tickets_finalize_at_exit(tmp_path):
    """Regression: an entry ticket stops accruing once the position closes.
    BUY decided 01-06 fills 01-07 open 12.0; SELL decided 01-07 fills 01-08
    open 13.0. Both legs realize (13/12 - 1) - 2*7bp = +8.19% over the single
    session 01-07 -- NOT the +11.76% an unrealized mark at the 13.5 close
    would show, and not '3 sessions held'."""
    mod = _mod()
    journal, data = _bars_fixture(tmp_path)
    fwd = journal / "forward" / "agent"
    _write_returns(fwd, [(f"2026-01-0{n}", 0.0) for n in (5, 6, 7, 8)])
    _write_pos(fwd, "AAA", [
        ("2026-01-05", 0.0, "ok"), ("2026-01-06", 1.0, "ok"),
        ("2026-01-07", 0.0, "ok"),
    ])
    (fwd / "decisions.jsonl").write_text(
        json.dumps({"date": "2026-01-06", "symbol": "AAA", "target": 1.0,
                    "reason": "enter", "status": "ok"}) + "\n" +
        json.dumps({"date": "2026-01-07", "symbol": "AAA", "target": 0.0,
                    "reason": "exit", "status": "ok"}) + "\n")
    tickets = mod._decision_tickets(journal, data)
    assert [t["side"] for t in tickets] == ["SELL", "BUY"]   # newest first
    sell, buy = tickets[0], tickets[1]
    realized = (13.0 / 12.0 - 1) - 2 * 7 / 1e4
    for t in (sell, buy):
        assert t["net"] == pytest.approx(realized)
        assert t["held"] == 1
        assert t["mark"] == pytest.approx(13.5)      # latest close still shown
    assert buy["fill"] == pytest.approx(12.0) and buy["fillDate"] == "2026-01-07"
    assert sell["fill"] == pytest.approx(13.0) and sell["fillDate"] == "2026-01-08"
    assert buy["net"] != pytest.approx(13.5 / 12.0 - 1 - 7 / 1e4)  # not unrealized
    assert sell["reason"] == "exit" and buy["reason"] == "enter"
    assert buy["attempts"] == 1 and buy["notScored"] is False


def test_decision_tickets_reverse_emits_two_legs(tmp_path):
    mod = _mod()
    journal, data = _bars_fixture(tmp_path)
    fwd = journal / "forward" / "agent"
    _write_returns(fwd, [(f"2026-01-0{n}", 0.0) for n in (5, 6, 7, 8)])
    _write_pos(fwd, "AAA", [
        ("2026-01-05", 0.0, "ok"), ("2026-01-06", 1.0, "ok"),
        ("2026-01-07", -1.0, "ok"),
    ])
    tickets = mod._decision_tickets(journal, data)
    # the 01-07 flip emits SELL (close the +1 leg) and SHORT (open -1); the
    # 01-06 BUY is finalized by the flip's closing leg.
    by_date = {}
    for t in tickets:
        by_date.setdefault(t["date"], []).append(t["side"])
    assert sorted(by_date["2026-01-07"]) == ["SELL", "SHORT"]
    assert by_date["2026-01-06"] == ["BUY"]
    sell = next(t for t in tickets
                if t["date"] == "2026-01-07" and t["side"] == "SELL")
    short = next(t for t in tickets
                 if t["date"] == "2026-01-07" and t["side"] == "SHORT")
    # SELL realized at the 01-08 open; SHORT is still open -> unrealized vs
    # the latest close, provisional.
    assert sell["net"] == pytest.approx((13.0 / 12.0 - 1) - 2 * 7 / 1e4)
    assert short["net"] == pytest.approx(-1 * (13.5 / 13.0 - 1) - 7 / 1e4)


def test_decision_tickets_blank_pos_and_missing_prices(tmp_path):
    """Regression: a blank pos cell must not overwrite the prior target (no
    phantom ADJUST pair), and missing prices yield '—', never nan."""
    mod = _mod()
    journal, data = _bars_fixture(tmp_path)
    fwd = journal / "forward" / "agent"
    _write_returns(fwd, [(f"2026-01-0{n}", 0.0) for n in (5, 6, 7, 8)])
    _write_pos(fwd, "AAA", [
        ("2026-01-05", 0.0, "ok"), ("2026-01-06", None, "ok"),   # blank pos
        ("2026-01-07", -1.0, "ok"),
        ("2026-01-08", 0.0, "ok"),
    ])
    tickets = mod._decision_tickets(journal, data)
    # one SHORT (flat -> -1) and one COVER (-1 -> flat); the blank row produced
    # no ADJUST tickets.
    assert [t["side"] for t in tickets] == ["COVER", "SHORT"]
    short = tickets[1]
    assert short["move"] == "flat → -1"
    # SHORT decided 01-07 fills 01-08 open 13.0, closed by the 01-08 decision
    # whose next open does not exist -> exit unpriced -> net '—', not nan.
    assert short["net"] is None and tickets[0]["net"] is None


def test_decision_tickets_legacy_prior_and_blank_status(tmp_path):
    """Regression: legacy rows still record the prior target. +1 with a blank
    status followed by 0,ok is a SELL (entry price unknown -> net '—'), not a
    phantom ADJUST pair from flat."""
    mod = _mod()
    journal, data = _bars_fixture(tmp_path)
    fwd = journal / "forward" / "agent"
    _write_returns(fwd, [(f"2026-01-0{n}", 0.0) for n in (5, 6, 7, 8)])
    # blank status on the +1 row -> treated as legacy, but pos still counts.
    _write_pos(fwd, "AAA", [
        ("2026-01-05", 1.0, ""), ("2026-01-06", 0.0, "ok"),
    ])
    tickets = mod._decision_tickets(journal, data)
    assert len(tickets) == 1
    t = tickets[0]
    assert t["side"] == "SELL" and t["move"] == "+1 → flat"
    assert t["net"] is None and t["held"] is None   # entry price unknown


def test_decision_tickets_mark_and_not_scored(tmp_path):
    """Regression: a decision on the newest cached date still shows that
    date's close as the mark, and an empty returns.csv means NOT SCORED."""
    mod = _mod()
    journal, data = _bars_fixture(tmp_path)
    fwd = journal / "forward" / "agent"
    _write_returns(fwd, [])                          # nothing scored yet
    _write_pos(fwd, "AAA", [("2026-01-08", 1.0, "ok")])
    tickets = mod._decision_tickets(journal, data)
    assert len(tickets) == 1
    t = tickets[0]
    assert t["side"] == "BUY" and t["mark"] == pytest.approx(13.5)
    assert t["fill"] is None                          # no next session open
    assert t["net"] is None
    assert t["notScored"] is True


def test_decision_index_latest_row_wins_as_unit(tmp_path):
    """Regression: a retry's ok row with reason:null must not inherit the
    failed attempt's reason; attempts still counts both rows."""
    mod = _mod()
    fwd = tmp_path / "agent"
    fwd.mkdir()
    (fwd / "decisions.jsonl").write_text(
        json.dumps({"date": "2026-01-06", "symbol": "AAA", "target": 1.0,
                    "reason": "boom", "status": "failed"}) + "\n" +
        json.dumps({"date": "2026-01-06", "symbol": "AAA", "target": 1.0,
                    "reason": None, "status": "ok"}) + "\n")
    idx = mod._decision_index(fwd)
    row = idx[("2026-01-06", "AAA")]
    assert row["status"] == "ok" and row["reason"] is None
    assert row["attempts"] == 2


def test_rows_jsonl_skips_non_dict(tmp_path):
    mod = _mod()
    p = tmp_path / "x.jsonl"
    p.write_text('{"a": 1}\nnull\n[1, 2]\n"str"\n{"b": 2}\nnot json\n')
    assert mod._rows_jsonl(p) == [{"a": 1}, {"b": 2}]


def test_ledger_skips_null_rows(tmp_path):
    mod = _mod()
    p = tmp_path / "results.jsonl"
    p.write_text(
        json.dumps({"sharpe_ci_lo": 1.0}) + "\nnull\n" +
        json.dumps({"sharpe_ci_lo": -1.0}) + "\n")
    led = mod._ledger(p)
    assert led["runs"] == 2 and led["ciPositive"] == 1


def test_blank_net_rows_not_counted(tmp_path):
    """Regression: dated rows with an empty/nonfinite net are dropped before
    any statistic -- they must not inflate the scored-day count."""
    mod = _mod()
    d = tmp_path / "rec"
    d.mkdir()
    (d / "returns.csv").write_text(
        "date,net\n2026-01-05,0.1\n2026-01-06,\n2026-01-07,-0.05\n"
        "2026-01-08,abc\n2026-01-09,nan\n")
    st = mod._record_stats(d)
    assert st["days"] == 2
    assert st["totalReturn"] == pytest.approx(1.1 * 0.95 - 1)
    assert st["maxDrawdown"] is not None


def test_criteria_float_tolerance(tmp_path):
    """Regression: exact-boundary verdicts must not flip on float ulp error.
    cum = -3.00% is >= -3%; equal shared-day returns are inclusive for
    mean_reversion_real but strict for the agent_ctx-vs-agent rule."""
    mod = _mod()
    spec = next(r for r in mod.RECORDS if r["id"] == "mean_reversion_real")
    d = tmp_path / "rec"
    _write_returns(d, [("2026-01-05", 0.0), ("2026-01-06", -0.03)])
    st = mod._record_stats(d)
    crit = {c["key"]: c for c in mod._criteria(spec, st, None, {}, 0, 0)}
    assert crit["cum"]["ok"] is False          # 0 * 0.97 - 1 = -3% < 0
    assert crit["maxdd"]["ok"] is True         # exactly -3% passes >= -3%

    agent_spec = next(r for r in mod.RECORDS if r["id"] == "agent_ctx")
    st2 = dict(st)
    shared = {
        ("agent_ctx", "mean_reversion_real"): {"days": 2, "a": 0.21, "b": 0.21},
        ("agent_ctx", "agent"): {"days": 2, "a": 0.21, "b": 0.21},
    }
    crit2 = {c["key"]: c for c in mod._criteria(agent_spec, st2, None, shared, 0, 0)}
    assert crit2["sharedRule"]["ok"] is True    # a >= b inclusive
    assert crit2["sharedAgent"]["ok"] is False  # a > b strict: tie fails


def test_bars_yaml_nonstring_spec_does_not_crash(tmp_path):
    """Regression: spec must be a nonempty string; a YAML list renders as an
    unknown spec instead of crashing the public build."""
    mod = _mod()
    bars = tmp_path / "bars.yaml"
    bars.write_text("entries:\n  - id: badspec\n    stage: spec\n"
                    "    spec: [docs/a.md, docs/b.md]\n")
    entries = mod._load_bars_yaml(bars)
    assert entries[0]["spec"] == "(invalid spec value)"
    out = tmp_path / "o.html"
    assert mod.main(["--journal-dir", str(tmp_path / "j"),
                     "--data-dir", str(tmp_path / "d"),
                     "--bars-yaml", str(bars),
                     "--experiments", str(tmp_path / "e.jsonl"),
                     "--out", str(out)]) == 0
    html = out.read_text()
    assert "badspec" in html and "not in this checkout" in html


def test_pipeline_spec_paths_wrap(tmp_path):
    """Visual regression: long spec paths get overflow-wrap + a title attr."""
    mod = _mod()
    bars = tmp_path / "bars.yaml"
    bars.write_text("entries:\n  - id: longspec\n    stage: spec\n"
                    "    spec: docs/" + "x" * 120 + "/missing.md\n")
    out = tmp_path / "o.html"
    assert mod.main(["--journal-dir", str(tmp_path / "j"),
                     "--data-dir", str(tmp_path / "d"),
                     "--bars-yaml", str(bars),
                     "--experiments", str(tmp_path / "e.jsonl"),
                     "--out", str(out)]) == 0
    html = out.read_text()
    assert "overflow-wrap:anywhere" in html
    assert f'title="docs/{"x" * 120}/missing.md"' in html


def test_actions_url_uses_current_repo():
    mod = _mod()
    assert "agentic-paper-trading/actions" in mod._ACTIONS_URL
    assert "papertrading-model" not in mod._ACTIONS_URL


def test_order_tickets_status_and_reason(tmp_path):
    mod = _mod()
    journal = tmp_path / "journal"
    journal.mkdir()
    (journal / "paper_orders.jsonl").write_text(
        json.dumps({"event": "order_placed", "symbol": "AAA", "side": "buy",
                    "notional_usd": 250.0, "status": "filled",
                    "ts": "2026-01-05T10:00:00+00:00"}) + "\n" +
        json.dumps({"event": "order_rejected", "symbol": "BBB", "side": "buy",
                    "notional_usd": 250.0, "reason": "cap",
                    "ts": "2026-01-06T10:00:00+00:00"}) + "\n")
    orders = mod._order_tickets(journal)
    assert [o["status"] for o in orders] == ["REJECTED", "FILLED"]
    assert orders[0]["reason"] == "cap" and orders[1]["sym"] == "AAA"
    assert mod._order_tickets(tmp_path / "missing") == []


# ---------------------------------------------------------------------------
# fill_mode: run.json decides next-open vs decision-date close
# ---------------------------------------------------------------------------

def _close_mode_fixture(tmp_path: Path):
    """journal/data with AAA bars and a run.json fill_mode=close record."""
    journal, data = _bars_fixture(tmp_path)
    fwd = journal / "forward" / "agent"
    fwd.mkdir(parents=True, exist_ok=True)
    (fwd / "run.json").write_text(json.dumps(
        {"cost_bps": 1, "fill_mode": "close"}))
    _write_returns(fwd, [(f"2026-01-0{n}", 0.0) for n in (5, 6, 7, 8)])
    return journal, data, fwd


def test_close_mode_entry_fills_at_decision_close(tmp_path):
    """fill_mode=close: BUY decided 01-06 fills at that day's close (11.5),
    not the next open (12.0)."""
    mod = _mod()
    journal, data, fwd = _close_mode_fixture(tmp_path)
    _write_pos(fwd, "AAA", [
        ("2026-01-05", 0.0, "ok"), ("2026-01-06", 1.0, "ok"),
    ])
    tickets = mod._decision_tickets(journal, data)
    assert len(tickets) == 1
    t = tickets[0]
    assert t["side"] == "BUY" and t["basis"] == "close" and t["costBps"] == 1
    assert t["fill"] == pytest.approx(11.5) and t["fillDate"] == "2026-01-06"
    assert t["mark"] == pytest.approx(13.5)
    assert t["net"] == pytest.approx(13.5 / 11.5 - 1 - 1 / 1e4)
    assert t["held"] == 3                        # 01-06,07,08 still open


def test_close_mode_exit_fills_at_exit_decision_close(tmp_path):
    """fill_mode=close: the exit decided 01-07 fills at 01-07's close (12.5);
    both legs realize (12.5/11.5 - 1) - 2bp over the 01-06 session."""
    mod = _mod()
    journal, data, fwd = _close_mode_fixture(tmp_path)
    _write_pos(fwd, "AAA", [
        ("2026-01-05", 0.0, "ok"), ("2026-01-06", 1.0, "ok"),
        ("2026-01-07", 0.0, "ok"),
    ])
    tickets = mod._decision_tickets(journal, data)
    assert [t["side"] for t in tickets] == ["SELL", "BUY"]
    sell, buy = tickets
    realized = (12.5 / 11.5 - 1) - 2 / 1e4
    for t in (sell, buy):
        assert t["net"] == pytest.approx(realized)
        assert t["held"] == 1
        assert t["basis"] == "close"
    assert sell["fill"] == pytest.approx(12.5)
    assert sell["fillDate"] == "2026-01-07"       # exit decision's own close
    assert buy["fill"] == pytest.approx(11.5)
    assert buy["fillDate"] == "2026-01-06"


def test_missing_run_json_defaults_to_next_open(tmp_path):
    """No run.json -> next_open fill at the next session's open, 7 bp cost."""
    mod = _mod()
    journal, data = _bars_fixture(tmp_path)
    fwd = journal / "forward" / "agent"
    _write_returns(fwd, [(f"2026-01-0{n}", 0.0) for n in (5, 6, 7, 8)])
    _write_pos(fwd, "AAA", [
        ("2026-01-05", 0.0, "ok"), ("2026-01-06", 1.0, "ok"),
    ])
    tickets = mod._decision_tickets(journal, data)
    t = tickets[0]
    assert t["side"] == "BUY" and t["basis"] == "next open"
    assert t["costBps"] == pytest.approx(7.0)
    assert t["fill"] == pytest.approx(12.0) and t["fillDate"] == "2026-01-07"
