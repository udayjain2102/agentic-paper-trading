import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import duckdb
import numpy as np
import pytest

import data
import evaluate
import portfolios
import train


@pytest.fixture
def cpu(monkeypatch):
    import torch
    torch.set_num_threads(1)
    monkeypatch.setattr(train, "_device", lambda: torch.device("cpu"))


def make_bars(days=420, symbols=130, start="2020-01-01", drifts=None, stop=None):
    dates = np.arange(np.datetime64(start), np.datetime64(start) + np.timedelta64(days, "D"),
                      dtype="datetime64[D]")
    syms = np.array([f"S{i:03d}" for i in range(symbols)])
    t = np.arange(days, dtype=np.float64)[:, None]
    if drifts is None:
        drifts = np.random.default_rng(7).uniform(-0.001, 0.003, symbols)
    drifts = np.asarray(drifts, dtype=np.float64)
    close = (100.0 * (1.0 + drifts[None, :]) ** t).astype(np.float32)
    open_ = np.empty_like(close)
    open_[0] = close[0]
    open_[1:] = close[:-1]
    high = close.copy()
    low = close.copy()
    volume = np.full((days, symbols), 1e6, dtype=np.float32)
    if stop is not None:
        si, day = stop
        for a in (open_, high, low, close, volume):
            a[day + 1:, si] = np.nan
    return {"dates": dates, "symbols": syms, "open": open_, "high": high,
            "low": low, "close": close, "volume": volume}


def planted_bars(days=420, symbols=130, start="2020-01-01", effect=1.0, seed=11):
    rng = np.random.default_rng(seed)
    dates = np.arange(np.datetime64(start), np.datetime64(start) + np.timedelta64(days, "D"),
                      dtype="datetime64[D]")
    syms = np.array([f"S{i:03d}" for i in range(symbols)])
    closes = np.empty((days, symbols), dtype=np.float64)
    closes[0] = 100.0
    for d in range(1, days):
        r = rng.normal(0.0, 0.02, symbols)
        if effect != 0.0:
            for u in range(max(5, d - 5), d):
                past5 = closes[u] / closes[u - 5] - 1.0
                r = r - 0.15 * effect * (past5 - past5.mean()) / 5.0
        closes[d] = closes[d - 1] * np.exp(r)
    close = closes.astype(np.float32)
    open_ = np.empty_like(close)
    open_[0] = close[0]
    open_[1:] = close[:-1]
    high = (np.maximum(open_, close) * 1.001).astype(np.float32)
    low = (np.minimum(open_, close) * 0.999).astype(np.float32)
    volume = np.full((days, symbols), 1e6, dtype=np.float32)
    return {"dates": dates, "symbols": syms, "open": open_, "high": high,
            "low": low, "close": close, "volume": volume}


@pytest.fixture(scope="module")
def panel():
    return data.build(make_bars())


@pytest.fixture(scope="module")
def planted_panel():
    return data.build(planted_bars(effect=1.0))


@pytest.fixture(scope="module")
def noise_panel():
    return data.build(planted_bars(effect=0.0))


def test_features_and_eligibility_are_causal(panel):
    bars = make_bars()
    t = 300
    trunc = {k: v[:t + 1].copy() for k, v in bars.items()}
    p_trunc = data.build(trunc)
    np.testing.assert_allclose(panel.seq[:, :t + 1, :], p_trunc.seq[:, :t + 1, :], equal_nan=True)
    np.testing.assert_allclose(panel.slow[:, :t + 1, :], p_trunc.slow[:, :t + 1, :], equal_nan=True)
    np.testing.assert_array_equal(panel.eligible[:t + 1], p_trunc.eligible)

    shock = {k: v.copy() for k, v in bars.items()}
    factor = 1.0 + 0.03 * np.sin(np.arange(len(panel.dates))[:, None] * 0.9)
    for key in ("open", "high", "low", "close"):
        shock[key][t + 1:] *= factor[t + 1:]
    shock["volume"][t + 1:] *= 1.7
    p_shock = data.build(shock)
    np.testing.assert_allclose(panel.seq[:, :t + 1, :], p_shock.seq[:, :t + 1, :], equal_nan=True)
    np.testing.assert_allclose(panel.slow[:, :t + 1, :], p_shock.slow[:, :t + 1, :], equal_nan=True)
    np.testing.assert_array_equal(panel.eligible[:t + 1], p_shock.eligible[:t + 1])


def test_fwd_target_alignment_and_stuck_name():
    bars = make_bars(days=300, symbols=4, drifts=[-0.002, 0.0, 0.001, 0.004], stop=(3, 265))
    p = data.build(bars)
    t = 260
    assert p.fwd[t, 0] == pytest.approx(bars["open"][266, 0] / bars["open"][261, 0] - 1)
    assert not p.stuck[t, 0]
    assert np.isnan(bars["open"][266, 3])
    assert p.stuck[t, 3]
    assert p.fwd[t, 3] == pytest.approx(bars["close"][265, 3] / bars["open"][261, 3] - 1)

    cand = np.flatnonzero(p.eligible[t] & np.isfinite(p.fwd[t]))
    assert len(cand) == 4
    vals = p.fwd[t, cand]
    order = np.argsort(vals, kind="stable")
    expected_vals = np.array([j / 3 - 0.5 for j in range(4)])
    expected = np.full(4, np.nan)
    expected[cand[order]] = expected_vals
    np.testing.assert_allclose(p.target[t], expected, atol=1e-6)


def test_resolved_never_returns_unresolved(panel):
    now = 350
    days = train.resolved(panel, now)
    assert days[-1] + 1 + data.HORIZON == now
    groups = train._test_groups(panel, "2020-12-31", "2021-01-01")
    assert [start for start, _ in groups] == [365, 366]
    np.testing.assert_array_equal(train._recent_resolved(panel, 365, 1), np.arange(274, 360))


def test_walk_forward_ignores_data_after_scored_quarter(cpu, panel):
    first, last = panel.dates[300], panel.dates[340]
    kw = dict(mode="learn", seeds=[0], first_test=first, last_test=last,
              epochs=1, max_names=64, stride=4)
    s1 = train.walk_forward(panel, **kw)
    bars = make_bars()
    shock = {k: v.copy() for k, v in bars.items()}
    factor = 1.0 + 0.03 * np.sin(np.arange(len(panel.dates))[:, None] * 0.9)
    for key in ("open", "high", "low", "close"):
        shock[key][341:] *= factor[341:]
    shock["volume"][341:] *= 1.7
    p2 = data.build(shock)
    s2 = train.walk_forward(p2, **kw)
    idx = np.flatnonzero((panel.dates >= first) & (panel.dates <= last))
    np.testing.assert_allclose(s1[idx], s2[idx], rtol=0, atol=0)


def test_sql_truncation_and_date_refusal(tmp_path):
    path = tmp_path / "bars.parquet"
    lit = str(path).replace("'", "''")
    con = duckdb.connect()
    con.execute(f"""
        COPY (
            SELECT 'S' || i::VARCHAR AS symbol,
                   (DATE '2020-01-01' + j::INTEGER)::VARCHAR AS report_date,
                   10.0::DECIMAL(10,2) AS open, 10.0::DECIMAL(10,2) AS high,
                   10.0::DECIMAL(10,2) AS low, 10.0::DECIMAL(10,2) AS close,
                   CASE WHEN i >= 99 AND j < 25 THEN 1 ELSE 1000000 END AS volume
            FROM range(0, 101) t(i), range(0, 50) t(j)
        ) TO '{lit}' (FORMAT PARQUET)
    """)
    con.close()
    bars = data.load_bars(path, end="2020-01-25")
    full = data.load_bars(path)
    assert len(bars["symbols"]) == 99 and len(full["symbols"]) == 101
    np.testing.assert_array_equal(bars["dates"], full["dates"][:25])
    np.testing.assert_array_equal(bars["close"], full["close"][:25, :99])
    assert bool((bars["dates"] <= np.datetime64("2020-01-25")).all())
    assert bars["dates"].max() == np.datetime64("2020-01-25")
    with pytest.raises(ValueError):
        data.load_bars(path, end="2025-01-01")


def test_cli_refuses_exam_dates(panel):
    with pytest.raises(ValueError):
        train.main(["--modes", "ridge", "--seeds", "1", "--first-test", "2025-01-01",
                    "--last-test", "2025-01-02"])
    with pytest.raises(ValueError):
        train.walk_forward(panel, mode="ridge", seeds=[0], first_test="2024-01-01",
                           last_test="2025-01-01")


def test_ic_loss_perfect_score():
    import torch
    import net
    score = torch.tensor([1.0, 2.0, 3.0])
    target = torch.tensor([-0.5, 0.0, 0.5])
    assert float(net.ic_loss(score, target)) == pytest.approx(-1.0)


def test_planted_signal_learned_and_shuffled_flat(cpu, planted_panel, noise_panel):
    first, last = planted_panel.dates[340], planted_panel.dates[413]
    kw = dict(seeds=[0], epochs=3, max_names=128, first_test=first, last_test=last)
    scores = train.walk_forward(planted_panel, mode="learn", **kw)
    _, ic = evaluate.weekly_ic(scores, planted_panel, first_test=first, last_test=last)
    assert len(ic) >= 8
    assert ic.mean() > 0.05

    seed_means = []
    for seed in range(8):
        scores = train.walk_forward(planted_panel, mode="shuffled", seeds=[seed],
                                    epochs=1, max_names=64, stride=2,
                                    first_test=first, last_test=last)
        _, ic = evaluate.weekly_ic(scores, planted_panel, first_test=first, last_test=last)
        assert len(ic) >= 8
        seed_means.append(float(ic.mean()))
    seed_means = np.array(seed_means)
    mean = float(seed_means.mean())
    se = float(seed_means.std(ddof=1) / np.sqrt(len(seed_means)))
    assert abs(mean) <= 3 * se
    assert not (np.all(seed_means > 0) or np.all(seed_means < 0))

    kw = dict(seeds=[0], epochs=2, max_names=128, first_test=first, last_test=last)
    for mode in ("learn", "shuffled"):
        scores = train.walk_forward(noise_panel, mode=mode, **kw)
        _, ic = evaluate.weekly_ic(scores, noise_panel, first_test=first, last_test=last)
        assert len(ic) > 1
        mean = float(ic.mean())
        se = float(ic.std(ddof=1) / np.sqrt(len(ic)))
        assert abs(mean) <= 4 * se


def test_frozen_matches_first_quarter_then_diverges(cpu, panel):
    kw = dict(seeds=[0], epochs=3, max_names=128, init_cache={})
    first, last = panel.dates[300], panel.dates[413]
    s_learn = train.walk_forward(panel, mode="learn", first_test=first, last_test=last, **kw)
    s_frozen = train.walk_forward(panel, mode="frozen", first_test=first, last_test=last, **kw)
    groups = train._test_groups(panel, first, last)
    first_days = groups[0][1]
    later = np.concatenate([g[1] for g in groups[1:]])
    np.testing.assert_allclose(s_learn[first_days], s_frozen[first_days], rtol=0, atol=0)
    assert not np.allclose(s_learn[later], s_frozen[later])


def _tiny_panel():
    d, s = 12, 4
    dates = np.arange(np.datetime64("2020-01-01"),
                      np.datetime64("2020-01-01") + np.timedelta64(d, "D"), dtype="datetime64[D]")
    fwd = np.full((d, s), np.nan, dtype=np.float32)
    fwd[0] = [np.nan, 0.05, 0.01, 0.0]
    fwd[5] = [0.02, 0.08, 0.06, 0.0]
    return data.Panel(dates=dates, symbols=np.array(["a", "b", "c", "d"]),
                      seq=np.zeros((5, d, s), np.float32), slow=np.zeros((5, d, s), np.float32),
                      eligible=np.ones((d, s), bool), target=np.zeros((d, s), np.float32),
                      fwd=fwd, stuck=np.zeros((d, s), bool))


def _wide_panel(days=12, symbols=30):
    d, s = days, symbols
    dates = np.arange(np.datetime64("2020-01-01"),
                      np.datetime64("2020-01-01") + np.timedelta64(d, "D"), dtype="datetime64[D]")
    fwd = np.zeros((d, s), dtype=np.float32)
    fwd[5] = 0.01
    return data.Panel(dates=dates, symbols=np.array([f"S{i:03d}" for i in range(s)]),
                      seq=np.zeros((5, d, s), np.float32), slow=np.zeros((5, d, s), np.float32),
                      eligible=np.ones((d, s), bool), target=np.zeros((d, s), np.float32),
                      fwd=fwd, stuck=np.zeros((d, s), bool))


def test_top_k_cost_and_turnover_by_hand():
    p = _tiny_panel()
    scores = np.full((12, 4), np.nan, dtype=np.float32)
    scores[:10] = 0.0
    scores[0] = [3, 2, 1, 0]
    scores[5] = [1, 3, 2, 0]
    res = evaluate.top_k(scores, p, k=2, cost_bps=10)
    # Half in cash, half in B. B drifts to 0.525 / 1.025 before buying C.
    trade = 0.525 / 1.025 - 0.5 + 0.5
    net = [0.025 - 0.0005, 0.07 - 0.001 * (trade + 1.07)]
    np.testing.assert_allclose(res["net"], net, atol=1e-7)
    np.testing.assert_allclose(res["universe"], [0.015, 0.04], atol=1e-7)
    np.testing.assert_allclose(res["turnover"], [0.5, trade + 1])
    p.stuck[0, 1] = True
    loss = evaluate.top_k(scores, p, k=2, stuck_loss=True)
    assert loss["stuck_picks"] == 1
    np.testing.assert_allclose(loss["net"], [-0.5005, 0.07 - 0.00207])
    np.testing.assert_allclose(loss["turnover"], [0.5, 2])


def test_top_k_choose_none_matches_default():
    p = _tiny_panel()
    scores = np.full((12, 4), np.nan, dtype=np.float32)
    scores[:10] = 0.0
    scores[0] = [3, 2, 1, 0]
    scores[5] = [1, 3, 2, 0]
    default = evaluate.top_k(scores, p, k=2, cost_bps=10)
    explicit = evaluate.top_k(scores, p, k=2, cost_bps=10, choose=None)
    np.testing.assert_array_equal(default["dates"], explicit["dates"])
    for key in ("net", "universe", "excess", "turnover"):
        np.testing.assert_array_equal(default[key], explicit[key])
    assert default["stuck_picks"] == explicit["stuck_picks"]
    assert default["summary"] == explicit["summary"]


def test_choose_b7_buffer_keeps_rank60_sells_rank61():
    scores_t = -np.arange(70, dtype=np.float32)
    cand = np.arange(70)
    held = np.array(list(range(18)) + [59, 60], dtype=np.intp)
    picks = portfolios.choose_b7(scores_t, cand, held)
    assert len(picks) == 20
    assert set(picks.tolist()) == set(range(19)) | {59}


def test_choose_b7_sells_ineligible_held():
    scores_t = -np.arange(5, dtype=np.float32)
    cand = np.array([0, 1, 2, 3], dtype=np.intp)
    held = np.array([4, 0], dtype=np.intp)
    picks = portfolios.choose_b7(scores_t, cand, held)
    assert 4 not in picks and 0 in picks


def test_b8_decile_size_and_equal_weights():
    p = _wide_panel(symbols=30)
    scores = np.full((12, 30), np.nan, dtype=np.float32)
    scores[0] = scores[5] = -np.arange(30, dtype=np.float32)
    p.fwd[0, :3] = [0.03, 0.02, 0.01]
    picks = portfolios.choose_b8(scores[0], np.arange(30), np.array([], dtype=np.intp))
    assert picks.tolist() == [0, 1, 2]
    res = evaluate.top_k(scores, p, choose=portfolios.choose_b8, cost_bps=10)
    assert res["net"][0] == pytest.approx(0.019)
    assert res["universe"][0] == pytest.approx(0.002)


def test_smooth_scores_window_today_and_causality():
    scores = np.array([
        [np.nan, np.nan, np.nan],
        [1.0, 10.0, np.nan],
        [2.0, np.nan, 30.0],
        [3.0, 30.0, np.nan],
        [4.0, 40.0, np.nan],
        [5.0, 50.0, np.nan],
        [100.0, 100.0, 100.0],
        [200.0, 200.0, 200.0],
    ], dtype=np.float32)
    sm = portfolios.smooth_scores(scores)
    assert sm[5, 0] == pytest.approx(3.0)
    assert sm[5, 1] == pytest.approx(32.5)
    assert np.isnan(sm[5, 2])
    changed = scores.copy()
    changed[6:] *= 10
    sm2 = portfolios.smooth_scores(changed)
    np.testing.assert_allclose(sm2[:6], sm[:6], equal_nan=True)


def test_stuck_name_still_counts_as_held_next_time():
    p = _tiny_panel()
    p.stuck[0, 1] = True
    seen = []

    def choose(scores_t, cand, held):
        seen.append(held.tolist())
        return np.array([1, 2])

    evaluate.top_k(np.zeros((12, 4), dtype=np.float32), p, choose=choose, stuck_loss=True)
    bought = [n for n in (1, 2) if np.isfinite(p.fwd[0, n])]
    assert seen[:2] == [[], bought] and 1 in bought


def test_boot_means_match_plain_resampling():
    x = np.random.default_rng(3).normal(size=31)
    starts = np.random.default_rng(0).integers(0, 31, size=(200, 4))
    idx = (starts[:, :, None] + np.arange(8)) % 31
    np.testing.assert_allclose(evaluate.boot_means(x, 8, 200), x[idx.reshape(200, -1)[:, :31]].mean(axis=1))
    np.testing.assert_allclose(evaluate.boot_means(np.full(30, .01), 8, 200), .01)
    assert np.isfinite(evaluate.boot_means(x[:3], 8, 5)).all()


def test_top_k_clip_caps_portfolio_and_universe():
    p = _tiny_panel()
    p.fwd[0] = [23, 0, 0, 0]
    scores = np.full((12, 4), np.nan, dtype=np.float32)
    scores[0] = [3, 2, 1, 0]
    res = evaluate.top_k(scores, p, k=1, cost_bps=0, clip=True)
    np.testing.assert_allclose([res["net"][0], res["universe"][0]], [1, .25])


def test_repeat_tickers_keep_the_first_listing():
    rng = np.random.default_rng(1)
    o = rng.uniform(5, 50, (700, 4)).astype(np.float32)
    c = o * 1.01
    o[:, 1], c[:, 1] = o[:, 0], c[:, 0]
    c[300:320, 1] += 1        # a few bad prices do not hide the copy
    o[400:, 3], c[400:, 3] = o[400:, 2], c[400:, 2]
    eligible = np.zeros((700, 4), bool)
    eligible[253:] = True
    eligible[600:, 0] = False  # the copy returns when the first listing is not usable
    kept = data._first_listing(o, c, eligible)
    assert kept[253:, 2].all() and kept[253:600, 0].all()
    assert not kept[253:600, 1].any() and kept[600:, 1].all()
    assert kept[253:628, 3].all() and not kept[628:, 3].any()  # 229 matching days of 254
    np.testing.assert_array_equal(data._first_listing(o[:500], c[:500], eligible[:500]), kept[:500])


def test_history_and_ties(panel):
    assert not panel.eligible[252].any() and panel.eligible[253].all()
    np.testing.assert_allclose(data._scaled_ranks(np.array([[4, 2, 2, np.nan]])),
                               [[0.5, -0.25, -0.25, np.nan]])


def test_dates_checked_first(tmp_path, monkeypatch):
    path = tmp_path / "bad.npz"
    monkeypatch.setattr(data, "PANEL_PATH", path)
    np.savez(path, dates=np.array(["2025-01-01", "2024-12-31"], dtype="datetime64[D]"))
    with pytest.raises(ValueError, match="sealed"):
        data.load_panel()


def test_fixed_sessions_and_exit(panel):
    scores = panel.fwd.copy()
    scores[301] = np.nan
    bounds = dict(first_test=panel.dates[301], last_test=panel.dates[316])
    dates, _ = evaluate.weekly_ic(scores, panel, **bounds)
    np.testing.assert_array_equal(dates, panel.dates[[306]])
    np.testing.assert_array_equal(evaluate.top_k(scores, panel, **bounds)["dates"], dates)
    assert evaluate._newey_west_t([1, 1, 3, 3], lags=1) == pytest.approx(8 / np.sqrt(5))


def test_schedule_and_cache(cpu, panel, noise_panel, monkeypatch):
    calls = []

    def capture(model, panel, days, **kw):
        calls.append((days, kw))

    monkeypatch.setattr(train, "fit", capture)
    kw = dict(seeds=[2], first_test="2020-12-31", last_test="2021-01-01", init_cache={})
    for mode in ("learn", "shuffled", "frozen"):
        train.walk_forward(panel, mode=mode, **kw)
    assert len(calls) == 4
    for i, cutoff in enumerate([358, 359]):
        assert calls[i][0][-1] == cutoff
        np.testing.assert_array_equal(calls[i][0], calls[i+2][0])
        assert not calls[i][1]["shuffle"] and calls[i+2][1]["shuffle"]
    train.walk_forward(noise_panel, mode="frozen", **kw)
    train.walk_forward(panel, mode="frozen", epochs=2, **kw)
    kw["first_test"] = "2020-12-30"
    train.walk_forward(panel, mode="frozen", **kw)
    assert len(calls) == 7 and calls[-1][0][-1] == 357
    train.walk_forward(panel, mode="learn", fresh_seeds=True, all_names=True,
                       replay_quarters=1, **kw)
    days, opts = calls[-1]
    assert days[0] == 274 and opts["seed"] != 2 and opts["max_names"] is None


def test_mps(panel):
    import torch
    if not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    assert train._device().type == "mps"
    scores = train.walk_forward(panel, mode="learn", seeds=[0], epochs=1, max_names=16,
                                first_test=panel.dates[260], last_test=panel.dates[260])
    assert np.isfinite(scores[260]).all()


@pytest.mark.parametrize("modes", [["ridge"], ["learn", "frozen", "ridge"]])
def test_run_records_and_failure(modes, panel, tmp_path, monkeypatch, request):
    if "learn" in modes:
        request.getfixturevalue("cpu")
    path = tmp_path / "panel.npz"
    np.savez(path, **{k: v for k, v in vars(panel).items() if k != "cache_id"})
    monkeypatch.setattr(data, "PANEL_PATH", path)
    monkeypatch.setattr(data, "ROOT", tmp_path)
    monkeypatch.setattr(train, "_git_sha", lambda: "synthetic")
    hashes = []
    sha = data.file_sha256
    monkeypatch.setattr(data, "file_sha256", lambda p: hashes.append(p) or sha(p))
    args = ["--first-test", "2020-09-20", "--last-test", "2020-10-09",
            "--epochs", "1", "--seeds", "1", "--note", "test", "--modes", *modes]
    train.main(args)

    def fail(*a, **kw):
        raise RuntimeError("training failed")

    monkeypatch.setattr(train, "walk_forward", fail)
    with pytest.raises(RuntimeError, match="training failed"):
        train.main(args + ["--fresh-seeds", "--all-names", "--replay-quarters", "1"])
    rows = [json.loads(line) for line in (tmp_path / "runs.jsonl").read_text().splitlines()]
    assert [r["status"] for r in rows] == ["started", "finished", "started", "failed"]
    assert hashes == [path, path]
    a, b, c, d = rows
    assert a["run_id"] == b["run_id"] != c["run_id"] == d["run_id"]
    if "learn" in modes:
        assert set(b["paired"]) == {"learn_minus_frozen", "learn_minus_ridge", "frozen_minus_ridge"}
    assert a["note"] == "test" and a["panel_sha256"] == sha(path)
    assert not a["fresh_seeds"] and not a["all_names"] and a["replay_quarters"] == 8
    assert d["fresh_seeds"] and d["all_names"] and d["replay_quarters"] == 1
    assert np.load(tmp_path / "runs" / a["run_id"] / "scores_ridge.npy").dtype == np.float16


@pytest.mark.parametrize("fault", [None, "net", "mean", "bound", "turnover"])
def test_b10_must_beat_both_of_its_parents(fault):
    def arm(net, turnover):
        return {k: (None, {"net_excess": net, "mean_turnover": turnover}) for k in portfolios.ASSUMPTIONS}

    # Turnover is judged against B8, the first comparison, and not against B9.
    arms = {"B8": arm(-.01, 1.5), "B9": arm(-.01, 1.7), "B10": arm(.01, 1.6 if fault == "turnover" else 1.2)}
    paired = {b: {k: {"weekly_mean": .001, "lower95": .0001} for k in portfolios.ASSUMPTIONS}
              for b in portfolios.AGAINST["B10"]}
    if fault == "net":
        arms["B10"]["stuck_loss"][1]["net_excess"] = -.001
    elif fault == "mean":
        paired["B9"]["stuck_loss"]["weekly_mean"] = -.001
    elif fault == "bound":
        paired["B9"]["last_price"]["lower95"] = -.0001
    assert all(portfolios.conditions("B10", arms, paired).values()) == (fault is None)
