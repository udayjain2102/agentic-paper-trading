from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
import uuid
from pathlib import Path

import numpy as np

import data
import evaluate


def _device():
    import torch
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def resolved(panel: data.Panel, now: int) -> np.ndarray:
    return np.arange(min(len(panel.dates), now - data.HORIZON))


def batch(panel: data.Panel, t: int, names: np.ndarray):
    import torch
    names = np.asarray(names, dtype=np.int64)
    lo = t - data.LOOKBACK + 1
    seq = panel.seq[:, lo:t + 1, :][:, :, names]
    seq = torch.from_numpy(np.ascontiguousarray(seq.transpose(2, 0, 1))).float()
    slow = panel.slow[:, t, :][:, names]
    slow = torch.from_numpy(np.ascontiguousarray(slow.T)).float()
    target = torch.from_numpy(np.ascontiguousarray(panel.target[t, names])).float()
    return seq, slow, target


def _zscore(x: np.ndarray) -> np.ndarray:
    if not np.isfinite(x).all():
        raise ValueError("nonfinite model scores")
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else np.zeros_like(x)


def _quarter_keys(dates: np.ndarray) -> np.ndarray:
    return dates.astype("datetime64[M]").astype(int) // 3


def _test_groups(panel: data.Panel, first_test, last_test):
    lo = panel.dates.searchsorted(np.datetime64(first_test))
    hi = panel.dates.searchsorted(np.datetime64(last_test), side="right")
    quarters = _quarter_keys(panel.dates[lo:hi])
    cuts = np.flatnonzero(np.diff(quarters)) + 1
    return [(int(days[0]), days) for days in np.split(np.arange(lo, hi), cuts) if len(days)]


def _fit_days(panel: data.Panel, now: int, stride: int) -> np.ndarray:
    return resolved(panel, now)[data.LOOKBACK - 1::stride]


def _recent_resolved(panel: data.Panel, now: int, back: int = 8, stride: int = 1) -> np.ndarray:
    days = _fit_days(panel, now, 1)
    q = _quarter_keys(panel.dates[days])
    return days[np.isin(q, np.unique(q)[-back:])][::stride]


def _check_replay(panel: data.Panel, q0: int, seen: list, back: int, stride: int) -> None:
    """Derive the due sessions apart from _recent_resolved. A wrong one can leave every count unchanged."""
    quarter, t = _quarter_keys(panel.dates), np.arange(len(panel.dates))
    # Bought at t + 1 and sold at t + 6, which must have opened before the update.
    due = t[(t >= data.LOOKBACK - 1) & (t + data.HORIZON + 1 < q0) & (quarter >= quarter[q0] - back)][::stride]
    if seen != [day for day in due if np.isfinite(panel.target[day]).any()]:
        raise ValueError("an update did not train on exactly the sessions due")


def _replay_counts(updates) -> dict:
    """Sessions each update trained on, and how many before the last update none of them used."""
    seen = sorted({t for _, days in updates for t in days})
    return {"sessions": [len(days) for _, days in updates],
            "omitted": int(updates[-1][0] - seen[0] - len(seen)) if seen else 0}


def fit(model, panel: data.Panel, days, *, epochs: int, lr: float, seed: int,
        max_names: int | None = 768, shuffle: bool = False, verbose=False, seen: list | None = None):
    import torch
    from net import ic_loss

    device = _device()
    model = model.to(device)
    model.train()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    permute = np.random.default_rng([seed, 1])
    start = time.monotonic()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    days = np.asarray(days, dtype=np.int64)
    days = days[(days >= data.LOOKBACK - 1) & (days < len(panel.dates))]
    for epoch in range(epochs):
        for t in days[rng.permutation(len(days))]:
            names = np.flatnonzero(np.isfinite(panel.target[int(t)]))
            if len(names) == 0:
                continue
            if max_names is not None and len(names) > max_names:
                names = rng.choice(names, max_names, replace=False)
            seq, slow, y = batch(panel, int(t), names)
            if shuffle:
                y = y[torch.from_numpy(permute.permutation(len(y))).long()]
            seq = seq.to(device)
            slow = slow.to(device)
            y = y.to(device)
            opt.zero_grad()
            loss = ic_loss(model(seq, slow), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if seen is not None:
                seen.append(int(t))
        if verbose:
            print(f"epoch={epoch + 1}/{epochs} elapsed={time.monotonic() - start:.1f}s", flush=True)
    return model


def _score_day(model, panel, t, names, device):
    import torch
    model.eval()
    parts = []
    for chunk in np.array_split(names, int(np.ceil(len(names) / 1024))):
        seq, slow, _ = batch(panel, t, chunk)
        with torch.no_grad():
            parts.append(model(seq.to(device), slow.to(device)).cpu().numpy())
    return _zscore(np.concatenate(parts))


def _ridge_stats(panel: data.Panel, seed: int, max_names: int = 300):
    rng = np.random.default_rng(seed)
    d, s = panel.target.shape
    a = np.zeros((d, 5, 5), dtype=np.float64)
    b = np.zeros((d, 5), dtype=np.float64)
    counts = np.zeros(d, dtype=np.int32)
    for t in range(data.LOOKBACK - 1, d):
        names = np.flatnonzero(np.isfinite(panel.target[t]))
        if len(names) == 0:
            continue
        if max_names is not None and len(names) > max_names:
            names = rng.choice(names, max_names, replace=False)
        x = panel.slow[:, t, :][:, names].T
        y = panel.target[t, names]
        ok = np.isfinite(x).all(axis=1) & np.isfinite(y)
        x = x[ok].astype(np.float64)
        yv = y[ok].astype(np.float64)
        if len(x) == 0:
            continue
        a[t] = x.T @ x
        b[t] = x.T @ yv
        counts[t] = len(x)
    return a, b, counts


def walk_forward(panel: data.Panel, *, mode: str, seeds, last_test, first_test="2016-01-01",
                 epochs: int = 4, lr: float = 1e-3, fine_tune_lr: float = 1e-4,
                 max_names: int = 768, stride: int = 1, checkpoint_dir=None,
                 init_cache: dict | None = None, verbose: bool = False,
                 fresh_seeds=False, all_names=False, replay_quarters=8,
                 updates: list | None = None) -> np.ndarray:
    if mode not in {"learn", "frozen", "shuffled", "ridge"}:
        raise ValueError(f"unknown mode {mode!r}")
    first = np.datetime64(first_test)
    last = np.datetime64(last_test)
    if np.isnat(first) or np.isnat(last) or first > last:
        raise ValueError("invalid test dates")
    if first > np.datetime64(data.DEV_END) or last > np.datetime64(data.DEV_END):
        raise ValueError("test dates are past the sealed exam boundary")
    groups = _test_groups(panel, first, last)
    if replay_quarters < 1:
        raise ValueError("replay_quarters must be positive")
    scores = np.full(panel.target.shape, np.nan, dtype=np.float32)
    if not groups:
        return scores
    counts = np.zeros(len(panel.dates), dtype=int)
    start = time.monotonic()
    if mode != "ridge":
        import torch
        from net import Ranker
        device = _device()
    first_idx = groups[0][0]
    limit = None if all_names else max_names
    settings = dict(max_names=limit, shuffle=mode == "shuffled", verbose=verbose)
    if checkpoint_dir is not None:
        out = Path(checkpoint_dir)
        out.mkdir(parents=True, exist_ok=True)

    for seed in map(int, seeds):
        if verbose:
            print(f"{mode} seed={seed} initial fit elapsed={time.monotonic()-start:.1f}s", flush=True)
        if mode == "ridge":
            a, b, n = _ridge_stats(panel, seed)
        else:
            torch.manual_seed(seed)
            model = Ranker().to(device)
            key = (panel.cache_id, first_idx, seed, epochs, lr, stride, limit, device)
            cache = init_cache if mode != "shuffled" else None
            if cache is not None and key in cache:
                model.load_state_dict(cache[key])
            else:
                fit(model, panel, _fit_days(panel, first_idx - 1, stride),
                    epochs=epochs, lr=lr, seed=seed, **settings)
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if cache is not None:
                    cache[key] = state
                if checkpoint_dir is not None:
                    name = "shuffled" if mode == "shuffled" else "initial"
                    torch.save(state, out / f"{name}_seed{seed}.pt")

        for qi, (q0, idxs) in enumerate(groups):
            if mode == "ridge":
                days = _fit_days(panel, q0 - 1, stride)
                if not n[days].sum():
                    continue
                beta = np.linalg.solve(a[days].sum(axis=0) + np.eye(5), b[days].sum(axis=0))
            elif qi and mode != "frozen":
                days = _recent_resolved(panel, q0 - 1, replay_quarters, stride)
                update_seed = seed + 1000003 * qi if fresh_seeds else seed
                if len(days):
                    seen = []
                    fit(model, panel, days, epochs=1, lr=fine_tune_lr, seed=update_seed, seen=seen, **settings)
                    if updates is not None:
                        _check_replay(panel, q0, sorted(seen), replay_quarters, stride)
                        updates.append((q0, sorted(seen)))
            for t in idxs:
                names = np.flatnonzero(panel.eligible[t])
                if not len(names):
                    continue
                if mode == "ridge":
                    z = _zscore((panel.slow[:, t, names].T @ beta).astype(np.float32))
                else:
                    z = _score_day(model, panel, t, names, device)
                if counts[t]:
                    scores[t, names] += z
                else:
                    scores[t, names] = z
                counts[t] += 1
            if verbose:
                print(f"{mode} seed={seed} quarter={qi+1}/{len(groups)} "
                      f"elapsed={time.monotonic()-start:.1f}s", flush=True)
        if mode == "learn" and checkpoint_dir is not None:
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()},
                       out / f"learn_final_seed{seed}.pt")
    for t in np.flatnonzero(counts):
        scores[t] /= counts[t]
    return scores


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=data.ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _code_hash():
    digest = hashlib.sha256()
    for path in sorted(data.ROOT.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--modes", nargs="+", default=["learn", "frozen", "shuffled", "ridge"],
                   choices=["learn", "frozen", "shuffled", "ridge"])
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--first-test", default="2016-01-01")
    p.add_argument("--last-test", default=data.DEV_END)
    p.add_argument("--note", default="")
    p.add_argument("--fresh-seeds", action="store_true")
    p.add_argument("--all-names", action="store_true")
    p.add_argument("--replay-quarters", type=int, default=8)
    args = p.parse_args(argv)
    if min(args.seeds, args.epochs, args.stride, args.replay_quarters) < 1:
        p.error("seeds, epochs, stride and replay quarters must be positive")
    first = np.datetime64(args.first_test)
    last = np.datetime64(args.last_test)
    if np.isnat(first) or np.isnat(last) or first > last or last > np.datetime64(data.DEV_END):
        raise ValueError("test dates are invalid or past the sealed exam boundary")
    start = time.monotonic()
    run_id = uuid.uuid4().hex
    out = data.PANEL_PATH.parent / "runs" / run_id
    settings = vars(args).copy()
    modes = settings.pop("modes")
    note = settings.pop("note")
    first_seed = settings.pop("first_seed")
    settings["seeds"] = list(range(first_seed, first_seed + args.seeds))
    record = dict(run_id=run_id, git=_git_sha(), code_sha256=_code_hash(),
                  panel_sha256=data.file_sha256(data.PANEL_PATH), modes=modes, note=note,
                  lr=1e-3, fine_tune_lr=1e-4, **settings)

    def log(status, **details):
        stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with open(data.ROOT / "runs.jsonl", "a") as f:
            f.write(json.dumps(dict(record, time=stamp, status=status, **details)) + "\n")
        print(f"{run_id} {status} elapsed={time.monotonic()-start:.1f}s", flush=True)

    log("started")
    reports, comparisons, replay, cache, scored = {}, {}, {}, {}, None
    try:
        if record["panel_sha256"] != data.PANEL_SHA256:
            raise ValueError("the panel is not the corrected one named in data.py")
        out.mkdir(parents=True)
        panel = data.load_panel()
        for mode in dict.fromkeys(modes):
            updates = [[] for _ in settings["seeds"]]
            seeds = [walk_forward(panel, mode=mode, checkpoint_dir=out, init_cache=cache,
                                  verbose=True, updates=u, **dict(settings, seeds=[s]))
                     for s, u in zip(settings["seeds"], updates)]
            replay[mode] = [_replay_counts(u) for u in updates]
            scores = np.mean(seeds, axis=0, dtype=np.float32)
            if scored is not None and (np.isfinite(scores) != scored).any():
                raise ValueError(f"{mode} scored different stocks from the modes before it")
            scored = np.isfinite(scores)
            np.save(out / f"scores_{mode}.npy", scores.astype(np.float16))
            metrics = evaluate.report(scores, panel, first_test=first, last_test=last)
            by_seed = [evaluate.weekly_ic(s, panel, first_test=first, last_test=last) for s in seeds]
            if any(evaluate._weekly(*weeks)["dates"] != metrics["ic_weekly"]["dates"] for weeks in by_seed):
                raise ValueError(f"a {mode} seed lacks a score for some week")
            metrics["ic_by_seed"] = [float(values.mean()) for _, values in by_seed]
            reports[mode] = metrics
            print(f"{mode} ic_mean={metrics['ic_mean']} ic_ci95={metrics['ic_ci95']} "
                  f"ic_newey_west_t={metrics['ic_newey_west_t']} top_k={metrics['top_k']}", flush=True)
            del scores, seeds
        for a, b in (("learn", "frozen"), ("learn", "ridge"), ("frozen", "ridge")):
            if a in reports and b in reports:
                name = f"{a}_minus_{b}"
                comparisons[name] = evaluate.paired(reports[a], reports[b])
                print(name, comparisons[name], flush=True)
    except BaseException as exc:
        log("failed", error=repr(exc), metrics=reports)
        raise
    log("finished", metrics=reports, paired=comparisons, replay=replay)


if __name__ == "__main__":
    main()
