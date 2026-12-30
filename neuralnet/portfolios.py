"""Score ways to trade less on a finished run's saved frozen scores. No training."""
from __future__ import annotations

import argparse
import json
import time
import uuid

import numpy as np

import data
import evaluate
import train

TOP_K, KEEP_RANK, DECILE, DAYS = 20, 60, 10, 5
ASSUMPTIONS = {"last_price": False, "stuck_loss": True}


def _ranked(scores_t, cand):
    """Best score first, lower column on ties."""
    return cand[np.lexsort((cand, -scores_t[cand]))]


def choose_top(scores_t, cand, held):
    return _ranked(scores_t, cand)[:TOP_K]


def choose_b7(scores_t, cand, held):
    order = _ranked(scores_t, cand)
    keep = np.isin(order, held) & (np.arange(len(order)) < KEEP_RANK)
    return np.concatenate([order[keep], order[~keep]])[:TOP_K]


def choose_b8(scores_t, cand, held):
    return _ranked(scores_t, cand)[:max(1, len(cand) // DECILE)]


def smooth_scores(scores):
    """Mean of the finite scores over the last DAYS sessions, only where today has one."""
    total, count = np.zeros(scores.shape), np.zeros(scores.shape, dtype=int)
    for lag in range(DAYS):
        past = scores[:len(scores) - lag]
        total[lag:] += np.nan_to_num(past)
        count[lag:] += np.isfinite(past)
    return np.where(np.isfinite(scores), total / np.maximum(count, 1), np.nan)


RECIPES = {
    "control": (choose_top, False, "top 20"),
    "B7": (choose_b7, False, "keep held names ranked 1-60, fill to 20"),
    "B8": (choose_b8, False, "top 10% of eligible names"),
    "B9": (choose_top, True, "top 20 on five-session mean scores"),
    "B10": (choose_b8, True, "top 10% of eligible names on five-session mean scores"),
}
AGAINST = {"B10": ("B8", "B9")}  # everything else is compared with the control


def measure(scores, panel, choose, **bounds):
    out = {}
    for key, stuck in ASSUMPTIONS.items():
        net, gross, clipped = (evaluate.top_k(scores, panel, choose=choose, stuck_loss=stuck, **kw, **bounds)
                               for kw in ({}, {"cost_bps": 0}, {"clip": True}))
        out[key] = net, {
            "net_excess": net["summary"]["annualised_excess"],
            "net_excess_clipped": clipped["summary"]["annualised_excess"],
            "gross_excess": gross["summary"]["annualised_excess"],
            "volatility": net["summary"]["volatility"],
            "mean_turnover": net["summary"]["mean_turnover"],
            "net_excess_lower_0.0025": 252 / data.HORIZON * _bounds(net["excess"], 8, .25)[0],
            "weekly_excess_by_year": evaluate._by_year(net["dates"], net["excess"].astype(float)),
            "n_periods": len(net["net"]),
        }
    return out


def _bounds(x, block, *percent):
    return [float(v) for v in np.percentile(evaluate.boot_means(x, block, 50_000), percent)]


def compare(arm, control):
    if not np.array_equal(arm["dates"], control["dates"]):
        raise ValueError("portfolios cover different weeks")
    diff = arm["excess"].astype(float) - control["excess"]
    lower, lo, hi = _bounds(diff, 8, 5, 2.5, 97.5)
    return {"weekly_mean": float(diff.mean()), "lower95": lower, "ci95": [lo, hi],
            "lower95_16w": _bounds(diff, 16, 5)[0]}


def conditions(name, arms, paired):
    arm, first = arms[name], arms[next(iter(paired))]
    out = {"net_excess_positive": all(arm[k][1]["net_excess"] > 0 for k in ASSUMPTIONS),
           "paired_mean_positive": all(p[k]["weekly_mean"] > 0 for p in paired.values() for k in ASSUMPTIONS),
           "paired_lower95_positive": all(p["last_price"]["lower95"] > 0 for p in paired.values())}
    if name != "B8":
        ratio = arm["last_price"][1]["mean_turnover"] / first["last_price"][1]["mean_turnover"]
        out["turnover_low_enough"] = ratio <= .75 if name == "B7" else ratio < 1
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", help="run id prefix")
    p.add_argument("--recipes", nargs="+", choices=RECIPES, default=list(RECIPES))
    rows = map(json.loads, (data.ROOT / "runs.jsonl").read_text().splitlines())
    args = p.parse_args(argv)
    prefix = args.run
    runs = [r for r in rows if r["status"] == "finished" and "frozen" in r.get("metrics", ())
            and r["run_id"].startswith(prefix)]
    if len(runs) != 1:
        raise SystemExit(f"{len(runs)} finished frozen runs start with {prefix!r}")
    panel_hash = data.file_sha256(data.PANEL_PATH)
    if runs[0]["panel_sha256"] != panel_hash:
        raise SystemExit("that run was trained on a different panel")
    panel = data.load_panel()
    source = runs[0]["run_id"]
    scores = np.load(data.PANEL_PATH.parent / "runs" / source / "scores_frozen.npy").astype(np.float32)
    smooth = smooth_scores(scores)
    stamp = dict(git=train._git_sha(), code_sha256=train._code_hash(), panel_sha256=panel_hash,
                 source_run_id=source, constants=dict(top_k=TOP_K, keep_rank=KEEP_RANK, decile=DECILE, days=DAYS))
    arms = {}

    def arm(name):
        if name not in arms:
            choose, smoothed, _ = RECIPES[name]
            arms[name] = measure(smooth if smoothed else scores, panel, choose,
                                 first_test=runs[0]["first_test"], last_test=runs[0]["last_test"])
        return arms[name]

    for name in args.recipes:
        row = dict(run_id=uuid.uuid4().hex, time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   status="finished", recipe=name, note=RECIPES[name][2], **stamp,
                   results={k: stats for k, (_, stats) in arm(name).items()})
        if name != "control":
            row["paired"] = {base: {k: compare(arm(name)[k][0], arm(base)[k][0]) for k in ASSUMPTIONS}
                             for base in AGAINST.get(name, ("control",))}
            row["conditions"] = conditions(name, arms, row["paired"])
            row["verdict"] = "keep" if all(row["conditions"].values()) else "drop"
        with open(data.ROOT / "runs.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps({k: row[k] for k in ("recipe", "note", "results", "paired", "conditions", "verdict")
                          if k in row}, indent=1), flush=True)


if __name__ == "__main__":
    main()
