"""Apply the B6-R rule, fixed in DESIGN.md before the run, to a finished run."""
from __future__ import annotations

import json
import sys

import numpy as np

import data
import evaluate

MODES = ["learn", "frozen", "shuffled", "ridge"]
LOCKED = dict(status="finished", panel_sha256=data.PANEL_SHA256, modes=MODES, seeds=[0, 1, 2],
              epochs=4, stride=1, lr=1e-3, fine_tune_lr=1e-4, first_test="2016-01-01",
              last_test="2024-12-31", fresh_seeds=False, all_names=False, replay_quarters=1)
EXTRA = dict(LOCKED, modes=["shuffled"], seeds=list(range(3, 15)))
WEEKS, OMITTED = 452, 210
# NYSE sessions per quarter from 2016 Q1 to 2024 Q3, less the last six, not yet resolved.
SESSIONS = [55, 58, 58, 57, 56, 57, 57, 57, 55, 58, 57, 57, 55, 57, 58, 58, 56, 57, 58, 58,
            55, 57, 58, 58, 56, 56, 58, 57, 56, 56, 57, 57, 55, 57, 58]
T_975 = 2.200985  # Student's t with 11 degrees of freedom
BASELINE = "f7f0191ea06d4b1291b283f2c4497535"


def _checked(run: dict, locked: dict) -> dict:
    """Each mode's weekly values, or an error if the run is not the locked experiment or is broken."""
    wrong = [k for k, v in locked.items() if run.get(k) != v]
    if wrong:
        raise ValueError(f"not the locked experiment: {wrong}")
    weekly = {}
    for mode in locked["modes"]:
        report, replay = run["metrics"][mode], run["replay"][mode]
        weekly[mode] = evaluate.series(report)[1]
        mean, lower, _ = evaluate.block_ci(weekly[mode])
        if len(weekly[mode]) != WEEKS or [mean, lower] != [report["ic_mean"], report["ic_lower95"]]:
            raise ValueError(f"{mode} has missing weeks or a summary that does not match them")
        seeds = np.array(report["ic_by_seed"], dtype=float)
        if seeds.shape != (len(locked["seeds"]),) or not np.isfinite(seeds).all():
            raise ValueError(f"{mode} lacks a result for every seed")
        want = (SESSIONS, OMITTED) if mode in ("learn", "shuffled") else ([], 0)
        if [(r["sessions"], r["omitted"]) for r in replay] != [want] * len(seeds):
            raise ValueError(f"{mode} did not make the scheduled updates")
    return weekly


def verdict(run: dict, baseline: dict, extra: dict | None = None) -> dict:
    """Raise if the run is broken. That is neither a pass nor a rejection."""
    weekly, metrics = _checked(run, LOCKED), run["metrics"]
    for m in MODES[1:]:
        evaluate.paired(metrics["learn"], metrics[m])  # refuses different weeks
    # Neither depends on the replay length, and training repeats exactly on one machine.
    for m in ("frozen", "ridge"):
        if metrics[m]["ic_weekly"] != baseline["metrics"][m]["ic_weekly"]:
            raise ValueError(f"{m} does not reproduce the baseline run")
    learn = weekly["learn"]
    first = np.array(metrics["learn"]["ic_weekly"]["dates"]) < "2016-04-01"
    if (learn != weekly["frozen"])[first].any():
        raise ValueError("learn and frozen differ before the first update")
    if (learn == weekly["frozen"]).all():
        raise ValueError("no update changed the network")

    tests = {}
    for name, x in {"learn": learn, "learn_minus_frozen": learn - weekly["frozen"],
                    "learn_minus_ridge": learn - weekly["ridge"]}.items():
        mean, lower, ci = evaluate.block_ci(x)
        tests[name] = dict(
            mean=mean, lower95=lower, ci95=ci, newey_west_t=evaluate._newey_west_t(x),
            # Reported only. None of these can change the verdict.
            lower95_8_weeks=evaluate.block_ci(x, 8)[1], lower95_16_weeks=evaluate.block_ci(x, 16)[1],
            lower_0025=float(np.percentile(evaluate.boot_means(x, 4, 50_000), 0.25)))
    result = dict(tests=tests, ic_by_seed={m: metrics[m]["ic_by_seed"] for m in MODES})

    sides = np.sign(metrics["shuffled"]["ic_by_seed"])
    if evaluate.block_ci(weekly["shuffled"])[1] > 0 or abs(sides.sum()) == len(sides):
        if extra is None:
            return dict(result, verdict="investigate the shuffled control as DESIGN.md says")
        more = _checked(extra, EXTRA)["shuffled"]
        evaluate.paired(metrics["learn"], extra["metrics"]["shuffled"])
        if extra["code_sha256"] != run["code_sha256"]:
            raise ValueError("the extra seeds ran on different code")
        means = np.array(extra["metrics"]["shuffled"]["ic_by_seed"])
        half = T_975 * means.std(ddof=1) / len(means) ** 0.5
        low, high = result["extra_seeds_ci95"] = (float(means.mean() - half), float(means.mean() + half))
        result["extra_weeks_ci95"] = evaluate.block_ci(more)[2]  # reported only
        if not low <= 0 <= high:
            return dict(result, verdict="investigate: the extra shuffled seeds are not centred on zero")
    return dict(result, verdict="keep" if all(t["lower95"] > 0 for t in tests.values()) else "drop")


if __name__ == "__main__":
    rows = [json.loads(line) for line in open(data.ROOT / "runs.jsonl")]
    done = {r["run_id"]: r for r in rows if r["status"] == "finished"}

    def find(prefix):
        match, = [r for i, r in done.items() if i.startswith(prefix)]
        return match

    run, *extra = map(find, sys.argv[1:])
    print(json.dumps(verdict(run, done[BASELINE], *extra), indent=1))
