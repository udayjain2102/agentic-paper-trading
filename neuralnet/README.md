# neuralnet

A small PyTorch ranker that learns, five sessions at a time, which liquid US stocks should outrank their peers. It is research code only: it does not trade and it never sees the sealed exam period.

## Setup

From this folder:

```sh
uv venv .venv
uv pip install -r requirements.txt
```

## Build the data

Put the pinned parquet at `data/stock_prices.parquet`, then:

```sh
python data.py
```

Rebuild older panels before training to pick up the calendar, eligibility and tie fixes. This command checks the file's SHA-256, builds `data/panel.npz`, and prints day, symbol and eligible-name counts.

## Train and score

```sh
python train.py --modes learn frozen shuffled ridge --seeds 3 --epochs 4 --stride 1 --last-test 2024-12-31 --note "baseline"
```

`learn` walks forward quarter by quarter, `frozen` keeps the first checkpoint, `shuffled` is the leak control, and `ridge` is the simple benchmark. The shuffled control is read across seeds, not from one average: scatter on both sides of zero is expected, while every seed landing on the same side is a warning of leakage. Each invocation writes float16 score arrays and small checkpoints under its own `data/runs/<run id>/` directory. Metrics use the original float32 scores. Progress includes elapsed seconds.

The baseline samples up to 768 names per training day and replays eight quarters. Try one change per run and put the hypothesis in `--note`.

- `--fresh-seeds` changes the random seed deterministically for each quarterly update.
- `--all-names` trains the network on every eligible name with a resolved target. Ridge keeps its 300-name cap.
- `--first-seed N` starts the seeds at N instead of 0.
- `--replay-quarters N` uses the last N quarters of resolved labels for updates. N must be positive.

## Test

```sh
.venv/bin/python -m pytest -rs tests/test_neuralnet.py
```

The tests use synthetic panels only; they do not read `data/`.

The 22 tests that need PyTorch are skipped where it is not installed, so a pass there does not cover training. After changing the network, use the command above and check that it lists no test skipped for missing PyTorch.

## Read results

Match the `started` and `finished` or `failed` lines in `runs.jsonl` by run ID. Each includes settings, the hypothesis, Git revision and SHA-256 hashes of the Python modules and panel. An unmatched start can indicate an interrupted process.

The finished line gives weekly rank correlations (IC), a block-bootstrap interval, a Newey-West t-statistic, yearly results and top-20 returns after costs under both stopped-stock assumptions. Paired IC differences for learn versus frozen, learn versus ridge and frozen versus ridge are included when both modes ran. A run fails if its modes score different stocks or weeks, if one seed lacks a week, or if an update trains on any session but those due. `replay` counts, for each seed, the sessions each update trained on and those that none used.

`train.py` refuses any panel except the one whose SHA-256 is in `data.py`. After an intended rebuild, update that constant.

`python verdict.py <run id prefix>` applies the B6-R rule in DESIGN.md to its finished run. Add the ID of the extra shuffled run if one was needed. It reads only `runs.jsonl`.

## Portfolio experiments

`python portfolios.py <run id prefix>` scores that run's saved `scores_frozen.npy` against `data/panel.npz` through 2024-12-31 and appends one `runs.jsonl` line per recipe; it does not train.
The control is the deterministic top 20.
B7 keeps held names ranked 1-60, at most 20, and fills vacancies to 20.
B8 holds the top floor(10%) of eligible scored names.
B9 averages five sessions of scores, requires today's score, and holds the top 20 without a buffer.
B10 holds B8's top 10% chosen on B9's averaged scores. `--recipes B10` scores and logs only that recipe.

## What is sealed

The builder, cached panel loader and training command refuse dates after `2024-12-31`. The 2025-on exam period is not present here and no exam code exists until a model is locked.
