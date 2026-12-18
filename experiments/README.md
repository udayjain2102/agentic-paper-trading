# Experiments

Research runs that are not part of the daily paper run. Every run is saved so
later runs can be compared against earlier ones on the same days.

- `results.jsonl` — one row per recorded variant (Sharpe, CI, return, drawdown, config, git sha).
- `runs/<run_id>/returns.csv` — that variant's full daily return series.
- `ledger.py` — `record()`, `compare()` (paired bootstrap of the Sharpe difference), and a table printer.

```bash
uv run --with duckdb python experiments/fetch_prices.py data_long
PYTHONPATH=src python experiments/ledger.py
```

The scripts behind the logged experiments were deleted once their results were
recorded. Each row's `git` field in `results.jsonl` is the HEAD the run was made
on; the script was not yet committed there and was committed in the next
commit. To reproduce a result, use the code at the git sha below:

| Experiment | `git` in results.jsonl | Code at git sha | Command (run at that sha) |
|---|---|---|---|
| `trade_filter` | `1b1d1c7f` | `630ae350` | `PYTHONPATH=src uv run --with-requirements requirements.txt --with scikit-learn python experiments/trade_filter.py data_long` |
| `trade_filter_split` | `630ae350` | `c46cd844` | `PYTHONPATH=src uv run --with-requirements requirements.txt --with scikit-learn python experiments/trade_filter_split.py data_long` |
| `other_markets` | `630ae350` | `c46cd844` | `PYTHONPATH=src uv run --with-requirements requirements.txt --with duckdb --with scikit-learn python experiments/other_markets.py data_long` |
| `pit_universe` | `c46cd844` | `32276eb5` | `PYTHONPATH=src uv run --with-requirements requirements.txt --with duckdb --with scikit-learn python experiments/pit_universe.py data_long` |

The shas pin the code, not the input data. `fetch_prices.py` (and `other_markets.py` / `pit_universe.py` at their shas) read `https://huggingface.co/datasets/defeatbeta/yahoo-finance-data/resolve/main/...`, and `main` changes whenever the dataset updates. So a rerun today can differ from the recorded rows, most of all for the open-ended variants (`since_selection`, `ft15`). For an exact rerun, pin the dataset by replacing `main` in that URL with a dataset commit sha. The revision used for the 2026-11-13 runs is no longer on the Hub: as of 2026-12-03 the dataset history was squashed into one commit, `5b1616de`. So the logged rows can only be approximated, not matched exactly.

Rule: fix the pass/fail bar before the first run, record the result either way,
and never delete a row.

## Log

| Date | Experiment | Bar | Verdict |
|---|---|---|---|
| 2026-11-13 | `trade_filter`: gradient-boosted classifier skips mean-reversion entries it scores below the base win rate; walk-forward by year, 2003 to 2025-05 | Beat the unfiltered rule's Sharpe at 7bp/next-open, CI of the difference above zero | **Failed.** Sharpe 0.43 vs 0.54 unfiltered (diff -0.11, CI -0.25 to +0.03). The model ranks trades slightly correctly (kept: 75.0% wins, skipped: 73.3%), but skipped trades were still profitable, so skipping them only removed return. |
| 2026-11-13 | `trade_filter_split`: same filter, trained on 1995-2009 then fine-tuned on later years; tested on held-out 2020 to 2025-05 (10-year fine-tune) and 2025 onward (15-year fine-tune) | Beat the unfiltered rule's Sharpe, CI of the difference above zero | **Failed.** Held-out 2020 to 2025-05: 0.30 fine-tuned vs 0.36 unfiltered (diff -0.06, CI -0.34 to +0.20). Fine-tuning helped the model a little relative to leaving it un-tuned (+0.06, CI -0.34 to +0.43), not enough to matter. |
| 2026-11-13 | `other_markets`: the locked rule, nothing re-tuned, on 200 other US stocks and 60 Hong Kong stocks, 2006 to 2025-05 | None set: this measures how much of the edge is specific to the 65 chosen names | Unfiltered rule: Sharpe 0.38 (CI -0.03 to 0.81) on other US stocks, 0.23 in Hong Kong at 7bp and 0.09 at 20bp. Conviction overlay: 0.16 on other US stocks and negative in Hong Kong. The edge is weaker off the chosen universe and the overlay does not carry over. A handful of unadjusted spin-off days are in the data. |
| 2026-11-13 | `pit_universe`: the locked rule on a stock list rebuilt every January from the prior year's dollar volume (top 65 and top 200 companies), 2003 to 2025-05 | None set: this measures how much of the fixed-list result is hindsight in choosing the names | Unfiltered rule: Sharpe 0.36 (CI 0.04 to 0.66) on the yearly top 65 and 0.42 on the yearly top 200, against 0.54 on the fixed 65. Conviction overlay: 0.30 and 0.26 against 0.45. About a third of the fixed-list Sharpe was hindsight. Delisted companies are still missing from the source, so even these are upper bounds. |

## Stage B

**Text-only requirement added 2026-12-04, before holdout.** On validation, a
company-identity-only model (logistic regression on a one-hot of `symbol`)
scored rank IC +0.071, the same as the text model's +0.070. The universe is
today's 65 large caps, so identity carries survivorship; the text model's
scores demeaned within symbol gave IC +0.021, 95% CI [-0.017, +0.055]. The
pass verdict now requires both the full model and the demeaned text-only
model to clear the bar (CI lower bound > 0 and tercile spread > 0), and each
run also reports the symbol-only baseline for comparison.
