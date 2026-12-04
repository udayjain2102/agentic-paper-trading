# Text-Signal Model — Data Layer + Stage B Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the EDGAR 8-K data layer and the Stage B word-count baseline, and record its pass/fail verdict against the spec's fixed bar.

**Architecture:** `rhagent.edgar` fetches and caches 8-K text (stdlib `urllib`, like `refresh._fetch_yahoo`). `rhagent.text_signal` holds the pure, reusable pieces — entry timing, labels, splits, the pass-bar metric — so Stage A and the live record reuse them unchanged. `experiments/text_signal_b.py` trains TF-IDF + logistic regression and writes ledger rows.

**Tech Stack:** Python 3, pandas/numpy, stdlib `urllib`/`html.parser`, scikit-learn (experiment-only, via `uv run --with scikit-learn`), pytest.

**Spec:** `docs/superpowers/specs/2026-11-22-text-signal-model-design.md`

**Out of scope (own plan later, only if Stage B passes):** Stage A (teacher + distilled transformer), the `text` forward engine, the `paper_cron.sh` tick. The daily-run hang fix is separate work.

## Global Constraints

- Work on a new branch `text-signal-model` cut from `main`; move the spec file onto it in Task 1.
- `PYTHONPATH=src` on every invocation; the package is not pip-installed.
- EDGAR `User-Agent` comes from env `SEC_USER_AGENT`; missing → raise `RuntimeError("SEC_USER_AGENT not set ...")`. Never hard-code a name or email.
- EDGAR rate: at most 10 requests/second (pace at ≥0.11 s between requests).
- Universe: `config.yaml` `strategy.universe` (65 symbols). Filings from 2005-01-01.
- Label: `close[entry+4] / open[entry] − 1` minus the same-window equal-weight mean of the 65 names, minus `2 × 7 bp` (= 0.0014). Horizon 5 trading days.
- Entry: first trading day whose 09:30 America/New_York open is strictly after `acceptanceDateTime`.
- Splits by acceptance date: train 2005-01-01→2018-12-31, validation 2019-01-01→2021-12-31, holdout 2022-01-01→2025-05-31. A row belongs to a split only if its label window ends before the next split starts.
- Pass bar (holdout): Spearman rank IC 95% block-bootstrap CI lower bound > 0 (blocks = calendar months), AND top-tercile minus bottom-tercile mean label > 0.
- Holdout is scored only when `--holdout` is passed, once, at the end. All tuning on validation.
- Experiment rule (`experiments/README.md`): record the row either way, never delete one.

## Review Focus

1. EDGAR's `acceptanceDateTime` carries a `Z` suffix but may be Eastern local time, not UTC — pin the real convention against a known after-close earnings 8-K (Task 2 test + Task 3 live check).
2. Filing accepted on a weekend/holiday or before 09:30 → entry is that day's (or next trading day's) open, not a day later (Task 3 tests).
3. 5-day window running past the last cached bar → row dropped, never labelled 0 (Task 3 test).
4. 8-K whose readable text is empty (content only in PDF/images) → skipped and counted, never a row with empty text (Task 2 test).
5. Ticker changes (META was FB before 2022) → history fetched by CIK, so pre-rename filings are included (Task 2 test).

---

### Task 1: Branch, deeper price history

**Files:**
- Move: `docs/superpowers/specs/2026-11-22-text-signal-model-design.md` (onto the new branch)
- No code changes.

- [ ] **Step 1:** `git stash -u && git switch -c text-signal-model main && git stash pop` (carries the spec and this plan over from `swing-live-bridge`).
- [ ] **Step 2:** Restore cache: `git fetch origin paper-state && git restore --source=origin/paper-state -- data`.
- [ ] **Step 3:** `PYTHONPATH=src python scripts/fetch_long_history.py --years 22`
  Expected: 65 lines `SYM: N bars`, N ≥ ~5,000 for long-listed names (ABBV listed 2013, fewer is correct). No `!! no data` line.
- [ ] **Step 4:** Commit spec + plan: `git add docs/superpowers && git commit -m "docs: text-signal model spec and Stage B plan"`.
  (`data/` is gitignored on main; it is not pushed to `paper-state` in this plan.)

### Task 2: `rhagent.edgar` — fetch and cache 8-K text

**Files:**
- Create: `src/rhagent/edgar.py`
- Create: `scripts/fetch_filings.py`
- Test: `tests/test_edgar.py`

**Interfaces:**
- Produces:
  - `cik_map(urlopen=None) -> dict[str, int]` — ticker → CIK from `https://www.sec.gov/files/company_tickers.json`.
  - `list_8k(cik: int, since: str, urlopen=None) -> list[dict]` — from `https://data.sec.gov/submissions/CIK{cik:010d}.json` plus its `files[]` older pages; each dict: `{"accession": str, "accepted": str (raw acceptanceDateTime), "items": list[str], "primary_doc": str}`, form `8-K` only (not `8-K/A`), filing date ≥ `since`.
  - `filing_text(cik: int, accession: str, primary_doc: str, urlopen=None) -> dict` → `{"main": str, "ex99": str}`; `ex99` is the first exhibit whose type starts with `EX-99.1` in the filing index (`.../Archives/edgar/data/{cik}/{acc_nodash}/index.json`), else `""`.
  - `html_to_text(html: str) -> str` — strip tags/scripts/styles, unescape entities, collapse whitespace.
  - `cache_filings(symbol: str, cik: int, since: str, cache_dir="data/filings", urlopen=None) -> tuple[int, int]` — writes `data/filings/<SYM>/<accession>.json` with keys `symbol, cik, accession, accepted, items, main, ex99`; skips accessions already cached; skips (and counts) filings where `main` and `ex99` are both empty after cleaning. Returns `(written, skipped_empty)`.
- Every network call goes through one `_get(url, urlopen)` that reads `SEC_USER_AGENT`, sets it as `User-Agent`, and paces ≥0.11 s between calls.

- [ ] **Step 1: Write failing tests** (fake `urlopen` serving fixture JSON/HTML keyed by URL; no network):
  - `test_missing_user_agent_raises` — `monkeypatch.delenv("SEC_USER_AGENT")`; `cik_map(fake)` raises `RuntimeError` matching `"SEC_USER_AGENT"`.
  - `test_user_agent_header_sent` — fake records request headers; header `User-Agent` equals the env value.
  - `test_list_8k_filters_form_and_date` — fixture with forms `["8-K","8-K/A","10-Q","8-K"]`, dates `["2004-12-30","2010-01-05","2010-02-01","2019-03-01"]`; `since="2005-01-01"` → exactly one accession (the 2019 `8-K`).
  - `test_list_8k_reads_older_pages` — fixture whose `filings.files` points to a second JSON; result includes accessions from both.
  - `test_cik_keeps_prerename_history` — fixture CIK 1326801 with `tickers=["META"]` and an 8-K dated 2015 → `list_8k` returns it (history is per CIK, not ticker).
  - `test_html_to_text` — `"<p>Revenue&nbsp;<b>up</b></p><script>x()</script>"` → `"Revenue up"`.
  - `test_cache_skips_empty_and_existing` — two filings, one whose main doc is `"<img src=a.png>"` and no EX-99.1 → returns `(1, 1)`; second call returns `(0, 0)` and makes no `filing_text` request for the cached one.
- [ ] **Step 2:** `PYTHONPATH=src python -m pytest tests/test_edgar.py -q` → FAIL (module missing).
- [ ] **Step 3:** Implement `src/rhagent/edgar.py` per the interfaces (stdlib `urllib.request`, `json`, `html.parser.HTMLParser`, `html.unescape`).
- [ ] **Step 4:** Re-run → all PASS. Then `PYTHONPATH=src python -m pytest -q` → whole suite PASS.
- [ ] **Step 5:** Create `scripts/fetch_filings.py` (`--since 2005-01-01 --cache-dir data/filings`, loops the universe via `cik_map`, prints `SYM: written=N skipped_empty=M`, prints `!! no CIK for SYM` and continues on a missing ticker).
- [ ] **Step 6:** Live run (needs `SEC_USER_AGENT` in `.env`, set by the user): `set -a; . ./.env; set +a; PYTHONPATH=src python scripts/fetch_filings.py`
  Expected: 65 lines, total written in the ~10k–15k range; spot-check `data/filings/AAPL/` has a 2024-10-31 accession with non-empty `ex99` containing "net sales".
- [ ] **Step 7:** Commit `src/rhagent/edgar.py scripts/fetch_filings.py tests/test_edgar.py`: `feat: EDGAR 8-K fetch + cache for the text-signal model`.

### Task 3: `rhagent.text_signal` — timing, labels, splits, pass-bar metric

**Files:**
- Create: `src/rhagent/text_signal.py`
- Test: `tests/test_text_signal.py`

**Interfaces:**
- Consumes: cached JSON from Task 2; `rhagent.data._read_csv` for `data/<SYM>.csv`.
- Produces:
  - `ACCEPTED_TZ: str` — the timezone `acceptanceDateTime` is really in (`"UTC"` or `"America/New_York"`), set from Step 6's live check.
  - `entry_date(accepted: str, trading_days: pd.DatetimeIndex) -> pd.Timestamp | None` — first trading day whose 09:30 New York open is strictly after the acceptance instant; `None` if none in range.
  - `label(sym: str, entry: pd.Timestamp, bars: dict[str, pd.DataFrame], horizon: int = 5, cost_bps: float = 7.0) -> float | None` — per Global Constraints; `None` if `entry + horizon−1` is past the symbol's last bar.
  - `build_dataset(filings_dir="data/filings", bars: dict[str, pd.DataFrame]) -> pd.DataFrame` — one row per filing: `symbol, accession, accepted, entry, label_end, items (str, space-joined), text (ex99 + "\n" + main), label`; rows with `label is None` dropped.
  - `SPLITS: dict[str, tuple[str, str]]` — `{"train": ("2005-01-01","2018-12-31"), "validation": ("2019-01-01","2021-12-31"), "holdout": ("2022-01-01","2025-05-31")}`.
  - `split(df: pd.DataFrame, name: str) -> pd.DataFrame` — rows with `accepted` date in the split's range AND `label_end` < the next split's start (holdout: ≤ 2025-05-31).
  - `pass_bar(scores: pd.Series, df: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict` → `{"ic": float, "ic_lo": float, "ic_hi": float, "tercile_spread": float, "n": int, "passed": bool}`; IC = Spearman(scores, df.label); CI by resampling calendar months (of `entry`) with replacement; `passed = ic_lo > 0 and tercile_spread > 0`.

- [ ] **Step 1: Write failing tests** (synthetic trading calendar + bars; no network):
  - `test_entry_after_close_is_next_day` — accepted Thursday 16:30 New York → entry = Friday.
  - `test_entry_premarket_is_same_day` — accepted Tuesday 07:00 New York → entry = Tuesday.
  - `test_entry_weekend_is_monday` — accepted Saturday → entry = Monday; holiday Monday missing from `trading_days` → Tuesday.
  - `test_entry_exactly_at_open_is_next_day` — accepted 09:30:00 New York → next trading day (strictly after).
  - `test_label_value` — one symbol open[entry]=100, close[entry+4]=110, basket same-window mean = 0.05 → `0.10 − 0.05 − 0.0014 = 0.0486` (approx 1e-12).
  - `test_label_past_end_is_none` — entry 3 bars before the last bar → `None`; `build_dataset` drops that row.
  - `test_split_respects_label_end` — filing accepted 2018-12-28 whose `label_end` is 2019-01-04 is in neither train nor validation.
  - `test_pass_bar_perfect_and_null` — scores = labels → `ic == 1`, `passed`; scores = shuffled labels on 2,000 rows → `ic_lo < 0 < ic_hi`, not `passed`.
- [ ] **Step 2:** `PYTHONPATH=src python -m pytest tests/test_text_signal.py -q` → FAIL.
- [ ] **Step 3:** Implement `src/rhagent/text_signal.py` per the interfaces (pandas `tz_localize/tz_convert`, `scipy`-free Spearman via `rank().corr()`).
- [ ] **Step 4:** Re-run → PASS; full suite PASS.
- [ ] **Step 5:** Add `test_accepted_tz_known_filing` to `tests/test_text_signal.py`: AAPL's FY2024 Q4 earnings 8-K (filed 2024-10-31, released after the close) → with `ACCEPTED_TZ`, `entry_date` = 2024-11-01. Use the `accepted` string from the cached file as a literal fixture.
- [ ] **Step 6:** Live check: print `accepted` for that cached AAPL filing. If its clock time reads ~16:30 it is Eastern → `ACCEPTED_TZ = "America/New_York"`; if ~20:30 it is UTC → `"UTC"`. Set the constant accordingly; Step 5's test must PASS either way.
- [ ] **Step 7:** Commit: `feat: text-signal timing, labels, splits and pass bar`.

### Task 4: Stage B experiment and verdict

**Files:**
- Create: `experiments/text_signal_b.py`
- Modify: `experiments/README.md` (run command + log row)
- Test: `tests/test_text_signal_b.py`

**Interfaces:**
- Consumes: `text_signal.build_dataset`, `split`, `pass_bar`, `entry`; `ledger.record`; `rhagent.backtest.net_returns`.
- Produces:
  - `fit_predict(train: pd.DataFrame, test: pd.DataFrame, C: float, max_features: int) -> pd.Series` — sklearn `TfidfVectorizer(ngram_range=(1,2), max_features=max_features, sublinear_tf=True, min_df=5)` on `text` (fit on train only) hstacked with one-hot `items`; `LogisticRegression(C=C, max_iter=2000)` on `label > 0`; returns P(label>0) indexed like `test`.
  - `daily_series(df: pd.DataFrame, scores: pd.Series, threshold: float, bars) -> pd.Series` — per symbol, position 1 on the 5 decision dates (trading day before `entry` through `entry+3`, so `net_returns(..., fill="next_open")` earns entry-open → close of `entry+4`), union of overlapping windows, 0 otherwise; `net_returns(cost_bps=7, fill="next_open")` per symbol; equal-weight mean over the 65 names per day.
  - CLI: default = tune on validation; `--holdout` = refit on train+validation with the chosen params and score holdout once.

- [ ] **Step 1: Write failing tests** (synthetic dataset, no network):
  - `test_vocab_fit_on_train_only` — a token present only in the test frame gets no column (vectorizer vocabulary ⊆ train tokens).
  - `test_learns_planted_word` — 600 synthetic rows where text contains `"raisedguidance"` iff label > 0 → validation `pass_bar(...)["passed"]` is True.
  - `test_daily_series_positions` — one filing, entry = day 10 → positions are 1 exactly on days 9–13 for that symbol, 0 elsewhere.
- [ ] **Step 2:** `PYTHONPATH=src uv run --with-requirements requirements.txt --with scikit-learn python -m pytest tests/test_text_signal_b.py -q` → FAIL.
- [ ] **Step 3:** Implement `experiments/text_signal_b.py`. Tuning grid: `C ∈ {0.01, 0.1, 1, 10}`, `max_features ∈ {20_000, 100_000}`; pick the pair with the highest validation IC. `threshold` = the train-score 2/3 quantile (top tercile). Default run records ledger variant `b.validation`; `--holdout` records `b.holdout`. Config dict in each row: `{"C", "max_features", "threshold", **pass_bar_result}`.
- [ ] **Step 4:** Re-run tests → PASS; full suite PASS.
- [ ] **Step 5:** Validation run: `PYTHONPATH=src uv run --with-requirements requirements.txt --with scikit-learn python experiments/text_signal_b.py`
  Expected: prints the grid with validation IC per pair, the chosen pair, one ledger row `b.validation`.
- [ ] **Step 6:** Holdout run, once: same command with `--holdout`. Expected: one ledger row `b.holdout` and a printed line `PASS` or `FAIL` with `ic, ic_lo, ic_hi, tercile_spread, n`.
- [ ] **Step 7:** Add the log row to `experiments/README.md` (Date 2026-11-22-or-run-date, `text_signal_b`, the bar from Global Constraints verbatim, verdict with the holdout numbers) and the run command to its command block.
- [ ] **Step 8:** Commit `experiments/text_signal_b.py experiments/README.md experiments/results.jsonl experiments/runs tests/test_text_signal_b.py`: `exp: text_signal Stage B -- <PASS|FAIL>`.
- [ ] **Step 9:** Report the verdict to the user. PASS → next is the Stage A + live-record plan. FAIL → stop; Stage A is not built (spec).
