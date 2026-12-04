# Own text-signal model — design

Date: 2026-11-22. Status: draft, awaiting approval.

## Intent

Build our own small model that does one job: read a company's SEC 8-K filing and
say whether the stock is likely to beat trading cost over the next few days. No
API keys at run time, no hosted LLM — the model file is ours and runs on CPU in
the daily GitHub Actions job.

Why: every LLM record today (`agent`, `agent_ctx`, `agent_open`, `agent_v2`)
depends on NVIDIA's hosted API and key. And the price-only models (#68 logistic,
#73 MLP/LightGBM on ~18,900 stocks) found no signal on liquid names — rank IC
≈ 0. Price history of big stocks is already priced in, so a model of any size
sees noise. Filing text is the one input not yet tested that carries information
prices may not have absorbed yet.

The new record runs **alongside** the NVIDIA agent records until it earns a good
standing. Nothing is removed in this work.

## Goals

1. Answer, with a pass/fail bar fixed before the first run: does 8-K text predict
   short-horizon excess returns on our 65 names, after cost?
2. If yes: ship our own small model as a new forward record (`text_signal`),
   ticked daily in `paper_cron.sh`, keyless.
3. Record every stage's result in `experiments/` whether it passes or fails.

## Non-goals

- Replacing or touching the NVIDIA agent records, their judging dates
  (2027-02-02, 2027-03-02), or `NVIDIA_API_KEY`.
- News, social media, earnings-call transcripts, 10-K/10-Q text (v1 is 8-K only).
- Shorting, sizing beyond the existing binary 0/1 convention, real-money orders.
- Training a general-purpose LLM.

## Anti-goals (would be failure even if it "works")

- **Lookahead.** Any label or feature that uses information after the filing was
  public. Two traps specific to this project:
  - *Filing timing.* Many 8-Ks are accepted after the close. Entry must be the
    first open strictly after EDGAR's `acceptanceDateTime`, never that day's close.
  - *Teacher knowledge.* A pretrained LLM labeling 2015 filings may already "know"
    what happened to the stock afterwards from its training data. See Stage A.
- Touching the holdout before the final run, or tuning on it.
- A model that just copies the old agent's verdicts (agent `decisions.jsonl` is
  not a training target).

## Constraints

- Daily run: GitHub Actions, CPU only, no key. The Robinhood MCP does not work
  there (interactive sessions only), so it is not a data source for this record.
- Data source: SEC EDGAR, free and keyless, full history. EDGAR requires a
  `User-Agent` naming the requester; read it from env var `SEC_USER_AGENT` (set as
  a repo secret / local `.env`), never hard-code personal details. Respect SEC's
  10 requests/second limit.
- Model files stay out of `main`; they live with the price cache on `paper-state`
  (or a release asset if too big — see Stage A).
- Survivorship: the 65 names are today's large caps across the whole window, so
  backtest numbers are upper bounds (same caveat as #68).
- Follow `experiments/README.md`: bar fixed before the run, row recorded either way,
  never delete a row.

## Data

- **Filings:** for each of the 65 symbols in `config.yaml` `strategy.universe`,
  every 8-K from `data.sec.gov/submissions/CIK##########.json` (CIK via SEC's
  `company_tickers.json`), 2005 onward. Keep: accession number, form, item codes
  (the `items` field, e.g. 2.02 = results of operations), `acceptanceDateTime`,
  main document text, and exhibit 99.1 text when present (the press release — the
  most informative part of earnings 8-Ks). Strip HTML to plain text.
  Rough size: ~65 × 20 years × ~10/year ≈ 13k filings.
- **Cache:** `data/filings/<SYM>/<accession>.json` on `paper-state`, append-only,
  same refresh pattern as `data/<SYM>.csv` (fetch only what is missing).
- **Prices:** existing `data/<SYM>.csv` (10y on `paper-state`); extend to 2005
  with `scripts/fetch_long_history.py` for training depth.
- **Label (per filing):** excess return = (close at day 5 after entry ÷ next open
  after acceptance − 1) − same-window equal-weight return of the 65 names − 2×7bp.
  Horizon 5 trading days, cost 7bp per side (same basis as `mean_reversion_real`).
  Market-relative so the model is judged on stock picking, not market drift.
- **Splits (by filing acceptance date):**
  - train 2005-01-01 → 2018-12-31
  - validation 2019-01-01 → 2021-12-31 (all tuning happens here)
  - holdout 2022-01-01 → 2025-05-31 (touched once, at the end of each stage)
  - after 2025-05-31: left to the live forward record.
  A training row is allowed only if its label window ends before the split start
  (label-resolution rule, as in `pretrain.py`).

## Pass bar (fixed now, applies to both stages)

On the holdout, over all filings:

1. Spearman rank IC between model score and label, with a 95% block-bootstrap CI
   (blocks = calendar months). **Pass requires the CI lower bound > 0.**
2. Top-tercile minus bottom-tercile mean label > 0 (after cost, already in label).
3. Stage A additionally: IC beats Stage B's holdout IC, with the paired bootstrap
   CI of the difference above zero.

Fail on any line = record the row, stop that stage.

## Approaches considered

| | What | Trade-off |
|---|---|---|
| A only | Distilled small transformer straight away | Most "own LLM", but days of work, torch in CI and big downloads before knowing whether text carries any signal |
| B only | Word-count model (TF-IDF + logistic) | Builds in a day, numpy-only; misses meaning ("did not miss" ≈ "miss"), not really an LLM |
| **Staged B → A (chosen)** | B first as a cheap signal test; A only if B passes, and A must beat B | Same end state as A when text works, much cheaper when it doesn't |

Chosen by the user on 2026-11-22.

## Stage B — word-count baseline

- Features: TF-IDF over unigrams + bigrams of 8-K main text + exhibit 99.1
  (vocabulary fit on train only), plus one-hot 8-K item codes.
- Model: L2 logistic regression predicting P(label > 0). Regularization strength
  and vocabulary size tuned on validation only.
- Deps: scikit-learn, experiment-only via `uv run --with scikit-learn` like the
  existing experiments.
- Output: `experiments/text_signal_b.py`, ledger rows for validation and holdout.
- If it fails the bar: write the verdict into `experiments/README.md` log and stop.
  Stage A is not built.

## Stage A — distilled small transformer (only if B passes)

- **Student:** a pretrained small encoder (DistilBERT-size, ~66M weights),
  fine-tuned with a regression/classification head on the label above. Input:
  item codes + first 512 tokens of exhibit 99.1 (fallback: main text).
- **Teacher (distillation):** a larger open-weights model run once, locally on
  the Mac (e.g. via Ollama), labels each filing bullish / bearish / neutral with
  a short fixed prompt. The student trains on a weighted mix of teacher label
  and realized label; the weight is tuned on validation.
- **Teacher knowledge rule:** the teacher may "know" how a stock moved after an
  old filing. On *training* rows that is harmless — the realized outcome is a
  legitimate training target there anyway. So the teacher labels **training rows
  only**: it never labels validation or holdout filings and is never called at
  inference (live or backtest). Validation and holdout scores come from the
  student alone. Pretrained student weights (general text, pre-2020 corpus) are
  acceptable.
- **Shrink:** 8-bit dynamic quantization of the fine-tuned student (~70 MB). Must
  match the unquantized model's validation IC within noise.
- Deps: torch + transformers (CPU) in the daily job for this record only.
- Downloads (teacher and student weights, several GB) are asked for before they happen.

## Live record (after a stage passes)

- New engine `text` in `forward.py`, record dir `journal/forward/text_signal`,
  following the `_model_positions` freeze-to-disk contract (`pos_<SYM>.csv`,
  `decisions.jsonl`, legacy seeding — no back-deciding history).
- Daily: fetch new 8-Ks for the 65 names since the last tick, score each, and
  hold a symbol (target 1) for 5 trading days from the first open after
  acceptance when score > threshold (threshold fixed from validation); flat otherwise.
  Overlapping filings for one symbol extend the hold (union of windows) — builder's call, noted.
- Basis: `--cost-bps 7 --fill-mode next_open`.
- New guarded, non-fatal tick in `scripts/paper_cron.sh`, alongside the others;
  does not need `NVIDIA_API_KEY`.
- The model is frozen at ship time (no daily retraining in v1).
- Keep-or-kill: judged on the same footing as the other forward records; date to
  be set when it ships (recorded in docs, like #51).

## Left to the builder

- EDGAR HTML-to-text cleaning details, exhibit discovery within a filing.
- Exact TF-IDF settings and tuning grid (validation only).
- Teacher model choice and prompt, within the knowledge rule.
- Where Stage A weights live if too large for `paper-state`.

## Dependency outside this work

On 2026-11-22, the daily run was blocked before persistence while the agent tick
worked through the deep price cache. PR #79 later bounded the agent tick. Stage B
runs offline and uses its own research price cache.
