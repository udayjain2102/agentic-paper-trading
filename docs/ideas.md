# Ideas board

One entry per hypothesis: where it stands, the bar it is judged by, what to know
before trusting it, and what happened to it. Adapted from the card protocol in
GiacomoGhi/ath-quant-desk (2026-12-03), minus its agents and platform.

Rules:

- **Bar before data.** An idea gets an entry, with a link to its bar, before its
  first scored run. The bar is never edited after that.
- **Hold-out once.** A hold-out or judgment run happens once. A fail retires the
  idea; it is never retuned. A variant is a new entry with its own bar.
- **Warnings travel.** A finding that doesn't fail the bar but matters goes under
  Warnings, one dated line each. Nobody removes one; anything built on the idea
  repeats them.
- **Nothing is deleted.** Retired ideas move to the bottom with the date and reason.
- **Log every step.** One line per step, newest last:
  `2026-12-03 · who · what happened → stage`.

Stages: `spec` → `built` → `validation` → `hold-out` / `forward record` →
`judged` → `live` (guarded, small money) or `retired`.

## Active

### mean_reversion_real — forward record

- Bar: README, "The bar, written down (2026-09-03)". Judged on the first run on
  or after **2027-02-02**.
- Warnings:
  - 2026-11-13 · `pit_universe` · on a yearly-rebuilt top-65 list the backtest
    Sharpe was 0.36 vs 0.54 on the fixed 65: about a third of the fixed-list
    result is hindsight in picking the names. Delisted names are still missing,
    so even 0.36 is an upper bound.
  - 2026-11-13 · `other_markets` · the rule is weaker off the chosen names
    (Sharpe 0.38 on 200 other US stocks, CI -0.03 to 0.81).
- Log:
  - 2026-07-21 · forward record started (7bp, next-open fills)
  - 2026-09-03 · bar written down

### agent — forward record (control LLM)

- Bar: README, same section. Judged on or after **2027-02-02**.
- Warnings (the model switches also apply to `agent_ctx`):
  - The decider changed twice: the original 49b model until 2026-09-03,
    `nemotron-3-super-120b-a12b` until it stopped being served on 2026-10-19,
    then `nemotron-3.5-super-vl-120b-a12b` from 2026-11-12 (`docs/ARCHITECTURE.md`).
  - Every call failed from 2026-10-28 through 2026-11-04 (0 good decisions a
    day; `docs/agent-v2.md`). That counts against bar criterion 3, fewer than 10%
    of candidate days excluded.
- Log:
  - 2026-07-24 · forward record started
  - 2026-09-03 · bar written down; first model switch
  - 2026-11-12 · second model switch

### agent_ctx — forward record (LLM plus market context)

- Bar: README, same section, criterion 4 is the hypothesis. Judged on or after
  **2027-03-02**.
- Warnings:
  - 2026-12-03 · 39 of the 90 scored days it needs. Every record's last day on
    `paper-state` is 2026-11-11, because the daily run hangs. 59 trading days
    are left before 2027-03-02, so it can miss at most 8 more. The same hang
    eats the margins of the 2027-02-02 records: `mean_reversion_real` has 81 of
    110 days with 40 left, and `agent` has 64 of 90.
- Log:
  - 2026-09-03 · first scored day on `paper-state` (README says started 2026-09-04)

### text_signal — Stage B built, not run

- Bar: `docs/superpowers/specs/2026-11-22-text-signal-model-design.md`,
  "Pass bar". Hold-out is 2022-01-01 to 2025-05-31, scored once with
  `experiments/text_signal_b.py --holdout`.
- Warnings:
  - 2026-11-22 · the 65 names are today's large caps over the whole window, so
    any backtest figure is an upper bound.
- Log:
  - 2026-11-22 · spec and Stage B plan written; staged B → A chosen by the user
  - 2026-11-22 · EDGAR fetch, labels, splits, pass bar and Stage B harness built
    (branch `text-signal-model`) → validation
  - 2026-12-03 · no `text_signal` rows in `experiments/results.jsonl` yet:
    validation and hold-out both unrun

### mean_reversion — forward record, continuity only (not judged)

- Warnings:
  - 2026-09-17 · the daily "2026-07-09 recomputes to" drift line is XOM leaving
    the universe (66 → 65 names). Known; the user chose to keep the line.
  - 1bp close fills flatter the result; `mean_reversion_real` is the honest number.

## Retired

- 2026-12-03 · `model` · no judgment date, no days ever saved, backtest rank IC ≈ 0.
- 2026-12-03 · `agent_open` · no judgment date; spent rate limit the judged records need.
- 2026-12-03 · `agent_v2` · no judgment date; same rate-limit cost.
- 2026-12-03 · `momentum` · only used as a test fixture.
- 2026-11-13 · `trade_filter`, `trade_filter_split` · failed their bars
  (see `experiments/README.md`).
