"""Stage B of the text-signal model: does 8-K text predict 5-day excess returns?

Word-count baseline -- TF-IDF over the filing text plus one-hot 8-K item codes,
L2 logistic regression on P(label > 0). Tuned on validation only. The holdout
is scored once, with --holdout, using the parameters the validation run chose.
Spec: docs/superpowers/specs/2026-11-22-text-signal-model-design.md.

Prices come from a RESEARCH cache (--prices-dir, default data_long), never
from data/ -- that is the live daily cache, and reading a deep history there
is what hung the daily run.

Pass bar (fixed before the first run, tightened 2026-12-04): holdout pooled
rank IC 95% month-block bootstrap CI lower bound > 0, AND top-minus-bottom
tercile mean label > 0, AND within-symbol rank IC CI lower bound > 0, AND
pooled rank IC minus the symbol-only baseline's (C=10) point AND CI lower
bound > 0. --holdout refuses unless the last b.validation ledger row records
a tightened-bar pass.

    PYTHONPATH=src uv run --with-requirements requirements.txt --with scikit-learn \
        python experiments/text_signal_b.py            # tune on validation
    ... python experiments/text_signal_b.py --holdout  # once, at the end
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ledger  # noqa: E402
from rhagent import text_signal as ts  # noqa: E402
from rhagent.backtest import net_returns  # noqa: E402
from rhagent.config import load as load_config  # noqa: E402
from rhagent.data import _read_csv  # noqa: E402

GRID = [(C, mf) for C in (0.01, 0.1, 1.0, 10.0) for mf in (20_000, 100_000)]
HOLD_DAYS = 5
COST_BPS = 7.0
HOLDOUT_START = ts.SPLITS["holdout"][0]


def fit_vectorizers(train: pd.DataFrame, max_features: int):
    tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=max_features,
                            sublinear_tf=True, min_df=5).fit(train["text"])
    items = CountVectorizer(token_pattern=r"[^ ]+", binary=True).fit(train["items"])
    return tfidf, items


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, C: float,
                max_features: int) -> pd.Series:
    tfidf, items = fit_vectorizers(train, max_features)
    X = lambda d: hstack([tfidf.transform(d["text"]), items.transform(d["items"])]).tocsr()  # noqa: E731
    model = LogisticRegression(C=C, max_iter=2000).fit(X(train), train["label"] > 0)
    return pd.Series(model.predict_proba(X(test))[:, 1], index=test.index)


def symbol_only_scores(fit_on: pd.DataFrame, test: pd.DataFrame,
                       C: float = 10.0) -> pd.Series:
    """Identity baseline: logistic regression on a one-hot of `symbol`, fit on
    fit_on only, C fixed at 10 (not the text model's tuned C). On a fixed
    large-cap universe this is survivorship, not signal."""
    vec = CountVectorizer(token_pattern=r"[^ ]+", binary=True).fit(fit_on["symbol"])
    model = LogisticRegression(C=C, max_iter=2000).fit(
        vec.transform(fit_on["symbol"]), fit_on["label"] > 0)
    return pd.Series(model.predict_proba(vec.transform(test["symbol"]))[:, 1],
                     index=test.index)


def positions(df: pd.DataFrame, scores: pd.Series, threshold: float,
              days: dict[str, pd.DatetimeIndex]) -> tuple[dict[str, pd.Series], int]:
    """Hold 1 on decision dates entry-1 .. entry+3: with next_open fills that
    earns open[entry] -> close[entry+4], the label's window. Overlaps union.

    A filing whose entry is the FIRST cached bar has no entry-1 decision date;
    it is skipped and counted, never clipped to bar 0 (that would charge a
    buy cost on a day the model could not have decided)."""
    out = {s: pd.Series(0.0, index=idx) for s, idx in days.items()}
    skipped = 0
    for key, row in df[scores.reindex(df.index) > threshold].iterrows():
        idx = days.get(row["symbol"])
        if idx is None or row["entry"] not in idx:
            continue
        i = idx.get_loc(row["entry"])
        if i == 0:
            skipped += 1
            continue
        out[row["symbol"]].iloc[i - 1: i + HOLD_DAYS - 1] = 1.0
    return out, skipped


def daily_series(df: pd.DataFrame, scores: pd.Series, threshold: float,
                 bars: dict[str, pd.DataFrame]) -> pd.Series:
    pos, skipped = positions(df, scores, threshold,
                             {s: b.index for s, b in bars.items()})
    if skipped:
        print(f"positions: skipped {skipped} filings whose entry is the first "
              "cached bar (no entry-1 decision date)")
    # hi is the last label_end, kept inside the window so the exit-day turnover
    # fee is counted by net_returns.
    lo, hi = df["entry"].min() - pd.Timedelta(days=7), df["label_end"].max()
    nets = {s: net_returns(bars[s], pos[s], cost_bps=COST_BPS, fill="next_open")
            for s in bars}
    return pd.concat(nets, axis=1).loc[lo:hi].mean(axis=1).dropna()


def _load(prices_dir: str, label_end_before: str | None = None):
    pdir = Path(prices_dir)
    files = sorted(pdir.glob("*.csv")) if pdir.is_dir() else []
    if not files:
        sys.exit(f"--prices-dir {prices_dir}: missing or contains no <SYM>.csv "
                 "files (fetch with experiments/fetch_prices.py)")
    universe = set(load_config().strategy.universe)
    bars = {}
    for f in files:
        if f.stem in universe:
            bars[f.stem] = _read_csv(f)
    if not bars:
        sys.exit(f"--prices-dir {prices_dir}: no CSVs match the universe")
    late = 0
    for s in sorted(bars):
        b = bars[s]
        first, last = b.index[0], b.index[-1]
        late += first > pd.Timestamp("2005-01-31")
        print(f"prices {s}: {first.date()} -> {last.date()} ({len(b)} bars)")
    print(f"prices-dir={prices_dir}: {len(bars)} symbols, {late} with first "
          "bar after 2005-01-31")
    df = ts.build_dataset("data/filings", bars, label_end_before=label_end_before)
    return bars, df


def _ledger_rows() -> list[dict]:
    if not ledger.LEDGER.exists():
        return []
    return [json.loads(x) for x in ledger.LEDGER.read_text().splitlines()]


def _last_validation() -> dict:
    rows = [r for r in _ledger_rows() if r["experiment"] == "text_signal_b"
            and r["variant"] == "b.validation"]
    if not rows:
        sys.exit("run the validation pass first (no b.validation row in the ledger)")
    return rows[-1]["config"]


def _refuse_if_holdout_done() -> None:
    if any(r["experiment"] == "text_signal_b" and r["variant"] == "b.holdout"
           for r in _ledger_rows()):
        sys.exit("--holdout refused: the ledger already has a b.holdout row; "
                 "the holdout is scored once")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="text_signal_b")
    p.add_argument("--holdout", action="store_true",
                   help="score the holdout ONCE with the validation-chosen params")
    p.add_argument("--prices-dir", default="data_long",
                   help="research price cache (<SYM>.csv); never data/")
    args = p.parse_args(sys.argv[1:] if argv is None else argv)

    holdout_cfg = None
    if args.holdout:
        _refuse_if_holdout_done()
        holdout_cfg = _last_validation()
        if holdout_cfg.get("tightened", {}).get("passed") is not True:
            sys.exit("--holdout refused: the last b.validation ledger row has "
                     "no tightened-bar pass (config['tightened']['passed'] is "
                     "not true); re-run the validation pass first")
        # The once-only holdout run computes holdout labels; the validation run
        # seals them via label_end_before.
        bars, df = _load(args.prices_dir)
    else:
        bars, df = _load(args.prices_dir, label_end_before=HOLDOUT_START)
    train, val = ts.split(df, "train"), ts.split(df, "validation")
    print(f"filings with labels: {len(df)}  train={len(train)}  validation={len(val)}")

    if not args.holdout:
        grid = []
        for C, mf in GRID:
            r = ts.pass_bar(fit_predict(train, val, C, mf), val, n_boot=200)
            grid.append({"C": C, "max_features": mf, **r})
            print(f"C={C:<6} max_features={mf:<7} ic={r['ic']:+.4f} "
                  f"[{r['ic_lo']:+.4f}, {r['ic_hi']:+.4f}] "
                  f"spread={r['tercile_spread']:+.5f} n={r['n']}")
        best = max(grid, key=lambda g: g["ic"] if np.isfinite(g["ic"]) else -np.inf)
        C, mf = best["C"], best["max_features"]
        fit_on, test, variant = train, val, "b.validation"
    else:
        C, mf = holdout_cfg["C"], holdout_cfg["max_features"]
        fit_on, test, variant = pd.concat([train, val]), ts.split(df, "holdout"), "b.holdout"
        print(f"holdout={len(test)} using validation-chosen C={C} max_features={mf}")

    threshold = float(np.quantile(fit_predict(fit_on, fit_on, C, mf), 2 / 3))
    scores = fit_predict(fit_on, test, C, mf)
    res = ts.pass_bar(scores, test)
    sym_scores = symbol_only_scores(fit_on, test)
    res_sym = ts.pass_bar(sym_scores, test)
    tight = ts.tightened_bar(scores, sym_scores, test)
    net = daily_series(test, scores, threshold, bars)
    config = {"C": C, "max_features": mf, "threshold": threshold, **res,
              "tightened": tight, "symbol_only": res_sym}
    if not args.holdout:
        config["grid"] = grid
    ledger.record("text_signal_b", variant, net, config)
    verdict = "PASS" if tight["passed"] else "FAIL"
    print(f"{variant} tightened bar:")
    print(f"  line1 pooled IC:          {tight['ic']:+.4f} "
          f"[{tight['ic_lo']:+.4f}, {tight['ic_hi']:+.4f}]")
    print(f"  line2 tercile spread:     {tight['tercile_spread']:+.5f}")
    print(f"  line3 within-symbol IC:   {tight['within_ic']:+.4f} "
          f"[{tight['within_lo']:+.4f}, {tight['within_hi']:+.4f}]")
    print(f"  line4 dIC vs symbol-only: {tight['d_ic']:+.4f} "
          f"[{tight['d_ic_lo']:+.4f}, {tight['d_ic_hi']:+.4f}]")
    print(f"{variant}: {verdict}")
    for r in (res, res_sym, tight):
        if r.get("note"):
            print(f"note: {r['note']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
