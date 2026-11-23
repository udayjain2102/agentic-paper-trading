"""Stage B of the text-signal model: does 8-K text predict 5-day excess returns?

Word-count baseline -- TF-IDF over the filing text plus one-hot 8-K item codes,
L2 logistic regression on P(label > 0). Tuned on validation only. The holdout
is scored once, with --holdout, using the parameters the validation run chose.
Spec: docs/superpowers/specs/2026-11-22-text-signal-model-design.md.

Pass bar (fixed before the first run): holdout Spearman rank IC 95% month-block
bootstrap CI lower bound > 0, AND top-minus-bottom tercile mean label > 0.

    PYTHONPATH=src uv run --with-requirements requirements.txt --with scikit-learn \\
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


def positions(df: pd.DataFrame, scores: pd.Series, threshold: float,
              days: dict[str, pd.DatetimeIndex]) -> dict[str, pd.Series]:
    """Hold 1 on decision dates entry-1 .. entry+3: with next_open fills that
    earns open[entry] -> close[entry+4], the label's window. Overlaps union."""
    out = {s: pd.Series(0.0, index=idx) for s, idx in days.items()}
    for key, row in df[scores.reindex(df.index) > threshold].iterrows():
        idx = days.get(row["symbol"])
        if idx is None or row["entry"] not in idx:
            continue
        i = idx.get_loc(row["entry"])
        out[row["symbol"]].iloc[max(i - 1, 0): i + HOLD_DAYS - 1] = 1.0
    return out


def daily_series(df: pd.DataFrame, scores: pd.Series, threshold: float,
                 bars: dict[str, pd.DataFrame]) -> pd.Series:
    pos = positions(df, scores, threshold, {s: b.index for s, b in bars.items()})
    lo, hi = df["entry"].min() - pd.Timedelta(days=7), df["label_end"].max()
    nets = {s: net_returns(bars[s], pos[s], cost_bps=COST_BPS, fill="next_open")
            for s in bars}
    return pd.concat(nets, axis=1).loc[lo:hi].mean(axis=1).dropna()


def _load():
    bars = {s: _read_csv(Path("data") / f"{s}.csv")
            for s in load_config().strategy.universe}
    return bars, ts.build_dataset("data/filings", bars)


def _last_validation() -> dict:
    rows = [json.loads(x) for x in ledger.LEDGER.read_text().splitlines()]
    rows = [r for r in rows if r["experiment"] == "text_signal_b"
            and r["variant"] == "b.validation"]
    if not rows:
        sys.exit("run the validation pass first (no b.validation row in the ledger)")
    return rows[-1]["config"]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="text_signal_b")
    p.add_argument("--holdout", action="store_true",
                   help="score the holdout ONCE with the validation-chosen params")
    args = p.parse_args(sys.argv[1:] if argv is None else argv)

    bars, df = _load()
    train, val = ts.split(df, "train"), ts.split(df, "validation")
    print(f"filings with labels: {len(df)}  train={len(train)}  validation={len(val)}")

    if not args.holdout:
        best = None
        for C, mf in GRID:
            r = ts.pass_bar(fit_predict(train, val, C, mf), val, n_boot=200)
            print(f"C={C:<6} max_features={mf:<7} val IC={r['ic']:+.4f}")
            if best is None or r["ic"] > best[0]:
                best = (r["ic"], C, mf)
        _, C, mf = best
        fit_on, test, variant = train, val, "b.validation"
    else:
        cfg = _last_validation()
        C, mf = cfg["C"], cfg["max_features"]
        fit_on, test, variant = pd.concat([train, val]), ts.split(df, "holdout"), "b.holdout"
        print(f"holdout={len(test)} using validation-chosen C={C} max_features={mf}")

    threshold = float(np.quantile(fit_predict(fit_on, fit_on, C, mf), 2 / 3))
    scores = fit_predict(fit_on, test, C, mf)
    res = ts.pass_bar(scores, test)
    net = daily_series(test, scores, threshold, bars)
    ledger.record("text_signal_b", variant, net,
                  {"C": C, "max_features": mf, "threshold": threshold, **res})
    verdict = "PASS" if res["passed"] else "FAIL"
    print(f"{variant}: {verdict}  ic={res['ic']:+.4f} [{res['ic_lo']:+.4f}, "
          f"{res['ic_hi']:+.4f}]  tercile_spread={res['tercile_spread']:+.5f}  n={res['n']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
