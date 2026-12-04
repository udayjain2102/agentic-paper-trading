"""Cache every 8-K for the strategy universe from SEC EDGAR (keyless).

Needs SEC_USER_AGENT (a contact string EDGAR requires). Safe to re-run:
cached filings are skipped, so a second run only fetches what is new.

    set -a; . ./.env; set +a
    PYTHONPATH=src python scripts/fetch_filings.py --since 2005-01-01
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rhagent.config import load as load_config  # noqa: E402
from rhagent.edgar import cache_filings, cik_map  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="fetch_filings")
    p.add_argument("--since", default="2005-01-01")
    p.add_argument("--cache-dir", default="data/filings")
    args = p.parse_args(sys.argv[1:] if argv is None else argv)

    ciks = cik_map()
    for sym in load_config().strategy.universe:
        cik = ciks.get(sym)
        if cik is None:
            print(f"!! no CIK for {sym}", file=sys.stderr)
            continue
        w, e = cache_filings(sym, cik, args.since, args.cache_dir)
        print(f"{sym}: written={w} skipped_empty={e}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
