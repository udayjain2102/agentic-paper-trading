"""Golden replay: tick the four judged forward records over frozen bars.

Replays the last N trading days of a bar cache through the real
rhagent.forward tick path (tick_and_reflect, the same call paper_cron.sh makes
via `python -m rhagent.forward`), one tick per day with `today` fixed to that
day's bar date. The bars are frozen: each tick sees only a byte-exact prefix of
the source CSVs, copied into a scratch cache, and any attempt to fetch raises.

The two agent records stub the NVIDIA endpoint itself: openai.OpenAI is replaced
by a fake client, so the real nvidia_complete still builds every request. The
stub hashes the whole chat.completions.create request (model, max_tokens,
temperature, extra_body, and every message including the system message), so a
change to any prompt or request setting changes the stub's answer. It picks
target -1/0/1 from sha256(seed + request), and fails about 1 call in 12 on its
first sight of a request so the retry path is exercised.

Hashed, per record (<out>/<record>/): returns.csv, pos_*.csv, decisions.jsonl,
run.json and trades.jsonl; plus the reflection memory each agent record writes,
<out>/<record>_memory*.md. The sha256 of each is printed and written to
<out>/hashes.json. Run it on main and on a branch, with two different --out dirs
(each run wipes its --out), and diff the two hashes.json files: any difference
means a judged record changed.

    PYTHONPATH=src python scripts/golden_replay.py --data-dir data --out /tmp/golden-main
    PYTHONPATH=src python scripts/golden_replay.py --data-dir data --out /tmp/golden-branch
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import shutil
import sys
import tempfile
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import openai

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from rhagent import engine as _engine  # noqa: E402
from rhagent import forward  # noqa: E402
from rhagent.config import load  # noqa: E402

# (eval_id, engine, cost_bps, fill, market_context) -- mirrors paper_cron.sh.
RECORDS = [
    ("mean_reversion", None, 1.0, "close", False),
    ("mean_reversion_real", None, 7.0, "next_open", False),
    ("agent", "agent", None, None, False),
    ("agent_ctx", "agent", None, None, True),
]
HASHED = ("returns.csv", "pos_*.csv", "decisions.jsonl", "run.json", "trades.jsonl")


def make_stub(seed: str = "golden"):
    """A deterministic stand-in for the chat endpoint: reply(request) -> text, where
    request is the full chat.completions.create kwargs."""
    seen: set[str] = set()

    def reply(request: dict) -> str:
        prompt = request["messages"][-1]["content"]
        key = json.dumps(request, sort_keys=True, default=str)
        h = hashlib.sha256((seed + key).encode()).hexdigest()
        if prompt.startswith("You are reviewing your own"):
            return f"- stub lesson {h[:8]}"
        first = key not in seen
        seen.add(key)
        if first and int(h[8:12], 16) % 12 == 0:
            return "stub: no json here"
        target = int(h[:8], 16) % 3 - 1
        return json.dumps({"target": target, "reason": f"stub {h[:8]}"})

    return reply


@contextmanager
def stub_model(seed: str = "golden"):
    reply = make_stub(seed)

    def create(**request):
        msg = SimpleNamespace(content=reply(request))
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=msg)],
                               usage=SimpleNamespace(completion_tokens=0))

    class FakeOpenAI:
        def __init__(self, *a, **k):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=create))

    orig_client, orig_pace = openai.OpenAI, _engine._pace
    openai.OpenAI, _engine._pace = FakeOpenAI, (lambda: None)
    try:
        yield reply
    finally:
        openai.OpenAI, _engine._pace = orig_client, orig_pace


def _no_fetch(symbols, start, end):
    raise RuntimeError(f"golden replay is offline; missing bars for {symbols}")


def _read_frozen(data_dir: Path, symbols: list[str]) -> dict[str, tuple[str, list[str]]]:
    """header + raw data lines per symbol, read once (source is never re-read)."""
    out = {}
    for s in symbols:
        lines = (data_dir / f"{s}.csv").read_text().splitlines(keepends=True)
        out[s] = (lines[0], lines[1:])
    return out


def _write_prefix(frozen, cache: Path, day: str) -> None:
    for s, (header, rows) in frozen.items():
        keep = [r for r in rows if r[:10] <= day]
        (cache / f"{s}.csv").write_text(header + "".join(keep))


def _symbols(cfg, data_dir: Path, symbols: list[str] | None) -> list[str]:
    if symbols:
        return symbols
    have = {p.stem for p in data_dir.glob("*.csv")}
    if set(cfg.strategy.universe) <= have:
        return list(cfg.strategy.universe)
    return sorted(have)


def replay(data_dir: str | Path, out_dir: str | Path, *, ticks: int = 20,
           symbols: list[str] | None = None, seed: str = "golden",
           config_path: str | Path = ROOT / "config.yaml") -> dict[str, str]:
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    cfg = load(config_path)
    syms = _symbols(cfg, data_dir, symbols)
    cfg = dataclasses.replace(
        cfg, strategy=dataclasses.replace(cfg.strategy, universe=syms))
    frozen = _read_frozen(data_dir, syms)
    days = sorted({r[:10] for _, rows in frozen.values() for r in rows})[-ticks:]
    if not days:
        raise SystemExit(f"no bars found in {data_dir}")
    src, dst = data_dir.resolve(), out_dir.resolve()
    if src == dst or dst in src.parents:
        raise SystemExit(f"--out {out_dir} would delete the bar cache {data_dir}")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp)
        for eval_id, eng, cost, fill, ctx in RECORDS:
            eval_dir = out_dir / eval_id
            engine = eng or cfg.strategy.name
            with stub_model(f"{seed}:{eval_id}"):
                for day in days:
                    _write_prefix(frozen, cache, day)
                    agent = (forward._build_agent(cfg, market_context=True)
                             if ctx else None)
                    forward.tick_and_reflect(
                        cfg, eval_dir, cost, engine=engine, fill=fill,
                        fetch=_no_fetch, today=date.fromisoformat(day),
                        cache_dir=cache, agent=agent,
                        memory_path=str(out_dir / f"{eval_id}_memory.md"))
    return hashes(out_dir)


def hashes(out_dir: str | Path) -> dict[str, str]:
    out_dir = Path(out_dir)
    found = {}
    for eval_id, *_ in RECORDS:
        for pat in HASHED:
            for f in sorted((out_dir / eval_id).glob(pat)):
                found[f"{eval_id}/{f.name}"] = hashlib.sha256(f.read_bytes()).hexdigest()
        for f in sorted(out_dir.glob(f"{eval_id}_memory*.md")):
            found[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
    return dict(sorted(found.items()))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="golden_replay")
    p.add_argument("--data-dir", required=True, help="bar cache (<SYM>.csv files); read only")
    p.add_argument("--out", required=True, help="output dir (wiped and rewritten)")
    p.add_argument("--ticks", type=int, default=20, help="trading days to replay")
    p.add_argument("--symbols", nargs="*", default=None,
                   help="default: config universe if fully cached, else every CSV")
    p.add_argument("--seed", default="golden")
    args = p.parse_args(argv)
    h = replay(args.data_dir, args.out, ticks=args.ticks, symbols=args.symbols,
               seed=args.seed)
    (Path(args.out) / "hashes.json").write_text(json.dumps(h, indent=2) + "\n")
    for k, v in h.items():
        print(f"{v}  {k}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
