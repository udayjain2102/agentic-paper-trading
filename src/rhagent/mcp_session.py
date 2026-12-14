"""Read-only Robinhood transport. The only callable tool is equity price history."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import sys
from functools import partial
from typing import Iterator

from .evidence import parse_json

ENDPOINT = "https://agent.robinhood.com/mcp/trading"
READ_TOOLS = ("get_accounts", "get_portfolio", "get_realized_pnl", "get_equity_positions",
              "get_equity_orders", "get_equity_quotes", "get_equity_historicals")


def _payload(result) -> dict:
    if result.is_error:
        raise ValueError("market-data provider reported an error")
    data = result.structured_content
    if data is None and len(result.content) == 1 and result.content[0].type == "text":
        data = parse_json(result.content[0].text)
    if not isinstance(data, dict) or not isinstance(data.get("data", data), dict):
        raise ValueError("missing or ambiguous market data")
    return data


class MarketData:
    def __init__(self, portal, session):
        self._bars = partial(portal.call, session.call_tool, "get_equity_historicals")
        self._list = lambda params: portal.call(partial(session.list_tools, params=params))

    def historicals(self, symbols, start, end) -> dict:
        result = self._bars({
            "symbols": list(symbols), "start_time": f"{start}T00:00:00Z",
            "end_time": f"{end}T00:00:00Z", "interval": "day", "adjustment_type": "split",
        })
        return _payload(result)

    def describe(self) -> dict:
        """Inspect published schemas without requesting account or order data."""
        from mcp.types import PaginatedRequestParams

        found = {}
        seen = set()
        cursor = None
        while True:
            page = self._list(PaginatedRequestParams(cursor=cursor))
            for tool in page.tools:
                if tool.name not in READ_TOOLS:
                    continue
                if tool.name in found:
                    raise ValueError("duplicate broker tool")
                schema = json.dumps([tool.input_schema, tool.output_schema], sort_keys=True,
                                    allow_nan=False, separators=(",", ":"))
                found[tool.name] = {
                    "inputs": sorted(tool.input_schema.get("properties", {})),
                    "required": sorted(tool.input_schema.get("required", [])),
                    "outputs": sorted((tool.output_schema or {}).get("properties", {})),
                    "sha256": hashlib.sha256(schema.encode()).hexdigest(),
                }
            cursor = page.next_cursor
            if cursor is None:
                return found
            if not cursor or cursor in seen or len(seen) >= 100:
                raise ValueError("invalid broker tool pagination")
            seen.add(cursor)


@contextlib.asynccontextmanager
async def _open(token: str):
    from mcp import ClientSession
    from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

    async with create_mcp_http_client(headers={"Authorization": f"Bearer {token}"}) as client:
        async with streamable_http_client(ENDPOINT, http_client=client) as streams:
            async with ClientSession(*streams, read_timeout_seconds=30) as session:
                await session.initialize()
                yield session


@contextlib.contextmanager
def mcp_session(url: str, token: str) -> Iterator[MarketData]:
    if url not in (ENDPOINT, ENDPOINT + "/") or not token or any(c.isspace() for c in token):
        raise RuntimeError("A Robinhood token and the official trading MCP endpoint are required")
    from anyio.from_thread import start_blocking_portal

    with start_blocking_portal() as portal:
        with portal.wrap_async_context_manager(_open(token)) as session:
            yield MarketData(portal, session)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="List Robinhood read-tool schemas only")
    parser.add_argument("--schema-only", required=True, action="store_true")
    parser.parse_args(argv)
    from .config import load

    cfg = load()
    try:
        with mcp_session(cfg.mcp_url, cfg.mcp_token) as market:
            schemas = market.describe()
    except Exception as exc:
        print(f"Read-only schema check unavailable ({type(exc).__name__}). "
              "Check local authentication and endpoint. Order submission disabled.", file=sys.stderr)
        return 1
    missing = sorted(set(READ_TOOLS) - schemas.keys())
    print(json.dumps({"schemas": schemas, "missing": missing, "order_submission": "disabled",
                      "account_and_fill_semantics": "unverified"}, sort_keys=True, indent=2))
    return int(bool(missing))


if __name__ == "__main__":
    sys.exit(main())
