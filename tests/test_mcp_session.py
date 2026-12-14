"""Exercise the installed MCP client against an in-memory HTTP transport, never a broker."""

import json
from datetime import date

import httpx2
from mcp import types
from mcp.client import streamable_http
import pytest

from rhagent import config, data, mcp_session, refresh


@pytest.fixture
def requests(monkeypatch):
    calls = []

    def respond(request):
        assert str(request.url) == mcp_session.ENDPOINT
        assert request.headers["Authorization"] == "Bearer simulated"
        assert request.method == "POST"
        msg = json.loads(request.content)
        calls.append(msg)
        method = msg["method"]
        if method == "initialize":
            result = {"protocolVersion": msg["params"]["protocolVersion"],
                      "capabilities": {"tools": {}}, "serverInfo": {"name": "fake", "version": "1"}}
        elif method == "notifications/initialized":
            return httpx2.Response(202)
        elif method == "tools/list":
            cursor = msg.get("params", {}).get("cursor")
            names = mcp_session.READ_TOOLS
            names = names[3:] if cursor else (*names[:3], "place_equity_order")
            result = {"tools": [{"name": name, "description": "provider private detail",
                                 "inputSchema": {"type": "object", "properties": {},
                                                 "description": "secret example"}} for name in names]}
            if not cursor:
                result["nextCursor"] = "history"
        elif method == "tools/call":
            assert msg["params"]["name"] == "get_equity_historicals"
            assert msg["params"]["arguments"]["symbols"] == ["AAA"]
            bar = {"begins_at": "2026-12-10T00:00:00Z", "open_price": "100", "close_price": "101",
                   "high_price": "102", "low_price": "98", "volume": 100}
            result = {"content": [], "structuredContent": {"data": {"results": [
                {"symbol": "AAA", "bars": [bar]}]}}}
        else:
            pytest.fail(method)
        return httpx2.Response(200, json={"jsonrpc": "2.0", "id": msg["id"], "result": result})

    def client(headers):
        return httpx2.AsyncClient(headers=headers, transport=httpx2.MockTransport(respond))

    monkeypatch.setattr(streamable_http, "create_mcp_http_client", client)
    monkeypatch.setenv("ROBINHOOD_MCP_TOKEN", "simulated")
    monkeypatch.setenv("ROBINHOOD_MCP_URL", mcp_session.ENDPOINT)
    return calls


def test_schema_check_only_lists_metadata_and_keeps_the_account_disconnected(requests, capsys):
    assert mcp_session.main(["--schema-only"]) == 0
    text = capsys.readouterr().out
    report = json.loads(text)
    assert report["order_submission"] == "disabled"
    assert report["account_and_fill_semantics"] == "unverified"
    assert set(report["schemas"]) == set(mcp_session.READ_TOOLS)
    assert not any(value in text for value in ("simulated", "private detail", "secret example"))
    assert [r["method"] for r in requests] == [
        "initialize", "notifications/initialized", "tools/list", "tools/list"]


def test_both_data_readers_use_the_actual_client_and_only_request_bars(requests, tmp_path):
    data_rows = data.mcp_fetch(["AAA"], "2026-12-09", "2026-12-11")
    assert float(data_rows["AAA"][0]["close"]) == 101
    assert refresh.fetch_and_update(tmp_path, ["AAA"], today=date(2026, 12, 11),
                                    source="mcp") == {"AAA": 1}
    assert (tmp_path / "AAA.csv").is_file()
    tools = [m["params"]["name"] for m in requests if m["method"] == "tools/call"]
    assert tools == ["get_equity_historicals"] * 2


@pytest.mark.parametrize("url", ["", "https://agent.robinhood.com.invalid/mcp/trading",
                                 "http://agent.robinhood.com/mcp/trading", "https://example.org"])
def test_untrusted_endpoint_never_receives_a_token(requests, monkeypatch, url, capsys):
    monkeypatch.setenv("ROBINHOOD_MCP_URL", url)
    assert mcp_session.main(["--schema-only"]) != 0
    assert "simulated" not in capsys.readouterr().err
    assert not requests


@pytest.mark.parametrize("blocks, failed", [(['{"data":{},"data":{}}'], False),
                                             (['{}', '{}'], False), (['{}'], True), ([], False)])
def test_market_data_rejects_ambiguous_or_failed_results(blocks, failed):
    result = types.CallToolResult(content=[types.TextContent(type="text", text=t) for t in blocks],
                                  isError=failed)
    with pytest.raises(ValueError):
        mcp_session._payload(result)


def test_secrets_and_live_flag_cannot_change_the_execution_mode_or_leak_in_repr(monkeypatch):
    monkeypatch.setenv("LIVE", "true")
    monkeypatch.setenv("NVIDIA_API_KEY", "private-model-key")
    monkeypatch.setenv("ROBINHOOD_MCP_TOKEN", "private-broker-key")
    cfg = config.load()
    assert cfg.dry_run and not config.is_live()
    assert cfg.nvidia_api_key not in repr(cfg) and cfg.mcp_token not in repr(cfg)
