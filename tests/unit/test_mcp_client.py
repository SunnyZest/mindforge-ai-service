"""轻量级 MCP Client（Streamable HTTP / JSON-RPC 2.0）单元测试。"""

import json

import httpx
import pytest

from app.core.ssrf import SsrfBlockedError
from app.services import mcp_client
from app.services.mcp_client import McpCallError


@pytest.mark.anyio
async def test_mcp_discover_tools_json_with_session(monkeypatch):
    """验证 initialize 握手携带 Mcp-Session-Id 并正确解析 tools/list。"""
    seen_headers: list[dict] = []

    async def fake_validate(url: str) -> str:
        return url

    monkeypatch.setattr(mcp_client, "validate_url", fake_validate)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        method = body.get("method")
        req_id = body.get("id")
        seen_headers.append(dict(request.headers))

        if method == "initialize":
            return httpx.Response(
                200,
                headers={"Mcp-Session-Id": "sess-xyz-123"},
                json={"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": "2025-03-26"}},
            )
        if method == "notifications/initialized":
            return httpx.Response(202)
        if method == "tools/list":
            assert request.headers.get("mcp-session-id") == "sess-xyz-123"
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "tools": [
                            {
                                "name": "company_lookup",
                                "description": "查询公司公开信息",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {"company": {"type": "string"}},
                                    "required": ["company"],
                                },
                            }
                        ]
                    },
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    orig_client = httpx.AsyncClient

    def patched_client(*args, **kwargs):
        kwargs["transport"] = transport
        return orig_client(*args, **kwargs)

    monkeypatch.setattr(mcp_client.httpx, "AsyncClient", patched_client)

    tools = await mcp_client.discover_tools("https://mcp.example.com/rpc", headers={"Authorization": "Bearer tok"})
    assert len(tools) == 1
    assert tools[0]["name"] == "company_lookup"
    assert tools[0]["inputSchema"]["required"] == ["company"]


@pytest.mark.anyio
async def test_mcp_call_tool_sse_response(monkeypatch):
    """验证兼容 text/event-stream 格式的 MCP tools/call 响应解析。"""
    async def fake_validate(url: str) -> str:
        return url

    monkeypatch.setattr(mcp_client, "validate_url", fake_validate)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        method = body.get("method")
        req_id = body.get("id")

        if method == "initialize":
            return httpx.Response(400, text="stateless server")
        if method == "tools/call":
            assert body["params"]["name"] == "salary_benchmark"
            assert body["params"]["arguments"] == {"city": "北京"}
            sse_body = (
                "event: message\n"
                f"data: {json.dumps({'jsonrpc': '2.0', 'id': req_id, 'result': {'content': [{'type': 'text', 'text': '北京 Java 架构师中位数 45K'}]}})}\n\n"
            )
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, text=sse_body)
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    orig_client = httpx.AsyncClient

    def patched_client(*args, **kwargs):
        kwargs["transport"] = transport
        return orig_client(*args, **kwargs)

    monkeypatch.setattr(mcp_client.httpx, "AsyncClient", patched_client)

    text = await mcp_client.call_tool("https://mcp.example.com/rpc", "salary_benchmark", {"city": "北京"})
    assert "北京 Java 架构师中位数 45K" in text


@pytest.mark.anyio
async def test_mcp_call_tool_blocks_ssrf():
    with pytest.raises(SsrfBlockedError):
        await mcp_client.discover_tools("http://127.0.0.1:9000/mcp")


@pytest.mark.anyio
async def test_mcp_call_tool_propagates_is_error(monkeypatch):
    async def fake_validate(url: str) -> str:
        return url

    monkeypatch.setattr(mcp_client, "validate_url", fake_validate)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        req_id = body.get("id")
        if body.get("method") == "tools/call":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"isError": True, "content": [{"type": "text", "text": "参数 city 缺失"}]},
                },
            )
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": req_id, "result": {}})

    transport = httpx.MockTransport(handler)
    orig_client = httpx.AsyncClient
    monkeypatch.setattr(mcp_client.httpx, "AsyncClient", lambda *a, **kw: orig_client(*a, transport=transport, **kw))

    with pytest.raises(McpCallError, match="参数 city 缺失"):
        await mcp_client.call_tool("https://mcp.example.com/rpc", "demo", {})
