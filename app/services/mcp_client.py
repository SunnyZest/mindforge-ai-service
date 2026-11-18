"""轻量级 MCP (Model Context Protocol) Client —— Streamable HTTP / JSON-RPC 2.0 实现。

【协议对齐】
  遵循 MCP Streamable HTTP 规范（2025-03-26）：
  1. `initialize`（可选握手）：部分有状态 MCP Server 会返回 `Mcp-Session-Id` 请求头，
     客户端自动携带该 Session ID 进行后续 `tools/list` 和 `tools/call`；
     无状态 MCP Server 即使跳过或忽略 `initialize` 也能平滑兼容。
  2. 双内容协商：响应既可以是标准 `application/json`，也可以是 `text/event-stream`（SSE 包裹的 JSON-RPC）。
  3. 安全防护：每次连接前均通过 `app.core.ssrf.validate_url` 校验，阻断内网/元数据 SSRF 攻击，
     并禁用重定向跟随（`follow_redirects=False`）防止 302 跳转绕过 SSRF 检查。
"""

import contextlib
import json
import logging
import uuid
from typing import Any

import httpx

from app.core.ssrf import validate_url

logger = logging.getLogger(__name__)

_MCP_PROTOCOL_VERSION = "2025-03-26"
_CLIENT_INFO = {"name": "mindforge-ai-agent", "version": "1.0.0"}
_DEFAULT_TIMEOUT = 15.0
_MAX_RESULT_CHARS = 6000


class McpCallError(RuntimeError):
    """MCP 远程服务调用异常。"""


def _parse_jsonrpc_response(response: httpx.Response, expected_id: str | None = None) -> dict[str, Any]:
    """解析 MCP Server 返回体（兼容 application/json 和 text/event-stream）。"""
    content_type = (response.headers.get("content-type") or "").lower()
    raw_text = response.text.strip()
    if not raw_text:
        return {}

    if "text/event-stream" in content_type:
        messages: list[dict[str, Any]] = []
        for line in raw_text.splitlines():
            stripped = line.strip()
            if not stripped.startswith("data:"):
                continue
            payload = stripped[5:].strip()
            if not payload or payload == "[DONE]":
                continue
            try:
                parsed = json.loads(payload)
                if isinstance(parsed, dict):
                    messages.append(parsed)
            except json.JSONDecodeError:
                continue

        if not messages:
            raise McpCallError("MCP SSE 响应中未解析到有效 JSON-RPC 消息")

        # 优先匹配请求 id 的那条响应，否则取最后一条含 result/error 的消息
        if expected_id is not None:
            for msg in messages:
                if str(msg.get("id")) == expected_id:
                    return msg
        for msg in reversed(messages):
            if "result" in msg or "error" in msg:
                return msg
        return messages[-1]

    try:
        parsed = response.json()
    except ValueError as exc:
        raise McpCallError(f"MCP 响应不是合法 JSON：{raw_text[:200]}") from exc

    if isinstance(parsed, list):
        # JSON-RPC batch 响应兼容
        for item in parsed:
            if isinstance(item, dict) and (expected_id is None or str(item.get("id")) == expected_id):
                return item
        return parsed[0] if parsed and isinstance(parsed[0], dict) else {}

    if not isinstance(parsed, dict):
        raise McpCallError(f"MCP 响应格式异常：{type(parsed).__name__}")
    return parsed


def _build_headers(extra_headers: dict[str, str] | None, session_id: str | None = None) -> dict[str, str]:
    headers: dict[str, str] = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    if extra_headers:
        for k, v in extra_headers.items():
            if k and v is not None:
                headers[str(k)] = str(v)
    if session_id:
        headers["Mcp-Session-Id"] = session_id
    return headers


async def _rpc_post(
    client: httpx.AsyncClient,
    url: str,
    *,
    method: str,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    session_id: str | None = None,
) -> tuple[dict[str, Any], str | None]:
    req_id = str(uuid.uuid4())
    body: dict[str, Any] = {
        "jsonrpc": "2.0",
        "id": req_id,
        "method": method,
    }
    if params is not None:
        body["params"] = params

    try:
        resp = await client.post(
            url,
            json=body,
            headers=_build_headers(headers, session_id),
        )
    except httpx.TimeoutException as exc:
        raise McpCallError(f"MCP 请求超时（{method}）") from exc
    except httpx.HTTPError as exc:
        raise McpCallError(f"MCP 网络请求失败（{method}）：{exc}") from exc

    if resp.status_code >= 400:
        raise McpCallError(f"MCP 服务返回 HTTP {resp.status_code}：{resp.text[:200]}")

    new_session = resp.headers.get("mcp-session-id") or session_id
    parsed = _parse_jsonrpc_response(resp, expected_id=req_id)

    if "error" in parsed and parsed["error"]:
        err = parsed["error"]
        msg = err.get("message") if isinstance(err, dict) else str(err)
        code = err.get("code") if isinstance(err, dict) else ""
        raise McpCallError(f"MCP RPC 错误（{method}, code={code}）：{msg}")

    result = parsed.get("result")
    return (result if isinstance(result, dict) else {"value": result}), new_session


async def _try_initialize(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str] | None,
) -> str | None:
    """尝试 MCP initialize 握手并提取 Mcp-Session-Id；若对端为无状态简版服务则静默跳过。"""
    try:
        _, session_id = await _rpc_post(
            client,
            url,
            method="initialize",
            params={
                "protocolVersion": _MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": _CLIENT_INFO,
            },
            headers=headers,
        )
        # 按规范发一条 initialized 通知（忽略结果）
        with contextlib.suppress(httpx.HTTPError):
            await client.post(
                url,
                json={"jsonrpc": "2.0", "method": "notifications/initialized"},
                headers=_build_headers(headers, session_id),
            )
        return session_id
    except McpCallError as exc:
        logger.debug("MCP initialize 握手跳过（对端可能为无状态端点）：%s", exc)
        return None


async def discover_tools(
    server_url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout_seconds: float = _DEFAULT_TIMEOUT,
) -> list[dict[str, Any]]:
    """探测外部 MCP Server，返回标准化的工具列表。

    Returns:
        [{"name": "...", "description": "...", "inputSchema": {...}}, ...]
    """
    safe_url = await validate_url(server_url)

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(timeout_seconds),
        follow_redirects=False,
    ) as client:
        session_id = await _try_initialize(client, safe_url, headers)
        result, _ = await _rpc_post(
            client,
            safe_url,
            method="tools/list",
            params={},
            headers=headers,
            session_id=session_id,
        )

    raw_tools = result.get("tools")
    if not isinstance(raw_tools, list):
        raise McpCallError("MCP tools/list 响应缺少 tools 数组")

    discovered: list[dict[str, Any]] = []
    for item in raw_tools:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        schema = item.get("inputSchema") or item.get("parameters") or {
            "type": "object",
            "properties": {},
        }
        discovered.append({
            "name": name,
            "description": str(item.get("description") or name).strip(),
            "inputSchema": schema,
        })
    return discovered


async def call_tool(
    server_url: str,
    tool_name: str,
    arguments: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    timeout_seconds: float = _DEFAULT_TIMEOUT,
) -> str:
    """远程调用 MCP Server 上的指定工具，返回裁剪后的文本结果。"""
    safe_url = await validate_url(server_url)

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(timeout_seconds),
        follow_redirects=False,
    ) as client:
        session_id = await _try_initialize(client, safe_url, headers)
        result, _ = await _rpc_post(
            client,
            safe_url,
            method="tools/call",
            params={"name": tool_name, "arguments": arguments or {}},
            headers=headers,
            session_id=session_id,
        )

    if result.get("isError"):
        text = _extract_content_text(result)
        raise McpCallError(f"MCP 工具 {tool_name} 返回执行错误：{text[:300]}")

    text = _extract_content_text(result)
    if len(text) > _MAX_RESULT_CHARS:
        return text[:_MAX_RESULT_CHARS] + "\n...[结果过长已截断]"
    return text


def _extract_content_text(result: dict[str, Any]) -> str:
    """将 MCP 标准 content 数组（text/resource/json）抽取为可读字符串。"""
    content = result.get("content")
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text" and block.get("text") is not None:
                    parts.append(str(block["text"]))
                else:
                    parts.append(json.dumps(block, ensure_ascii=False))
            else:
                parts.append(str(block))
        return "\n".join(parts).strip()
    if isinstance(content, str):
        return content.strip()
    return json.dumps(result, ensure_ascii=False)
