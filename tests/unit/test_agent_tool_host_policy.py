"""Agent 外部工具主机白名单策略。

目标：模型参数不能通过 URL 模板占位符把 HTTP_API / MCP_HTTP 请求改写到任意主机。
"""

import asyncio

import pytest

from app.services import agent_store, agent_tools
from app.services.agent_store import AgentToolDef


def _tool(url: str) -> AgentToolDef:
    return AgentToolDef(
        code="custom_api",
        name="Custom API",
        description="test",
        tool_type=agent_store.TOOL_TYPE_HTTP_API,
        parameters_schema={"type": "object", "properties": {}},
        http_url=url,
    )


def test_fixed_template_host_allowed_by_default(monkeypatch):
    monkeypatch.setattr(agent_tools.settings, "agent_tool_allowed_hosts", "")

    agent_tools._enforce_tool_host_policy(
        "https://api.example.com/v1/items/1",
        "https://api.example.com/v1/items/{id}",
    )


def test_final_host_rewrite_blocked(monkeypatch):
    monkeypatch.setattr(agent_tools.settings, "agent_tool_allowed_hosts", "")

    with pytest.raises(ValueError, match="被改写"):
        agent_tools._enforce_tool_host_policy(
            "https://evil.example.com/v1/items/1",
            "https://api.example.com/v1/items/{id}",
        )


def test_dynamic_template_host_requires_allowlist(monkeypatch):
    monkeypatch.setattr(agent_tools.settings, "agent_tool_allowed_hosts", "")

    with pytest.raises(ValueError, match="白名单"):
        agent_tools._enforce_tool_host_policy(
            "https://tenant1.api.example.com/items/1",
            "https://{tenant}.api.example.com/items/{id}",
        )


def test_allowlist_restricts_hosts(monkeypatch):
    monkeypatch.setattr(
        agent_tools.settings,
        "agent_tool_allowed_hosts",
        " api.example.com , mcp.partner.com ",
    )

    agent_tools._enforce_tool_host_policy(
        "https://api.example.com/items/1",
        "https://{tenant}.api.example.com/items/{id}",
    )
    agent_tools._enforce_tool_host_policy(
        "https://mcp.partner.com/rpc", "https://mcp.partner.com/rpc"
    )
    with pytest.raises(ValueError, match="不在白名单"):
        agent_tools._enforce_tool_host_policy(
            "https://evil.example.com/rpc", "https://mcp.partner.com/rpc"
        )


def test_exec_http_api_blocks_placeholder_host_rewrite(monkeypatch):
    monkeypatch.setattr(agent_tools.settings, "agent_tool_allowed_hosts", "")
    tool = _tool("https://{tenant}.api.example.com/items/{id}")

    with pytest.raises(ValueError, match="白名单"):
        asyncio.run(agent_tools._exec_http_api(tool, {"tenant": "evil.com", "id": "1"}))