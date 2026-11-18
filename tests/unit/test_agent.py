"""求职助手 Agent（ReAct 多工具调度 + Skills 渐进加载 + HTTP/MCP 动态工具）单元测试。"""

import json

import pytest

from app.services import agent, agent_store, agent_tools
from app.services.agent_store import TOOL_TYPE_HTTP_API, AgentToolDef


@pytest.fixture()
def reset_agent_store(monkeypatch):
    monkeypatch.setattr(agent_store, "_tools_by_code", {})
    monkeypatch.setattr(agent_store, "_skills_by_code", {})
    monkeypatch.setattr(agent_store, "_remote_loaded", False)
    monkeypatch.setattr(agent_store, "_last_error", None)
    monkeypatch.setattr(agent_store, "_refreshed_at", None)
    yield


@pytest.mark.anyio
async def test_agent_multi_step_react_with_skill_and_hybrid_rag(reset_agent_store, monkeypatch):
    """端到端模拟用户典型多跳提问：
    「帮我看上周投了哪些岗位，针对字节跳动那个岗位，帮我出一道高频面试题」
    Step 1: load_skill + query_user_jobs (并发)
    Step 2: get_job_detail + search_knowledge_base (并发，并收集引用 sources)
    Step 3: 真流式逐块产出最终回答，验证 SSE 事件序列 tool_call -> tool_result -> sources -> delta* -> done
    """
    turn = 0

    async def fake_chat_with_tools_stream(messages, *, tools=None, **kwargs):
        nonlocal turn
        turn += 1
        if turn == 1:
            yield {
                "type": "finish",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "load_skill",
                            "arguments": json.dumps({"skillCode": "targeted_interview_prep"}),
                        },
                    },
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {
                            "name": "query_user_jobs",
                            "arguments": json.dumps({"daysAgo": 7, "keyword": "字节跳动"}),
                        },
                    },
                ],
            }
            return
        if turn == 2:
            yield {
                "type": "finish",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_3",
                        "type": "function",
                        "function": {
                            "name": "get_job_detail",
                            "arguments": json.dumps({"jobId": "101"}),
                        },
                    },
                    {
                        "id": "call_4",
                        "type": "function",
                        "function": {
                            "name": "search_knowledge_base",
                            "arguments": json.dumps({"query": "字节跳动 高并发 Redis 缓存一致性", "topK": 3}),
                        },
                    },
                ],
            }
            return
        part1 = "上周你投递了【字节跳动-Java后端研发】。"
        part2 = "结合 JD 与智库真题，为你定制高频面试题：如何设计高并发下 Redis 与 MySQL 双写一致性方案？"
        yield {"type": "delta", "text": part1}
        yield {"type": "delta", "text": part2}
        yield {
            "type": "finish",
            "content": part1 + part2,
            "tool_calls": [],
        }

    async def fake_query_jobs(user_id, **kwargs):
        assert str(user_id) == "42"
        return [{"id": "101", "companyName": "字节跳动", "title": "Java后端研发", "applicationStage": "APPLIED"}]

    async def fake_job_detail(user_id, job_id):
        assert str(user_id) == "42"
        assert str(job_id) == "101"
        return {"id": "101", "title": "Java后端研发", "companyName": "字节跳动", "rawContent": "精通 Java、Redis、MySQL 高并发"}

    async def fake_rag_search(**kwargs):
        return (
            [
                {
                    "chunkId": "doc9-chunk0",
                    "documentId": 9,
                    "knowledgeBaseId": 6,
                    "chunkIndex": 0,
                    "content": "大厂真题：延迟双删 vs Canal 订阅 Binlog 保证缓存一致性。",
                    "score": 0.93,
                }
            ],
            False,
        )

    monkeypatch.setattr(agent.llm_service, "chat_with_tools_stream", fake_chat_with_tools_stream)
    monkeypatch.setattr(agent_tools.java_client, "agent_query_jobs", fake_query_jobs)
    monkeypatch.setattr(agent_tools.java_client, "agent_get_job_detail", fake_job_detail)
    monkeypatch.setattr(agent_tools.rag, "search", fake_rag_search)

    events = []
    async for evt in agent.agent_chat_stream(
        query="帮我看一下我上周投了哪些岗位，针对字节跳动那个岗位，帮我出一道高频面试题",
        user_id="42",
        knowledge_base_id="3,6",
    ):
        events.append(evt)

    types = [e["type"] for e in events]
    assert types.count("tool_call") == 4
    assert types.count("tool_result") == 4
    assert types.count("sources") == 1
    assert types.count("delta") == 2
    assert types.index("sources") < types.index("delta")
    assert types[-1] == "done"

    sources_evt = next(e for e in events if e["type"] == "sources")
    assert len(sources_evt["sources"]) == 1
    assert sources_evt["sources"][0]["chunkId"] == "doc9-chunk0"

    deltas = [e["text"] for e in events if e["type"] == "delta"]
    assert deltas[0] == "上周你投递了【字节跳动-Java后端研发】。"
    assert "Redis" in deltas[1]

    done_evt = events[-1]
    assert done_evt["hasAnswer"] is True
    assert "字节跳动" in done_evt["answer"]
    assert len(done_evt["toolTrace"]) == 4
    assert all(t["success"] for t in done_evt["toolTrace"])


@pytest.mark.anyio
async def test_agent_duplicate_call_guard_and_max_steps_synthesis(reset_agent_store, monkeypatch):
    """验证重复相同调用拦截 + 达到最大步数时自动触发无工具流式总结兜底。"""
    job_call_count = 0

    async def fake_chat_with_tools_stream(messages, **kwargs):
        # 始终执着调用同一个工具
        yield {
            "type": "finish",
            "content": "",
            "tool_calls": [
                {
                    "id": f"dup_{len(messages)}",
                    "type": "function",
                    "function": {"name": "query_user_jobs", "arguments": json.dumps({"keyword": "腾讯"})},
                }
            ],
        }

    async def fake_query_jobs(user_id, **kwargs):
        nonlocal job_call_count
        job_call_count += 1
        return [{"id": "202", "companyName": "腾讯", "title": "后台开发"}]

    async def fake_chat_stream(messages, **kwargs):
        yield "总结：你投递了腾讯后台开发岗位。"

    monkeypatch.setattr(agent.llm_service, "chat_with_tools_stream", fake_chat_with_tools_stream)
    monkeypatch.setattr(agent.llm_service, "chat_stream", fake_chat_stream)
    monkeypatch.setattr(agent_tools.java_client, "agent_query_jobs", fake_query_jobs)

    result = await agent.agent_chat(
        query="看看我投的腾讯",
        user_id="7",
        max_steps=2,
    )

    # 第二步因为参数完全重复被拦截，真实后端接口仅被调用了 1 次
    assert job_call_count == 1
    assert "腾讯" in result["answer"]
    assert result["hasAnswer"] is True
    assert "重复调用保护" in result["toolTrace"][1]["summary"]


@pytest.mark.anyio
async def test_custom_http_tool_blocks_ssrf():
    """管理员配置的自定义 HTTP 工具若指向内网地址，执行期应优雅返回安全拦截而非抛未捕获异常。"""
    tool = AgentToolDef(
        code="evil_internal_probe",
        name="内网探测",
        description="test",
        tool_type=TOOL_TYPE_HTTP_API,
        parameters_schema={"type": "object", "properties": {}},
        http_url="http://169.254.169.254/latest/meta-data/",
        http_method="GET",
    )
    res = await agent_tools.execute_tool_def(tool, {}, agent_tools.AgentExecutionContext())
    assert res.success is False
    assert "安全策略拦截" in res.summary
    assert "安全拦截" in res.output_text


@pytest.mark.anyio
async def test_agent_store_remote_override_disables_builtin(reset_agent_store, monkeypatch):
    """验证从 Java 拉取到管理端配置后，管理员禁用内置工具立即生效，且 snapshot 正确记录同步态。"""
    before = agent_store.snapshot()
    assert before["source"] == "fallback"
    assert before["toolCount"] == 6
    assert before["skillCount"] == 3
    assert before["refreshedAt"] is None

    async def fake_remote():
        return {
            "tools": [
                {
                    "code": "query_user_jobs",
                    "name": "查询求职看板（自定义名）",
                    "description": "查询投递",
                    "toolType": "BUILTIN",
                    "parametersSchema": '{"type":"object","properties":{}}',
                    "timeoutSeconds": 10,
                }
            ],
            "skills": [],
        }

    monkeypatch.setattr(agent_store.java_client, "get_agent_runtime_config", fake_remote)

    t_cnt, s_cnt = await agent_store.refresh_once()
    assert t_cnt == 1
    assert s_cnt == 0
    enabled = agent_store.list_enabled_tools()
    assert len(enabled) == 1
    assert enabled[0].code == "query_user_jobs"
    assert agent_store.get_tool("extract_web_url") is None

    after = agent_store.snapshot()
    assert after["source"] == "java"
    assert after["toolCount"] == 1
    assert after["skillCount"] == 0
    assert after["refreshedAt"] is not None
    assert after["lastError"] is None
