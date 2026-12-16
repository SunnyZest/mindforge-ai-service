"""Agent 统一工具执行引擎（支持 BUILTIN / HTTP_API / MCP_HTTP / 渐进式 Skill 加载）。

【安全边界】
  1. 严格用户隔离：所有访问用户私有数据（岗位看板、简历、错题本）的 BUILTIN 工具，
     均使用由 Java 侧鉴权后注入的 `ctx.user_id`，**绝不采信** LLM 参数中可能注入的 userId；
  2. 严格 SSRF 防护：所有 `HTTP_API` 与 `MCP_HTTP` 工具在发起外部 HTTP 请求前，
     必经 `app.core.ssrf.validate_url` 校验且关闭重定向跟随（`follow_redirects=False`）；
  3. 上下文防爆：单次工具输出严格截断至 6000 字符，避免超大网页/JSON 撑爆上下文窗口；
  4. 异常自愈：工具执行失败不中断整轮对话，返回结构化错误 JSON 给大模型自行纠错或解释。
"""

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote, urlparse

import httpx

from app.clients.java_client import java_client
from app.config import settings
from app.core.ssrf import SsrfBlockedError, validate_url
from app.services import agent_store, mcp_client, rag
from app.services.agent_store import (
    TOOL_TYPE_BUILTIN,
    TOOL_TYPE_HTTP_API,
    TOOL_TYPE_MCP_HTTP,
    AgentToolDef,
)
from app.services.tools import web_extractor

logger = logging.getLogger(__name__)

MAX_TOOL_OUTPUT_CHARS = 6000
LOAD_SKILL_TOOL_CODE = "load_skill"

_PATH_PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z0-9_]+)\}")


@dataclass
class AgentExecutionContext:
    """一次 Agent 对话请求的安全执行上下文（由 Java 侧鉴权后下发）。"""

    user_id: str | None = None
    knowledge_base_id: int | str | None = None
    enable_rerank: bool = False
    top_k: int | None = None


@dataclass
class ToolExecutionResult:
    """单次工具调用的结构化执行结果。"""

    success: bool
    output_text: str
    summary: str
    duration_ms: int
    sources: list[dict[str, Any]] = field(default_factory=list)


def build_load_skill_openai_tool(skills: list[agent_store.AgentSkillDef]) -> dict[str, Any]:
    """构造内置元工具 `load_skill` 的 OpenAI Function Calling 契约（渐进式加载核心）。"""
    codes = [s.code for s in skills]
    return {
        "type": "function",
        "function": {
            "name": LOAD_SKILL_TOOL_CODE,
            "description": (
                "按需加载指定领域技能（Skill）的完整 SOP 执行手册。当用户的意图匹配系统提示词中列出的某项技能时，"
                "先调用此工具读取详细步骤与输出规范，再严格遵循手册调用业务工具并作答。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "skillCode": {
                        "type": "string",
                        "description": "要加载的技能编码",
                        "enum": codes,
                    }
                },
                "required": ["skillCode"],
            },
        },
    }


def _truncate(text: str, limit: int = MAX_TOOL_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "\n...[内容过长已截断]"


def _to_json(data: Any) -> str:
    return _truncate(json.dumps(data, ensure_ascii=False))


def _clamp_int(val: Any, default: int, lo: int, hi: int) -> int:
    try:
        n = int(val)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, n))


def _host_of(url: str) -> str:
    try:
        return (urlparse(url).hostname or "").lower()
    except ValueError:
        return ""


def _allowed_tool_hosts() -> set[str]:
    raw = settings.agent_tool_allowed_hosts or ""
    return {h.strip().lower() for h in raw.split(",") if h.strip()}


def _enforce_tool_host_policy(final_url: str, template_url: str) -> None:
    """限制外部工具有效目标主机：白名单优先，否则必须是模板里的固定主机。

    防止模型参数改写工具 URL 的主机部分，把用户数据发往任意地址。
    """
    final_host = _host_of(final_url)
    if not final_host:
        raise ValueError("工具 URL 缺少主机名")

    allowed = _allowed_tool_hosts()
    if allowed:
        if final_host not in allowed:
            raise ValueError(f"工具目标域名不在白名单内：{final_host}")
        return

    try:
        template_netloc = urlparse(template_url).netloc or ""
    except ValueError:
        template_netloc = ""
    template_host = _host_of(template_url)
    if not template_host or "{" in template_netloc:
        raise ValueError("工具 URL 模板主机包含动态占位符，请先配置 AGENT_TOOL_ALLOWED_HOSTS 白名单")
    if final_host != template_host:
        raise ValueError(f"工具目标主机被改写：{final_host}")


# ---------- BUILTIN 工具执行器 ----------


async def _exec_builtin(
    code: str,
    args: dict[str, Any],
    ctx: AgentExecutionContext,
) -> tuple[str, str, list[dict[str, Any]]]:
    """执行系统内置求职算子。返回 (output_text, human_summary, rag_sources)。"""
    if code == "query_user_jobs":
        if not ctx.user_id:
            raise ValueError("当前上下文缺少已认证用户身份，无法查询个人求职看板")
        keyword = str(args.get("keyword") or "").strip() or None
        stage = str(args.get("stage") or "").strip().upper() or None
        days_ago = _clamp_int(args.get("daysAgo"), 0, 1, 365) if args.get("daysAgo") is not None else None
        limit = _clamp_int(args.get("limit"), 10, 1, 20)
        jobs = await java_client.agent_query_jobs(
            ctx.user_id,
            keyword=keyword,
            stage=stage,
            days_ago=days_ago,
            limit=limit,
        )
        summary = f"查询到 {len(jobs)} 条岗位投递记录"
        return _to_json({"total": len(jobs), "jobs": jobs}), summary, []

    if code == "get_job_detail":
        if not ctx.user_id:
            raise ValueError("当前上下文缺少已认证用户身份，无法查询岗位详情")
        job_id = str(args.get("jobId") or "").strip()
        if not job_id:
            raise ValueError("缺少必填参数 jobId")
        detail = await java_client.agent_get_job_detail(ctx.user_id, job_id)
        if detail is None:
            return _to_json({"found": False, "message": f"未找到岗位 {job_id}（不存在或无权访问）"}), "未找到目标岗位", []
        title = detail.get("title") or job_id
        return _to_json({"found": True, "job": detail}), f"已获取岗位「{title}」详情", []

    if code == "list_user_resumes":
        if not ctx.user_id:
            raise ValueError("当前上下文缺少已认证用户身份，无法查询个人简历")
        limit = _clamp_int(args.get("limit"), 5, 1, 10)
        resumes = await java_client.agent_list_resumes(ctx.user_id, limit=limit)
        return _to_json({"total": len(resumes), "resumes": resumes}), f"读取到 {len(resumes)} 份简历摘要", []

    if code == "search_knowledge_base":
        query_text = str(args.get("query") or "").strip()
        if not query_text:
            raise ValueError("缺少必填参数 query")
        kb_id = ctx.knowledge_base_id
        if kb_id is None or str(kb_id).strip() in ("", "0", "None", "null"):
            return (
                _to_json({
                    "hitCount": 0,
                    "message": "当前对话未绑定知识库，请基于通用技术知识直接作答，或提示用户绑定知识库。",
                }),
                "未绑定知识库",
                [],
            )
        top_k = _clamp_int(args.get("topK"), ctx.top_k or 6, 1, 12)
        results, reranked = await rag.search(
            knowledge_base_id=kb_id,
            query=query_text,
            top_k=top_k,
            enable_rerank=ctx.enable_rerank,
            enable_hybrid=True,
        )
        compact_hits = [
            {
                "chunkId": r.get("chunkId"),
                "score": r.get("score"),
                "content": (r.get("content") or "")[:1200],
            }
            for r in results
        ]
        tag = "混合检索+精排" if reranked else "混合检索(BM25+向量+RRF)"
        return (
            _to_json({"hitCount": len(compact_hits), "mode": tag, "hits": compact_hits}),
            f"{tag}命中 {len(compact_hits)} 条参考片段",
            results,
        )

    if code == "get_mistake_book":
        if not ctx.user_id:
            raise ValueError("当前上下文缺少已认证用户身份，无法查询错题本")
        mastery_status = str(args.get("masteryStatus") or "").strip().upper() or None
        limit = _clamp_int(args.get("limit"), 10, 1, 20)
        data = await java_client.agent_get_mistakes(
            ctx.user_id,
            mastery_status=mastery_status,
            limit=limit,
        )
        weak_cnt = (data.get("stats") or {}).get("weakCount", 0)
        items = data.get("mistakes") or []
        return _to_json(data), f"读取错题本：返回 {len(items)} 题（待攻克 {weak_cnt} 题）", []

    if code == "extract_web_url":
        url = str(args.get("url") or "").strip()
        if not url:
            raise ValueError("缺少必填参数 url")
        safe_url = await validate_url(url)
        extracted = await web_extractor.extract_url(safe_url)
        title = extracted.get("title") or safe_url
        content = _truncate(str(extracted.get("content") or ""), 4500)
        return _to_json({"title": title, "url": safe_url, "content": content}), f"已提取网页「{title[:30]}」正文", []

    raise ValueError(f"未知的内置工具：{code}")


# ---------- 自定义 HTTP_API 工具执行器 ----------


async def _exec_http_api(tool: AgentToolDef, args: dict[str, Any]) -> tuple[str, str]:
    """执行管理员配置的自定义 HTTP/Webhook 工具（含 SSRF 校验与路径占位符替换）。"""
    if not tool.http_url:
        raise ValueError(f"工具 {tool.code} 未配置 httpUrl")

    # 支持路径参数替换，如 https://api.example.com/companies/{company}
    remaining_args = dict(args or {})
    used_keys: set[str] = set()

    def _replace_placeholder(match: re.Match[str]) -> str:
        key = match.group(1)
        if key in remaining_args and remaining_args[key] is not None:
            used_keys.add(key)
            return quote(str(remaining_args[key]), safe="")
        return match.group(0)

    rendered_url = _PATH_PLACEHOLDER_RE.sub(_replace_placeholder, tool.http_url)
    for k in used_keys:
        remaining_args.pop(k, None)

    _enforce_tool_host_policy(rendered_url, tool.http_url)
    safe_url = await validate_url(rendered_url)
    method = (tool.http_method or "POST").upper()
    if method not in {"GET", "POST", "PUT"}:
        raise ValueError(f"不支持的 HTTP 方法：{method}")

    headers: dict[str, str] = {"Accept": "application/json, text/plain, */*"}
    headers.update(tool.auth_headers)

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(float(tool.timeout_seconds)),
        follow_redirects=False,
    ) as client:
        if method == "GET":
            resp = await client.get(safe_url, params=remaining_args or None, headers=headers)
        elif method == "PUT":
            resp = await client.put(safe_url, json=remaining_args, headers=headers)
        else:
            resp = await client.post(safe_url, json=remaining_args, headers=headers)

    if resp.status_code >= 400:
        raise RuntimeError(f"外部 HTTP 工具返回状态码 {resp.status_code}：{resp.text[:300]}")

    body_text = _truncate(resp.text.strip())
    return body_text or '{"ok": true}', f"HTTP {method} 成功（{resp.status_code}）"


# ---------- 外部 MCP_HTTP 工具执行器 ----------


async def _exec_mcp_http(tool: AgentToolDef, args: dict[str, Any]) -> tuple[str, str]:
    """通过标准 MCP Client 远程调用外部 MCP Server 工具。"""
    if not tool.http_url:
        raise ValueError(f"MCP 工具 {tool.code} 未配置 MCP Server URL")
    _enforce_tool_host_policy(tool.http_url, tool.http_url)
    remote_name = tool.mcp_tool_name or tool.code
    output = await mcp_client.call_tool(
        tool.http_url,
        remote_name,
        args or {},
        headers=tool.auth_headers or None,
        timeout_seconds=float(tool.timeout_seconds),
    )
    return _truncate(output), f"MCP 远程调用 {remote_name} 成功"


# ---------- 统一调度入口 ----------


async def execute_tool_def(
    tool: AgentToolDef,
    args: dict[str, Any],
    ctx: AgentExecutionContext,
) -> ToolExecutionResult:
    """执行任意一个已定义的工具（支持超时保护与统一错误包装）。"""
    started = time.monotonic()
    try:
        coro: Any
        if tool.tool_type == TOOL_TYPE_BUILTIN:
            coro = _exec_builtin(tool.code, args, ctx)
            output_text, summary, sources = await asyncio.wait_for(
                coro, timeout=float(tool.timeout_seconds)
            )
            elapsed = int((time.monotonic() - started) * 1000)
            return ToolExecutionResult(
                success=True,
                output_text=output_text,
                summary=summary,
                duration_ms=elapsed,
                sources=sources,
            )

        if tool.tool_type == TOOL_TYPE_HTTP_API:
            output_text, summary = await asyncio.wait_for(
                _exec_http_api(tool, args), timeout=float(tool.timeout_seconds) + 2.0
            )
            elapsed = int((time.monotonic() - started) * 1000)
            return ToolExecutionResult(
                success=True,
                output_text=output_text,
                summary=summary,
                duration_ms=elapsed,
            )

        if tool.tool_type == TOOL_TYPE_MCP_HTTP:
            output_text, summary = await asyncio.wait_for(
                _exec_mcp_http(tool, args), timeout=float(tool.timeout_seconds) + 2.0
            )
            elapsed = int((time.monotonic() - started) * 1000)
            return ToolExecutionResult(
                success=True,
                output_text=output_text,
                summary=summary,
                duration_ms=elapsed,
            )

        raise ValueError(f"不支持的工具类型：{tool.tool_type}")

    except TimeoutError:
        elapsed = int((time.monotonic() - started) * 1000)
        err_msg = f"工具 {tool.name} 执行超时（>{tool.timeout_seconds}s）"
        logger.warning(err_msg)
        return ToolExecutionResult(
            success=False,
            output_text=_to_json({"error": err_msg}),
            summary="执行超时",
            duration_ms=elapsed,
        )
    except SsrfBlockedError as exc:
        elapsed = int((time.monotonic() - started) * 1000)
        logger.warning("工具 %s 触发 SSRF 防护拦截：%s", tool.code, exc)
        return ToolExecutionResult(
            success=False,
            output_text=_to_json({"error": f"安全拦截：{exc}"}),
            summary="安全策略拦截",
            duration_ms=elapsed,
        )
    except Exception as exc:  # noqa: BLE001
        elapsed = int((time.monotonic() - started) * 1000)
        logger.warning("工具 %s 执行失败：%s", tool.code, exc)
        return ToolExecutionResult(
            success=False,
            output_text=_to_json({"error": str(exc)}),
            summary=f"调用失败：{str(exc)[:80]}",
            duration_ms=elapsed,
        )


async def execute_by_name(
    tool_name: str,
    args: dict[str, Any],
    ctx: AgentExecutionContext,
    enabled_tools: dict[str, AgentToolDef],
    enabled_skills: dict[str, agent_store.AgentSkillDef],
) -> ToolExecutionResult:
    """按大模型返回的 function name 分发执行（含内置 `load_skill` 元工具）。"""
    started = time.monotonic()

    if tool_name == LOAD_SKILL_TOOL_CODE:
        skill_code = str(args.get("skillCode") or "").strip()
        skill = enabled_skills.get(skill_code)
        elapsed = int((time.monotonic() - started) * 1000)
        if skill is None:
            return ToolExecutionResult(
                success=False,
                output_text=_to_json({"error": f"未找到技能 {skill_code}"}),
                summary=f"技能 {skill_code} 不存在",
                duration_ms=elapsed,
            )
        payload = {
            "skillCode": skill.code,
            "skillName": skill.name,
            "recommendedTools": list(skill.recommended_tools),
            "instruction": skill.instruction_markdown,
        }
        return ToolExecutionResult(
            success=True,
            output_text=_to_json(payload),
            summary=f"已加载技能手册「{skill.name}」",
            duration_ms=elapsed,
        )

    tool = enabled_tools.get(tool_name)
    if tool is None:
        elapsed = int((time.monotonic() - started) * 1000)
        return ToolExecutionResult(
            success=False,
            output_text=_to_json({"error": f"工具 {tool_name} 未启用或不存在"}),
            summary="工具未启用",
            duration_ms=elapsed,
        )

    return await execute_tool_def(tool, args, ctx)
