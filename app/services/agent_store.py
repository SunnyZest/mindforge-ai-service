"""Agent 动态工具箱与技能库（Skills）热缓存。

与 ai_config / prompt_store 保持完全一致的架构模式：
  - Java 侧维护 `sys_agent_tool` 与 `sys_agent_skill`（管理员可随时启停内置工具、新增 HTTP 工具、导入 MCP 工具、维护 Skills）；
  - 本模块后台协程每 60 秒向 Java `/internal/agent/runtime-config` 拉取一次启用配置并原子替换内存缓存；
  - 若 Java 尚未初始化表或启动阶段暂未连上，自动回退到内置默认的 6 个核心求职工具 + 3 个核心技能，保证零配置开箱可用；
  - 一旦从 Java 成功拉取过配置（`_remote_loaded = True`），则严格以管理端配置为准（管理员禁用某内置工具会立即生效）。
"""

import asyncio
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

from app.clients.java_client import java_client

logger = logging.getLogger(__name__)

REFRESH_SECONDS = 60
_CST = timezone(timedelta(hours=8))

TOOL_TYPE_BUILTIN = "BUILTIN"
TOOL_TYPE_HTTP_API = "HTTP_API"
TOOL_TYPE_MCP_HTTP = "MCP_HTTP"


@dataclass(frozen=True)
class AgentToolDef:
    """一条运行态 Agent 工具定义。"""

    code: str
    name: str
    description: str
    tool_type: str
    parameters_schema: dict[str, Any]
    http_url: str | None = None
    http_method: str = "POST"
    mcp_tool_name: str | None = None
    auth_headers: dict[str, str] = field(default_factory=dict)
    timeout_seconds: int = 15

    def to_openai_tool(self) -> dict[str, Any]:
        """转换为 OpenAI / DashScope 兼容的 Function Calling 工具契约。"""
        schema = self.parameters_schema or {"type": "object", "properties": {}}
        if not isinstance(schema, dict) or schema.get("type") != "object":
            schema = {"type": "object", "properties": {}}
        return {
            "type": "function",
            "function": {
                "name": self.code,
                "description": self.description,
                "parameters": schema,
            },
        }


@dataclass(frozen=True)
class AgentSkillDef:
    """一条运行态 Agent Skill（渐进式加载的领域 SOP 手册）。"""

    code: str
    name: str
    description: str
    instruction_markdown: str
    recommended_tools: tuple[str, ...] = ()


# ---------- 默认内置工具（Java 暂未配置时的兜底） ----------

DEFAULT_BUILTIN_TOOLS: tuple[AgentToolDef, ...] = (
    AgentToolDef(
        code="query_user_jobs",
        name="查询求职投递看板",
        description=(
            "查询当前用户的求职投递记录与职位看板。支持按公司名/岗位关键词、投递阶段（WISHLIST/APPLIED/SCREENING/"
            "INTERVIEW_1/INTERVIEW_2/HR/OFFER/REJECTED）和最近天数过滤。当用户询问「我投了哪些岗位」「上周投了哪家」"
            "「字节跳动进展如何」时优先调用。"
        ),
        tool_type=TOOL_TYPE_BUILTIN,
        parameters_schema={
            "type": "object",
            "properties": {
                "keyword": {"type": "string", "description": "公司名或职位名称关键词，如「字节跳动」「Java」"},
                "stage": {
                    "type": "string",
                    "description": "投递阶段过滤",
                    "enum": ["WISHLIST", "APPLIED", "SCREENING", "INTERVIEW_1", "INTERVIEW_2", "HR", "OFFER", "REJECTED"],
                },
                "daysAgo": {"type": "integer", "description": "查询最近 N 天内创建或更新的岗位，例如上周传 7"},
                "limit": {"type": "integer", "description": "返回条数上限（1~20），默认 10"},
            },
        },
        timeout_seconds=15,
    ),
    AgentToolDef(
        code="get_job_detail",
        name="获取岗位 JD 详情",
        description=(
            "根据岗位 jobId 获取目标职位的完整 JD 原文、AI 提取的技能要求、经验学历要求与跟进备注。"
            "常在 query_user_jobs 拿到 jobId 后继续调用，用于针对该岗位出题、评估匹配度或准备面试。"
        ),
        tool_type=TOOL_TYPE_BUILTIN,
        parameters_schema={
            "type": "object",
            "properties": {
                "jobId": {"type": "string", "description": "岗位 ID（从 query_user_jobs 返回结果获取）"},
            },
            "required": ["jobId"],
        },
        timeout_seconds=15,
    ),
    AgentToolDef(
        code="list_user_resumes",
        name="查询用户简历摘要",
        description=(
            "查询当前用户上传的简历列表、目标岗位以及 AI 解析出的核心技能、项目经历与工作经历摘要。"
            "当用户需要结合自身简历分析岗位匹配度、定制自我介绍或深挖简历项目考点时调用。"
        ),
        tool_type=TOOL_TYPE_BUILTIN,
        parameters_schema={
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "description": "返回简历数量上限（1~10），默认 5"},
            },
        },
        timeout_seconds=15,
    ),
    AgentToolDef(
        code="search_knowledge_base",
        name="双路混合检索知识库",
        description=(
            "在当前会话绑定的个人知识库与官方大厂智库中执行双路混合检索（BM25 关键词精确匹配 + 向量语义检索 + RRF/Rerank 融合）。"
            "当需要查找大厂高频面经、八股考点、技术原理或用户私域笔记时调用。"
        ),
        tool_type=TOOL_TYPE_BUILTIN,
        parameters_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "检索关键词或技术问题，尽量包含精确技术名词"},
                "topK": {"type": "integer", "description": "返回片段数（1~12），默认 6"},
            },
            "required": ["query"],
        },
        timeout_seconds=20,
    ),
    AgentToolDef(
        code="get_mistake_book",
        name="查询面试错题本",
        description=(
            "查询当前用户的模拟面试答题统计、平均分以及低分错题/薄弱知识点列表。"
            "当用户要求「复盘我的错题」「看我最近面试薄弱项」「给我做针对性补强计划」时调用。"
        ),
        tool_type=TOOL_TYPE_BUILTIN,
        parameters_schema={
            "type": "object",
            "properties": {
                "masteryStatus": {
                    "type": "string",
                    "description": "掌握状态过滤：WEAK（待攻克 <75分）或 MASTERED（已掌握）",
                    "enum": ["WEAK", "MASTERED"],
                },
                "limit": {"type": "integer", "description": "返回错题数量上限（1~20），默认 10"},
            },
        },
        timeout_seconds=15,
    ),
    AgentToolDef(
        code="extract_web_url",
        name="网页正文高纯度提取",
        description=(
            "抓取并提取指定公开网页（如招聘 JD 链接、技术博客、大厂面经文章）的纯净 Markdown 正文。"
            "当用户在对话中直接给出一个 http/https 链接希望分析其内容时调用。"
        ),
        tool_type=TOOL_TYPE_BUILTIN,
        parameters_schema={
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "目标网页完整 URL（必须以 http:// 或 https:// 开头）"},
            },
            "required": ["url"],
        },
        timeout_seconds=25,
    ),
)

# ---------- 默认内置 Skills（渐进式加载） ----------

DEFAULT_BUILTIN_SKILLS: tuple[AgentSkillDef, ...] = (
    AgentSkillDef(
        code="targeted_interview_prep",
        name="大厂靶向押题与面试突击",
        description="当用户希望针对某家已投递公司/目标岗位出高频面试题、押题或突击准备面试时激活。",
        recommended_tools=("query_user_jobs", "get_job_detail", "list_user_resumes", "search_knowledge_base"),
        instruction_markdown=(
            "## 执行 SOP：大厂靶向押题与面试突击\n"
            "1. **先查真实岗位**：调用 `query_user_jobs` 定位用户提到的公司/岗位，拿到 `jobId` 后调用 `get_job_detail` 获取完整 JD 与核心技能栈。\n"
            "2. **结合个人经历**：必要时调用 `list_user_resumes` 了解候选人的真实项目背景，让考题贴合其简历深水区。\n"
            "3. **智库真题检索**：若会话绑定了知识库，调用 `search_knowledge_base` 检索对应技术栈的大厂高频真题与考核标准。\n"
            "4. **结构化输出考卷**：每道题必须包含：\n"
            "   - **题目内容**（结合 JD 业务场景与简历深挖）\n"
            "   - **考察维度与难度**\n"
            "   - **高分答题要点（Bullet Points）**\n"
            "   - **面试官可能的连环追问（Follow-up）**"
        ),
    ),
    AgentSkillDef(
        code="resume_gap_diagnosis",
        name="简历与目标岗位深度诊断",
        description="当用户希望对比自己的简历与某岗位 JD、排查薄弱项或改写项目经历时激活。",
        recommended_tools=("list_user_resumes", "query_user_jobs", "get_job_detail"),
        instruction_markdown=(
            "## 执行 SOP：简历与岗位深度差距诊断\n"
            "1. 并行调用 `list_user_resumes` 与 `query_user_jobs` 获取用户简历摘要和目标岗位。\n"
            "2. 若锁定具体岗位，调用 `get_job_detail` 拉取 JD 技能要求。\n"
            "3. 严格按以下四类输出可落地诊断，避免空泛百分比：\n"
            "   - **核心匹配优势**（简历已有强证据支撑的 JD 要求）\n"
            "   - **表达缺口**（做了但写得太浅，直接给出 STAR 法则量化改写前后对比）\n"
            "   - **真实技能缺口**（JD 硬要求但简历缺失，给出短期补齐路线）\n"
            "   - **面试高频防雷问题**（基于缺口预测面试官最可能挑战的问题）"
        ),
    ),
    AgentSkillDef(
        code="weekly_job_review",
        name="求职投递与错题周报复盘",
        description="当用户要求总结近期投递进展、盘点面试错题薄弱点或制定下周冲刺计划时激活。",
        recommended_tools=("query_user_jobs", "get_mistake_book"),
        instruction_markdown=(
            "## 执行 SOP：求职进展与薄弱点复盘\n"
            "1. 并行调用 `query_user_jobs`（拉取近期投递记录）与 `get_mistake_book`（拉取错题统计与待攻克弱项）。\n"
            "2. 输出清晰的复盘面板：\n"
            "   - **投递漏斗概览**（各阶段岗位分布与需紧急跟进的面试）\n"
            "   - **能力短板聚类**（从错题本归纳出 Top 3 高频失分技术域）\n"
            "   - **下周可执行冲刺清单**（按优先级排列的 3~5 项具体行动）"
        ),
    ),
)

_tools_by_code: dict[str, AgentToolDef] = {}
_skills_by_code: dict[str, AgentSkillDef] = {}
_remote_loaded: bool = False
_last_error: str | None = None
_refreshed_at: datetime | None = None


def _parse_json_dict(raw: Any, fallback: dict[str, Any] | None = None) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return dict(fallback) if fallback is not None else {}


def _tool_from_java(raw: dict[str, Any]) -> AgentToolDef | None:
    code = str(raw.get("code") or "").strip()
    name = str(raw.get("name") or code).strip()
    description = str(raw.get("description") or "").strip()
    tool_type = str(raw.get("toolType") or TOOL_TYPE_BUILTIN).strip().upper()
    if not code or not description:
        logger.warning("跳过不完整的 Agent 工具配置：code=%s", code)
        return None

    schema = _parse_json_dict(raw.get("parametersSchema"), {"type": "object", "properties": {}})
    headers_raw = _parse_json_dict(raw.get("authHeaders"), {})
    auth_headers = {str(k): str(v) for k, v in headers_raw.items() if k and v is not None}

    return AgentToolDef(
        code=code,
        name=name,
        description=description,
        tool_type=tool_type,
        parameters_schema=schema,
        http_url=(str(raw.get("httpUrl")).strip() if raw.get("httpUrl") else None),
        http_method=str(raw.get("httpMethod") or "POST").strip().upper(),
        mcp_tool_name=(str(raw.get("mcpToolName")).strip() if raw.get("mcpToolName") else None),
        auth_headers=auth_headers,
        timeout_seconds=max(1, min(60, int(raw.get("timeoutSeconds") or 15))),
    )


def _skill_from_java(raw: dict[str, Any]) -> AgentSkillDef | None:
    code = str(raw.get("code") or "").strip()
    name = str(raw.get("name") or code).strip()
    description = str(raw.get("description") or "").strip()
    instruction = str(raw.get("instructionMarkdown") or "").strip()
    if not code or not instruction:
        logger.warning("跳过不完整的 Agent Skill 配置：code=%s", code)
        return None

    rec_raw = raw.get("recommendedTools")
    rec_tools: tuple[str, ...]
    if isinstance(rec_raw, list):
        rec_tools = tuple(str(x).strip() for x in rec_raw if str(x).strip())
    elif isinstance(rec_raw, str):
        rec_tools = tuple(p.strip() for p in rec_raw.split(",") if p.strip())
    else:
        rec_tools = ()

    return AgentSkillDef(
        code=code,
        name=name,
        description=description or name,
        instruction_markdown=instruction,
        recommended_tools=rec_tools,
    )


def list_enabled_tools() -> list[AgentToolDef]:
    """返回当前生效的启用工具列表（未连上 Java 时自动回退内置默认工具）。"""
    if _remote_loaded:
        return list(_tools_by_code.values())
    return list(DEFAULT_BUILTIN_TOOLS)


def get_tool(code: str) -> AgentToolDef | None:
    if _remote_loaded:
        return _tools_by_code.get(code)
    for t in DEFAULT_BUILTIN_TOOLS:
        if t.code == code:
            return t
    return None


def list_enabled_skills() -> list[AgentSkillDef]:
    """返回当前生效的启用 Skills 列表（未连上 Java 时回退内置默认技能）。"""
    if _remote_loaded:
        return list(_skills_by_code.values())
    return list(DEFAULT_BUILTIN_SKILLS)


def get_skill(code: str) -> AgentSkillDef | None:
    if _remote_loaded:
        return _skills_by_code.get(code)
    for s in DEFAULT_BUILTIN_SKILLS:
        if s.code == code:
            return s
    return None


def describe() -> str:
    tools = list_enabled_tools()
    skills = list_enabled_skills()
    src = "管理端" if _remote_loaded else "内置兜底"
    return f"{len(tools)} 个工具 / {len(skills)} 个技能（来源：{src}）"


def last_error() -> str | None:
    return _last_error


def snapshot() -> dict[str, Any]:
    """导出当前内存缓存运行态快照（供管理端 Agent 页展示同步状态）。"""
    tools = list_enabled_tools()
    skills = list_enabled_skills()
    return {
        "toolCount": len(tools),
        "skillCount": len(skills),
        "source": "java" if _remote_loaded else "fallback",
        "refreshedAt": _refreshed_at.isoformat() if _refreshed_at else None,
        "lastError": _last_error,
    }


async def refresh_once() -> tuple[int, int]:
    """从 Java 拉取最新 Agent 工具与技能配置并原子替换缓存。"""
    global _tools_by_code, _skills_by_code, _remote_loaded, _last_error, _refreshed_at
    try:
        data = await java_client.get_agent_runtime_config()
    except Exception as exc:  # noqa: BLE001
        _last_error = f"{type(exc).__name__}: {exc}"
        raise

    raw_tools = data.get("tools") or []
    raw_skills = data.get("skills") or []

    new_tools: dict[str, AgentToolDef] = {}
    for item in raw_tools:
        if isinstance(item, dict):
            parsed = _tool_from_java(item)
            if parsed is not None:
                new_tools[parsed.code] = parsed

    new_skills: dict[str, AgentSkillDef] = {}
    for item in raw_skills:
        if isinstance(item, dict):
            parsed_skill = _skill_from_java(item)
            if parsed_skill is not None:
                new_skills[parsed_skill.code] = parsed_skill

    # 仅在表里至少有一条记录（或明确下发了 tools/skills 键）时切到管理端托管态
    if isinstance(data, dict) and ("tools" in data or "skills" in data):
        _tools_by_code = new_tools
        _skills_by_code = new_skills
        _remote_loaded = True
    _last_error = None
    _refreshed_at = datetime.now(_CST).replace(microsecond=0)
    return len(new_tools), len(new_skills)


async def refresh_loop() -> None:
    """后台每 60 秒热刷新 Agent 工具与技能配置。"""
    while True:
        await asyncio.sleep(REFRESH_SECONDS)
        try:
            t_cnt, s_cnt = await refresh_once()
            logger.debug("Agent 工具与技能缓存刷新完成：tools=%d, skills=%d", t_cnt, s_cnt)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning("刷新 Agent 运行时配置失败，继续沿用旧缓存：%s", exc)
