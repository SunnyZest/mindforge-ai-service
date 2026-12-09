# MindForge AI Service（心铸智聘 AI 服务）

<p align="center">
  <strong>基于 FastAPI + ChromaDB + DashScope 的无状态 AI 服务（文档解析、混合检索与 Agent 工具调度）</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12" />
  <img src="https://img.shields.io/badge/FastAPI-0.142+-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/ChromaDB-1.5+-FF6F61?style=flat-square" alt="ChromaDB" />
  <img src="https://img.shields.io/badge/DashScope-Compatible-FF6A00?style=flat-square" alt="DashScope" />
  <img src="https://img.shields.io/badge/PyTest-8.3.5-0A9EDC?style=flat-square&logo=pytest" alt="PyTest" />
  <img src="https://img.shields.io/badge/License-MIT-blue?style=flat-square" alt="License" />
</p>

---

## 目录

- [项目介绍](#项目介绍)
- [架构设计与取舍](#架构设计与取舍)
- [核心功能与实现细节](#核心功能与实现细节)
- [技术选型](#技术选型)
- [项目结构](#项目结构)
- [快速开始与本地运行](#快速开始与本地运行)
- [自动化测试](#自动化测试)
- [接口文档与错误码规范](#接口文档与错误码规范)
- [许可证](#许可证)

---

## 项目介绍

**MindForge AI Service** 是 MindForge AI（心铸智聘）的 Python 计算服务，负责与大模型、向量库及文档解析相关的全部无状态逻辑，通过内部令牌 `X-Service-Token` 与 Java 业务后端协同。

核心职责：
- **多格式文档解析与切块**：提取 PDF、DOCX、网页及图片文本并做切片入库。
- **混合检索（Hybrid RAG）**：Dense 向量检索 + BM25 稀疏检索双路召回，RRF 融合与可选 DashScope Rerank 精排。
- **Agent 工具循环与流式输出**：支持动态工具装配、渐进式 Skill 加载与 SSE 逐 token 转发。
- **人岗匹配与面试评测**：简历结构化抽取、JD 契合度分析、模拟面试出题与五维复盘评分。

---

## 架构设计与取舍

```text
┌────────────────────────────────────────────────────────┐
│               Java 业务后端 (mindforge-ai)              │
│         持有 MySQL / RBAC 鉴权 / 文件存储与签名链接       │
└───────────────────────────┬────────────────────────────┘
                            │
               X-Service-Token 内部服务令牌
               (REST 同步调用 / SSE 推流 / 异步任务认领)
                            │
┌───────────────────────────▼────────────────────────────┐
│          Python AI 服务 (mindforge-ai-service)          │
│                   FastAPI ASGI 服务                     │
│                                                        │
│  ├── Poller        ──► 定时向 Java 认领待处理文档任务    │
│  ├── Parser/Split  ──► 多格式解析 / 重叠分块 / 向量化    │
│  ├── Hybrid RAG    ──► Chroma + BM25 + RRF / Rerank    │
│  └── Agent         ──► Function Calling 循环 + SSE     │
└──────────────┬──────────────────────────┬──────────────┘
               │                          │
         本地持久化目录              阿里云百炼 DashScope API
┌──────────────▼──────────────┐    (对话 / Embedding / text-rerank)
│      Chroma 向量数据库       │
│  (单 collection 元数据过滤)  │
└─────────────────────────────┘
```

### 设计取舍与代价

1. **无状态计算 + Pull 模式任务轮询（`worker/poller.py`）**
   - **为什么这么做**：Python 不直连业务库也不持存储密钥，文件读取通过 Java 下发的临时签名 URL。文档入库采用 Python 主动每 5 秒轮询 Java（每次最多领 10 篇、串行处理），当 Java 与 Python 分处容器/VM 或 NAT 两侧时，由 Python 发起请求天然可达，省去反向端口转发配置；串行处理也能防止并发打爆 Embedding API 限流。
   - **代价**：文档入库存在最高 5 秒的认领延迟，且单协程串行吞吐有限；后续如需提升吞吐，可改为多协程或接入消息队列（受限于上游 Embedding QPS 配额）。

2. **ChromaDB 单 Collection + 元数据过滤**
   - **为什么这么做**：所有知识库向量存放在同一个 Chroma collection 中，检索时通过 `where={"knowledge_base_id": ...}` 过滤，避免为每个用户/知识库频繁创建和句柄管理大量独立 collection。`vector_store.query()` 强制要求传入非空 `knowledge_base_id`，缺失直接抛异常；资源归属权由上游 Java 在调用前校验。
   - **代价**：Python 侧依赖 Java 传对 `knowledge_base_id`，一旦上游传错会跨库召回；此外 Chroma collection 首次写入时会隐式锁定向量维度，运行中更换同维度但不同空间的 Embedding 模型不会自动报错，为此在数据目录维护了 `embedding_info.json` 做运行时模型与维度一致性校验。

---

## 核心功能与实现细节

### 1. 多源文档解析与事实约束
- **解析链路**：集成 `pdfplumber`、`pypdf`、`python-docx`、`trafilatura` 与离线 `RapidOCR`（`rapidocr-onnxruntime`），覆盖 PDF、Word、网页正文与扫描图片。
- **原文锚定**：简历结构化抽取要求每个抽取字段附带 `evidence` 原文片段，供上游做子串校验，降低模型编造概率；同时通过 `json_utils` 处理模型偶发的非标准 JSON 输出。
- **代价**：Prompt 体积与解析耗时会有所增加；部分复杂双栏 PDF 仍可能出现段落顺序错位。

### 2. 混合检索（Chroma + BM25 + RRF / DashScope Rerank）
- **为什么用双路**：纯向量检索擅长语义同义关联，但对类名、版本号、专有名词（如 `ConcurrentHashMap`、`Spring Boot 3.5`）不敏感；因此叠加稀疏检索做精确词面命中。
- **BM25 实现**：使用 `jieba.lcut_for_search` 分词 + `rank-bm25` 的 `BM25Okapi`，并自定义 `LuceneBM25` 平滑 IDF 公式 `ln(1 + (N - n + 0.5) / (n + 0.5))`，解决经典公式在小语料下算出负 IDF 的问题。索引按排序后的 `kb_ids` 懒加载在内存中，并通过 `vector_store` 变更订阅自动失效。
  - *取舍*：用进程内缓存代替独立部署 Elasticsearch，省去一台中间件的内存与运维成本；*代价*是服务重启后首次查询需从 Chroma 拉取切片重建内存索引，且内存占用随知识库规模增长。
- **融合与重排**：两路并发召回后默认用 RRF（Reciprocal Rank Fusion，`k=60`）做无量纲融合，避免硬调向量余弦分与 BM25 无界分的权重。开启精排时，调用阿里云百炼 DashScope 原生 `text-rerank` REST 接口（如 `gte-rerank`）对初筛候选重排。
  - *为什么用 API 不用本地模型*：避免在 4 核 4G 服务器上常驻本地 Cross-Encoder 模型占用内存；*代价*是受外部接口延迟与可用性影响，当未配置或超时失败时自动降级回 RRF 排序，并在响应中标记 `reranked=false`。

### 3. Agent 工具循环与 SSE 流式输出
- **动态工具与渐进式 Skill**：支持装配 `BUILTIN`、`HTTP_API` 与 `MCP_HTTP` 工具；首轮系统提示词只注入可用 Skill 的名称与摘要，模型命中意图后再通过 `load_skill` 拉取完整 SOP，控制首轮 Token 开销。
- **防死循环熔断**：单次对话最多执行 `MAX_AGENT_STEPS = 5` 轮工具调用，拦截相同参数的重复调用；触及上限时强制切入无工具总结回复。
- **流式输出策略**：工具调用阶段仅推送 `tool_call` / `tool_result` 状态事件，不输出正文；进入最终回复阶段后以 `stream=True` 直接把模型增量通过 SSE 逐 token 转发。首字时间取决于模型端响应与前置工具调用轮数，未做专门的基准压测。

### 4. 配置热更新
- 优先使用 Java 管理端下发的运行时配置与 Prompt，本地 `.env` 与 `prompts/` 作为兜底，后台每 60 秒轮询刷新，无需重启进程。*代价*：后台修改配置后最多有 60 秒生效延迟。

---

## 技术选型

| 类别 | 选用技术 | 说明 |
| :--- | :--- | :--- |
| **语言与运行时** | Python `3.12+` | 使用 `uv` 管理虚拟环境与依赖 |
| **Web 框架** | FastAPI `0.142+` / Uvicorn `0.54+` | 异步 ASGI 服务与原生 SSE 推流 |
| **向量数据库** | ChromaDB `1.5+` | 本地持久化 HNSW 向量存储 |
| **稀疏检索** | `rank-bm25` + `jieba` | 内存倒排索引与中文细粒度分词 |
| **文档与 OCR** | `pdfplumber` / `pypdf` / `python-docx` / `RapidOCR` / `trafilatura` | 异构文档文本提取与离线 OCR |
| **模型接入** | `openai` SDK + `httpx` | DashScope OpenAI 兼容接口与原生 `text-rerank` REST API |
| **质量工具** | `pytest 8.3.5` / `ruff` / `mypy` | 单元测试、静态 lint 与类型检查 |

---

## 项目结构

```text
mindforge-ai-service/
├── app/
│   ├── api/                     # 路由层（health 健康检查 / internal 内部算法接口）
│   ├── clients/                 # 反向调用 Java 后端的 HTTP 客户端
│   ├── config.py                # pydantic-settings 配置声明
│   ├── main.py                  # FastAPI 入口与全局异常处理（ParseError 等脱敏返回）
│   ├── services/                # 核心领域与计算服务
│   │   ├── agent.py             # Agent 工具循环、MCP/HTTP 工具调度与 SSE 推流
│   │   ├── bm25_store.py        # jieba + LuceneBM25 内存索引与缓存失效
│   │   ├── vector_store.py      # ChromaDB 封装与 embedding_info 维度校验
│   │   ├── rag.py               # 双路并发召回 + RRF 融合 + 重排降级
│   │   ├── rerank.py            # DashScope 原生 text-rerank 接口封装
│   │   ├── parser.py            # PDF / DOCX / OCR / 网页解析
│   │   ├── splitter.py          # 文本重叠切片
│   │   ├── pipeline.py          # 单文档入库流水线（下载 → 解析 → 切块 → 向量化）
│   │   ├── resume.py            # 简历结构化抽取（含 evidence）与改写
│   │   ├── interview.py         # 模拟面试出题与五维评估
│   │   └── invitation.py        # 面试邀约时间地点抽取
│   └── worker/                  # 后台定时任务认领与孤儿向量清理 Poller
├── prompts/                     # 本地兜底提示词模板
├── tests/                       # 单元测试（tests/unit）与端到端测试（e2e marker）
├── pyproject.toml               # uv 依赖与 ruff / mypy / pytest 配置
└── README.md
```

---

## 快速开始与本地运行

### 1. 前置要求
- **Python**: `3.12+`
- **包管理器**: [uv](https://github.com/astral-sh/uv)
- **Java 后端**: 已运行在 `http://localhost:8080/api`

### 2. 环境配置
```bash
git clone https://github.com/SunnyZest/mindforge-ai-service.git
cd mindforge-ai-service

uv venv --python 3.12
uv sync

cp .env.example .env
```

在 `.env` 中配置核心参数：
```env
JAVA_BASE_URL=http://localhost:8080/api      # 必须带 /api 前缀
JAVA_SERVICE_TOKEN=your-internal-token       # 与 Java 侧 mindforge.internal.service-token 一致
DASHSCOPE_API_KEY=sk-...                     # 阿里云百炼 API Key
```

### 3. 启动与检查
```bash
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

```bash
curl http://localhost:8000/health
# {"status":"ok","service":"mindforge-ai-service","pollerEnabled":true,"pollIntervalSeconds":5}
```

---

## 自动化测试

```bash
# 运行单元测试（不依赖外部大模型与 Java 服务，已通过 279 passed, 2 skipped）
uv run pytest tests/unit -v

# 代码规范检查
uv run ruff check .
```

需要真实联调四端服务时，可显式运行带 `e2e` 标记的测试（会消耗真实 Token）：
```bash
uv run pytest -m e2e -v
```

---

## 接口文档与错误码规范

- **Swagger UI**：`http://localhost:8000/docs`
- **ReDoc**：`http://localhost:8000/redoc`
- **错误码对齐**：异常状态码与 Java 后端 `ErrorCode.java` 保持一致（如 `42201` 文档不可读/类型不支持、`50201` AI 服务内部异常、`50401` 调用超时）；底层解析异常信息仅记录在服务日志中，不直接透传给前端。

---

## 许可证

本项目基于 [MIT License](LICENSE) 许可证发布。
