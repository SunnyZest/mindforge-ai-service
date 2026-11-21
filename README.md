# MindForge AI Service（心铸智聘 AI 引擎）

<p align="center">
  <strong>基于 FastAPI + ChromaDB + Hybrid RAG 的企业级大模型智能体编排与高性能推理计算引擎</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12" />
  <img src="https://img.shields.io/badge/FastAPI-0.115+-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/ChromaDB-1.5+-FF6F61?style=flat-square" alt="ChromaDB" />
  <img src="https://img.shields.io/badge/DashScope-Compatible-FF6A00?style=flat-square" alt="DashScope" />
  <img src="https://img.shields.io/badge/PyTest-8.3+-0A9EDC?style=flat-square&logo=pytest" alt="PyTest" />
  <img src="https://img.shields.io/badge/License-MIT-blue?style=flat-square" alt="License" />
</p>

---

## 目录

- [项目介绍](#项目介绍)
- [架构设计与拓扑](#架构设计与拓扑)
- [核心算法与功能特性](#核心算法与功能特性)
- [技术选型](#技术选型)
- [项目结构](#项目结构)
- [快速开始与本地运行](#快速开始与本地运行)
- [自动化测试](#自动化测试)
- [官方说明与文档规范](#官方说明与文档规范)
- [许可证](#许可证)

---

## 项目介绍

**MindForge AI Service** 是 MindForge AI（心铸智聘）系统的核心算法与推理中枢，提供高并发、无状态、多模态的专业计算服务。

### 为什么做这个项目？
通用大语言模型直接应用于招聘匹配与职业咨询场景时，往往面临显著的专业瓶颈：
- **领域幻觉与严肃事实失真**：通用模型缺少事实证据的严密锚定机制，容易凭空捏造经历或过度美化，破坏招聘评估的真实性与严肃性。
- **复杂异构排版抽取困难**：PDF 双栏排版、DOCX 嵌套表格、图片扫描件等格式杂乱，传统提取极易造成信息错位或丢字段。
- **长文本检索与相关度衰减**：单纯使用通用向量相似度容易召回不相关噪音，缺少关键词精准匹配与深度语义重排机制，难以支撑专业技术智库的高精度问答。
- **智能体推演延迟高**：多轮 Agent 工具调用过程耗时较长，若直接一次性返回，用户首字等待时间过长。

### 核心定位
本服务与 Java 业务中枢紧密配合，专注于解决多源异构文档解析、混合检索增强（Hybrid RAG）、智能体多轮工具循环编排、真流式（True Streaming）零延迟推流以及人岗精准匹配推演。

---

## 架构设计与拓扑

系统在微服务层面上保持严格的职责边界，业务控制与算法推理深度解耦：

```text
┌────────────────────────────────────────────────────────┐
│               Java 业务与调度中枢 (MindForge AI)         │
│         持有数据库 / 用户权限 / 业务流程 / OSS 签名凭证        │
└───────────────────────────┬────────────────────────────┘
                            │
               X-Service-Token 安全服务间令牌
               (REST 同步调用 / SSE 实时推流 / 异步任务认领)
                            │
┌───────────────────────────▼────────────────────────────┐
│          AI 推理引擎 (MindForge AI Service)             │
│                 FastAPI 异步微服务                      │
│                                                        │
│  ├── 异步任务 Poller ──► 主动向 Java 认领待处理文档任务     │
│  ├── 文档处理引擎   ──► 多源解析 / 智能分块 / 文本向量化     │
│  ├── 混合检索 RAG    ──► Dense 召回 + BM25 + Rerank 重排│
│  └── Agent 编排      ──► 工具循环调用 + 真流式推流输出     │
└──────────────┬──────────────────────────┬──────────────┘
               │                          │
        本地磁盘目录挂载            阿里云百炼 DashScope / Qwen
┌──────────────▼──────────────┐    (对话生成 / 向量嵌入 / 语义重排)
│      Chroma 向量数据库       │
│  (支持元数据隔离与持久化存储)  │
└─────────────────────────────┘
```

### 核心设计原则
1. **计算无状态，数据不落锁**：本服务不直连 MySQL 业务库、不存储用户主档案，所有输入文件均通过 Java 端生成的临时受限预签名 URL 读取，计算结果结构化回传 Java 端统一持久化。
2. **Pull 模式主动任务认领**：文档入库采用后台轮询主动拉取模式（基于数据库行级悲观排他锁），天然实现负载背压控制。

---

## 核心算法与功能特性

### 1. 多模态与异构文档智能抽取
- **高保真多源文档解析**：集成 `pdfplumber`、`pypdf`、`python-docx`、`trafilatura` 及离线 `RapidOCR`，全面支持 PDF、Word、富文本、图片及网页正文的高精度清洗与提取。
- **事实基准原则（“只抽不推”）**：结构化抽取严格基于原文证据，每一个抽取字段均附带 `evidence`（原文出处片段），支持上游执行严格的子串校验，严防大模型幻觉编造。
- **时空要素智能解析**：精准提取面试邀约中的时间、轮次、形式、地点等关键要素，自动完成 UTC+8 规范化时区换算与日期对齐。

### 2. 双轨混合检索增强架构（Hybrid RAG）
- **混合检索模型（Dense + BM25）**：结合稠密向量语义嵌入与 BM25 稀疏关键词逆文档频率检索，既保障语义泛化能力，又保证专业术语、技术名词的精准召回。
- **语义交叉重排（Cross-Encoder Rerank）**：引入深度重排算法对初筛候选切片进行二次打分，有效解决长上下文中的“迷失在中间（Lost in the Middle）”难题。
- **公私双轨知识库隔离**：在同一向量空间内基于 `knowledge_base_id` 元数据实现严密空间隔离，支持官方公共智库与个人私有文档的跨库联合召回。

### 3. 智能体工具循环与真流式推流（Agent & True Streaming）
- **函数调用（Function Calling）编排**：内置完善的智能体工具循环，支持大模型在推理过程中自主调度知识库检索、岗位比对、薪酬测算等工具。
- **毫秒级真流式输出**：严格区分工具执行阶段与最终生成阶段。当 Agent 结束工具调用进入最终回复时，立即以 `stream=True` 原生流式向客户端逐字推流，首字响应时间（TTFT）缩减至 0.5s 以内。

### 4. 人岗深度语义匹配与能力评测模型
- **多维人岗匹配推演**：解构职位 JD 与简历履历之间的深层语义映射，输出技术契合度、经验相关性、综合评分与关键短板（Gap）清单。
- **标准化面试评测五维雷达**：从技术深度、工程规范、问题解决、沟通表达与岗位契合五大维度建立标准化量化模型，输出结构化复盘建议。

### 5. 双层动态配置与热更新体系
- **配置优先级热感知**：支持管理端动态下发配置优先生效，本地 `.env` 与静态提示词模板优雅兜底，运行时 60s 周期性热刷新生效，无需重启服务进程。

---

## 技术选型

| 类别 | 选用技术 | 说明 |
| :--- | :--- | :--- |
| **开发语言与运行时** | Python 3.12+ | 现代化高性能 Python 运行时 |
| **Web 框架** | FastAPI 0.115+ / Uvicorn | 异步高性能 ASGI 微服务框架，支持原生高效 SSE 推流 |
| **向量数据库** | ChromaDB 1.5+ | 轻量化本地持久化向量存储与相似度检索 |
| **混合检索与精排** | BM25 / Cross-Encoder Rerank | 稀疏关键词逆向匹配与交叉语义重排 |
| **文档与 OCR 处理** | pdfplumber / python-docx / RapidOCR | 多源异构文档解析与离线图像文字识别 |
| **模型接入体系** | DashScope / OpenAI Compatible | 阿里云通义千问系列多模态大模型接入 |
| **包与环境管理** | uv | 极速现代 Python 包管理与环境隔离工具 |

---

## 项目结构

```text
mindforge-ai-service/
├── app/
│   ├── api/                     # 接口路由层（health 健康探测 / internal 内部算法接口）
│   ├── clients/                 # 反向调用 Java 业务中枢的 HTTP 客户端
│   ├── config.py                # pydantic-settings 全局动态配置声明
│   ├── main.py                  # FastAPI 主应用入口、全局异常处理器与统一响应信封
│   ├── services/                # 核心算法与领域服务实现
│   │   ├── agent.py             # 智能体工具循环编排与真流式推流
│   │   ├── parser/              # PDF / DOCX / OCR / Web 多源异构文档解析器
│   │   ├── splitter.py          # 文本分块与滑动重叠切片策略
│   │   ├── rag.py               # 混合检索 RAG 流程编排与来源溯源
│   │   ├── rerank.py            # 语义交叉重排模型接入与降级
│   │   ├── resume.py            # 简历结构化抽取与人岗匹配算法
│   │   ├── interview.py         # 模拟面试生成与五维雷达评测
│   │   └── invitation.py        # 面试邀约精准时空抽取
│   └── worker/                  # 后台异步文档认领与入库 Poller
├── prompts/                     # 生产级提示词模板库
├── tests/                       # 单元测试与端到端回归测试集
├── pyproject.toml               # uv 依赖清单与项目配置
└── README.md                    # 官方总览文档
```

---

## 快速开始与本地运行

### 1. 前置环境要求
- **Python**: 3.12+
- **包管理器**: [uv](https://github.com/astral-sh/uv)（推荐极速安装）
- **Java 后端服务**: 已运行在 `http://localhost:8080/api`

### 2. 本地虚拟环境配置
```bash
# 1. 克隆代码并进入目录
git clone https://github.com/SunnyZest/mindforge-ai-service.git
cd mindforge-ai-service

# 2. 使用 uv 创建 Python 3.12 虚拟环境并同步全量依赖
uv venv --python 3.12
uv sync

# 3. 复制并编辑环境变量
cp .env.example .env
```

在 `.env` 中配置三项核心参数：
```env
JAVA_BASE_URL=http://localhost:8080/api      # 指向 Java 后端（必须带 /api 前缀）
JAVA_SERVICE_TOKEN=your-internal-token       # 必须与 Java 侧 mindforge.internal.service-token 一致
DASHSCOPE_API_KEY=sk-...                     # 阿里云百炼大模型访问密钥
```

### 3. 启动服务
```bash
# 启动 FastAPI 开发服务（默认端口 :8000）
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 4. 服务健康检查
```bash
curl http://localhost:8000/health
# 返回: {"status":"ok","service":"mindforge-ai-service","pollerEnabled":true,"pollIntervalSeconds":5}
```
启动后可在浏览器打开 `http://localhost:8000/docs` 查看交互式 OpenAPI (Swagger) 接口调试页面。

---

## 自动化测试

服务配置了完备的自动化单元测试集，全面覆盖文档解析器、文本切片、BM25 混合检索、结构化 JSON 容错解析、SSRF 防御拦截与 Agent 工具调用链路：

```bash
# 执行全量单元测试套件（280+ 测试用例全部通过，不消耗外部 Token）
pytest tests/unit -v
```

---

## 接口文档与错误码规范

AI 服务基于 FastAPI 原生 OpenAPI 架构，提供高透明度的交互式文档与统一错误响应：
- **交互式文档（Swagger UI）**：启动后访问 `http://localhost:8000/docs`
- **ReDoc 离线规范文档**：访问 `http://localhost:8000/redoc`
- **契约协同**：服务抛出的异常状态码与错误代码与 Java 后端 `ErrorCode.java` 严格一致（如 42201 对应文档解析不支持，50201 对应推理异常，50401 对应调用超时），便于调用方精准归因。

---

## 许可证

本项目基于 [MIT License](LICENSE) 许可证发布。
