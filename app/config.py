"""全局配置。

所有配置项都从环境变量 / .env 文件读，不写死在代码里 —— 换环境只改 .env。

优先级（从高到低）：
  1. 环境变量        —— 临时覆盖用，比如 `CHUNK_SIZE=999 uv run ...`
  2. .env 文件
  3. 下面代码里的默认值

⚠️ 大小写不敏感：字段 `java_base_url` 对应 `JAVA_BASE_URL`，两种写法都能识别。
"""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# app/config.py → parents[1] 就是项目根目录
#
# ⚠️ 必须用绝对路径，不能写 env_file=".env" ——
# 相对路径是相对【当前工作目录】的，从别的目录启动就读不到 .env，
# 配置会静默退回代码里的默认值（token 变成空字符串，所有内部请求 401）。。
PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",          # .env 里有别的键也不报错
    )

    # ---------- Java 后端 ----------
    # 注意要带 context-path：Java 侧 server.servlet.context-path=/api
    java_base_url: str = "http://localhost:8080/api"

    # 必须和 Java 的 mindforge.internal.service-token 完全一致（包括大小写和末尾的 =）
    java_service_token: str = ""

    # ---------- DashScope（LLM + 嵌入）----------
    dashscope_api_key: str = ""
    dashscope_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    chat_model: str = "qwen-plus"
    embedding_model: str = "qwen3.7-text-embedding"
    # 向量维度。0 表示不指定、用模型默认值。
    #
    # ⚠️ 换 embedding 模型 = 必须重建向量，哪怕维度没变 —— 语义空间是模型训练出来的，
    #    两个模型都输出 1536 维，同一个词的坐标也完全不同，混在一起算 cosine 会静默变差。
    #    改这个值之前先看 vector_store.py 类注释里的流程。
    #
    # ⚠️ 并非所有模型都支持 dimensions 参数：text-embedding-v1/v2 固定 1536、
    #    qwen3.7-text-embedding-flash 固定 1024（传了会被静默忽略）。
    #    传了不支持的维度不会报错，但实际返回的维度对不上时，
    #    vector_store 的校验会拦住 —— 这是最后一道闸。
    embedding_dim: int = 1536

    # ---------- 轮询 ----------
    # 没有任务时的休眠秒数。别设太小 —— 会把 Java 的日志刷爆。
    poll_interval_seconds: int = 5
    # 单次认领的文档数上限（Java 侧还有 claim-limit 兜底）
    claim_limit: int = 10
    # 是否在应用启动时就开启轮询（调试时可先关掉）
    enable_poller: bool = True
    # 每隔多少轮清理一次「已删除文档的向量」。
    # 认领是每 poll_interval_seconds 一轮，清理不需要那么勤 ——
    # 12 轮约 1 分钟，延迟完全可以接受。
    vector_purge_every_n_rounds: int = 12

    # ---------- 分块 ----------
    # 文档里建议 800/150；原 agent 项目用的是 200/20（偏碎，检索时上下文不够）
    chunk_size: int = 800
    chunk_overlap: int = 150

    # ---------- 向量库 ----------
    # Chroma 的持久化目录（相对项目根，代码里会转成绝对路径，不依赖 CWD）
    chroma_path: str = "data/chroma"
    chroma_collection: str = "mindforge_chunks"

    # ---------- 嵌入 ----------
    # 单批嵌入的条数上限。各模型不一样，取最小值 10 才能换模型不炸：
    #   text-embedding-v1/v2   25 条
    #   text-embedding-v3/v4   10 条
    #   qwen3.7-text-embedding 20 条
    # ⚠️ 配大了会在真调 API 时 400（"batch size is invalid, it should not be
    #    larger than 20"）—— 这个错只在有文档要向量化时才出现，纯启动测不出来。
    embedding_batch_size: int = 10
    # 单文档最多切多少块 —— 防御性上限。
    # 超大文件可能切出几万块，把 embedding API 打爆（也烧钱）。
    max_chunks_per_document: int = 2000
    # 检索时返回的片段数
    retrieval_top_k: int = 8
    # 调用方传 topK 时的上限兜底 ——
    # 传太大会把一堆无关片段塞进 prompt，既费钱又降低答案质量
    max_retrieval_top_k: int = 50

    # ---------- 对话 ----------
    # 温度：问答场景要调低，越低越不容易编造。
    # 用模型默认的 1.0 会让它在资料里没有答案时「自由发挥」。
    chat_temperature: float = 0.3
    # 单次回答的长度上限
    chat_max_tokens: int = 2000
    # 拼进 prompt 的参考资料总长度上限（字符）。
    # 超了会被截断 —— 与其让模型收到超长 prompt 报错，不如主动截断并说明。
    max_context_chars: int = 12000
    # 多轮对话最多带几轮历史（太多会挤占参考资料的空间）
    max_history_rounds: int = 5
    # 相似度低于这个值的片段不放进参考资料 ——
    # 宁可不答，也别拿不相关的内容硬凑
    min_relevance_score: float = 0.35

    # ---------- 结构化抽取（简历 / JD 解析）----------
    # ⚠️ 【不能复用 chat_max_tokens】—— 那是给「对话回答」定的 2000。
    #    抽取任务要一次吐一整个 JSON：技能列表 + 每段工作经历的 description
    #    （单条就允许 4000 字）+ 项目 + 教育 + 证书，很容易超过 2000 被截断。
    #    截断的表现是「模型输出不是合法 JSON」（末尾花括号不闭合），
    #    看起来像提示词写坏了，其实只是输出上限太小 —— 排查方向很容易被带偏。
    extract_max_tokens: int = 8000
    # ⚠️ 同理，抽取的【超时】也不能复用对话的 120 秒。
    #    实测：一份 2800 字的简历，模型要吐几千 token，跑满 120 秒是常态
    #    （踩过 —— Java 侧读超时也是 120 秒，两边赛跑，Java 先掐断连接，
    #      客户端拿到的是「响应读不出来」而不是「超时」，完全看不出真因）。
    #
    # ★★ 超时预算必须把【重试】算进去 —— 2026-10-10 踩过一次：
    #    OpenAI SDK 默认会自动重试（默认 max_retries=2）。一次 300 秒的超时
    #    不会直接失败，而是【再试一遍】，所以实际最坏耗时是
    #        单次超时 × (1 + 重试次数)
    #    而不是单次超时。实测日志：第一次尝试 10:27:42 超时 → SDK 重试
    #    → 10:30:43 成功，全程约 8 分钟，而 Java 的 360 秒早就到了 ——
    #    用户看到「AI 服务超时」，但 Python 其实成功了。
    #
    #    ⚠️ 所以规则是：Java 的 read-timeout > 下面这两个值的乘积
    #       extract_timeout_seconds × (1 + llm_max_retries)
    #       现在 = 300 × 2 = 600 秒，Java 配的是 660 秒。
    extract_timeout_seconds: int = 300

    # 纯抽取类场景（简历解析 / JD 解析 / 邀约抽取）是否让模型先「思考」再输出。
    # ⚠️ 只给「从原文抄字段」的场景用；面试出题/评分/报告、简历匹配/分析、薪资估算
    #    属于判断/推理场景，刻意不传这个参数，跟随模型默认行为（避免影响质量）。
    #
    # ★★ 2026-10-28 实测：这是简历解析慢的真正原因，不是 description 写太长。
    #    同一份 2746 字简历、同一个提示词，只切这一个开关：
    #        思考开（默认）: 8634 completion token，164 秒，其中约 6300 是思考过程
    #        思考关（False）: 2301 completion token， 41 秒，字段一个没少
    #    description 从 300 字收到 200 字只省了 746 个字符，耗时没有可测变化
    #    （158 秒 vs 164 秒，都在噪声范围内）—— 之前把慢归因到 description 上是错的。
    #
    #    邀约抽取更明显：思考开时「一封含两轮面试的邮件」跑满 60 秒超时直接失败，
    #    关掉后同样的输入 10 秒内出结果。
    #
    # ⚠️ 抽的是「原文里写了什么」，不是「该怎么答」，思考过程对这类任务没有增益，
    #    反而会把 max_tokens 和超时预算吃掉一大半。
    # ⚠️ 如果换成不支持 enable_thinking 参数的模型（报错里会带这个字段名），
    #    把它设成 true 即可恢复「不干预」的旧行为，不用改代码。
    extract_enable_thinking: bool = False

    # ---------- 简历优化（AI 建议）----------
    # 官方智库检索属于「增强项」：检索到就写进提示词，检索不到就按通用标准评。
    # 它排在模型调用前面【串行】执行（向量化 + 检索 + 可能的重排），
    # 一旦这条链路抖动，用户就要为一段可选内容多等好几秒。
    # 超过这个时间就放弃本次增强，直接进模型 —— 宁可少一点参考，也别让首包更慢。
    analyze_rag_timeout_seconds: float = 3.0

    # ---------- 邀约抽取（面试邀约 → 日程候选）----------
    # ⚠️ 【不要复用上面那组 extract_*】
    #    那组是给简历 / JD 的：输出 8000 token、超时 300 秒。
    #    邀约只输出 300~600 token（几条日程而已），照抄会把超时预算放大 5 倍 ——
    #    表现是用户在前端盯着进度条干等，而他等的只是一个不到 1KB 的 JSON。
    #    单独配 1500 / 55，最坏耗时 = 55 × (1 + llm_max_retries=1) = 110 秒，
    #    小于 Java 侧的 115 秒读超时和前端 120 秒超时。
    # ⚠️ 这里是 55 不是 60：60 × 2 = 120 秒反而比 Java 的 115 秒还长，
    #    真超时时用户看到的是浏览器报的「请求超时」，而不是后端给的可读文案 ——
    #    正好违反「Java 读超时 > 单次超时 × (1+重试)」这条规则。
    #    关掉思考后实测只要 4~7 秒，55 秒仍有 8 倍余量。
    invitation_max_tokens: int = 1500
    invitation_timeout_seconds: int = 55
    # 原文长度上限。一封邀约邮件几百字，给 20000 是为了容纳「整个邮件线程都粘进来」。
    # 再长就不是邀约了，而且模型输入越长越容易抽错。
    invitation_max_chars: int = 20000

    # 调用模型的自动重试次数。
    # ⚠️ 显式写出来而不是吃 SDK 默认值（默认 2）—— 默认值会让最坏耗时变成 3 倍，
    #    和 Java 的读超时对不上（见上面那段）。1 次是折中：
    #    连接抖动这类「重试一下就好」的错误能救回来，
    #    又不会把一个已经跑了 5 分钟的超时再拖 5 分钟。
    llm_max_retries: int = 1

    # 非流式模型调用（含重试）的总墙钟上限，必须严格小于 Java 的 660s 读超时。
    # ⚠️ 单靠「单次超时 × (1 + 重试)」不可靠：SDK 的 timeout 约束的是单次请求，
    #    实测出现过单次 726s 才返回的情况（2026-12-16 JOBS_PARSE），
    #    远超 300×2=600s 的预算，最终 Java 先超时、Python 才成功。
    #    这里再加一层总上限兜底：到点一定抛错返回，让 Java 拿到可读的失败文案。
    llm_total_timeout_seconds: int = 420

    # Agent 外部工具（HTTP_API / MCP_HTTP）允许访问的域名白名单，逗号分隔。
    # 留空时：HTTP_API 只允许访问工具配置模板里的固定主机（模板主机含占位符则拒绝，
    # 必须显式配白名单）；MCP_HTTP 只允许其管理员配置的固定主机。
    # 配了白名单后，所有外部工具最终目标主机都必须命中白名单。
    agent_tool_allowed_hosts: str = ""

    # ---------- 本服务 ----------
    service_port: int = 8000


settings = Settings()
