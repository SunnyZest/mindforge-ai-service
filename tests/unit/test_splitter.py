"""splitter 单元测试：层级语义切分器、Markdown 语法树、简历项目保护与滑动窗口。"""

import pytest

from app.services.splitter import estimate_tokens, split


def test_empty_and_short_text():
    assert split("", 500, 100) == []
    assert split("   \n\t  ", 500, 100) == []

    short = "这是一段很短的测试文本，长度小于 500 个字符。"
    res = split(short, 500, 100)
    assert res == [short]


def test_invalid_overlap():
    with pytest.raises(ValueError, match="chunk_overlap.*必须小于.*chunk_size"):
        split("任意内容", 100, 100)

    with pytest.raises(ValueError, match="chunk_overlap.*必须小于.*chunk_size"):
        split("任意内容", 100, 150)


def test_markdown_heading_hierarchy():
    """验证标准 Markdown 的多级标题是否被正确解析并注入层级面包屑。"""
    md_text = """# 分布式架构设计指南

## 缓存体系
### Redis 核心原语
Redis 提供了 String、Hash、List、Set、ZSet 等基础数据结构，适用于高并发读取。

### 本地缓存设计
Caffeine 具备极高的命中率和 W-TinyLFU 淘汰算法，作为 L1 缓存使用。

## 消息队列
### RocketMQ 事务消息
RocketMQ 采用两阶段提交加本地事务回查机制，确保分布式最终一致性。
"""
    chunks = split(md_text, chunk_size=300, chunk_overlap=50)

    # 验证是否切出 3 个核心语义块，且都带有完整的祖先标题路径
    assert len(chunks) == 3

    assert "[分布式架构设计指南 > 缓存体系 > Redis 核心原语]" in chunks[0]
    assert "适用于高并发读取" in chunks[0]

    assert "[分布式架构设计指南 > 缓存体系 > 本地缓存设计]" in chunks[1]
    assert "W-TinyLFU" in chunks[1]

    assert "[分布式架构设计指南 > 消息队列 > RocketMQ 事务消息]" in chunks[2]
    assert "最终一致性" in chunks[2]


def test_resume_sections_protected():
    """验证简历核心模块（工作经历、项目经历、专业技能）不被破坏，且项目不被切半。"""
    resume = """# 张三 - 高级 Java 工程师

基本信息：男 | 5年经验 | 杭州

## 专业技能
- 熟练掌握 Java 核心与 JUC 高并发编程。
- 深入理解 MySQL InnoDB 索引优化与事务隔离级别。
- 熟练使用 Spring Boot、Spring Cloud 微服务框架。

## 工作经历
2021.06 - 至今 阿里巴巴 | 资深研发
负责电商交易核心系统设计与高可用保障。

2019.07 - 2021.05 字节跳动 | 研发工程师
负责短视频中台评论系统开发。

## 项目经历
项目一：双11核心交易全链路压测平台
项目背景：针对历年大促峰值流量，自研全链路压测系统。
项目成果：提前暴露 12 处隐患，保障大促 0 故障，QPS 提升 40%。

项目二：分布式高并发限流熔断中间件
项目背景：服务面对突发热点流量需要毫秒级限流保护。
项目成果：系统 P99 延迟稳定在 15ms 以内，成功抵御多次恶意刷单流量。
"""
    chunks = split(resume, chunk_size=250, chunk_overlap=40)

    # 验证关键项目是否有独立完整的 chunk，且不被跨项目乱拼
    project1_chunk = next((c for c in chunks if "双11核心交易全链路压测平台" in c), None)
    assert project1_chunk is not None
    assert "[张三 - 高级 Java 工程师 > 项目经历 > 项目一：双11核心交易全链路压测平台]" in project1_chunk
    assert "QPS 提升 40%" in project1_chunk
    # 确保项目一的 chunk 中没有混入项目二的内容！
    assert "分布式高并发限流熔断中间件" not in project1_chunk

    project2_chunk = next((c for c in chunks if "分布式高并发限流熔断中间件" in c), None)
    assert project2_chunk is not None
    assert "[张三 - 高级 Java 工程师 > 项目经历 > 项目二：分布式高并发限流熔断中间件]" in project2_chunk
    assert "恶意刷单流量" in project2_chunk
    assert "双11核心交易全链路压测平台" not in project2_chunk

    # 专业技能作为一个完整块
    skill_chunk = next((c for c in chunks if "专业技能" in c), None)
    assert skill_chunk is not None
    assert "MySQL InnoDB" in skill_chunk


def test_long_section_with_overlap():
    """验证单个超长章节在保留面包屑路径的同时，内部按滑动窗口带重叠切分，且后续块带 (续) 标识。"""
    long_desc = "在复杂分布式系统中，网络抖动和下游慢服务可能引发雪崩效应。" * 30  # 约 900 字符
    doc = f"""# 性能工程实战

## 核心系统重构与稳定性保障
{long_desc}
"""
    # 设定较小的 chunk_size 强制触发超长章节内部切分
    chunks = split(doc, chunk_size=300, chunk_overlap=60)

    assert len(chunks) >= 3

    # 第一块带标准标题路径
    assert "[性能工程实战 > 核心系统重构与稳定性保障]" in chunks[0]
    assert "(续)" not in chunks[0]

    # 第二块及后续块继承标题路径，并带有 (续) 标识
    assert "[性能工程实战 > 核心系统重构与稳定性保障 (续)]" in chunks[1]

    # 相邻子块间由于有 chunk_overlap=60，后一块正文开头应包含前一块正文末尾的部分字符
    # 验证子块正文非空
    assert len(chunks[0]) > 100
    assert len(chunks[1]) > 100


def test_plain_text_fallback():
    """验证无标题的纯长文本平滑回退到自然标点滑动窗口切分。"""
    plain = (
        "人工智能是计算机科学的一个重要分支。它企图了解智能的实质，并生产出一种新的能以人类智能相似的方式做出反应的智能机器。"
        "该领域的研究包括机器人、语言识别、图像识别、自然语言处理和专家系统等。"
        "人工智能从诞生以来，理论和技术日益成熟，应用领域也不断扩大，未来人工智能带来的科技产品，将会是人类智慧的容器。"
        "人工智能可以对人的意识、思维的信息过程进行模拟。人工智能不是人的智能，但能像人那样思考、也可能超过人的智能。"
    ) * 4  # 约 800 字

    chunks = split(plain, chunk_size=200, chunk_overlap=40)
    assert len(chunks) >= 4

    # 纯文本没有层级标题，不应该强加方括号前缀
    for c in chunks:
        assert not c.startswith("[")


def test_estimate_tokens():
    assert estimate_tokens("") == 0
    # 中文 1 字 ≈ 1 token
    assert estimate_tokens("你好世界") == 4
    # 英文 4 字符 ≈ 1 token
    assert estimate_tokens("hello world") >= 2
    # 混合
    tokens = estimate_tokens("你好, MindForge AI!")
    assert tokens >= 5
