"""BM25 倒排索引服务单元测试。"""

import pytest

from app.services.bm25_store import BM25Store, _tokenize_text


class TestTokenize:
    def test_empty_or_whitespace(self):
        assert _tokenize_text("") == []
        assert _tokenize_text("   \n\t  ") == []

    def test_mixed_chinese_english(self):
        tokens = _tokenize_text("Java 中的 ConcurrentHashMap 扩容与性能调优")
        # 英文转小写，中文结巴分词
        assert "concurrenthashmap" in tokens
        assert "扩容" in tokens or "性能" in tokens


class TestBM25Store:
    @pytest.mark.anyio
    async def test_empty_knowledge_base_returns_empty(self, monkeypatch):
        store = BM25Store()

        async def fake_get_by_kb(kb_ids):
            return []

        monkeypatch.setattr("app.services.vector_store.vector_store.get_by_knowledge_base", fake_get_by_kb)
        results = await store.query(knowledge_base_id=999, query="Spring Boot")
        assert results == []

    @pytest.mark.anyio
    async def test_keyword_matching_and_ranking(self, monkeypatch):
        store = BM25Store()

        chunks = [
            {
                "chunkId": "doc1-chunk0",
                "documentId": 1,
                "knowledgeBaseId": 10,
                "chunkIndex": 0,
                "content": "Spring Boot 3 自动配置原理剖析，@EnableAutoConfiguration 的实现机制。",
            },
            {
                "chunkId": "doc2-chunk0",
                "documentId": 2,
                "knowledgeBaseId": 10,
                "chunkIndex": 0,
                "content": "深入理解 ConcurrentHashMap 的 sizeCtl 控制与多线程扩容机制。",
            },
            {
                "chunkId": "doc3-chunk0",
                "documentId": 3,
                "knowledgeBaseId": 10,
                "chunkIndex": 0,
                "content": "MySQL InnoDB 存储引擎的 MVCC 多版本并发控制与 Undo Log 链条。",
            },
        ]

        async def fake_get(kb_ids):
            return chunks

        monkeypatch.setattr("app.services.vector_store.vector_store.get_by_knowledge_base", fake_get)

        # 1. 搜专有名词 ConcurrentHashMap
        results = await store.query(knowledge_base_id=10, query="ConcurrentHashMap 扩容", top_k=5)
        assert len(results) > 0
        assert results[0]["chunkId"] == "doc2-chunk0"
        assert results[0]["score"] == 1.0  # 最高分归一化为 1.0
        assert results[0]["bm25Score"] > 0

        # 2. 搜 Spring Boot
        results_spring = await store.query(knowledge_base_id=10, query="Spring Boot 自动装配", top_k=5)
        assert len(results_spring) > 0
        assert results_spring[0]["chunkId"] == "doc1-chunk0"

        # 3. 搜完全无关的词
        results_none = await store.query(knowledge_base_id=10, query="量子力学黑洞视界", top_k=5)
        assert len(results_none) == 0

    @pytest.mark.anyio
    async def test_cache_and_invalidation(self, monkeypatch):
        store = BM25Store()

        call_count = 0

        async def fake_get(kb_ids):
            nonlocal call_count
            call_count += 1
            return [
                {
                    "chunkId": "doc1-chunk0",
                    "documentId": 1,
                    "knowledgeBaseId": 10,
                    "chunkIndex": 0,
                    "content": "Redis 分布式锁看门狗机制",
                }
            ]

        monkeypatch.setattr("app.services.vector_store.vector_store.get_by_knowledge_base", fake_get)

        # 第一次请求：构建索引
        await store.query(knowledge_base_id=10, query="Redis")
        assert call_count == 1

        # 第二次请求：命中缓存，不应再查底座
        await store.query(knowledge_base_id=10, query="看门狗")
        assert call_count == 1

        # 失效指定知识库缓存
        store.invalidate(kb_id=10)
        await store.query(knowledge_base_id=10, query="Redis")
        assert call_count == 2
