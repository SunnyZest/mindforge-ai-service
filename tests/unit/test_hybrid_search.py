"""混合检索（向量 + BM25 双路召回 + RRF / Rerank 融合）单元测试。"""

import pytest

from app.services import ai_config, ai_usage, rag
from app.services.rag import reciprocal_rank_fusion
from app.services.rerank import RerankCallError


class TestRRF:
    def test_rrf_scoring_and_ranking(self):
        # 模拟场景：
        # 片段 A：向量排第 1，BM25 排第 2
        # 片段 B：只有向量排第 2
        # 片段 C：只有 BM25 排第 1（专有名词精确命中）
        vector_results = [
            {"chunkId": "A", "content": "内容 A", "score": 0.95},
            {"chunkId": "B", "content": "内容 B", "score": 0.85},
        ]
        bm25_results = [
            {"chunkId": "C", "content": "内容 C", "score": 1.0},
            {"chunkId": "A", "content": "内容 A", "score": 0.7},
        ]

        fused = reciprocal_rank_fusion(vector_results, bm25_results, top_k=3, rrf_k=60)

        # 片段 A 被两路共同召回，得分显著最高，必须排第一
        assert fused[0]["chunkId"] == "A"
        # 结果应包含三条去重后的内容
        assert [f["chunkId"] for f in fused] == ["A", "C", "B"]
        assert all("rrfScore" in f for f in fused)
        assert fused[0]["score"] > fused[1]["score"] >= fused[2]["score"]

    def test_rrf_empty_inputs(self):
        assert reciprocal_rank_fusion([], [], top_k=5) == []
        assert len(reciprocal_rank_fusion([{"chunkId": "A"}], [], top_k=5)) == 1


@pytest.fixture()
def clean_state(monkeypatch):
    monkeypatch.setattr(ai_config, "_cache", {})
    monkeypatch.setattr(ai_config, "_last_error", None)
    yield


@pytest.mark.anyio
async def test_hybrid_search_boosts_exact_keyword(monkeypatch):
    """测试经典翻车场景：
    向量模型把通用概念排在前面（漏掉或低估特定专有名词），
    BM25 精确命中关键词，RRF 融合后将专有名词精准提升至前列。
    """
    # 假向量检索：认为通用集合更相似
    async def fake_embed(text, *, scene):
        return [0.1] * 4

    async def fake_vector_query(**kwargs):
        return [
            {"chunkId": "doc-generic", "content": "Java 集合框架总览与 List 接口介绍", "score": 0.92},
            {"chunkId": "doc-specific", "content": "ConcurrentHashMap 扩容与 CAS 机制", "score": 0.65},
        ]

    # BM25 检索：专有名词排第一
    async def fake_bm25_query(**kwargs):
        return [
            {"chunkId": "doc-specific", "content": "ConcurrentHashMap 扩容与 CAS 机制", "score": 1.0, "bm25Score": 12.5},
        ]

    monkeypatch.setattr(rag.embedding_service, "embed_one", fake_embed)
    monkeypatch.setattr(rag.vector_store, "query", fake_vector_query)
    monkeypatch.setattr(rag.bm25_store, "query", fake_bm25_query)

    # 1. 纯向量检索（关闭混合检索）
    vec_only, _ = await rag.search(
        knowledge_base_id="1", query="ConcurrentHashMap", top_k=2, enable_hybrid=False
    )
    assert vec_only[0]["chunkId"] == "doc-generic"  # 纯向量模式下，通用集合排在第一（不理想）

    # 2. 混合检索（开启双路召回 + RRF 融合）
    hybrid_res, reranked = await rag.search(
        knowledge_base_id="1", query="ConcurrentHashMap", top_k=2, enable_hybrid=True, enable_rerank=False
    )
    assert reranked is False
    # RRF 融合后，BM25 强力命中使得 doc-specific 跃升为第一名！
    assert hybrid_res[0]["chunkId"] == "doc-specific"


@pytest.mark.anyio
async def test_hybrid_search_with_rerank_cross_encoder(monkeypatch):
    """当开启 Rerank 时，向量路与 BM25 路候选合并为候选集，由重排模型重新打分。"""
    async def fake_embed(text, *, scene):
        return [0.1] * 4

    async def fake_vector_query(**kwargs):
        return [
            {"chunkId": "v1", "content": "向量候选 1", "score": 0.9},
        ]

    async def fake_bm25_query(**kwargs):
        return [
            {"chunkId": "b1", "content": "BM25 候选 1", "score": 1.0},
        ]

    # 模拟重排模型把 b1 打最高分
    async def fake_rerank(query, documents, top_n=None):
        return [(1, 0.98), (0, 0.42)]  # 索引 1 (b1) 分数 0.98，索引 0 (v1) 分数 0.42

    monkeypatch.setattr(rag.embedding_service, "embed_one", fake_embed)
    monkeypatch.setattr(rag.vector_store, "query", fake_vector_query)
    monkeypatch.setattr(rag.bm25_store, "query", fake_bm25_query)
    monkeypatch.setattr(rag.rerank_service, "rerank", fake_rerank)
    monkeypatch.setattr(rag.rerank_service, "configured", lambda: True)

    results, reranked = await rag.search(
        knowledge_base_id="1", query="问题", top_k=2, enable_rerank=True, enable_hybrid=True
    )
    assert reranked is True
    assert results[0]["chunkId"] == "b1"
    assert results[0]["score"] == 0.98
    assert results[1]["chunkId"] == "v1"
    assert results[1]["score"] == 0.42
