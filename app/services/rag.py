"""RAG 混合检索编排。

把「嵌入 query → 向量密集检索 + BM25 稀疏检索（双路并发） → （可选）重排序 / RRF 融合 → 组装结果」串起来。

【为什么是双路召回（Hybrid Search）】
  - 纯向量检索（Dense）：懂语义和同义词，但对专有名词、方法名、版本号（如 ConcurrentHashMap、Spring Boot 3.2）不敏感；
  - 纯 BM25 检索（Sparse）：词面精确匹配极强，但不懂语义关联与深层同义词；
  - 双路并发召回 + 融合：两路候选取并集，再由 RRF（倒数排名融合）或交叉编码器 Rerank 模型重新打分，
    兼顾语义理解与关键词精确命中，大幅消除长尾专业问答与冷门技术项的召回盲区。

⚠️ 权限边界
本模块【不判权限】—— 调用方（Java）已经在调过来之前完成了权限检查，
并把确认过的 userId / knowledgeBaseId 传进来。这是文档 §十七 的硬性要求：
「Python 不自行决定用户是否有权限访问资源」。
本模块只负责「在给定的知识库范围内检索」。
"""

import asyncio
import logging

from app.config import settings
from app.services import ai_usage
from app.services import rerank as rerank_service
from app.services.bm25_store import bm25_store
from app.services.embedding import embedding_service
from app.services.rerank import RerankCallError
from app.services.vector_store import vector_store

logger = logging.getLogger(__name__)

# 开启重排时向量召回的放大倍数：召回宽一点（近似近邻的排序不够准），
# 交给 rerank 精排后收窄到 topK。倍数不宜太大 —— 候选多了 rerank 慢、且长尾没用。
RERANK_RECALL_MULTIPLIER = 3

# 放大后的召回上限，防止 topK 传很大时 rerank 候选失控
RERANK_RECALL_CAP = 30


def reciprocal_rank_fusion(
    vector_results: list[dict],
    bm25_results: list[dict],
    top_k: int,
    rrf_k: int = 60,
    vector_weight: float = 1.0,
    bm25_weight: float = 1.0,
) -> list[dict]:
    """倒数排名融合算法（Reciprocal Rank Fusion, RRF）。

    公式：RRF_score(d) = Σ [ weight_m / (rrf_k + rank_m(d)) ]

    优势：
    - 无量纲融合：无需将向量 cosine 相似度与 BM25 无界得分做脆弱的分数映射；
    - 两路共识放大：被语义向量和关键词双路都召回的文档，得分显著跃升；
    - 极端关键词保真：单路极高排名的专有名词片段（如 BM25 第 1 名），能有效冲出重围。
    """
    scores: dict[str, float] = {}
    doc_map: dict[str, dict] = {}

    for rank, item in enumerate(vector_results, start=1):
        cid = item["chunkId"]
        doc_map[cid] = item
        scores[cid] = scores.get(cid, 0.0) + vector_weight * (1.0 / (rrf_k + rank))

    for rank, item in enumerate(bm25_results, start=1):
        cid = item["chunkId"]
        if cid not in doc_map:
            doc_map[cid] = item
        scores[cid] = scores.get(cid, 0.0) + bm25_weight * (1.0 / (rrf_k + rank))

    if not doc_map:
        return []

    # 按 RRF 得分降序排序
    sorted_items = sorted(doc_map.values(), key=lambda x: scores[x["chunkId"]], reverse=True)

    # 归一化展示分数到 0~1 区间，量纲统一为可读相似度
    max_possible_score = (vector_weight + bm25_weight) / (rrf_k + 1)
    results = []
    for item in sorted_items[:top_k]:
        raw_rrf = scores[item["chunkId"]]
        normalized_score = round(min(1.0, raw_rrf / max_possible_score), 6)
        results.append({
            **item,
            "score": normalized_score,
            "rrfScore": round(raw_rrf, 6),
        })
    return results


async def search(
    *,
    knowledge_base_id: int | str | list[int | str],
    query: str,
    top_k: int | None = None,
    min_score: float | None = None,
    enable_rerank: bool = False,
    enable_hybrid: bool = True,
) -> tuple[list[dict], bool]:
    """在指定知识库内做混合检索（语义向量 + BM25 双路召回 + RRF/Rerank 融合）。

    Args:
        knowledge_base_id: 知识库 id（支持单库或多库） —— **必传**，是数据隔离的安全边界
        query: 用户问题
        top_k: 返回条数上限，默认取配置
        min_score: 相似度下限（0~1），低于它的丢掉。None 表示不过滤
        enable_rerank: 是否用 rerank 模型精排。True 但未配置 RERANK 模型、
            或调用失败时，静默降级回 RRF 融合排序（reranked=False，不报错）
        enable_hybrid: 是否开启混合检索（默认 True）。False 时退回纯向量单路检索

    Returns:
        (results, reranked) 二元组。
        results: [{chunkId, documentId, knowledgeBaseId, chunkIndex, content, score}, ...]
                 按相关性从高到低。开启重排时 score 是 rerank 的相关性分数。
        reranked: 本次结果是否真的经过重排。

    Raises:
        ValueError: 参数不合法（query 为空 / knowledgeBaseId 缺失）
    """
    if not query or not query.strip():
        raise ValueError("查询内容不能为空")

    if knowledge_base_id is None or str(knowledge_base_id).strip() == "":
        raise ValueError("knowledgeBaseId 不能为空")

    k = top_k or settings.retrieval_top_k
    k = min(max(1, k), settings.max_retrieval_top_k)

    # 开重排时召回放大，多召回一些候选给 rerank 挑
    recall_k = k
    want_rerank = enable_rerank and rerank_service.configured()
    if want_rerank:
        recall_k = min(k * RERANK_RECALL_MULTIPLIER, RERANK_RECALL_CAP)

    # ---------- ① 双路并发召回 ----------
    query_clean = query.strip()
    query_vector = await embedding_service.embed_one(
        query_clean, scene=ai_usage.SCENE_EMBEDDING
    )

    vector_task = vector_store.query(
        knowledge_base_id=knowledge_base_id,
        query_embedding=query_vector,
        top_k=recall_k,
    )

    if enable_hybrid:
        bm25_task = bm25_store.query(
            knowledge_base_id=knowledge_base_id,
            query=query_clean,
            top_k=recall_k,
        )
        vector_results, bm25_results = await asyncio.gather(vector_task, bm25_task)
    else:
        vector_results = await vector_task
        bm25_results = []

    # 向量路 min_score 过滤
    if min_score is not None:
        before = len(vector_results)
        vector_results = [r for r in vector_results if (r.get("score") or 0) >= min_score]
        if len(vector_results) < before:
            logger.debug("按 min_score=%.2f 过滤掉 %d 条向量低分结果",
                         min_score, before - len(vector_results))

    # ---------- ② 融合排序（Rerank 或 RRF） ----------
    reranked = False

    if want_rerank:
        # 并集去重构建精排候选集
        merged_candidates: list[dict] = []
        seen_ids: set[str] = set()

        max_len = max(len(vector_results), len(bm25_results))
        for i in range(max_len):
            if i < len(vector_results):
                item = vector_results[i]
                cid = item["chunkId"]
                if cid not in seen_ids:
                    seen_ids.add(cid)
                    merged_candidates.append(item)
            if i < len(bm25_results):
                item = bm25_results[i]
                cid = item["chunkId"]
                if cid not in seen_ids:
                    seen_ids.add(cid)
                    merged_candidates.append(item)
            if len(merged_candidates) >= RERANK_RECALL_CAP:
                break

        if merged_candidates:
            try:
                ranked = await rerank_service.rerank(
                    query_clean,
                    [r.get("content") or "" for r in merged_candidates],
                    top_n=k,
                )
                results = [
                    {**merged_candidates[index], "score": score}
                    for index, score in ranked
                    if 0 <= index < len(merged_candidates)
                ]
                reranked = True
            except RerankCallError as exc:
                logger.warning("重排序失败，降级为 RRF 融合打分（reranked=False）：%s", exc)
                results = reciprocal_rank_fusion(vector_results, bm25_results, top_k=k)
        else:
            results = []
    else:
        # 未开启精排时，双路采用 RRF 融合打分；若未开混合检索则保持向量序
        if enable_hybrid and bm25_results:
            results = reciprocal_rank_fusion(vector_results, bm25_results, top_k=k)
        else:
            results = vector_results[:k]

    results = results[:k]

    logger.info("RAG 混合检索：kb=%s，topK=%d，向量命中 %d 条，BM25 命中 %d 条，最终返回 %d 条%s",
                knowledge_base_id, k, len(vector_results), len(bm25_results), len(results),
                "（已重排）" if reranked else ("（RRF 融合）" if (enable_hybrid and bm25_results) else ""))

    return results, reranked
