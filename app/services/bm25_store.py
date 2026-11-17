"""BM25 倒排索引服务 —— 稀疏关键词精确检索。

【为什么需要 BM25】
  1. 密集向量检索（Embedding）擅长语义联想与同义词（如「高并发」↔「多线程」），
     但对精确专有名词、类名、方法名、框架版本号不敏感（如「ConcurrentHashMap」、「Spring Boot 3.2.1」）。
  2. BM25 作为经典稀疏检索算法，能精确命中词面，计算词频（TF）与逆文档频率（IDF）。
  3. 双路召回：向量路（语义）+ BM25 路（词面）并发召回，再通过 RRF（倒数排名融合）或 Rerank 模型精排，
     彻底解决专有名词搜不到、版本号混淆等 RAG 落地痛点。

【架构设计与工业级优化】
  - 文本清洗与分词：基于结巴分词（jieba）进行细粒度搜索引擎分词，过滤无意义纯标点符号，
    保留诸如 C++、C#、Vue.js、Spring Boot 3.2 等技术专有名词；
  - 对齐 Lucene 平滑 IDF 公式：原生 rank-bm25 在词频高或小样本时 IDF 会计算出负数，
    通过 LuceneBM25 平滑公式 IDF = ln(1.0 + (N - n + 0.5) / (n + 0.5)) 确保词权恒非负且未命中严格为 0；
  - 多租户与缓存自愈：按 knowledge_base_id 维护隔离内存索引，自动监听 vector_store 增删事件联动失效；
  - 线程池异步构建：切词计算在线程池（asyncio.to_thread）中执行，避免阻塞主事件循环。
"""

import asyncio
import logging
import math
from typing import Any

import jieba
from rank_bm25 import BM25Okapi

from app.services.vector_store import vector_store

logger = logging.getLogger(__name__)

# 过滤纯标点符号集合（避免标点干扰 BM25 词频统计，但保留包含英文/数字的混合专有词）
_PUNCTUATION_CHARS = set("，。！？；：、“”‘’（）《》【】…—,.;:!?\"'()[]<>{}/\\|~`@#$%^&* \t\r\n")


def _tokenize_text(text: str) -> list[str]:
    """文本切词：转小写，结巴细粒度切词，过滤纯空白与纯标点符号。"""
    if not text:
        return []
    tokens: list[str] = []
    for w in jieba.lcut_for_search(text.lower()):
        w_clean = w.strip()
        if w_clean and not all(c in _PUNCTUATION_CHARS for c in w_clean):
            tokens.append(w_clean)
    return tokens


class LuceneBM25(BM25Okapi):
    """对齐 Apache Lucene / Elasticsearch 的平滑 BM25 实现。

    解决经典 Okapi BM25 在高词频或小语料下 IDF 出现负数的缺陷：
    IDF = ln(1.0 + (corpus_size - doc_freq + 0.5) / (doc_freq + 0.5))
    确保 IDF 恒 >= 0，且文档未命中任一检索词时得分严格等于 0.0。
    """

    def _calc_idf(self, nd: dict[str, int]) -> None:
        for word, freq in nd.items():
            self.idf[word] = math.log(1.0 + (self.corpus_size - freq + 0.5) / (freq + 0.5))


class BM25Store:
    """BM25 稀疏检索索引库。"""

    def __init__(self) -> None:
        # key: tuple[int, ...] 已排序的 kb_ids；value: (LuceneBM25, list[chunk_dict])
        self._cache: dict[tuple[int, ...], tuple[LuceneBM25 | None, list[dict[str, Any]]]] = {}
        self._lock = asyncio.Lock()

        # 订阅向量库变更事件，数据更新时自动失效缓存
        vector_store.subscribe_change(self.invalidate)

    def invalidate(self, kb_id: int | str | None = None) -> None:
        """失效缓存。若指定 kb_id，清除包含该 kb_id 的缓存；否则全量清空。"""
        if kb_id is None:
            self._cache.clear()
            logger.info("BM25 索引缓存已全量清空")
            return

        try:
            target_id = int(str(kb_id).strip())
        except (ValueError, TypeError):
            target_id = None

        if target_id is None:
            self._cache.clear()
            return

        keys_to_del = [key for key in self._cache if target_id in key]
        for key in keys_to_del:
            self._cache.pop(key, None)
        if keys_to_del:
            logger.info("BM25 索引缓存已失效：kb=%s（清理 %d 个缓存条目）", target_id, len(keys_to_del))

    async def get_or_build_index(
        self,
        kb_ids: list[int],
    ) -> tuple[LuceneBM25 | None, list[dict[str, Any]]]:
        """获取或构建指定知识库的 BM25 索引。"""
        cache_key = tuple(sorted(kb_ids))
        if cache_key in self._cache:
            return self._cache[cache_key]

        async with self._lock:
            # 双重检查
            if cache_key in self._cache:
                return self._cache[cache_key]

            chunks = await vector_store.get_by_knowledge_base(kb_ids)
            if not chunks:
                self._cache[cache_key] = (None, [])
                return None, []

            def _build() -> LuceneBM25:
                corpus = [_tokenize_text(c.get("content") or "") for c in chunks]
                return LuceneBM25(corpus)

            bm25 = await asyncio.to_thread(_build)
            self._cache[cache_key] = (bm25, chunks)
            logger.info("BM25 索引构建完成：kb=%s，共 %d 个分块", kb_ids, len(chunks))
            return bm25, chunks

    async def query(
        self,
        *,
        knowledge_base_id: int | str | list[int | str],
        query: str,
        top_k: int = 15,
    ) -> list[dict[str, Any]]:
        """在指定知识库中执行 BM25 关键词精确检索。

        Args:
            knowledge_base_id: 知识库 ID（单库或多库）
            query: 查询字符串
            top_k: 期望返回条数

        Returns:
            [{chunkId, documentId, knowledgeBaseId, chunkIndex, content, score, bm25Score}, ...]
            score 归一化为 0~1 的浮点数，按相关度降序排列
        """
        if not query or not query.strip():
            return []

        kb_ids = vector_store._require_kb_ids(knowledge_base_id)
        query_tokens = _tokenize_text(query.strip())
        if not query_tokens:
            return []

        bm25, chunks = await self.get_or_build_index(kb_ids)
        if bm25 is None or not chunks:
            return []

        def _calc_scores() -> list[tuple[int, float]]:
            scores = bm25.get_scores(query_tokens)
            # 过滤没有关键词命中的条目 (score <= 0)
            positive_indices = [(i, float(s)) for i, s in enumerate(scores) if s > 0.0]
            positive_indices.sort(key=lambda x: x[1], reverse=True)
            return positive_indices[:top_k]

        ranked = await asyncio.to_thread(_calc_scores)
        if not ranked:
            return []

        max_score = ranked[0][1] if ranked else 1.0
        results = []
        for idx, raw_score in ranked:
            chunk = chunks[idx]
            # 归一化分数至 0~1 区间
            norm_score = round(raw_score / max_score, 6) if max_score > 0 else 0.0
            results.append({
                "chunkId": chunk["chunkId"],
                "documentId": chunk["documentId"],
                "knowledgeBaseId": chunk["knowledgeBaseId"],
                "chunkIndex": chunk["chunkIndex"],
                "content": chunk["content"],
                "score": norm_score,
                "bm25Score": round(raw_score, 6),
            })

        logger.info("BM25 检索完成：kb=%s，命中 %d 条（最高 BM25 得分: %.4f）",
                    kb_ids, len(results), max_score)
        return results


# 模块级单例
bm25_store = BM25Store()
