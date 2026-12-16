"""非流式模型调用的总墙钟上限。

背景：单次超时 × (1 + 重试) 不可靠 —— 2026-12-16 实测 JOBS_PARSE 单次跑了 726s，
超过 Java 660s 读超时，Java 先失败、Python 随后成功。这里钉住总预算兜底。
"""

import asyncio
import time

import pytest

from app.config import settings
from app.services import ai_config, ai_usage, llm


def _run(coro):
    return asyncio.run(coro)


class _SlowCompletions:
    async def create(self, **kwargs):
        await asyncio.sleep(2)
        raise AssertionError("不应该等到模型返回")


class _FakeClient:
    class chat:
        completions = _SlowCompletions()


def test_total_timeout_budget_rules(monkeypatch):
    monkeypatch.setattr(settings, "llm_max_retries", 1)
    monkeypatch.setattr(settings, "llm_total_timeout_seconds", 420)

    # 抽取：300 × 2 = 600，被总上限 420 截断
    assert llm.LlmService._total_timeout(300) == 420
    # 默认对话：120 × 2 = 240，低于总上限，保持原值
    assert llm.LlmService._total_timeout(None) == 240
    # 邀约：55 × 2 = 110
    assert llm.LlmService._total_timeout(55) == 110


def test_chat_stops_at_total_budget(monkeypatch):
    monkeypatch.setattr(settings, "llm_max_retries", 1)
    monkeypatch.setattr(settings, "llm_total_timeout_seconds", 0.05)
    monkeypatch.setattr(llm.llm_service, "_ensure_configured", lambda: None)
    monkeypatch.setattr(llm.llm_service, "_client", lambda: _FakeClient())
    monkeypatch.setattr(
        ai_config, "get",
        lambda scene: ai_config.ModelConfig(
            scene="CHAT", api_key="x", base_url="http://x", model="m",
            provider="dashscope", temperature=None, max_tokens=None,
        ),
    )
    monkeypatch.setattr(ai_usage, "record", lambda **kwargs: None)

    started = time.monotonic()
    with pytest.raises(llm.LlmCallError, match="总耗时超过"):
        _run(llm.llm_service.chat([{"role": "user", "content": "hi"}], timeout=0.04))

    elapsed = time.monotonic() - started
    assert elapsed < 1.0, f"应在总预算处立刻中止，实际耗时 {elapsed:.2f}s"