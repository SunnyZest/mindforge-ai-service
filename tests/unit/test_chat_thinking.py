"""用户端「深度思考」开关的透传测试。

开关只影响对话（同步/流式 + Agent），默认必须关闭；
抽取类接口不走这个字段，避免用户误开导致解析翻倍耗时。
"""

from unittest.mock import AsyncMock, patch

import pytest

from app.api.internal import RagChatRequest
from app.services import chat


def test_rag_chat_request_defaults_thinking_off():
    req = RagChatRequest(userId="1", query="你好")
    assert req.enableThinking is False
    assert RagChatRequest(userId="1", query="你好", enableThinking=True).enableThinking is True


@pytest.mark.anyio
async def test_chat_forwards_enable_thinking():
    with patch("app.services.chat._retrieve", new_callable=AsyncMock) as mock_retrieve, \
         patch("app.services.chat.llm_service.chat", new_callable=AsyncMock) as mock_llm:
        mock_retrieve.return_value = []
        mock_llm.return_value = "回答"

        await chat.chat(knowledge_base_id="kb", query="复杂问题", enable_thinking=True)

        assert mock_llm.await_args.kwargs["enable_thinking"] is True


@pytest.mark.anyio
async def test_chat_stream_forwards_enable_thinking():
    captured: dict = {}

    async def fake_stream(*args, **kwargs):
        captured.update(kwargs)
        yield "回答"

    with patch("app.services.chat._retrieve", new_callable=AsyncMock) as mock_retrieve, \
         patch("app.services.chat.llm_service.chat_stream", side_effect=fake_stream):
        mock_retrieve.return_value = []
        async for _ in chat.chat_stream(
            knowledge_base_id="kb", query="复杂问题", enable_thinking=True
        ):
            pass

    assert captured["enable_thinking"] is True