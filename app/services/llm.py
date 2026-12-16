"""DashScope 对话模型封装。

和 embedding.py 一样，用 openai SDK 调 DashScope 的 OpenAI 兼容接口。
"""

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from typing import Any

from openai import AsyncOpenAI

from app.config import settings
from app.services import ai_config, ai_usage

logger = logging.getLogger(__name__)

# 对话生成比嵌入慢得多（要等模型逐 token 生成），超时给宽一点。
# ⚠️ 这是【客户端默认值】。抽取任务要吐几千 token，得单独传更长的超时
#    （见 settings.extract_timeout_seconds）—— 120 秒对详细简历是不够的。
_TIMEOUT_SECONDS = 120.0


# 没配 key 时用它占位 —— 理由同 embedding.py：
# 模块级单例在 import 时构造，直接传空 key 会让整个服务起不来。
_KEY_NOT_CONFIGURED = "NOT_CONFIGURED"


class LlmCallError(RuntimeError):
    """调用大模型失败（网络、鉴权、限流、返回空结果等）。

    单独定义而不是直接抛 RuntimeError，是为了让上层能**区分**这件事：
    调用模型失败是「上游依赖不可用」（该返回 502），
    而 RuntimeError 还可能是本服务自己的代码 bug（该返回 500）。
    两者混在一起的话，运维看到 500 会去查自己的代码，方向就错了。

    继承 RuntimeError 是兼容考虑 —— 已有的 `except RuntimeError` 照样能接住。
    """


class LlmService:
    """对话模型。"""

    def __init__(self) -> None:
        # ⚠️ 懒建 client —— api_key / base_url / 模型名都可能来自管理端配置，
        #    而那份配置每 60 秒会刷新一次（见 app/services/ai_config.py）。
        #    在 __init__ 里固化下来，改了配置就得重启服务。
        self._openai: AsyncOpenAI | None = None
        self._openai_key: tuple[str, str] | None = None

    def _client(self) -> AsyncOpenAI:
        """按【当前】配置拿 client；配置变了就重建。

        ⚠️ 重建而不是改属性：连接池是绑在 base_url 上的，
           改属性不会让已有连接换目标。
        """
        config = ai_config.get(ai_config.SCENE_CHAT)
        key = (config.api_key, config.base_url)
        if self._openai is None or self._openai_key != key:
            self._openai = AsyncOpenAI(
                api_key=config.api_key or _KEY_NOT_CONFIGURED,
                base_url=config.base_url,
                timeout=_TIMEOUT_SECONDS,
                # ⚠️ 显式配，不吃 SDK 默认值（默认 2）——
                #    重试次数直接决定「最坏耗时 = 超时 × (1+重试)」，
                #    而 Java 侧的读超时是按这个最坏耗时定的（见 config.py 里的说明）。
                max_retries=settings.llm_max_retries,
            )
            self._openai_key = key
        return self._openai

    @staticmethod
    def _ensure_configured() -> None:
        if not ai_config.get(ai_config.SCENE_CHAT).api_key:
            raise LlmCallError(
                "没有可用的对话模型 API Key。请检查两处："
                "① 管理端「AI 模型配置」里有没有配 CHAT 场景；"
                "② 项目根目录 .env 里的 DASHSCOPE_API_KEY"
                "（本项目用 DashScope 的 OpenAI 兼容接口，配的是 DASHSCOPE_API_KEY，"
                "不是 OPENAI_API_KEY）"
            )

    @staticmethod
    def _resolve(
        config: "ai_config.ModelConfig",
        temperature: float | None,
        max_tokens: int | None,
    ) -> tuple[float, int]:
        """把「调用方显式传的」和「配置里的默认值」合成最终参数。

        ⚠️ 三级回退：调用方入参 > 生效配置 > 代码里的默认值。
           配置来自管理端时 temperature/max_tokens 可能是空的，所以最后一级不能省。
        """
        final_temperature = (
            temperature
            if temperature is not None
            else (config.temperature if config.temperature is not None else settings.chat_temperature)
        )
        final_max_tokens = max_tokens or config.max_tokens or settings.chat_max_tokens
        return final_temperature, final_max_tokens

    @staticmethod
    def _total_timeout(timeout: float | None) -> float:
        """含重试的总墙钟预算：必须早于 Java 的 660s 读超时返回。"""
        per_attempt = float(timeout) if timeout is not None else _TIMEOUT_SECONDS
        worst = per_attempt * (1 + settings.llm_max_retries)
        return min(worst, float(settings.llm_total_timeout_seconds))

    async def chat(
        self,
        messages: list[dict],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout: float | None = None,
        scene: str = ai_usage.SCENE_UNKNOWN,
        user_id: str | int | None = None,
        enable_thinking: bool | None = None,
    ) -> str:
        """一次对话，返回完整回答。

        Args:
            messages: OpenAI 格式的消息列表 [{role, content}, ...]
            temperature: 温度。**问答场景应该调低** —— 默认 0.3，
                越低越不容易编造，但太死板。不要用默认的 1.0。
            max_tokens: 回答长度上限
            timeout: 本次调用的超时（秒）。不传用客户端默认的 120 秒。
                ⚠️ **抽取类任务必须传更长的值** —— 输出量大，生成时间远超对话。
                ⚠️ 而且它必须【小于】调用方（Java）的读超时，否则本服务
                报出来的错误根本没机会传回去，对方只会看到「连接断了」。
            scene: 业务场景（{@code ai_usage.SCENE_*}），只用于 AI 使用量统计。
            user_id: 触发用户，只用于 AI 使用量统计。
            enable_thinking: 是否让模型先「思考」再输出。
                None（默认）= 不干预，跟随模型自身的默认行为。
                ⚠️ **抽取类场景要显式传 False**，理由见 config.py 的
                extract_enable_thinking —— 实测 qwen3 系列默认开思考，
                简历解析 8600 个 completion token 里有 6300 个是思考过程，
                耗时 164 秒；关掉后同样一份简历 2301 token、41 秒，
                抽出来的字段一个没少。

        Raises:
            LlmCallError: 调用失败
        """
        if not messages:
            raise ValueError("messages 不能为空")

        self._ensure_configured()

        config = ai_config.get(ai_config.SCENE_CHAT)
        final_temperature, final_max_tokens = self._resolve(config, temperature, max_tokens)
        started = time.monotonic()

        budget = self._total_timeout(timeout)
        try:
            resp = await asyncio.wait_for(
                self._client().chat.completions.create(
                    model=config.model,
                    messages=messages,
                    temperature=final_temperature,
                    max_tokens=final_max_tokens,
                    timeout=timeout,
                    extra_body=_thinking_body(enable_thinking),
                ),
                timeout=budget,
            )
        except TimeoutError as exc:
            _report(scene, user_id, config, started, status=ai_usage.FAILED,
                    error=f"超过总耗时上限 {budget:.0f}s")
            raise LlmCallError(
                f"对话模型生成超时（总耗时超过 {budget:.0f} 秒上限）"
            ) from exc
        except Exception as exc:                     # noqa: BLE001
            _report(scene, user_id, config, started, status=ai_usage.FAILED,
                    error=f"{type(exc).__name__}: {exc}")
            raise LlmCallError(
                f"对话模型调用失败：{type(exc).__name__}: {exc}"
            ) from exc

        if not resp.choices:
            _report(scene, user_id, config, started, status=ai_usage.FAILED,
                    error="模型返回了空结果")
            raise LlmCallError("对话模型返回了空结果")

        answer = (resp.choices[0].message.content or "").strip()

        if resp.usage:
            logger.info("对话完成：prompt=%d tokens, completion=%d tokens",
                        resp.usage.prompt_tokens or 0,
                        resp.usage.completion_tokens or 0)

        _report(scene, user_id, config, started, usage=resp.usage)
        return answer

    async def chat_stream(
        self,
        messages: list[dict],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout: float | None = None,
        scene: str = ai_usage.SCENE_UNKNOWN,
        user_id: str | int | None = None,
        enable_thinking: bool | None = None,
    ) -> AsyncIterator[str]:
        """流式对话 —— 逐段吐出增量文本。

        ⚠️ 和 chat() 的区别：这里只吐【增量文本】，不吐完整回答、不吐 usage。
        调用方要自己把增量拼起来（比如 chat.py 靠完整回答判断 hasAnswer）。

        ⚠️ 生成器里抛异常时，HTTP 响应头【已经发出去了】——
        调用方没法再改状态码，只能把错误当成流里的一个事件发出去。
        见 internal.py 的 /rag/chat/stream。

        Args:
            messages: OpenAI 格式的消息列表
            temperature: 温度，默认用 settings.chat_temperature
            max_tokens: 回答长度上限
            timeout: 本次调用的超时（秒）

        Yields:
            文本增量（可能为空串以外的任意片段，不保证按句/按词切）

        Raises:
            LlmCallError: 调用失败，或者流中途断了
        """
        if not messages:
            raise ValueError("messages 不能为空")

        self._ensure_configured()

        config = ai_config.get(ai_config.SCENE_CHAT)
        final_temperature, final_max_tokens = self._resolve(config, temperature, max_tokens)
        started = time.monotonic()

        stream = await self._open_stream(config, messages, final_temperature, final_max_tokens,
                                         timeout, scene, user_id, started, enable_thinking)

        usage = None
        try:
            async for chunk in stream:
                # 流式的 usage 只在最后一个 chunk 上（要显式开 stream_options 才有）
                if getattr(chunk, "usage", None):
                    usage = chunk.usage
                # 有些 chunk 只带 usage、没有 choices（末尾那一个），要跳过
                if not chunk.choices:
                    continue
                text = chunk.choices[0].delta.content
                if text:
                    yield text
        except Exception as exc:                     # noqa: BLE001
            _report(scene, user_id, config, started, status=ai_usage.FAILED,
                    error=f"流式中断 {type(exc).__name__}: {exc}")
            # ⚠️ 中途断了 —— 前面已经吐出去的内容收不回来，
            #    调用方只能把这条错误追加到流末尾，让前端知道「后面没了」。
            raise LlmCallError(
                f"流式对话中断：{type(exc).__name__}: {exc}"
            ) from exc

        _report(scene, user_id, config, started, usage=usage)

    async def _open_stream(self, config: "ai_config.ModelConfig", messages: list[dict],
                           temperature: float, max_tokens: int, timeout: float | None,
                           scene: str, user_id: str | int | None,
                           started: float,
                           enable_thinking: bool | None = None) -> AsyncIterator[object]:
        """建流。

        ⚠️ 先带 {@code stream_options} 试一次 —— 它能让我们拿到流式的 token 用量，
           但那是 OpenAI 协议的扩展，不是每个提供方都认。
           不认就退回去不带重试：**记账是附加功能，不能因为它把流式对话搞挂**。
        """

        async def create(include_usage: bool):
            extra = {"stream_options": {"include_usage": True}} if include_usage else {}
            return await self._client().chat.completions.create(
                model=config.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout,
                stream=True,
                extra_body=_thinking_body(enable_thinking),
                **extra,
            )

        try:
            return await create(True)
        except Exception as exc:                     # noqa: BLE001
            if "stream_options" not in str(exc):
                _report(scene, user_id, config, started, status=ai_usage.FAILED,
                        error=f"{type(exc).__name__}: {exc}")
                raise LlmCallError(
                    f"对话模型调用失败：{type(exc).__name__}: {exc}"
                ) from exc
            logger.warning("这个模型不支持 stream_options，本次流式拿不到 token 用量：%s", exc)

        try:
            return await create(False)
        except Exception as exc:                     # noqa: BLE001
            _report(scene, user_id, config, started, status=ai_usage.FAILED,
                    error=f"{type(exc).__name__}: {exc}")
            raise LlmCallError(
                f"对话模型调用失败：{type(exc).__name__}: {exc}"
            ) from exc

    async def chat_with_tools(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        tool_choice: str = "auto",
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout: float | None = None,
        scene: str = ai_usage.SCENE_RAG_CHAT,
        user_id: str | int | None = None,
        enable_thinking: bool | None = False,
    ) -> dict:
        """支持 Function Calling（Tool Use）的单轮决策对话。

        Returns:
            {
              "content": str,
              "tool_calls": [
                  {"id": "...", "type": "function", "function": {"name": "...", "arguments": "{...}"}},
                  ...
              ]
            }
        """
        if not messages:
            raise ValueError("messages 不能为空")

        self._ensure_configured()

        config = ai_config.get(ai_config.SCENE_CHAT)
        final_temperature, final_max_tokens = self._resolve(config, temperature, max_tokens)
        started = time.monotonic()

        kwargs: dict = {
            "model": config.model,
            "messages": messages,
            "temperature": final_temperature,
            "max_tokens": final_max_tokens,
            "timeout": timeout,
            "extra_body": _thinking_body(enable_thinking),
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice

        budget = self._total_timeout(timeout)
        try:
            resp = await asyncio.wait_for(
                self._client().chat.completions.create(**kwargs),
                timeout=budget,
            )
        except TimeoutError as exc:
            _report(scene, user_id, config, started, status=ai_usage.FAILED,
                    error=f"超过总耗时上限 {budget:.0f}s")
            raise LlmCallError(
                f"Agent 模型生成超时（总耗时超过 {budget:.0f} 秒上限）"
            ) from exc
        except Exception as exc:                     # noqa: BLE001
            _report(scene, user_id, config, started, status=ai_usage.FAILED,
                    error=f"{type(exc).__name__}: {exc}")
            raise LlmCallError(
                f"Agent 模型调用失败：{type(exc).__name__}: {exc}"
            ) from exc

        if not resp.choices:
            _report(scene, user_id, config, started, status=ai_usage.FAILED,
                    error="模型返回了空结果")
            raise LlmCallError("Agent 模型返回了空结果")

        msg = resp.choices[0].message
        content = (msg.content or "").strip()
        normalized_calls: list[dict] = []
        for tc in (msg.tool_calls or []):
            fn = getattr(tc, "function", None)
            if fn is None:
                continue
            normalized_calls.append({
                "id": getattr(tc, "id", "") or "",
                "type": "function",
                "function": {
                    "name": getattr(fn, "name", "") or "",
                    "arguments": getattr(fn, "arguments", "") or "{}",
                },
            })

        _report(scene, user_id, config, started, usage=resp.usage)
        return {"content": content, "tool_calls": normalized_calls}

    async def chat_with_tools_stream(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        tool_choice: str = "auto",
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout: float | None = None,
        scene: str = ai_usage.SCENE_RAG_CHAT,
        user_id: str | int | None = None,
        enable_thinking: bool | None = False,
    ) -> AsyncIterator[dict[str, Any]]:
        """流式 Function Calling 决策与生成。

        与 `chat_with_tools` 的区别：当模型决定直接回答（含工具循环结束后的最终总结轮）时，
        每收到一个内容 token 就立刻产出 `{"type": "delta", "text": ...}`，首字响应快 2~4 秒；
        若本轮产出的是工具调用，则按 `tool_calls[index]` 增量拼接，流结束时统一产出
        `{"type": "finish", "content": str, "tool_calls": [...]}`。
        """
        if not messages:
            raise ValueError("messages 不能为空")

        self._ensure_configured()

        config = ai_config.get(ai_config.SCENE_CHAT)
        final_temperature, final_max_tokens = self._resolve(config, temperature, max_tokens)
        started = time.monotonic()

        base_kwargs: dict[str, Any] = {
            "model": config.model,
            "messages": messages,
            "temperature": final_temperature,
            "max_tokens": final_max_tokens,
            "timeout": timeout,
            "extra_body": _thinking_body(enable_thinking),
            "stream": True,
        }
        if tools:
            base_kwargs["tools"] = tools
            base_kwargs["tool_choice"] = tool_choice

        async def _create(include_usage: bool):
            kwargs = dict(base_kwargs)
            if include_usage:
                kwargs["stream_options"] = {"include_usage": True}
            return await self._client().chat.completions.create(**kwargs)

        try:
            stream = await _create(True)
        except Exception as exc:                     # noqa: BLE001
            if "stream_options" not in str(exc):
                _report(scene, user_id, config, started, status=ai_usage.FAILED,
                        error=f"{type(exc).__name__}: {exc}")
                raise LlmCallError(
                    f"Agent 流式模型调用失败：{type(exc).__name__}: {exc}"
                ) from exc
            logger.warning("当前模型不支持 stream_options，Agent 流式本轮拿不到 token 用量：%s", exc)
            try:
                stream = await _create(False)
            except Exception as retry_exc:           # noqa: BLE001
                _report(scene, user_id, config, started, status=ai_usage.FAILED,
                        error=f"{type(retry_exc).__name__}: {retry_exc}")
                raise LlmCallError(
                    f"Agent 流式模型调用失败：{type(retry_exc).__name__}: {retry_exc}"
                ) from retry_exc

        usage = None
        content_parts: list[str] = []
        tool_calls_by_index: dict[int, dict[str, str]] = {}

        try:
            async for chunk in stream:
                if getattr(chunk, "usage", None):
                    usage = chunk.usage
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                text = getattr(delta, "content", None)
                if text:
                    content_parts.append(text)
                    yield {"type": "delta", "text": text}
                for tc in (getattr(delta, "tool_calls", None) or []):
                    idx = int(getattr(tc, "index", 0) or 0)
                    entry = tool_calls_by_index.setdefault(
                        idx, {"id": "", "name": "", "arguments": ""}
                    )
                    tc_id = getattr(tc, "id", None)
                    if tc_id:
                        entry["id"] = str(tc_id)
                    fn = getattr(tc, "function", None)
                    if fn is not None:
                        fn_name = getattr(fn, "name", None)
                        if fn_name:
                            entry["name"] += str(fn_name)
                        fn_args = getattr(fn, "arguments", None)
                        if fn_args:
                            entry["arguments"] += str(fn_args)
        except Exception as exc:                     # noqa: BLE001
            _report(scene, user_id, config, started, status=ai_usage.FAILED,
                    error=f"Agent 流式中断 {type(exc).__name__}: {exc}")
            raise LlmCallError(
                f"Agent 流式对话中断：{type(exc).__name__}: {exc}"
            ) from exc

        normalized_calls: list[dict[str, Any]] = []
        for idx in sorted(tool_calls_by_index):
            entry = tool_calls_by_index[idx]
            if not entry["name"] and not entry["arguments"]:
                continue
            normalized_calls.append({
                "id": entry["id"],
                "type": "function",
                "function": {
                    "name": entry["name"],
                    "arguments": entry["arguments"] or "{}",
                },
            })

        _report(scene, user_id, config, started, usage=usage)
        yield {
            "type": "finish",
            "content": "".join(content_parts).strip(),
            "tool_calls": normalized_calls,
        }

    async def aclose(self) -> None:
        # client 是懒建的，可能压根没建过
        if self._openai is not None:
            await self._openai.close()


def _thinking_body(enable_thinking: bool | None) -> dict | None:
    """把 enable_thinking 包成 OpenAI SDK 的 extra_body。

    ⚠️ 为什么走 extra_body 而不是给 create() 加参数：
       这是 DashScope（OpenAI 兼容模式）的扩展字段，不在 OpenAI 的
       chat.completions 契约里，SDK 没有对应的形参。
    ⚠️ 为什么 None 要返回 None 而不是空 dict：
       不干预就必须真的不传 —— 传了 enable_thinking=None 有些网关会当成
       字符串 "None" 或直接 400，而默认值应当由模型自己决定。
    """
    if enable_thinking is None:
        return None
    return {"enable_thinking": enable_thinking}


def _report(scene: str, user_id: str | int | None, config: "ai_config.ModelConfig",
            started: float, *, usage: object = None,
            status: str = ai_usage.SUCCESS, error: str | None = None) -> None:
    """记一次账。同步函数，内部异步发出去，不阻塞调用方。

    ⚠️ 它自己不会抛异常（见 ai_usage.record）—— 记账失败不能影响 AI 调用。
    """
    ai_usage.record(
        scene=scene,
        user_id=user_id,
        provider=config.provider,
        model=config.model,
        usage=usage,
        duration_ms=int((time.monotonic() - started) * 1000),
        status=status,
        error_message=error,
    )


# 模块级单例
llm_service = LlmService()