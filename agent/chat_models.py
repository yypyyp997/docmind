"""聊天模型适配层。

_QwenChatModel 调用 DashScope，_LocalChatModel 调用 Ollama 的 OpenAI 兼容接口。
两者都实现 BaseChatModel，共用重试、熔断和 usage 记录逻辑，由 make_llm() 按配置选择。
"""
import json

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

from config.settings import settings
from utils.circuit_breaker import get_chat_breaker
from utils.logger import get_logger
from utils.resilience import call_with_retry, is_transient_failure

logger = get_logger("agent.chat_models")

_http_client = None   # 本地 LLM 通道的 httpx.Client 进程级单例（None = 未创建，见 _LocalChatModel._client）

def _usage_metadata(usage) -> dict | None:
    """dashscope usage（GenerationUsage 或 dict）→ LangChain 标准 usage_metadata。

    字段缺失/非法/全零 → None（无用量可记，不造数据）。
    mock 场景的 usage 是 MagicMock，int() 会抛 TypeError → 同样归 None。
    """
    if not usage:
        return None

    def _get(obj, name):
        return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)

    try:
        input_tokens = int(_get(usage, "input_tokens") or 0)
        output_tokens = int(_get(usage, "output_tokens") or 0)
    except (TypeError, ValueError):
        return None
    if input_tokens <= 0 and output_tokens <= 0:
        return None
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }

class _QwenChatModel(BaseChatModel):
    """DashScope 多模态聊天实现。

    _generate 对瞬时失败做有限重试，_stream 不重试。两种形态都经过熔断器，
    usage 归一化后挂在消息上，流式只在收尾帧记录 usage。
    temperature 为 None 时不传给端点。
    """

    model_name: str = ""             # 构造时必传；make_llm 统一解析 settings 默认
    api_key: str = ""
    temperature: float | None = None  # 判定类调用锁 0；None = 端点默认（生成类不动）

    @property
    def _llm_type(self) -> str:
        return "dashscope-multimodal"

    def _convert(self, messages: list) -> str:
        """System(规则) + Human(内容) 拼接为单段提示词文本（多模态端点单 user 消息的载荷）。"""
        return "\n\n".join(str(m.content) for m in messages)

    def _payload(self, prompt: str, stream: bool) -> dict:
        """多模态端点请求载荷（阻塞/流式共用一份参数，差异只在 stream 分支）。

        enable_thinking=False：3.7/3.8 代默认开思考（实测轻问题多烧 ~25 倍输出
        token、首 token 延迟数秒），RAG 问答与查询理解都不需要——显式关闭
        （3.7-plus 官方文档称限制思考开，多模态端点实测可关，探针）。
        """
        payload = dict(
            model=self.model_name,
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            api_key=self.api_key,
            request_timeout=settings.LLM_TIMEOUT_SECONDS,
            enable_thinking=False,
        )
        if self.temperature is not None:
            # 判定类锁温透传：只在显式设置时携带，生成类载荷保持原样
            payload["temperature"] = self.temperature
        if stream:
            payload.update(stream=True, incremental_output=True)
        return payload

    @staticmethod
    def _resp_text(resp) -> str:
        """多模态端点响应 → 正文：choices[0].message.content 是 [{'text': ...}] 列表。

        思考关闭时 content 只含 text 块；思维链走 message.reasoning_content
        独立字段，不混进正文。
        """
        content = resp.output.choices[0].message.content
        if isinstance(content, list):
            return "".join(i.get("text", "") for i in content if isinstance(i, dict))
        return str(content or "")

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        """阻塞生成：调用 + 状态码校验一起作为重试单元（瞬时故障有限重试）。

        熔断接线：allow() 在重试循环之外——开启期的拒绝不进
        重试、不计失败（熔断器自己抛的信号不是供应商反馈）；重试期间每次
        瞬时失败经 on_retry 计数，打满后的最后一次在 except 补计
        （on_retry 只覆盖非末次尝试——两种路径合起来恰好每次失败计 1）。
        """
        import dashscope
        prompt = self._convert(messages)
        breaker = get_chat_breaker()
        breaker.allow()

        def _call() -> tuple[str, dict | None]:
            resp = dashscope.MultiModalConversation.call(**self._payload(prompt, stream=False))
            if resp.status_code != 200:
                raise RuntimeError(f"API {resp.code}: {resp.message}")
            return self._resp_text(resp).strip(), _usage_metadata(resp.usage)

        def _on_retry(attempt: int, exc: Exception) -> None:
            logger.warning("LLM 瞬时失败，第 %s 次重试: %s", attempt, exc)
            breaker.record_failure(exc)

        try:
            text, usage_md = call_with_retry(_call, on_retry=_on_retry)
        except Exception as e:
            if is_transient_failure(e):
                breaker.record_failure(e)
            raise
        breaker.record_success()
        return ChatResult(generations=[ChatGeneration(
            message=AIMessage(content=text, usage_metadata=usage_md))])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        """流式生成：逐段产出，不重试（断流重发 = 客户端收到重复 token）。

        熔断接线：allow() 前置——开启期 ask_stream 收到 error
        事件（秒级），不烧供应商；整流完整消费才算成功（中途断流按瞬时
        失败计数）。客户端主动断开（GeneratorExit）不算——那是调用方行为
        不是供应商健康问题（GeneratorExit 是 BaseException，except 不接）。

        usage 记账（端点迁移后修订）：多模态流式每帧都带累计 usage，
        而 LangChain 聚合 chunk 时 usage_metadata 逐帧相加（实测）——只在收尾帧
        （finish_reason 非 null）挂账，聚合结果即真实总用量。
        """
        import dashscope
        breaker = get_chat_breaker()
        breaker.allow()
        prompt = self._convert(messages)
        responses = dashscope.MultiModalConversation.call(**self._payload(prompt, stream=True))
        try:
            for resp in responses:
                if resp.status_code != 200:
                    raise RuntimeError(f"API {resp.code}: {resp.message}")
                delta = self._resp_text(resp)
                # 多模态流式每帧都带累计 usage（旧 Generation 仅末帧带）——LangChain
                # 聚合 chunk 时 usage_metadata 逐帧相加（实测），中间帧挂账会把账本
                # 加成天价。只在收尾帧（finish_reason 非 null）挂账，对齐
                # 「usage 挂末帧」的记账契约。
                finish = getattr(resp.output.choices[0], "finish_reason", None)
                usage_md = (_usage_metadata(resp.usage)
                            if finish not in (None, "", "null") else None)
                if delta or usage_md:
                    yield ChatGenerationChunk(message=AIMessageChunk(
                        content=delta, usage_metadata=usage_md))
            breaker.record_success()
        except Exception as e:
            if is_transient_failure(e):
                breaker.record_failure(e)
            raise

class _LocalChatModel(BaseChatModel):
    """Ollama OpenAI 兼容接口实现。

    请求体使用标准 messages 数组，流式响应按 SSE 解析。重试、熔断和 usage 记录
    语义与云端实现一致，流式同样只在收尾帧记录 usage。
    """

    model_name: str = ""             # Ollama 模型名（settings.LLM_LOCAL_MODEL，工厂统一注入）
    base_url: str = ""               # OpenAI 兼容基址（settings.LLM_BASE_URL）
    temperature: float | None = None  # 语义同云实现：判定类锁 0，生成类不传

    @property
    def _llm_type(self) -> str:
        return "ollama-openai-compat"

    @staticmethod
    def _client():
        """进程级 httpx.Client 单例（连接复用）。httpx 惰性导入：未安装时导入本
        模块不报错、调用到才报错，错误信息带安装指引（与 local_reranker 同惯例）。"""
        global _http_client
        if _http_client is None:
            try:
                import httpx
            except ImportError as e:
                raise RuntimeError(
                    "httpx 未安装（本地 LLM 通道依赖）：pip install httpx "
                    "后可用 LLM_PROVIDER=local") from e
            _http_client = httpx.Client()
        return _http_client

    def _messages(self, messages: list) -> list[dict]:
        """LangChain 消息 → OpenAI 形态 messages 数组（role 映射，非 str 内容转 str）。"""
        role_map = {"system": "system", "human": "user", "ai": "assistant"}
        out = []
        for m in messages:
            role = role_map.get(getattr(m, "type", "human"), "user")
            content = m.content if isinstance(m.content, str) else str(m.content)
            out.append({"role": role, "content": content})
        return out

    def _body(self, messages: list, stream: bool) -> dict:
        """OpenAI 兼容请求体（阻塞/流式共用，差异只在 stream 字段）。"""
        payload = {
            "model": self.model_name,
            "messages": self._messages(messages),
            "stream": stream,
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        return payload

    @staticmethod
    def _openai_usage(usage) -> dict | None:
        """OpenAI 形态 usage（prompt_tokens/completion_tokens）→ usage_metadata。
        缺失/非法/全零 → None（本地 token 不计费，记账只为观测一致，不造数据）。"""
        if not usage:
            return None
        try:
            input_tokens = int(usage.get("prompt_tokens") or 0)
            output_tokens = int(usage.get("completion_tokens") or 0)
        except (TypeError, ValueError, AttributeError):
            return None
        if input_tokens <= 0 and output_tokens <= 0:
            return None
        return {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        }

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        """阻塞生成：调用 + 状态码校验一起作为重试单元（瞬时故障有限重试）。

        熔断接线与云实现完全同款：allow() 在重试循环之外（开启期的拒绝不进
        重试、不计失败）；重试期间每次瞬时失败经 on_retry 计数，打满后的最后
        一次在 except 补计——每次失败恰好计 1。
        """
        breaker = get_chat_breaker()
        breaker.allow()

        def _call() -> tuple[str, dict | None]:
            resp = self._client().post(
                f"{self.base_url.rstrip('/')}/chat/completions",
                json=self._body(messages, stream=False),
                timeout=settings.LLM_TIMEOUT_SECONDS,
            )
            if resp.status_code != 200:
                # 与云实现同款 "API {code}: {message}" 形态——消息里带状态码，
                # is_transient_failure 的标记扫描（429/5xx 瞬时、unauthorized
                # /not found 确定性）对它同样成立
                raise RuntimeError(f"API {resp.status_code}: {resp.text[:200]}")
            data = resp.json()
            try:
                text = data["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError) as e:
                raise RuntimeError(f"API 响应缺 choices/message: {e}") from e
            return (text or "").strip(), self._openai_usage(data.get("usage"))

        def _on_retry(attempt: int, exc: Exception) -> None:
            logger.warning("本地 LLM 瞬时失败，第 %s 次重试: %s", attempt, exc)
            breaker.record_failure(exc)

        try:
            text, usage_md = call_with_retry(_call, on_retry=_on_retry)
        except Exception as e:
            if is_transient_failure(e):
                breaker.record_failure(e)
            raise
        breaker.record_success()
        return ChatResult(generations=[ChatGeneration(
            message=AIMessage(content=text, usage_metadata=usage_md))])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        """流式生成：SSE 逐帧产出，不重试（断流重发 = 客户端收到重复 token）。

        熔断接线与云实现同款：allow() 前置——开启期 ask_stream 收到 error
        事件（秒级），不排队；整流完整消费才算成功（中途断流按瞬时失败计数）。
        客户端主动断开（GeneratorExit）不算（BaseException，except 不接）。

        SSE 解析：Ollama OpenAI 兼容端点按 "data: {json}" 行产出，"[DONE]"
        收尾（OpenAI 形态惯例）。读取超时 = chunk 间空闲超时（httpx read
        timeout，与云实现 request_timeout 的流式语义对齐）。
        """
        breaker = get_chat_breaker()
        breaker.allow()
        try:
            with self._client().stream(
                "POST",
                f"{self.base_url.rstrip('/')}/chat/completions",
                json=self._body(messages, stream=True),
                timeout=settings.LLM_TIMEOUT_SECONDS,
            ) as resp:
                if resp.status_code != 200:
                    raise RuntimeError(f"API {resp.status_code}: {resp.read().text[:200]}")
                for line in resp.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[len("data:"):].strip()
                    if not data or data == "[DONE]":
                        continue
                    frame = json.loads(data)
                    chs = frame.get("choices") or []
                    delta = ""
                    finish = None
                    if chs:
                        delta = (chs[0].get("delta") or {}).get("content") or ""
                        finish = chs[0].get("finish_reason")
                    # usage 只挂收尾帧（finish_reason 非空帧）：LangChain 聚合
                    # chunk 时 usage_metadata 逐帧相加，中间帧挂账会把账本加成
                    # 天价（与云实现同款实测教训）。usage 缺席 → None，不造数据。
                    usage_md = (self._openai_usage(frame.get("usage"))
                                if finish not in (None, "", "null") else None)
                    if delta or usage_md:
                        yield ChatGenerationChunk(message=AIMessageChunk(
                            content=delta, usage_metadata=usage_md))
            breaker.record_success()
        except Exception as e:
            if is_transient_failure(e):
                breaker.record_failure(e)
            raise

# ---- 工厂：供应商选择唯一收口 ----

_PROVIDERS = {"cloud": _QwenChatModel, "local": _LocalChatModel}
"""供应商注册表：新增供应商 = 加一个实现类 + 这里一行（业务层零改动）。"""

def make_llm(model_name: str | None = None,
             temperature: float | None = None) -> BaseChatModel:
    """聊天模型工厂（业务层唯一入口，测试替换点）。

    :param model_name: cloud 档不传 → 主力（settings.QA_MODEL）；浓缩/改写显式传
        REWRITE_MODEL——成本分层，模型名一律走配置（qwen-turbo 下线事故后不再
        写死）。local 档此参数被忽略（单模型合并，见模块 docstring）。
    :param temperature: 判定类调用（仲裁）传 0 锁采样；生成类不传
        （端点默认）。
    :return: 统一接口 BaseChatModel 的实例——调用方不知道具体供应商。
    """
    provider = settings.LLM_PROVIDER
    if provider == "local":
        return _LocalChatModel(
            model_name=settings.LLM_LOCAL_MODEL,
            base_url=settings.LLM_BASE_URL,
            temperature=temperature,
        )
    if provider == "cloud":
        return _QwenChatModel(
            model_name=model_name or settings.QA_MODEL,
            api_key=settings.DASHSCOPE_API_KEY.get_secret_value(),
            temperature=temperature,
        )
    raise ValueError(f"未知的聊天模型供应商: {provider!r}（可选 {'/'.join(_PROVIDERS)}）")
