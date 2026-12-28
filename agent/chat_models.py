"""聊天模型供应商层（批次二十五，ADR-020）：统一接口 + 分别实现 + 工厂。

三层结构（策略模式 + 简单工厂）：
- 统一接口 = LangChain 的 BaseChatModel（抽象基类）：invoke / bind / 流式回调
  是接口契约的全部——graph 的 messages 流式模式只认这条 callback 链，
  所以接口天然成立，不需要另造抽象类。
- 分别实现：
    _QwenChatModel   cloud 实现——直调 DashScope 多模态端点（批次七形态）
    _LocalChatModel  local 实现——直调 Ollama 的 OpenAI 兼容端点（SSE over HTTP）
  两条实现共用同一套可靠性语义：同一熔断闸（get_chat_breaker）、同一瞬时故障
  分类器（is_transient_failure）、同一重试口径（_generate 重试 / _stream 不重试）、
  同一 usage 记账契约（挂消息的 usage_metadata，流式只挂收尾帧）——
  通道换了，降级与观测语义不换。
- 工厂 = make_llm()：按 settings.LLM_PROVIDER 返回 BaseChatModel 实例。
  业务层（agent.graph 的节点与链）只 import make_llm，拿到的统一是
  BaseChatModel——不知道也不需要知道背后是 DashScope 还是 Ollama；
  新增供应商 = 加一个实现类 + 注册一行，业务层零改动。

本地档单模型合并：LLM_LOCAL_MODEL 唯一，QA/REWRITE 的成本分层在 local 档
合并（显存只驻留一个 LLM，本地 token 免费，分层只剩延迟分层）——传入的
轻模型名被工厂忽略。

测试替换约定：本层不 mock 的调用，测试 patch 全局 dashscope.MultiModalConversation.call
（实现内部 import dashscope 拿的是同一模块对象，patch 生效）——与既有测试
惯例一致，业务层测试不感知供应商存在。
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
    """cloud 实现：qwen 的 LangChain ChatModel 封装，直调 dashscope（阻塞 + 流式）。

    不引第三方集成包：依赖面最小。
    批次七（端点迁移）：现役 qwen 3.6/3.7/3.8 代全部只支持 multimodal-generation
    端点（文本 Generation 端点报 InvalidParameter url error，探针实测），调用形态
    随之切换；实例可按用途取不同模型：生成用主力（settings.QA_MODEL），查询理解用
    轻模型（settings.REWRITE_MODEL）——成本分层，轻任务不烧主力模型的单价。

    可靠性（批次一）：非流式 _generate 做有限重试（瞬时故障指数退避）；
    流式 _stream 不重试。注意重试只放在 _generate 方法内是刻意的：
    SSE 形态下 BaseChatModel.invoke 会经 _should_stream 路由到 _stream，
    天然绕开重试——JSON 形态才走 _generate，两种形态的重试语义就此分流。

    熔断（批次十九）：两种形态都过闸——allow() 前置（开启期 CircuitOpenError
    秒级拒绝）、瞬时失败按尝试计数、成功清零/闭合。计数口径与快败语义见
    utils.circuit_breaker 模块契约；确定性失败不计数（供应商健康问题才计）。

    用量（批次二）：两种形态都把 dashscope usage 归一化后挂到消息的
    usage_metadata 上（非流式挂 AIMessage，流式挂末帧 AIMessageChunk）。

    采样（批次九）：temperature 可选字段——判定类调用（仲裁）构造时锁 0，
    经 _payload 透传端点；None = 不携带该参数，端点默认（生成类不动）。
    """

    model_name: str = ""             # 构造时必传；make_llm 统一解析 settings 默认
    api_key: str = ""
    temperature: float | None = None  # 判定类调用锁 0（批次九）；None = 端点默认（生成类不动）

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
        （3.7-plus 官方文档称限制思考开，多模态端点实测可关，批次七探针）。
        """
        payload = dict(
            model=self.model_name,
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            api_key=self.api_key,
            request_timeout=settings.LLM_TIMEOUT_SECONDS,
            enable_thinking=False,
        )
        if self.temperature is not None:
            # 判定类锁温透传（批次九）：只在显式设置时携带，生成类载荷保持原样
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

        熔断接线（批次十九）：allow() 在重试循环之外——开启期的拒绝不进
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

        熔断接线（批次十九）：allow() 前置——开启期 ask_stream 收到 error
        事件（秒级），不烧供应商；整流完整消费才算成功（中途断流按瞬时
        失败计数）。客户端主动断开（GeneratorExit）不算——那是调用方行为
        不是供应商健康问题（GeneratorExit 是 BaseException，except 不接）。

        usage 记账（批次七端点迁移后修订）：多模态流式每帧都带累计 usage，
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
                # 加成天价。只在收尾帧（finish_reason 非 null）挂账，对齐批次二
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
    """local 实现：Ollama 的 OpenAI 兼容端点直调（SSE over HTTP）。

    不引第三方集成包（langchain-openai 等）——依赖面最小，httpx 一个 HTTP
    客户端就够。与云实现共用同一套可靠性语义（见模块 docstring）：
    - 同一熔断闸 get_chat_breaker()：本地 Ollama 进程挂掉/超载同样快败
      （allow() 前置秒级拒绝，瞬时失败按尝试计数）——通道换了，降级语义不换
    - _generate 有限重试（连接拒绝/超时/5xx 指数退避）：is_transient_failure
      的类型快速通道与消息标记扫描对 httpx 异常同样成立（"connecterror: …"
      命中 connection、"readtimeout" 命中 timeout、"API 503: …" 命中 5xx）；
      _stream 不重试（断流重发 = 客户端收到重复 token）
    - usage 归一化挂消息（OpenAI 形态 prompt/completion_tokens → usage_metadata）；
      流式只挂收尾帧（finish_reason 非空帧——LangChain 聚合 chunk 时逐帧相加，
      中间帧挂账会把账本加成天价，与云实现同款教训）。本地 token 免费，记账只为
      段级观测一致；不带 stream_options（include_usage），usage 尽力而为——
      缺失不挂账、不崩。

    与云实现的差异（都是端点形态差异，不是语义差异）：
    - messages 数组带角色（OpenAI 形态），不做 _convert 单 user 合并
      （单 user 是 dashscope 多模态端点的载荷约束）
    - 不带 think/enable_thinking 参数——qwen3 系在 Ollama 默认开思考，
      思考文本可能混进 content（<think>…</think> 包裹）。关闭属可选优化
      （Ollama 原生 API think:false / 模型名带 -nothink 变体），先保守不动，
      观察项与触发器见 ADR-020。
    """

    model_name: str = ""             # Ollama 模型名（settings.LLM_LOCAL_MODEL，工厂统一注入）
    base_url: str = ""               # OpenAI 兼容基址（settings.LLM_BASE_URL）
    temperature: float | None = None  # 语义同云实现：判定类锁 0（批次九），生成类不传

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
    :param temperature: 判定类调用（仲裁）传 0 锁采样（批次九）；生成类不传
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
