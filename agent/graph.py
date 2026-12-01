"""Agent 层：LangGraph 问答图（检索 → 生成 → 组装），引用溯源输出。

图结构（agent/__init__.py 的设计契约：双层图简化为单层线性）：
    START → retrieve → generate → build_answer → END

两种执行形态共用同一张图（编排单源，入口两个）：
- ask()：graph.invoke —— 阻塞跑完返回终态（/api/ask stream=false）
- ask_stream()：graph.stream(stream_mode=["messages", "updates"]) —— LLM token
  从图内逐段透出（/api/ask stream=true，SSE 真流式）

messages 模式能透传 token 的前提：模型调用走 LangChain ChatModel 抽象
（本模块的 _QwenChatModel 封装直调 dashscope），直调 SDK 的 token 不进图的事件流。

批次一（并发防护）：
- 模型调用带超时与有限重试：非流式 _generate 以「调用 + 状态码校验」为重试单元
  （dashscope 对限流/5xx 返回非 200 响应对象而非异常，只圈调用会漏掉最该重试的场景）；
  流式 _stream 不重试——断流重发会让 SSE 客户端收到重复 token
- 超时经 dashscope 的 request_timeout 按次覆盖（已核 SDK 源码：
  legacy_1x/client/base_api.py kwargs.pop("request_timeout")；
  流式语义 = chunk 间空闲超时，非流式 = 整请求超时）

批次二（可观测性）：
- usage 记账：dashscope 响应的 usage（input/output_tokens）归一化为 LangChain
  标准 usage_metadata 挂在 AIMessage 上 → generate 节点回传进图状态 → api 层落
  Redis 三维度。流式形态的 usage 随最后一个 chunk 到达（服务端契约：末帧带全量
  计费），挂在该 chunk 上经 chunks 聚合后仍是全量；两种形态共用 generate 节点的
  抽取代码（编排单源原则不破）

批次四（注入防线）：
- 机制层清洗：检索内容在渲染进提示词前经 sanitize_context 清洗（fitness 9.22
  双层防御的机制层；提示词层在 qa_prompt 规则 8-10）。清洗点唯一——_generate
  里 JSON 与流式共用；contexts/sources 保持原始内容（清洗只作用于提示词，
  不污染展示与溯源）
- injection_flagged 进图状态：本轮被标记的疑似指令片段数，api 层据此计数进
  stats（观测职责在 api 层，图不碰存储——沿用批次二的分层）
"""
import re
from typing import TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage,AIMessageChunk, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import RunnableConfig
from langgraph.graph import StateGraph, START, END

from agent.prompts.qa_prompt import QA_SYSTEM_PROMPT, QA_USER_PROMPT
from config.settings import settings
from utils.logger import get_logger
from utils.resilience import call_with_retry
from utils.sanitize import sanitize_context

logger = get_logger("agent.graph")

class QAState(TypedDict):
    """问答图的状态契约：节点间只通过这个字典传递数据。"""
    question: str                    # 用户问题
    doc_name: str                    # 可选文档过滤（"" = 不过滤）
    top_k: int                       # 返回切片数
    contexts: list[dict]             # 检索切片（searcher 返回结构，原始内容）
    query_vector: list[float] | None  # 问题向量（复用：知识库检索 + 会话召回）
    history: list[dict]              # 装配好的对话历史 [{"role","content"}]
    context_text: str                # 编号后的检索内容文本（已清洗）
    answer: str                      # LLM 生成的答案原文
    sources: list[dict]              # 溯源结构（引用解析结果）
    llm_error: str                   # LLM 调用失败信息（空 = 成功）
    usage: dict | None               # 本轮 token 用量（usage_metadata 归一化；空检索/异常 → None）
    injection_flagged: int           # 本轮检索内容中被清洗机制标记的疑似指令片段数（批次四）

def _retrieve(state: QAState) -> dict:
    """检索节点：两阶段检索（召回→精排），失败降级为纯向量。"""
    from retrieval.searcher import search_with_rerank

    results = search_with_rerank(
        state["question"],
        recall_k=settings.RECALL_K,
        top_n=state["top_k"],
        doc_name=state["doc_name"] or None,
        query_vector=state.get("query_vector"),
    )
    logger.info("检索完成: %s 条", len(results),
                extra={"hits": len(results), "question": state["question"][:50]})
    return {"contexts": results}

def _format_context(contexts: list[dict]) -> str:
    """切片编号组装：[1] 标题路径 (文档 p页)\n内容\n\n[2] ...

    注意：清洗发生在 _generate（唯一调用点）——这里只管排版，不做内容改写。
    """
    parts = []
    for i, ctx in enumerate(contexts, 1):
        page = f" p{ctx['page']}" if ctx.get("page") else ""
        parts.append(f"[{i}] {ctx['heading_path']} ({ctx['doc_name']}{page})\n{ctx['content']}")
    return "\n\n".join(parts)

def _format_history(history: list[dict]) -> str:
    """历史消息 → 提示词文本块（带序号，模型能分清时序）。"""
    if not history:
        return "（无，本轮为会话首轮）"
    lines = []
    for i, msg in enumerate(history, 1):
        role = "用户" if msg.get("role") == "user" else "助手"
        lines.append(f"{i}. {role}: {(msg.get('content') or '').strip()[:500]}")
    return "\n".join(lines)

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
    """qwen-max 的 LangChain ChatModel 封装：直调 dashscope（阻塞 + 流式）。

    存在的理由：graph 的 messages 流式模式只认 LangChain ChatModel 的
    callback 链——把项目既有的直调 dashscope 封装进这个抽象，
    同一张图就能同时服务 JSON 与流式两种形态（编排单源）。
    不引第三方集成包：依赖面最小，dashscope 调用形态与 93 例基线完全同源。

    可靠性（批次一）：非流式 _generate 做有限重试（瞬时故障指数退避）；
    流式 _stream 不重试。注意重试只放在 _generate 方法内是刻意的：
    SSE 形态下 BaseChatModel.invoke 会经 _should_stream 路由到 _stream，
    天然绕开重试——JSON 形态才走 _generate，两种形态的重试语义就此分流。

    用量（批次二）：两种形态都把 dashscope usage 归一化后挂到消息的
    usage_metadata 上（非流式挂 AIMessage，流式挂末帧 AIMessageChunk）。
    """

    model_name: str = "qwen-max"
    api_key: str = ""

    @property
    def _llm_type(self) -> str:
        return "dashscope-generation"

    def _convert(self, messages: list) -> str:
        """System(规则) + Human(内容) 拼回 prompt 文本（dashscope prompt 式接口的输入）。"""
        return "\n\n".join(str(m.content) for m in messages)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        """阻塞生成：调用 + 状态码校验一起作为重试单元（瞬时故障有限重试）。"""
        import dashscope
        prompt = self._convert(messages)

        def _call() -> tuple[str, dict | None]:
            resp = dashscope.Generation.call(
                model=self.model_name,
                prompt=prompt,
                api_key=self.api_key,
                request_timeout=settings.LLM_TIMEOUT_SECONDS,
            )
            if resp.status_code != 200:
                raise RuntimeError(f"API {resp.code}: {resp.message}")
            return (resp.output.text or "").strip(), _usage_metadata(resp.usage)

        text, usage_md = call_with_retry(
            _call,
            on_retry=lambda attempt, exc: logger.warning(
                "LLM 瞬时失败，第 %s 次重试: %s", attempt, exc),
        )
        return ChatResult(generations=[ChatGeneration(
            message=AIMessage(content=text, usage_metadata=usage_md))])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        """流式生成：逐段产出，不重试（断流重发 = 客户端收到重复 token）。

        usage 在末帧（服务端契约）：哪个 chunk 带了非零 usage 就挂在哪个 chunk 上，
        经 LangChain 的 chunk 聚合后全量不变。
        """
        import dashscope
        prompt = self._convert(messages)
        responses = dashscope.Generation.call(
            model=self.model_name,
            prompt=prompt,
            api_key=self.api_key,
            stream=True,
            incremental_output=True,
            request_timeout=settings.LLM_TIMEOUT_SECONDS,
        )
        for resp in responses:
            if resp.status_code != 200:
                raise RuntimeError(f"API {resp.code}: {resp.message}")
            delta = resp.output.text or ""
            usage_md = _usage_metadata(resp.usage)
            if delta or usage_md:
                yield ChatGenerationChunk(message=AIMessageChunk(
                    content=delta, usage_metadata=usage_md))

def _make_llm() -> _QwenChatModel:
    """构造聊天模型实例（独立函数：测试替换点）。"""
    return _QwenChatModel(
        model_name="qwen-max",
        api_key=settings.DASHSCOPE_API_KEY.get_secret_value(),
    )

def _generate(state: QAState, config: RunnableConfig) -> dict:
    """生成节点：ChatModel 消息式调用。config 必须透传给模型——
    LangGraph 的 messages 流式模式靠 config 里的回调链收到 token。

    注入防线（批次四）：检索内容渲染进提示词前过机制层清洗——疑似指令片段
    包上〔疑似指令片段：…〕标记（提示词规则 9 与之配对），片段数进图状态。
    清洗只作用于提示词文本；state["contexts"] 保持原始内容，sources 溯源
    展示的是文档原貌（显示层不是注入面）。
    """
    flagged = 0
    cleaned_contexts = []
    for ctx in state["contexts"]:
        text, n = sanitize_context(ctx.get("content") or "")
        flagged += n
        cleaned_contexts.append({**ctx, "content": text})
    context_text = _format_context(cleaned_contexts)
    if flagged:
        logger.warning("检索内容命中疑似注入 %s 处", flagged,
                       extra={"event": "injection_flagged", "count": flagged,
                              "question": state["question"][:50]})

    # 检索为空：跳过 LLM 调用（省钱+省延迟），直接诚实说不知道
    if not state["contexts"]:
        return {
            "context_text": context_text,
            "answer": "知识库中没有相关内容。",
            "llm_error": "",
            "usage": None,
            "injection_flagged": 0,
        }

    llm = _make_llm()
    messages = [
        SystemMessage(content=QA_SYSTEM_PROMPT),
        HumanMessage(content=QA_USER_PROMPT.format(
            history=_format_history(state.get("history", [])),
            context=context_text[:6000],  # 防超长（约 4-5 个切片的安全余量）
            question=state["question"],
        )),
    ]
    try:
        resp = llm.invoke(messages, config=config)
        usage_md = getattr(resp, "usage_metadata", None)
        answer = resp.content if isinstance(resp.content, str) else str(resp.content)
        if not answer.strip():
            # 空回答也是烧了 token 的——照记（降级但计费）
            return {"context_text": context_text, "llm_error": "LLM 返回了空回答",
                    "usage": usage_md, "injection_flagged": flagged}
        return {
            "context_text": context_text,
            "answer": answer.strip(),
            "llm_error": "",
            "usage": usage_md,
            "injection_flagged": flagged,
        }
    except Exception as e:
        logger.warning("LLM 调用失败: %s", e)
        return {"context_text": context_text, "llm_error": str(e)[:200],
                "injection_flagged": flagged}

def _parse_citations(answer: str, contexts: list[dict]) -> list[dict]:
    """解析答案中的 [n] 引用 → 结构化 sources（图与流式路径共用）。"""
    cited = []
    for m in re.finditer(r"\[(\d+)\]", answer):
        n = int(m.group(1))
        if 1 <= n <= len(contexts) and n not in cited:
            cited.append(n)

    return [
        {
            "ref": n,
            "doc_name": contexts[n - 1]["doc_name"],
            "heading_path": contexts[n - 1]["heading_path"],
            "page": contexts[n - 1].get("page"),
            "snippet": contexts[n - 1]["content"][:120],
        }
        for n in cited
    ]

def _build_answer(state: QAState) -> dict:
    """组装节点：解析答案中的 [n] 引用 → 结构化 sources（引用溯源）。"""
    sources = _parse_citations(state.get("answer", ""), state["contexts"])
    logger.info("答案组装完成: 引用 %s 个来源", len(sources),
                extra={"cited": [s["ref"] for s in sources]})
    return {"sources": sources}

def build_graph():
    """构建并编译问答图。返回 CompiledGraph（invoke/stream 双接口）。"""
    g = StateGraph(QAState)
    g.add_node("retrieve", _retrieve)
    g.add_node("generate", _generate)
    g.add_node("build_answer", _build_answer)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "generate")
    g.add_edge("generate", "build_answer")
    g.add_edge("build_answer", END)
    return g.compile()

def ask(question: str, doc_name: str = "", top_k: int | None = None,
        query_vector: list[float] | None = None,
        history: list[dict] | None = None) -> QAState:
    """阻塞问答入口：graph.invoke 跑完整图，返回终态（/api/ask stream=false）。"""
    graph = build_graph()
    result = graph.invoke({
        "question": question,
        "doc_name": doc_name,
        "top_k": top_k or settings.SEARCH_TOP_K,
        "query_vector": query_vector,
        "history": history or [],
        "contexts": [],
        "context_text": "",
        "answer": "",
        "sources": [],
        "llm_error": "",
        "usage": None,
        "injection_flagged": 0,
    })
    return result

def ask_stream(question: str, doc_name: str = "", top_k: int | None = None,
               query_vector: list[float] | None = None,
               history: list[dict] | None = None,
               session_id: str = ""):
    """流式问答入口：消费 graph.stream 的多模式事件，逐个产出 api 层事件 dict。

    真流式：LLM token 由 messages 模式从图内透出，到达即 yield。
    事件契约（api 层 SSE 客户端按此消费）：
      session   首个事件，带回 session_id（客户端续会话用）
      retrieved 检索完成，带 contexts（客户端可先渲染引用来源）
      delta     增量答案文本（顺序拼接即全量）
      done      生成结束：全量 answer + sources + session_id + usage（批次二）
                + injection_flagged（批次四）
      error     失败（之后不再有事件；批次四起带 injection_flagged 供计数）
    会话持久化与用量记账由 api 层在 done 事件后完成（agent 层不碰存储）。
    """
    top_k = top_k or settings.SEARCH_TOP_K
    history = history or []
    yield {"type": "session", "session_id": session_id}

    graph = build_graph()
    stream = graph.stream(
        {
            "question": question,
            "doc_name": doc_name,
            "top_k": top_k,
            "query_vector": query_vector,
            "history": history,
            "contexts": [],
            "context_text": "",
            "answer": "",
            "sources": [],
            "llm_error": "",
            "usage": None,
            "injection_flagged": 0,
        },
        stream_mode=["messages", "updates"],
    )

    contexts: list[dict] = []
    chunks: list[str] = []
    sources: list[dict] = []
    usage: dict | None = None
    flagged = 0
    try:
        for mode, payload in stream:
            if mode == "messages":
                msg_chunk, _meta = payload
                text = msg_chunk.content if isinstance(msg_chunk.content, str) else ""
                if text:
                    chunks.append(text)
                    yield {"type": "delta", "text": text}
            elif mode == "updates":
                for node_name, update in payload.items():
                    if node_name == "retrieve":
                        contexts = update.get("contexts", [])
                        yield {"type": "retrieved", "contexts": contexts}
                    elif node_name == "generate":
                        usage = update.get("usage") or usage
                        flagged = update.get("injection_flagged", 0) or 0
                        llm_error = update.get("llm_error", "")
                        if llm_error:
                            yield {"type": "error", "detail": llm_error,
                                   "injection_flagged": flagged}
                            return
                        if not chunks and update.get("answer"):
                            # 空检索直通：答案不经 LLM 流式生成，从节点更新里取出
                            chunks.append(update["answer"])
                            yield {"type": "delta", "text": update["answer"]}
                    elif node_name == "build_answer":
                        sources = update.get("sources", [])
    except Exception as e:
        logger.warning("流式执行异常: %s", e)
        yield {"type": "error", "detail": str(e)[:200], "injection_flagged": flagged}
        return

    answer = "".join(chunks).strip()
    logger.info("流式答案组装完成: 引用 %s 个来源", len(sources),
                extra={"cited": [s["ref"] for s in sources]})
    yield {"type": "done", "answer": answer, "sources": sources,
           "session_id": session_id, "usage": usage, "injection_flagged": flagged}
