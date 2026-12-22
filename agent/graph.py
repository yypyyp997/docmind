"""Agent 层：LangGraph 问答图（查询理解 → 检索 → 生成 → 组装），引用溯源输出。

图结构（agent/__init__.py 的设计契约：双层图简化为单层图）：
    START → prepare_query → retrieve → grade ─┬─（弱检索且有额度）→ rewrite → retrieve（回环）
                                              └─（否则）→ generate → build_answer → END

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
  legacy_1x/client/base_api.py kwargs.pop("request_timeout")；流式语义 = chunk 间空闲超时）

批次二（可观测性）：
- usage 记账：dashscope 响应的 usage 归一化为 LangChain 标准 usage_metadata
  → generate 节点回传进图状态 → api 层落 Redis 三维度。批次七起浓缩/改写的
  token 同样入账——每个会调 LLM 的节点都必须把 usage 并入 state
  （LangGraph 回传是整体覆盖不是增量，不合并就会丢账）

批次四（注入防线）：
- 机制层清洗：检索内容在渲染进提示词前经 sanitize_context 清洗。清洗点唯一——
  _generate 里 JSON 与流式共用；contexts/sources 保持原始内容
- injection_flagged 进图状态，api 层据此计数进 stats（观测职责在 api 层，图不碰存储）

批次七（查询理解，ADR-003 预留的条件边触发器按计划启用）：
- 多轮浓缩（condense）：历史只进生成提示词不进检索是缺口——"第二点展开说说"
  按字面检索必然跑偏。prepare_query 用 LCEL 子链（prompt | 轻模型 | 取响应）把
  追问+历史浓缩成独立检索式；单轮直通零调用
- 弱检索补救（grade + rewrite）：启发式评估判弱则改写重检索，两轮结果在结果层
  合并（不加 rerank 调用）；REWRITE_MAX_ROUNDS 有界
- 成本三件套：AGENTIC_REWRITE_ENABLED（kill switch，关 = 批次六行为原样）
  + REWRITE_MAX_ROUNDS=1 + REWRITE_MODEL 轻模型（成本分层；
  模型名全走 settings 配置——qwen-turbo 下线事故后不再写死在代码里）
- 降级方向：浓缩/改写失败保留原查询继续，绝不阻断问答主链路
- 检索用 search_query（浓缩/改写后），生成提示词仍用 question 原话——
  回答要对齐用户的问法，指代消解在生成层由规则 6 兜底
- 质量闸门在离线（agentic_eval 真实链路 + faithfulness judge），运行时不做内联自检
- 流式隔离（两层）：① 查询理解链 bind(stream=False)——LangGraph 流式执行时
  节点内 Runnable 经 contextvar 继承图的流式回调，_should_stream 会把浓缩/改写
  也路由进 _stream；② ask_stream 只透出 langgraph_node=generate 的 message 事件——
  messages 模式对非流式 LLM 调用也会发出完整 AIMessage（实测），不过滤会把
  浓缩/改写文本漏进 SSE 答案流（测试实锤后修复）

批次八（检索质量仲裁，ADR-005/006）：
- grade 两级信号：快速通道（零 LLM：空→弱 / max≥上限→好 / max<下限→弱 /
  无精排分→fail-open 不判弱）+ 边缘带 LLM 仲裁（"这批切片能否回答问题"，
  REWRITE_MODEL 1 次调用，失败回退批次七阈值语义）。批次七诊断：max 精排分与
  金块是否在场几乎无关（在场最低 0.153 / 缺席最高 0.665），单一阈值假阳:真弱 =
  24:4——分数只配做带宽信号，判定交仲裁
- grade_basis 全链路透出（JSON 响应 / done 事件 / 评估存档）：判弱/不判弱的
  依据可追溯——批次七诊断被迫离线重跑 72 条的直接教训
- 补救合并改后轮优先（retrieval.hybrid.merge_contexts）：rerank_score 跨查询
  不可比，批次七的"分数取优"曾把二轮 rank3 金块挤出（gs-069）
- 仲裁提示词渲染前过 sanitize_context（批次四原则延伸：提示词渲染点即清洗点）
- 精排引擎三态（RERANK_ENGINE=api|local|auto，ADR-006）：API 单点的降级路径
  是本地 cross-encoder（retrieval/local_reranker），精排失败计数+日志可观测
- 浓缩/改写提示词补锚词保留规则（gs-070：浓缩丢了 FastAPI 主体词，金块够不着）

批次九（判定可复现性，ADR-005 修订记录）：
- 仲裁链锁定 temperature=0（_query_chain/_make_llm/_QwenChatModel 三层透传）——
  判定类 LLM 调用锁采样：gs-048 探针实测，默认温度下同一输入三次判定
  [True, False, False]，评估尺子与线上行为都不可复现。生成类调用（浓缩/改写/
  问答生成）保持端点默认不动——判定与生成的采样策略分层，也不给检索链路引入新变量

批次十三（margin 相对信号快过，ADR-005 升级触发器 1 结案）：
- 边缘带内 top1-top2 分差 ≥ GRADE_MARGIN_MIN → 免仲裁直接判好（fast_pass_margin）——
  绝对分数不可校准（批次七 24:4 教训），但相对分差是"检索拿得准"的信号；62 条
  金标准离线重跑校准阈值 0.10：快过 9 例三代存档逐例核对与现行为零结果差，
  gs-053（margin 0.078，b11 改写真有收益）留在仲裁路径。GRADE_MARGIN_ENABLED
  总开关（关 = 批次八行为）；GRADE_ARBITER_ENABLED=False 时 margin 惰性
  （批次七行为复现档不被污染）

批次十八（段级耗时观测，ADR-014）：
- 每个节点经 _timed_node 包装：墙钟毫秒写进 state["timings"] 累积——与 usage
  记账同构（节点回传整体覆盖 → 先读 state 后合并）。执行过的节点键恒在，
  未执行的键缺席 = 未执行（单轮不触发补救时 rewrite_ms 缺席）；
  补救回环下 retrieve_ms 累加两轮
- 检索子段（recall/rerank/vector/fulltext/embed）由 retrieval 层经
  utils.timing 的 contextvar 通道自报，retrieve 节点捕获后并入 timings——
  searcher 函数签名不变，评估 harness 与直连调用方零影响
- api 层把 api 前置的向量化（embed_ms）并入响应 timings；JSON 响应体与
  SSE done 事件都带 timings 字段。三层证据链对齐：
  bench_load（端到端） ↔ timings（进程内段级） ↔ slow_queries（SQL 层）

批次十九（LLM 供应商熔断，ADR-015）：
- _QwenChatModel 是聊天类调用的唯一收口（生成/浓缩/改写/仲裁四类、JSON 与
  流式两形态全走这里）——熔断闸挂在这里一处覆盖全部：
  ① allow() 前置：熔断开启期 CircuitOpenError 秒级拒绝（不烧供应商不排队），
     节点既有降级契约把它转 llm_error → api 层 status=degraded 带检索结果；
     流式形态 → error 事件
  ② 瞬时失败按尝试计数：on_retry 钩子覆盖非末次尝试，打满重试的最后一次
     在 except 补计（is_transient_failure 判 True 才计）——确定性失败
     （认证/参数）不计数，那是我们的 bug 不是供应商健康问题
  ③ 成功清零/闭合：任一成功在 CLOSED 下清零连续计数，HALF_OPEN 下闭合熔断
- 快败语义（显式降级，秒级返回）：供应商故障期用户拿到"检索结果 + 熔断提示"
  而不是几分钟的白等——批次十八实测 LLM 段占 67-75%，这是故障期最大的体验
  与容量保护
- 嵌入不进闸：storage.embedder 单次调用天然快败（2×15s 上限），api 层显式 503
"""
import inspect
import json
import re
import time
from typing import TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage,AIMessageChunk, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableConfig
from langgraph.graph import StateGraph, START, END

from agent.prompts.qa_prompt import QA_SYSTEM_PROMPT, QA_USER_PROMPT
from agent.prompts.grade_prompt import ARBITER_SYSTEM_PROMPT, ARBITER_USER_PROMPT
from agent.prompts.rewrite_prompt import (
    CONDENSE_SYSTEM_PROMPT, CONDENSE_USER_PROMPT,
    REWRITE_SYSTEM_PROMPT, REWRITE_USER_PROMPT,
)
from config.settings import settings
from utils.circuit_breaker import get_chat_breaker
from utils.logger import get_logger
from utils.resilience import call_with_retry, is_transient_failure
from utils.sanitize import sanitize_context
from utils.timing import capture_segments, merge_timings

logger = get_logger("agent.graph")

class QAState(TypedDict):
    """问答图的状态契约：节点间只通过这个字典传递数据。"""
    question: str                    # 用户问题原话（生成提示词始终用它）
    doc_name: str                    # 可选文档过滤（"" = 不过滤）
    top_k: int                       # 返回切片数
    search_query: str                # 实际用于检索的查询（浓缩/改写后；批次七）
    contexts: list[dict]             # 检索切片（searcher 返回结构，原始内容；补救回环后为两轮合并）
    rewrite_rounds: int              # 已执行的补救改写轮数（批次七，有界）
    rewrites: int                    # 已应用的查询改写次数（浓缩+补救，批次七，api 层计数用）
    weak_retrieval: bool             # 最终检索是否仍判弱（质量残差信号，批次七）
    grade_basis: str                 # 最终检索的判定依据（批次八：empty/fast_pass/fast_fail/
                                     # threshold/arbiter:answerable/arbiter:insufficient/
                                     # arbiter_error_fallback/no_score_fail_open；kill switch 关 = ""）
    query_vector: list[float] | None  # 问题向量（复用：知识库检索 + 会话召回；改写后的新查询重新向量化）
    history: list[dict]              # 装配好的对话历史 [{"role","content"}]
    allowed_groups: list[str] | None  # 可见分组前缀白名单（批次十一 ACL；None = 不过滤，
                                     # 检索节点原样透传 recall 层，SQL 层收窄）
    context_text: str                # 编号后的检索内容文本（已清洗）
    answer: str                      # LLM 生成的答案原文
    sources: list[dict]              # 溯源结构（引用解析结果）
    llm_error: str                   # LLM 调用失败信息（空 = 成功；熔断快败时为熔断提示，批次十九）
    usage: dict | None               # 本轮全部 LLM 调用的 token 用量累计（生成+浓缩+改写+仲裁，批次七起合并记账）
    timings: dict[str, float]        # 段级耗时（批次十八，ADR-014）：执行过的节点毫秒累积，
                                     # 键名契约见 utils.timing（检索子段由 retrieve 节点并入）
    injection_flagged: int           # 本轮检索内容中被清洗机制标记的疑似指令片段数（批次四）

def _timed_node(name: str, fn):
    """节点计时包装器（批次十八）：墙钟毫秒写进 state["timings"] 累积。

    config 透传：LangGraph 靠函数签名决定是否注入 RunnableConfig——包装器
    显式声明 config 参数（不声明的话流式回调链断掉，token 到不了 SSE），
    内层函数按自己的签名决定收不收。
    内层可自带子段（out["timings"]，如 retrieve 的 recall/rerank 明细），
    包装器 pop 出来一并合并进累计值（不 pop 会并两次）。
    节点抛异常时不计时不造数据——失败路径的耗时没有观测意义，错误本身照常传播。
    """
    takes_config = "config" in inspect.signature(fn).parameters

    def wrapper(state: QAState, config: RunnableConfig | None = None) -> dict:
        t0 = time.perf_counter()
        out = fn(state, config) if takes_config else fn(state)
        sub = out.pop("timings", {})
        out["timings"] = merge_timings(
            merge_timings(state.get("timings"), sub),
            {name: (time.perf_counter() - t0) * 1000},
        )
        return out

    return wrapper

def _retrieve(state: QAState) -> dict:
    """检索节点：两阶段检索（召回→精排），失败降级为纯向量。

    检索用 search_query（浓缩/改写后的查询）而非用户原话——查询理解发生在检索之前；
    生成提示词仍用 question 原话（回答要对齐用户的问法）。
    向量复用：查询未被改写时复用外部传入的问题向量（零额外调用）；
    改写后的新查询语义已变，必须重新向量化（传 None 让 searcher 现算）。
    第二轮（补救后）与第一轮结果合并：后轮优先（批次八，ADR-005）——
    rerank_score 跨查询不可比，不再按分数取优（gs-069 教训）。

    段级耗时（批次十八）：searcher 内部的子段（recall/rerank/vector/fulltext/
    embed）经 contextvar 通道自报，这里捕获后随节点回传——包装器再把它
    并进 state 累计值；补救回环下本节点跑两轮，同名键自动累积。
    """
    from retrieval.searcher import search_with_rerank

    query = state.get("search_query") or state["question"]
    reused_vector = state.get("query_vector") if query == state["question"] else None
    with capture_segments() as sub_timings:
        results = search_with_rerank(
            query,
            recall_k=settings.RECALL_K,
            top_n=state["top_k"],
            doc_name=state["doc_name"] or None,
            query_vector=reused_vector,
            allowed_groups=state.get("allowed_groups"),
        )
    previous = state.get("contexts") or []
    if previous:
        from retrieval.hybrid import merge_contexts
        results = merge_contexts(previous, results, top_k=state["top_k"])
    logger.info("检索完成: %s 条", len(results),
                extra={"hits": len(results), "query": query[:50]})
    return {"contexts": results, "timings": sub_timings}

def _format_context(contexts: list[dict]) -> str:
    """切片编号组装：[1] 标题路径 (文档 p页)\n内容\n\n[2] ...

    注意：清洗发生在 _generate（唯一调用点）——这里只管排版，不做内容改写。
    （例外：_arbiter_answerable 渲染仲裁提示词前自己清洗——提示词渲染点即清洗点）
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

def _merge_usage(state_usage: dict | None, add: dict | None) -> dict | None:
    """把一次 LLM 调用的 usage 并入累计值（批次二原则：所有调用都进账本）。

    LangGraph 节点回传是整体覆盖不是增量——每个会调 LLM 的节点都要
    先读 state.usage 合并自己的，否则浓缩/改写的 token 会被 generate 覆盖丢失。
    """
    if not add:
        return state_usage
    if not state_usage:
        return dict(add)
    keys = ("input_tokens", "output_tokens", "total_tokens")
    return {k: int(state_usage.get(k) or 0) + int(add.get(k) or 0) for k in keys}

def _pick_response(message) -> dict:
    """AIMessage → {text, usage}。LCEL 子链的末段：StrOutputParser 会丢
    usage_metadata——记账不能漏，所以自己取文本顺带把 usage 带出来。"""
    text = message.content if isinstance(message.content, str) else str(message.content)
    return {"text": (text or "").strip(), "usage": getattr(message, "usage_metadata", None)}

class _QwenChatModel(BaseChatModel):
    """qwen 的 LangChain ChatModel 封装：直调 dashscope（阻塞 + 流式）。

    存在的理由：graph 的 messages 流式模式只认 LangChain ChatModel 的
    callback 链——把项目既有的直调 dashscope 封装进这个抽象，
    同一张图就能同时服务 JSON 与流式两种形态（编排单源）。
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

    model_name: str = ""             # 构造时必传；_make_llm 统一解析 settings 默认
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

def _make_llm(model_name: str | None = None,
              temperature: float | None = None) -> _QwenChatModel:
    """构造聊天模型实例（独立函数：测试替换点）。

    不传 → 主力（settings.QA_MODEL）；浓缩/改写显式传 REWRITE_MODEL——
    成本分层，模型名一律走配置（qwen-turbo 下线事故后不再写死）。
    temperature：判定类调用（仲裁）传 0 锁采样（批次九）；生成类不传（端点默认）。
    """
    return _QwenChatModel(
        model_name=model_name or settings.QA_MODEL,
        api_key=settings.DASHSCOPE_API_KEY.get_secret_value(),
        temperature=temperature,
    )

def _query_chain(system_prompt: str, user_prompt: str,
                 temperature: float | None = None):
    """查询理解链工厂（LCEL）：prompt | 轻模型（强制非流式）| 取文本+usage。

    浓缩/改写/仲裁共用这条装配线，四个不变量收拢一处：流式隔离、轻模型选择、
    usage 取回、判定锁温（temperature 只由仲裁传入，批次九）——改公共行为只改这里。
    函数内构建（每次调用新建）：设置读取与测试替换都走 _make_llm，
    与检索层 lazy import 的隔离思路一致。
    bind(stream=False)：BaseChatModel 的显式短路（kwargs 里带 stream 优先判定）——
    LangGraph 流式执行时节点内 Runnable 经 contextvar 继承图的流式回调，
    不压住的话查询理解会被路由进 _stream，其 token 泄漏进 SSE 答案流。
    """
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", user_prompt),
    ])
    return (prompt
            | _make_llm(settings.REWRITE_MODEL, temperature=temperature).bind(stream=False)
            | _pick_response)

def _condense_chain():
    """多轮浓缩链：追问 + 历史 → 独立检索式（多轮指代消解）。"""
    return _query_chain(CONDENSE_SYSTEM_PROMPT, CONDENSE_USER_PROMPT)

def _rewrite_chain():
    """补救改写链：弱检索查询 → 术语化重写（同义扩展 + 去泛词）。"""
    return _query_chain(REWRITE_SYSTEM_PROMPT, REWRITE_USER_PROMPT)

def _arbiter_chain():
    """检索质量仲裁链（批次八）：边缘带分数的可回答性判定（轻模型，1 次调用）。

    批次九：temperature=0——判定可复现（gs-048 探针：默认温度下同一输入三次
    判定 [True, False, False]，评估尺子带采样噪声）。"""
    return _query_chain(ARBITER_SYSTEM_PROMPT, ARBITER_USER_PROMPT, temperature=0.0)

def _arbiter_answerable(question: str, contexts: list[dict]) -> tuple[bool | None, dict | None]:
    """边缘带仲裁（批次八）：这批检索切片能否回答该查询？

    :param question: 检索意图（search_query——浓缩后的自包含形态，多轮指代已消解；
                     用它而不是用户原话，仲裁判的是"检索有没有找对东西"）
    :return: (verdict, usage_md)。verdict True=能回答/False=不能；None=调用或
             解析失败（调用方回退批次七阈值判定——已知基线，不新造行为）。
             usage_md 在响应解析失败时仍然返回（token 已烧，账不能丢）。
    注入防线：检索内容渲染进提示词前过 sanitize_context（批次四原则延伸——
    提示词渲染点即清洗点）；仲裁是内部判定不进生成链路，标记数不在此透出
    （generate 节点对 state 原始内容再清洗一次，计数口径不变）。
    """
    cleaned = []
    for ctx in contexts:
        text, _n = sanitize_context(ctx.get("content") or "")
        cleaned.append({**ctx, "content": text})
    try:
        out = _arbiter_chain().invoke({
            "question": question,
            "context": _format_context(cleaned)[:3000],   # 与 judge 同款截断（防超长）
        })
    except Exception as e:
        logger.warning("检索质量仲裁失败，回退阈值判定: %s", e)
        return None, None
    text, usage_md = out["text"], out["usage"]
    try:
        # 提取 JSON（契约 {"answerable": bool, "reason": str}；LLM 可能在前后加说明文字）
        start, end = text.find("{"), text.rfind("}") + 1
        parsed = json.loads(text[start:end])
        return bool(parsed.get("answerable")), usage_md
    except (ValueError, AttributeError) as e:
        logger.warning("仲裁响应解析失败，回退阈值判定: %s", e)
        return None, usage_md

def _prepare_query(state: QAState) -> dict:
    """查询理解第一跳（批次七）：多轮浓缩（指代消解），单轮直通零调用。

    - history 非空且开关开 → LCEL 浓缩链（REWRITE_MODEL，1 次调用）：
      "第二点展开说说"这类指代追问按字面检索必然跑偏，先浓缩成独立检索式
    - 单轮 / 开关关 → 直通，零额外调用（成本有界的第一层）
    - 浓缩失败（LLM 异常/空输出）→ 保留原问题继续（降级不阻断）
    """
    question = state["question"]
    if not (settings.AGENTIC_REWRITE_ENABLED and state.get("history")):
        return {"search_query": question, "rewrites": 0}
    try:
        out = _condense_chain().invoke({
            "history": _format_history(state["history"]),
            "question": question,
        })
        condensed, usage_md = out["text"], out["usage"]
    except Exception as e:
        logger.warning("查询浓缩失败，保留原问题继续: %s", e)
        condensed, usage_md = "", None
    search_query = condensed or question
    applied = 1 if search_query != question else 0
    if applied:
        logger.info("多轮查询浓缩: %r -> %r", question[:50], search_query[:80],
                    extra={"event": "query_condensed", "question": question[:50],
                           "search_query": search_query[:80]})
    return {"search_query": search_query, "rewrites": applied,
            "usage": _merge_usage(state.get("usage"), usage_md)}

def _log_weak(basis: str, hits: int, query: str) -> None:
    """弱检索判定日志（观测点统一：basis 区分判定依据，event 契约不变）。"""
    logger.info("弱检索判定（%s）", basis,
                extra={"event": "weak_retrieval", "basis": basis,
                       "hits": hits, "query": (query or "")[:50]})

def _grade(state: QAState) -> dict:
    """检索质量评估（批次八：两级信号，ADR-005）。

    批次七诊断：max 精排分与"金块是否在场"几乎无关（在场最低 0.153 / 缺席最高
    0.665，分数由域/语言/措辞主导）——任何单一阈值的假阳都压倒真弱（0.35 档
    实测 24:4）。改两级：
    - 快速通道（零 LLM）：
      空 → 弱（empty）；max ≥ GRADE_PASS_HIGH → 好（fast_pass）；
      max < GRADE_EDGE_LOW → 弱（fast_fail，深度噪声连仲裁都省）；
      无分数（精排降级）→ 不判弱（no_score_fail_open，批次七 fail-open 契约不变）
    - 边缘带 margin 快过（批次十三）：top1-top2 分差 ≥ GRADE_MARGIN_MIN → 好
      （fast_pass_margin，零 LLM——仅在仲裁开启时生效，批次七复现档不受影响）
    - 边缘带 → LLM 仲裁（这批切片能否回答；REWRITE_MODEL 轻模型 1 次调用）；
      仲裁失败回退批次七阈值语义（arbiter_error_fallback）——已知基线，不新造行为
    - GRADE_ARBITER_ENABLED=False → 纯阈值判定（threshold，批次七行为，A/B 归因用）
    开关关 → 不评估（kill switch = 批次六行为原样，信号也不产生）。
    grade_basis 记录判定依据（批次八观测契约：为什么判弱不再靠猜）。
    """
    if not settings.AGENTIC_REWRITE_ENABLED:
        return {"weak_retrieval": False, "grade_basis": ""}
    contexts = state.get("contexts") or []
    if not contexts:
        _log_weak("empty", 0, state.get("search_query"))
        return {"weak_retrieval": True, "grade_basis": "empty"}
    present = [float(c["rerank_score"]) for c in contexts
               if isinstance(c.get("rerank_score"), (int, float))]
    if not present:
        return {"weak_retrieval": False, "grade_basis": "no_score_fail_open"}
    max_score = max(present)
    if max_score >= settings.GRADE_PASS_HIGH:
        return {"weak_retrieval": False, "grade_basis": "fast_pass"}
    if max_score < settings.GRADE_EDGE_LOW:
        _log_weak("fast_fail", len(contexts), state.get("search_query"))
        return {"weak_retrieval": True, "grade_basis": "fast_fail"}
    if not settings.GRADE_ARBITER_ENABLED:
        weak = max_score < settings.RETRIEVAL_GRADE_THRESHOLD
        if weak:
            _log_weak("threshold", len(contexts), state.get("search_query"))
        return {"weak_retrieval": weak, "grade_basis": "threshold"}
    # ---- 批次十三（ADR-005 触发器 1 结案）：边缘带 margin 快过 ----
    # top1-top2 分差大 = 检索拿得准的相对信号（绝对分数不可校准，批次七教训）。
    # 阈值 0.10 由 62 条金标准离线重跑校准：快过 9 例三代存档逐例核对全部与
    # 现行为零结果差；gs-053（margin 0.078，改写真有收益）留在仲裁路径。
    # 放在仲裁开关分支之后：GRADE_ARBITER_ENABLED=False 是批次七行为复现档，
    # margin 不参与（A/B 归因基线不被污染）。本地精排降级时分数尺度不同，
    # 阈值按 gte-rerank 校准（与既有带宽阈值同一局限，见 ADR-005 修订记录）。
    ranked = sorted(present, reverse=True)
    if (settings.GRADE_MARGIN_ENABLED and len(ranked) >= 2
            and ranked[0] - ranked[1] >= settings.GRADE_MARGIN_MIN):
        return {"weak_retrieval": False, "grade_basis": "fast_pass_margin"}
    verdict, arb_usage = _arbiter_answerable(
        state.get("search_query") or state["question"], contexts)
    usage = _merge_usage(state.get("usage"), arb_usage)
    if verdict is None:
        weak = max_score < settings.RETRIEVAL_GRADE_THRESHOLD
        if weak:
            _log_weak("arbiter_error_fallback", len(contexts), state.get("search_query"))
        return {"weak_retrieval": weak, "grade_basis": "arbiter_error_fallback",
                "usage": usage}
    weak = not verdict
    basis = "arbiter:insufficient" if weak else "arbiter:answerable"
    if weak:
        _log_weak(basis, len(contexts), state.get("search_query"))
    return {"weak_retrieval": weak, "grade_basis": basis, "usage": usage}

def _route_after_grade(state: QAState) -> str:
    """条件边：弱检索且补救额度未用完 → rewrite，否则 generate。

    开关关时 grade 恒返回 weak=False，本边恒走 generate——kill switch 语义由
    grade 统一兜住，这里不再重复判开关。
    """
    if (state.get("weak_retrieval")
            and state.get("rewrite_rounds", 0) < settings.REWRITE_MAX_ROUNDS):
        return "rewrite"
    return "generate"

def _rewrite(state: QAState) -> dict:
    """补救改写（批次七）：弱检索时把查询术语化重写（同义扩展 + 去泛词），再检索一轮。

    攻批次六实测的三个短板：synonym 切片、跨语言 en 切片、全文通道泛词占坑。
    改写失败 → 保留原查询再检索一轮（降级不阻断；轮次照常消耗）。
    """
    query = state.get("search_query") or state["question"]
    try:
        out = _rewrite_chain().invoke({"query": query})
        rewritten, usage_md = out["text"], out["usage"]
    except Exception as e:
        logger.warning("查询改写失败，保留原查询继续: %s", e)
        rewritten, usage_md = "", None
    applied = 1 if rewritten and rewritten != query else 0
    search_query = rewritten if applied else query
    if applied:
        logger.info("补救改写: %r -> %r", query[:50], search_query[:80],
                    extra={"event": "query_rewritten",
                           "round": state.get("rewrite_rounds", 0) + 1,
                           "search_query": search_query[:80]})
    return {"search_query": search_query,
            "rewrite_rounds": state.get("rewrite_rounds", 0) + 1,
            "rewrites": state.get("rewrites", 0) + applied,
            "usage": _merge_usage(state.get("usage"), usage_md)}

def _generate(state: QAState, config: RunnableConfig) -> dict:
    """生成节点：ChatModel 消息式调用。config 必须透传给模型——
    LangGraph 的 messages 流式模式靠 config 里的回调链收到 token。

    提示词的 question 是用户原话（不是 search_query）——回答要对齐用户的问法；
    指代消解由提示词规则 6 在生成层兜底。

    注入防线（批次四）：检索内容渲染进提示词前过机制层清洗——疑似指令片段
    包上〔疑似指令片段：…〕标记（提示词规则 9 与之配对），片段数进图状态。
    清洗只作用于提示词文本；state["contexts"] 保持原始内容，sources 溯源
    展示的是文档原貌（显示层不是注入面）。

    熔断快败（批次十九）：熔断开启期 _QwenChatModel 抛 CircuitOpenError →
    落进既有 except 契约转 llm_error → api 层返回 degraded（带检索结果，
    秒级）。浓缩/改写/仲裁的调用方同样按各自既有降级分支快败，主链路不阻断。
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
            "usage": state.get("usage"),     # 保留浓缩/改写/仲裁的记账（覆盖语义下不能丢）
            "injection_flagged": 0,
        }

    llm = _make_llm(settings.QA_MODEL)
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
                    "usage": _merge_usage(state.get("usage"), usage_md),
                    "injection_flagged": flagged}
        return {
            "context_text": context_text,
            "answer": answer.strip(),
            "llm_error": "",
            "usage": _merge_usage(state.get("usage"), usage_md),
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
    """构建并编译问答图。返回 CompiledGraph（invoke/stream 双接口）。

    批次七：ADR-003 预留的条件边触发器按计划启用——grade 弱检索且额度未用完
    时回环 retrieve（REWRITE_MAX_ROUNDS 有界），控制流仍在代码里，
    是受控 workflow 不是自由 agent 循环（升级自主工具序列另立 ADR）。
    批次十八：六个节点统一经 _timed_node 包装——段级毫秒进 state["timings"]
    （执行过的节点键恒在；观测不改控制流，包装器零行为变更）。
    """
    g = StateGraph(QAState)
    g.add_node("prepare_query", _timed_node("condense_ms", _prepare_query))
    g.add_node("retrieve", _timed_node("retrieve_ms", _retrieve))
    g.add_node("grade", _timed_node("grade_ms", _grade))
    g.add_node("rewrite", _timed_node("rewrite_ms", _rewrite))
    g.add_node("generate", _timed_node("generate_ms", _generate))
    g.add_node("build_answer", _timed_node("build_ms", _build_answer))
    g.add_edge(START, "prepare_query")
    g.add_edge("prepare_query", "retrieve")
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", _route_after_grade,
                            {"rewrite": "rewrite", "generate": "generate"})
    g.add_edge("rewrite", "retrieve")
    g.add_edge("generate", "build_answer")
    g.add_edge("build_answer", END)
    return g.compile()

def ask(question: str, doc_name: str = "", top_k: int | None = None,
        query_vector: list[float] | None = None,
        history: list[dict] | None = None,
        allowed_groups: list[str] | None = None) -> QAState:
    """阻塞问答入口：graph.invoke 跑完整图，返回终态（/api/ask stream=false）。

    allowed_groups（批次十一 ACL）：可见分组前缀白名单，None = 不过滤（默认，
    评估 harness 与既有调用方的现行为）；api 层按调用方档位传入。
    终态带 timings（批次十八）：执行过的节点段级毫秒累积，api 层并入响应。
    llm_error 非空 = 降级（含熔断快败，批次十九：消息带"熔断"语义可辨识）。
    """
    graph = build_graph()
    result = graph.invoke({
        "question": question,
        "doc_name": doc_name,
        "top_k": top_k or settings.SEARCH_TOP_K,
        "search_query": "",
        "contexts": [],
        "rewrite_rounds": 0,
        "rewrites": 0,
        "weak_retrieval": False,
        "grade_basis": "",
        "query_vector": query_vector,
        "history": history or [],
        "allowed_groups": allowed_groups,
        "context_text": "",
        "answer": "",
        "sources": [],
        "llm_error": "",
        "usage": None,
        "timings": {},
        "injection_flagged": 0,
    })
    return result

def ask_stream(question: str, doc_name: str = "", top_k: int | None = None,
               query_vector: list[float] | None = None,
               history: list[dict] | None = None,
               allowed_groups: list[str] | None = None,
               session_id: str = ""):
    """流式问答入口：消费 graph.stream 的多模式事件，逐个产出 api 层事件 dict。

    真流式：LLM token 由 messages 模式从图内透出，到达即 yield。
    事件契约（api 层 SSE 客户端按此消费）：
      session   首个事件，带回 session_id（客户端续会话用）
      rewrite   查询理解改写了检索式（批次七；source=condense|corrective，带改写后
                的 query——客户端可忽略；排障与前端展示"已优化检索词"用）
      retrieved 检索完成，带 contexts——补救回环下可能出现多次，以最后一次为准
      delta     增量答案文本（顺序拼接即全量；只含生成节点 token，查询理解的
                message 事件被节点过滤掉，不进答案流）
      done      生成结束：全量 answer + sources + session_id + usage（批次二）
                + injection_flagged（批次四）+ rewrites / weak_retrieval（批次七）
                + grade_basis（批次八，判定依据可追溯）+ timings（批次十八段级毫秒）
      error     失败（之后不再有事件；批次四起带 injection_flagged 供计数；
                熔断开启期为秒级快败，detail 带"熔断"语义——批次十九）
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
            "search_query": "",
            "contexts": [],
            "rewrite_rounds": 0,
            "rewrites": 0,
            "weak_retrieval": False,
            "grade_basis": "",
            "query_vector": query_vector,
            "history": history,
            "allowed_groups": allowed_groups,
            "context_text": "",
            "answer": "",
            "sources": [],
            "llm_error": "",
            "usage": None,
            "timings": {},
            "injection_flagged": 0,
        },
        stream_mode=["messages", "updates"],
    )

    contexts: list[dict] = []
    chunks: list[str] = []
    sources: list[dict] = []
    usage: dict | None = None
    timings: dict[str, float] = {}
    flagged = 0
    weak = False
    grade_basis = ""
    rewrites = 0
    last_query = question
    try:
        for mode, payload in stream:
            if mode == "messages":
                msg_chunk, meta = payload
                # 只透出生成节点的 token：messages 模式对非流式 LLM 调用也会
                # 发出完整 AIMessage（实测）——浓缩/改写/仲裁的结果文本不得混进答案流
                if (meta or {}).get("langgraph_node") != "generate":
                    continue
                text = msg_chunk.content if isinstance(msg_chunk.content, str) else ""
                if text:
                    chunks.append(text)
                    yield {"type": "delta", "text": text}
            elif mode == "updates":
                # 节点回传键均为契约字段（QAState），.get(键, 现值) 足够——
                # 两个例外：generate 的 usage（None 表示本节点无更新，保留旧值）；
                # timings（批次十八）：包装器回传的是 state 累计值——直接覆盖，
                # 最后一个节点的累计即全图分段（再合并会把同一笔耗时加两遍）
                for node_name, update in payload.items():
                    if "timings" in update:
                        timings = dict(update["timings"])
                    if node_name == "prepare_query":
                        rewrites = update.get("rewrites", 0)
                        new_query = update.get("search_query") or question
                        if new_query != question:
                            last_query = new_query
                            yield {"type": "rewrite", "source": "condense",
                                   "query": new_query}
                    elif node_name == "rewrite":
                        rewrites = update.get("rewrites", rewrites)
                        new_query = update.get("search_query") or last_query
                        if new_query != last_query:
                            last_query = new_query
                            yield {"type": "rewrite", "source": "corrective",
                                   "query": new_query}
                    elif node_name == "grade":
                        weak = update.get("weak_retrieval", False)
                        grade_basis = update.get("grade_basis", grade_basis)
                    elif node_name == "retrieve":
                        contexts = update.get("contexts", [])
                        yield {"type": "retrieved", "contexts": contexts}
                    elif node_name == "generate":
                        usage = update.get("usage") or usage          # None = 无更新，保留旧值
                        flagged = update.get("injection_flagged", 0)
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
           "session_id": session_id, "usage": usage, "injection_flagged": flagged,
           "rewrites": rewrites, "weak_retrieval": weak, "grade_basis": grade_basis,
           "timings": timings}
