"""LangGraph 问答编排。

图节点：prepare_query -> retrieve -> grade -> (rewrite -> retrieve) -> generate -> build_answer。
ask() 为阻塞入口，ask_stream() 为流式入口。节点之间只通过 QAState 传递数据。
"""
import inspect
import json
import re
import time
from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableConfig
from langgraph.graph import StateGraph, START, END

from agent.chat_models import make_llm
from agent.prompts.qa_prompt import QA_SYSTEM_PROMPT, QA_USER_PROMPT
from agent.prompts.grade_prompt import ARBITER_SYSTEM_PROMPT, ARBITER_USER_PROMPT
from agent.prompts.rewrite_prompt import (
    CONDENSE_SYSTEM_PROMPT, CONDENSE_USER_PROMPT,
    REWRITE_SYSTEM_PROMPT, REWRITE_USER_PROMPT,
)
from config.settings import settings
from utils.logger import get_logger
from utils.sanitize import sanitize_context
from utils.timing import capture_segments, merge_timings

logger = get_logger("agent.graph")

class QAState(TypedDict):
    """问答图的状态契约：节点间只通过这个字典传递数据。"""
    question: str                    # 用户问题原话（生成提示词始终用它）
    doc_name: str                    # 可选文档过滤（"" = 不过滤）
    top_k: int                       # 返回切片数
    search_query: str                # 实际用于检索的查询（浓缩/改写后）
    contexts: list[dict]             # 检索切片（searcher 返回结构，原始内容；补救回环后为两轮合并）
    rewrite_rounds: int              # 已执行的补救改写轮数（有界）
    rewrites: int                    # 已应用的查询改写次数（浓缩+补救，api 层计数用）
    weak_retrieval: bool             # 最终检索是否仍判弱（质量残差信号）
    grade_basis: str                 # 最终检索的判定依据（empty/fast_pass/fast_fail/
                                     # threshold/arbiter:answerable/arbiter:insufficient/
                                     # arbiter_error_fallback/no_score_fail_open；kill switch 关 = ""）
    query_vector: list[float] | None  # 问题向量（复用：知识库检索 + 会话召回；改写后的新查询重新向量化）
    history: list[dict]              # 装配好的对话历史 [{"role","content"}]
    allowed_groups: list[str] | None  # 可见分组前缀白名单（ACL；None = 不过滤，
                                     # 检索节点原样透传 recall 层，SQL 层收窄）
    context_text: str                # 编号后的检索内容文本（已清洗）
    answer: str                      # LLM 生成的答案原文
    sources: list[dict]              # 溯源结构（引用解析结果）
    llm_error: str                   # LLM 调用失败信息（空 = 成功；熔断快败时为熔断提示）
    usage: dict | None               # 本轮全部 LLM 调用的 token 用量累计（生成+浓缩+改写+仲裁，起合并记账）
    timings: dict[str, float]        # 段级耗时（ADR-014）：执行过的节点毫秒累积，
                                     # 键名契约见 utils.timing（检索子段由 retrieve 节点并入）
    injection_flagged: int           # 本轮检索内容中被清洗机制标记的疑似指令片段数

def _timed_node(name: str, fn):
    """节点计时包装器：墙钟毫秒写进 state["timings"] 累积。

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
    第二轮（补救后）与第一轮结果合并：后轮优先（ADR-005）——
    rerank_score 跨查询不可比，不再按分数取优（gs-069 教训）。

    段级耗时：searcher 内部的子段（recall/rerank/vector/fulltext/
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
        return ("（无历史——本轮是会话首轮。若用户问题提到\"上面/刚才/之前\"的内容，"
                "那些内容并不存在：绝不编造，向用户说明这是新会话、尚无上文，"
                "请先描述具体问题）")
    lines = []
    for i, msg in enumerate(history, 1):
        role = "用户" if msg.get("role") == "user" else "助手"
        lines.append(f"{i}. {role}: {(msg.get('content') or '').strip()[:500]}")
    return "\n".join(lines)

def _merge_usage(state_usage: dict | None, add: dict | None) -> dict | None:
    """把一次 LLM 调用的 usage 并入累计值（原则：所有调用都进账本）。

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

def _query_chain(system_prompt: str, user_prompt: str,
                 temperature: float | None = None):
    """查询理解链工厂（LCEL）：prompt | 轻模型（强制非流式）| 取文本+usage。

    浓缩/改写/仲裁共用这条装配线，四个不变量收拢一处：流式隔离、轻模型选择、
    usage 取回、判定锁温（temperature 只由仲裁传入）——改公共行为只改这里。
    函数内构建（每次调用新建）：设置读取与测试替换都走 make_llm 工厂，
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
            | make_llm(settings.REWRITE_MODEL, temperature=temperature).bind(stream=False)
            | _pick_response)

def _condense_chain():
    """多轮浓缩链：追问 + 历史 → 独立检索式（多轮指代消解）。"""
    return _query_chain(CONDENSE_SYSTEM_PROMPT, CONDENSE_USER_PROMPT)

def _rewrite_chain():
    """补救改写链：弱检索查询 → 术语化重写（同义扩展 + 去泛词）。"""
    return _query_chain(REWRITE_SYSTEM_PROMPT, REWRITE_USER_PROMPT)

def _arbiter_chain():
    """检索质量仲裁链：边缘带分数的可回答性判定（轻模型，1 次调用）。

    temperature=0——判定可复现（gs-048 探针：默认温度下同一输入三次
    判定 [True, False, False]，评估尺子带采样噪声）。"""
    return _query_chain(ARBITER_SYSTEM_PROMPT, ARBITER_USER_PROMPT, temperature=0.0)

def _arbiter_answerable(question: str, contexts: list[dict]) -> tuple[bool | None, dict | None]:
    """边缘带仲裁：这批检索切片能否回答该查询？

    :param question: 检索意图（search_query——浓缩后的自包含形态，多轮指代已消解；
                     用它而不是用户原话，仲裁判的是"检索有没有找对东西"）
    :return: (verdict, usage_md)。verdict True=能回答/False=不能；None=调用或
             解析失败（调用方回退阈值判定——已知基线，不新造行为）。
             usage_md 在响应解析失败时仍然返回（token 已烧，账不能丢）。
    注入防线：检索内容渲染进提示词前过 sanitize_context（原则延伸——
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
    """查询理解第一跳：多轮浓缩（指代消解），单轮直通零调用。

    - history 非空且开关开 → LCEL 浓缩链（轻模型，1 次调用）：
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
    """检索质量评估（两级信号，ADR-005）。

    诊断：max 精排分与"金块是否在场"几乎无关（在场最低 0.153 / 缺席最高
    0.665，分数由域/语言/措辞主导）——任何单一阈值的假阳都压倒真弱（0.35 档
    实测 24:4）。改两级：
    - 快速通道（零 LLM）：
      空 → 弱（empty）；max ≥ GRADE_PASS_HIGH → 好（fast_pass）；
      max < GRADE_EDGE_LOW → 弱（fast_fail，深度噪声连仲裁都省）；
      无分数（精排降级）→ 不判弱（no_score_fail_open，fail-open 契约不变）
    - 边缘带 margin 快过：top1-top2 分差 ≥ GRADE_MARGIN_MIN → 好
      （fast_pass_margin，零 LLM——仅在仲裁开启时生效，复现档不受影响）
    - 边缘带 → LLM 仲裁（这批切片能否回答；轻模型 1 次调用）；
      仲裁失败回退阈值语义（arbiter_error_fallback）——已知基线，不新造行为
    - GRADE_ARBITER_ENABLED=False → 纯阈值判定（threshold，行为，A/B 归因用）
    开关关 → 不评估（kill switch = 行为原样，信号也不产生）。
    grade_basis 记录判定依据（观测契约：为什么判弱不再靠猜）。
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
    # ---- （ADR-005 触发器 1 结案）：边缘带 margin 快过 ----
    # top1-top2 分差大 = 检索拿得准的相对信号（绝对分数不可校准，教训）。
    # 阈值 0.10 由 62 条金标准离线重跑校准：快过 9 例三代存档逐例核对全部与
    # 现行为零结果差；gs-053（margin 0.078，改写真有收益）留在仲裁路径。
    # 放在仲裁开关分支之后：GRADE_ARBITER_ENABLED=False 是行为复现档，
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
    """补救改写：弱检索时把查询术语化重写（同义扩展 + 去泛词），再检索一轮。

    攻实测的三个短板：synonym 切片、跨语言 en 切片、全文通道泛词占坑。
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

    注入防线：检索内容渲染进提示词前过机制层清洗——疑似指令片段
    包上〔疑似指令片段：…〕标记（提示词规则 9 与之配对），片段数进图状态。
    清洗只作用于提示词文本；state["contexts"] 保持原始内容，sources 溯源
    展示的是文档原貌（显示层不是注入面）。

    熔断快败：熔断开启期 ChatModel 实现抛 CircuitOpenError →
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

    llm = make_llm(settings.QA_MODEL)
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

    ADR-003 预留的条件边触发器按计划启用——grade 弱检索且额度未用完
    时回环 retrieve（REWRITE_MAX_ROUNDS 有界），控制流仍在代码里，
    是受控 workflow 不是自由 agent 循环（升级自主工具序列另立 ADR）。
    六个节点统一经 _timed_node 包装——段级毫秒进 state["timings"]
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

    allowed_groups（ACL）：可见分组前缀白名单，None = 不过滤（默认，
    评估 harness 与既有调用方的现行为）；api 层按调用方档位传入。
    终态带 timings：执行过的节点段级毫秒累积，api 层并入响应。
    llm_error 非空 = 降级（含熔断快败，消息带"熔断"语义可辨识）。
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
      rewrite   查询理解改写了检索式（source=condense|corrective，带改写后
                的 query——客户端可忽略；排障与前端展示"已优化检索词"用）
      retrieved 检索完成，带 contexts——补救回环下可能出现多次，以最后一次为准
      delta     增量答案文本（顺序拼接即全量；只含生成节点 token，查询理解的
                message 事件被节点过滤掉，不进答案流）
      done      生成结束：全量 answer + sources + session_id + usage
                + injection_flagged+ rewrites / weak_retrieval
                + grade_basis（判定依据可追溯）+ timings（段级毫秒）
      error     失败（之后不再有事件；起带 injection_flagged 供计数；
                熔断开启期为秒级快败，detail 带"熔断"语义——九）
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
                # timings：包装器回传的是 state 累计值——直接覆盖，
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
