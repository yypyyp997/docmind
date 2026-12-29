"""api/main.py v2：settings 化 + 结构化请求日志中间件。

相对 v1 的变化：
- 配置全部走 config.settings（load_dotenv/os.getenv 私用清零）
- LOG_LEVEL/LOG_FORMAT 环境变量可控（LOG_FORMAT=json 生产结构化）
- 请求日志中间件：方法/路径/状态码/耗时一次成型（/health 降噪跳过）
- 认证失败与降级事件进日志（security 事件可审计）

批次一（并发防护）：
- make_rate_limiter 限流依赖工厂，挂 /api/ask 与 /api/search：
  认证态按 API-Key 哈希计数、匿名/开发态按来源 IP 计数；超限 429 + Retry-After；
  Redis 不可用放行（降级方向：故障不拦客）

批次二（可观测性）：
- request_id 全链路：透传/生成 X-Request-Id → contextvars → 日志自动携带 → 响应头返回
- token 用量记账：dashscope usage → Redis 三维度（会话/密钥/全局），写入方 storage.usage
- GET /api/usage（用量查询）、GET /api/stats（请求/降级/检空/限流拒绝计数）

批次四（注入防线 + 响应缓存）：
- /api/ask 接响应缓存：键 = 知识库版本 + 问题 + 历史指纹（多轮正确性要求——
  历史不进键会把追问答成首轮答案）；入库/删除在 storage 层递增版本即失效，
  TTL 是时间维度的兜底；RESPONSE_CACHE_ENABLED 是 kill switch
- 缓存命中跳过检索与 LLM（usage 为 None——不造数据），JSON 直接返回、
  SSE 按事件契约重放（session → retrieved → delta → done），会话照常持久化
  （否则下一轮历史缺一轮）
- 注入计数：图状态的 injection_flagged（本轮被清洗机制标记的疑似指令片段数）
  → stats.injection_flagged + 响应体/.done 事件透出（可观测增量字段，客户端可忽略）

批次十一（检索侧分组权限 ACL，ADR-008）：
- 档位 public < team < restricted：匿名/开发态 = public，主 API_KEY = restricted
  （全量，向后兼容），API_KEY_CLEARANCES 映射钥匙 → 指定档位（也参与认证）
- ask/search 按调用方档位把可见分组白名单传进检索层（SQL 前缀过滤，两条召回
  通道同源收窄）；ACL_ENABLED=False 或评估 harness 直连 agent 层 = 不过滤（现行为）
- 响应缓存键加档位段——restricted 的答案不能 replay 给低档位调用方

批次十二（会话越权校验，ADR-009）：
- 会话归属登记 chat_sessions（owner = 调用方身份 key:哈希 / anon）；续会话
  先验归属：不是你的 → 404（不泄露存在性）；查无归属行（存量旧会话/捏造 ID）
  → 同样 404（fail-closed，宁可作废不可越权）
- 校验在 api_ask 分叉之前——阻塞/流式/缓存重放三条路径单点覆盖；被拒请求
  在 embedding 调用之前返回（不花冤枉钱）
- SESSION_OWNERSHIP_ENABLED 总开关（关 = 现行为）；存储失败按拒绝处理

批次十八（段级耗时观测，ADR-014）：
- /api/ask 与 /api/search 响应体带 timings 字段（SSE 在 done 事件）：进程内
  段级毫秒，键名契约见 utils.timing——api 前置的向量化（embed_ms）由本层
  capture 后并入图内段级；缓存命中只花了向量化，timings 如实只有 embed_ms
- 每次问答落一条 ask_segments 日志（JSON 与流式 finally 各一处）——
  "从请求到 SQL"三层证据链的中间层：bench_load（端到端）↔ timings（本层）
  ↔ slow_queries（SQL 层）

批次十九（LLM 供应商熔断，ADR-015）：
- 供应商故障的显式行为在本层收口为三种（全部秒级，不再有分钟级白等或 500 裸栈）：
  ① 生成熔断快败：图层熔断开启 → llm_error 带"熔断"语义 → status=degraded
     响应（检索结果保留）——降级路径是批四既有契约，本层零新增分支
  ② 流式熔断快败：error 事件秒级（detail 带"熔断"语义）
  ③ 向量化失败显式 503：EmbeddingError 在 api_ask/api_search 捕获——
     嵌入不进熔断闸（单次调用天然快败），503 + embed_degraded 计数 + 日志
- /api/health/deep 增 llm_breaker 字段（三态 + 连续失败数 + 冷却剩余秒）——
  运维与负载均衡可直接读供应商健康；/api/stats 增 llm_breaker_open /
  llm_breaker_rejected / embed_degraded 三个计数
"""
import hashlib
import json
import logging
import time
import uuid

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from config.settings import groups_for_clearance, settings
from utils.logger import get_logger, request_id_var
from utils.timing import capture_segments, merge_timings, segment
from pathlib import Path
from fastapi.staticfiles import StaticFiles

logger = get_logger("api")

API_KEY = settings.API_KEY.get_secret_value()    # SecretStr -> 真实值（空 = 开发模式）

app = FastAPI(
    title="DocMind API",
    description="企业文档知识库：语义检索 + 入库管理",
    version="0.4.0",
)

# 批次二十六：演示前端（web/ 三文件，无构建链）；__file__ 锚定不依赖 WORKDIR（工作目录）
app.mount("/app", StaticFiles(directory=str(Path(__file__).resolve().parent.parent / "web"), html=True), name="demo")


@app.middleware("http")
async def request_logging(request: Request, call_next):
    """请求日志 + request_id 全链路 + 请求计数。健康检查降噪（不计数不打日志）。"""
    if request.url.path == "/health":
        return await call_next(request)
    # request_id：优先透传上游/网关生成的（长度封顶防头滥用），否则本服务生成
    request_id = (request.headers.get("x-request-id") or "").strip()[:64] \
        or uuid.uuid4().hex[:16]
    request_id_var.set(request_id)
    from storage.cache import incr_counter
    from storage.usage import STATS_REQUESTS
    incr_counter(STATS_REQUESTS)
    started = time.perf_counter()
    response = await call_next(request)
    latency_ms = round((time.perf_counter() - started) * 1000)
    response.headers["X-Request-Id"] = request_id
    logger.info(
        "%s %s -> %s %sms",
        request.method, request.url.path, response.status_code, latency_ms,
        extra={"path": request.url.path, "status": response.status_code,
               "latency_ms": latency_ms, "request_id": request_id},
    )
    return response


def _caller_clearance(x_api_key: str) -> str | None:
    """调用方权限档位（批次十一 ACL，ADR-008）。None = 不过滤（ACL 关闭时）。

    判定顺序（先具体后兜底，拿不准往低档靠——fail-safe 方向）：
    - ACL 关（ACL_ENABLED=False）→ None（全量，等于批次十一前行为）
    - 开发态（API_KEY 未配置）→ public（本地调试只看公开语料，不再匿名全量）
    - 带钥匙但为空 / 未知钥匙 → public
    - 档位映射命中 → 映射档位
    - 主钥匙 → restricted（全量，向后兼容）
    """
    if not settings.ACL_ENABLED:
        return None
    if not API_KEY:
        return "public"
    key = (x_api_key or "").strip()
    if not key:
        return "public"
    mapped = settings.API_KEY_CLEARANCES.get(key)
    if mapped:
        return mapped
    if key == API_KEY:
        return "restricted"
    return "public"


def verify_api_key(x_api_key: str = Header(default="")) -> None:
    """API Key 认证依赖。未配置 API_KEY 时跳过认证（开发模式）。

    批次十一：档位映射钥匙与主钥匙同权通过认证——映射只决定能看什么
    （_caller_clearance），不改变有没有资格调用。空串守卫防映射含空钥匙
    被匿名请求利用。"""
    if not API_KEY:
        return
    if x_api_key and (x_api_key == API_KEY or x_api_key in settings.API_KEY_CLEARANCES):
        return
    logger.warning("认证失败", extra={"event": "auth_failed"})
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="无效的 API Key",
    )


def _key_hash(x_api_key: str) -> str | None:
    """认证态判定 + Key 哈希（不落原始密钥）：有效 Key → 16 位十六进制，否则 None。

    批次十一：映射钥匙与主钥匙同权参与哈希——限流与用量记账按钥匙身份区分，
    映射钥匙不再与匿名混在一个桶里。"""
    key = (x_api_key or "").strip()
    if API_KEY and key and (key == API_KEY or key in settings.API_KEY_CLEARANCES):
        return hashlib.sha256(key.encode()).hexdigest()[:16]
    return None


def _caller_key_id(x_api_key: str) -> str:
    """用量记账的 key 维度身份：认证态 key:{哈希}，匿名 anon。"""
    key_hash = _key_hash(x_api_key)
    return f"key:{key_hash}" if key_hash else "anon"


def make_rate_limiter(scope: str):
    """限流依赖工厂（批次一：并发防护第一件套）。

    用法：dependencies=[Depends(make_rate_limiter("ask"))]——每个路由一个
    独立作用域（ask 与 search 的配额互不挤占）。
    - 身份维度：认证态按 API-Key 的 SHA-256 前 16 位十六进制计数（不落原始密钥）；
      匿名/开发态按来源 IP 计数（取 X-Forwarded-For 首段——前提是部署在可信反代
      之后、XFF 由反代覆写；直连部署时该头可被伪造，属已知局限）
    - 配额：ask 区分认证态（RATE_LIMIT_ASK_AUTH）与匿名态（RATE_LIMIT_ASK_ANON），
      search 统一用 RATE_LIMIT_SEARCH；窗口统一 RATE_LIMIT_WINDOW_SECONDS
    - 超限 → 429 + Retry-After（秒）+ 限流拒绝计数进 stats；Redis 不可用 → 放行
    """
    def _rate_limit(request: Request, x_api_key: str = Header(default="")) -> None:
        from storage.cache import check_rate_limit, incr_counter
        from storage.usage import STATS_RATE_LIMITED
        key_hash = _key_hash(x_api_key)
        if scope == "ask":
            limit = (settings.RATE_LIMIT_ASK_AUTH if key_hash
                     else settings.RATE_LIMIT_ASK_ANON)
        else:
            limit = settings.RATE_LIMIT_SEARCH
        if key_hash:
            identity = "key:" + key_hash
        else:
            forwarded = request.headers.get("x-forwarded-for", "")
            ip = (forwarded.split(",")[0].strip() if forwarded
                  else (request.client.host if request.client else "unknown"))
            identity = "ip:" + ip
        allowed = check_rate_limit(
            f"ratelimit:{scope}:{identity}",
            limit=limit,
            window=settings.RATE_LIMIT_WINDOW_SECONDS,
        )
        if not allowed:
            incr_counter(STATS_RATE_LIMITED)
            logger.warning("限流触发", extra={
                "event": "rate_limited", "scope": scope, "path": request.url.path})
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="请求过于频繁，请稍后再试",
                headers={"Retry-After": str(settings.RATE_LIMIT_WINDOW_SECONDS)},
            )
    return _rate_limit

@app.get("/health")
def health():
    """存活探针（无认证——负载均衡/容器编排用）"""
    # 批次二十六：三通道档位（ADR-020）供演示页徽标展示；仅档位字符串无敏感信息
    return {"status": "ok",
            "llm_provider": settings.LLM_PROVIDER,
            "embed_provider": settings.EMBED_PROVIDER,
            "rerank_engine": settings.RERANK_ENGINE}

@app.get("/health/deep", dependencies=[Depends(verify_api_key)])
def health_deep():
    """深度健康：PG、Redis 连通探针 + 连接池指标 + LLM 熔断状态（批次十九）。

    llm_breaker 字段：三态（closed/open/half_open）+ 连续失败数 + 冷却剩余秒——
    供应商健康一读即知；运维可据此摘流量，负载均衡可据此调整权重。
    读状态失败不影响其余探针（观测字段绝不拖垮健康端点）。"""
    pg_ok, redis_ok = False, False
    try:
        from storage.db import get_connection, pool_stats
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                pg_ok = True
    except Exception as e:
        logger.warning("PG 探针失败: %s", e)
    try:
        from storage.cache import _get_client
        redis_ok = _get_client() is not None
    except Exception as e:
        logger.warning("Redis 探针失败: %s", e)
    try:
        from utils.circuit_breaker import get_chat_breaker
        llm_breaker = get_chat_breaker().snapshot()
    except Exception as e:
        logger.warning("熔断状态读取失败: %s", e)
        llm_breaker = None
    return {
        "status": "ok" if pg_ok else "degraded",
        "postgres": pg_ok,
        "redis": redis_ok,
        "pool": pool_stats(),          # 批次十四：池指标（池关 = null）
        "llm_breaker": llm_breaker,    # 批次十九：熔断三态快照
    }


# ---------- 请求/响应模型 ----------

class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    top_k: int = Field(3, ge=1, le=20)
    doc_name: str = ""
    use_rerank: bool = True


class IngestRequest(BaseModel):
    path: str = Field(..., description="文档绝对路径（服务与解析同机的部署形态）")

class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500)
    doc_name: str = ""
    top_k: int = Field(3, ge=1, le=20)
    session_id: str = ""     # 多轮：回传上次响应的 session_id 续会话；空 = 新会话
    stream: bool = False     # true = SSE 真流式；false = 完整 JSON（默认）

def _sse(event: dict) -> str:
    """SSE 帧编码：data: {json}\n\n（ensure_ascii=False 保中文直读；换行由 JSON 转义，帧结构安全）。"""
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

@app.post("/api/search", dependencies=[Depends(make_rate_limiter("search")), Depends(verify_api_key)])
def api_search(req: SearchRequest, x_api_key: str = Header(default="")):
    """语义检索（rerank 可选开关）。批次十一 ACL：结果按调用方档位过滤
    （SQL 层分组前缀白名单，两条召回通道同源收窄）。
    timings（批次十八）：embed/vector/recall/rerank 段级毫秒——检索端点是
    纯基建（无 LLM），它的分段就是"检索与精排各占多少"的直接答案。
    批次十九：向量化失败显式 503（嵌入不进熔断闸——单次调用天然快败，
    供应商故障期不再 500 裸栈）。
    """
    from retrieval.searcher import search, search_with_rerank
    from storage.embedder import EmbeddingError

    allowed_groups = groups_for_clearance(_caller_clearance(x_api_key))
    try:
        with capture_segments() as timings:
            if req.use_rerank:
                results = search_with_rerank(req.query, recall_k=settings.RECALL_K,
                                             top_n=req.top_k, doc_name=req.doc_name or None,
                                             allowed_groups=allowed_groups)
            else:
                results = search(req.query, top_k=req.top_k, doc_name=req.doc_name or None,
                                 allowed_groups=allowed_groups)
    except EmbeddingError as e:
        from storage.cache import incr_counter
        from storage.usage import STATS_EMBED_DEGRADED
        incr_counter(STATS_EMBED_DEGRADED)
        logger.warning("向量化失败（供应商故障），显式拒绝", extra={
            "event": "embed_degraded", "detail": str(e)[:200]})
        raise HTTPException(status_code=503,
                            detail=f"向量化服务暂不可用，请稍后重试（{str(e)[:120]}）")

    return {
        "query": req.query,
        "results": results,
        "timings": dict(timings),   # 段级毫秒（批次十八）；键缺席 = 该段未执行
        "latency_ms": 0,        # 由中间件统一记录（响应头 X-Process-Time-ms）
    }


@app.post("/api/ingest", dependencies=[Depends(verify_api_key)])
def api_ingest(req: IngestRequest):
    """文档入库：解析 → 切分 → 向量化 → 存储（增量，哈希相同跳过）"""
    from ingest.factory import get_parser
    from chunking.splitter import split_blocks
    from storage.document_store import save_document, compute_hash

    path = __import__("pathlib").Path(req.path)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"文件不存在: {req.path}")

    try:
        blocks = get_parser(str(path)).parse(str(path))
        chunks = split_blocks(blocks)
        file_hash = compute_hash(path.read_text(encoding="utf-8", errors="ignore"))
        saved = save_document(path.name, chunks, content_hash=file_hash)
    except Exception as e:
        logger.error("入库失败: %s %s", req.path, e, exc_info=True)
        raise HTTPException(status_code=500, detail=f"入库失败: {e}")

    if saved == 0:
        return {"status": "skipped", "doc_name": path.name, "detail": "内容未变（哈希相同）"}
    return {"status": "ingested", "doc_name": path.name,
            "blocks": len(blocks), "chunks": len(chunks)}


@app.get("/api/documents", dependencies=[Depends(verify_api_key)])
def api_documents():
    """文档清单"""
    from storage.document_store import list_documents
    return list_documents()


@app.delete("/api/documents/{doc_name}", dependencies=[Depends(verify_api_key)])
def api_delete_document(doc_name: str):
    """删除文档（级联删除 Chunk）"""
    from storage.document_store import delete_document, get_document_chunks
    existing = get_document_chunks(doc_name)
    if not existing:
        raise HTTPException(status_code=404, detail=f"文档不存在: {doc_name}")
    deleted = delete_document(doc_name)
    return {"status": "deleted", "doc_name": doc_name, "chunks_removed": deleted}

@app.post("/api/ask", dependencies=[Depends(make_rate_limiter("ask")), Depends(verify_api_key)])
def api_ask(req: AskRequest, x_api_key: str = Header(default="")):
    """文档问答：完整 RAG 链路（检索 → 生成 → 引用溯源）。

    两种响应形态（同一端点，stream 参数切换）：
    - stream=false（默认）：完整 JSON——answer + sources + session_id + usage
      + injection_flagged（批次四）+ timings（批次十八段级毫秒）
    - stream=true：SSE 真流式——session → retrieved → delta×N → done；失败 → error
      （done 事件带 usage、injection_flagged、timings 字段）
    多轮对话：带 session_id 按分层记忆装配历史；不带则新建会话并回传 session_id。
    用量记账（批次二）：LLM 调用成功后 token 用量落 Redis 三维度；
    降级/检空计数进 stats（Redis 不可用全部静默跳过）。
    响应缓存（批次四）：命中跳过检索与 LLM；usage 为 None（无调用不造数据）；
    timings 如实只剩 embed_ms（缓存探测前唯一真实执行的开销）。
    段级耗时（批次十八）：图内各节点毫秒由 state["timings"] 回传，本层把
    api 前置的向量化并入——一次请求"检索/精排/生成各占多少"直接可读。
    供应商故障的显式行为（批次十九，ADR-015）：生成熔断快败 → status=degraded
    响应带检索结果（秒级）；流式 → error 事件（秒级）；向量化失败 → 503
    （嵌入不进熔断闸：单次调用天然快败，不再 500 裸栈）。
    """
    from agent.graph import ask, ask_stream
    from storage.cache import cache_get, cache_set, get_kb_version, incr_counter
    from storage.chat_store import (assemble_history, bind_session_owner,
                                    get_session_owner, new_session_id, save_exchange)
    from storage.embedder import EmbeddingError, embed_texts
    from storage.usage import (STATS_CACHE_HITS, STATS_DEGRADED,
                               STATS_EMPTY_RETRIEVAL, STATS_EMBED_DEGRADED,
                               STATS_INJECTION_FLAGGED, STATS_STREAM_ABORTED,
                               record_usage)

    key_id = _caller_key_id(x_api_key)
    # ---- 会话归属（批次十二，ADR-009）：续会话先验归属（404 不泄露存在性），
    # 新会话登记归属；校验放在 embedding 之前，被拒请求不花模型调用 ----
    if req.session_id and settings.SESSION_OWNERSHIP_ENABLED:
        if get_session_owner(req.session_id) != key_id:
            logger.warning("会话越权拒绝", extra={
                "event": "session_forbidden", "session_fp": req.session_id[:8]})
            raise HTTPException(status_code=404, detail="会话不存在或无权访问")
    session_id = req.session_id or new_session_id()
    if settings.SESSION_OWNERSHIP_ENABLED:
        bind_session_owner(session_id, key_id)    # 新会话登记；续会话幂等不覆盖
    # api 前置向量化也是真实开销（批次十八）：capture 后并入响应 timings——
    # 不并入的话 sum(段级) 比端到端总耗时少一截，证据链对不上账。
    # 批次十九：向量化失败显式 503（供应商向量化端点故障期不再 500 裸栈）。
    try:
        with capture_segments() as pre_timings, segment("embed_ms"):
            query_vector = embed_texts([req.question.strip()])[0]
    except EmbeddingError as e:
        incr_counter(STATS_EMBED_DEGRADED)
        logger.warning("向量化失败（供应商故障），显式拒绝", extra={
            "event": "embed_degraded", "detail": str(e)[:200]})
        raise HTTPException(status_code=503,
                            detail=f"向量化服务暂不可用，请稍后重试（{str(e)[:120]}）")
    history = assemble_history(session_id, query_vector) if req.session_id else []
    clearance = _caller_clearance(x_api_key)          # 批次十一 ACL：调用方档位
    allowed_groups = groups_for_clearance(clearance)  # None = 不过滤（ACL 关或 restricted 满档）
    request_id = request_id_var.get()   # 流式段在新任务里执行，需显式恢复请求上下文

    # ---- 响应缓存探测（批次四）----
    # 键 = 知识库版本 + 调用方档位 + 问题 + 历史指纹。历史必须进指纹：同一问题
    # 在不同会话上下文里答案可以不同，只按 (query, 库版本) 缓存会把追问答成
    # 首轮答案；档位必须进键（批次十一）——restricted 缓存的答案不能 replay 给
    # 低档位调用方（缓存键失配 = 天然未授权，旧条目 TTL 兜底过期）。
    # 版本失效靠 storage 层入库/删除递增（cache.KB_VERSION_KEY），TTL 是时间兜底。
    cache_key = ""
    cached = None
    if settings.RESPONSE_CACHE_ENABLED:
        history_fp = hashlib.sha256(json.dumps(
            history, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        digest = hashlib.sha256(
            f"{req.question.strip()}|{history_fp}".encode("utf-8")).hexdigest()[:24]
        cache_key = f"resp:{get_kb_version()}:{clearance or 'all'}:{digest}"
        raw = cache_get(cache_key)
        if raw:
            try:
                candidate = json.loads(raw)
            except (TypeError, ValueError):
                candidate = None
            if candidate and candidate.get("answer"):
                cached = candidate

    if cached:
        incr_counter(STATS_CACHE_HITS)
        save_exchange(session_id, req.question, cached["answer"], query_vector)
        logger.info("响应缓存命中", extra={"event": "cache_hit"})
        if req.stream:
            def _replay_stream():
                request_id_var.set(request_id)
                yield _sse({"type": "session", "session_id": session_id})
                yield _sse({"type": "retrieved", "contexts": cached.get("contexts", [])})
                yield _sse({"type": "delta", "text": cached["answer"]})
                yield _sse({"type": "done",
                            "answer": cached["answer"],
                            "sources": cached.get("sources", []),
                            "session_id": session_id,
                            "usage": None,
                            "injection_flagged": cached.get("injection_flagged", 0),
                            "timings": dict(pre_timings)})   # 只花了向量化，如实记录
            return StreamingResponse(
                _replay_stream(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        return {
            "status": "ok",
            "query": req.question,
            "answer": cached["answer"],
            "sources": cached.get("sources", []),
            "contexts": cached.get("contexts", []),
            "session_id": session_id,
            "usage": None,           # 缓存命中没有 LLM 调用——不造数据
            "injection_flagged": cached.get("injection_flagged", 0),
            "timings": dict(pre_timings),   # 缓存命中只花了向量化（批次十八）
        }

    if req.stream:
        def _event_stream():
            request_id_var.set(request_id)
            final = None
            retrieved_contexts: list[dict] = []
            aborted = False
            try:
                for event in ask_stream(req.question, doc_name=req.doc_name,
                                        top_k=req.top_k, query_vector=query_vector,
                                        history=history, allowed_groups=allowed_groups,
                                        session_id=session_id):
                    if event["type"] == "done":
                        # 批次十八：api 前置向量化并入图内段级（图侧 timings 已是
                        # 全图累计值——包装器逐节点累积回传）；注意必须替换 event
                        # 本身再 yield——只写 final 的话客户端收到的 done 不带 timings
                        event = {**event, "timings": merge_timings(
                            pre_timings, event.get("timings") or {})}
                        final = event
                    elif event["type"] == "error":
                        incr_counter(STATS_DEGRADED)
                        if event.get("injection_flagged"):
                            incr_counter(STATS_INJECTION_FLAGGED)
                    elif event["type"] == "retrieved":
                        retrieved_contexts = event.get("contexts", [])
                        if not retrieved_contexts:
                            incr_counter(STATS_EMPTY_RETRIEVAL)
                    yield _sse(event)
            except GeneratorExit:
                # 批次十四（ADR-010）：客户端中途断开——图随生成器关闭而中止（探针实证，
                # LLM 调用不会烧完），本层补记账：日志 + 计数器，止损可观测。
                aborted = True
                raise
            finally:
                # 断开也执行：拿到完整答案才落会话与缓存（半截答案不进记忆），
                # 在途 LLM 的 token 记不到 usage（dashscope 只在收尾块给 usage）——
                # 断开的代价 = 已生成部分不可回收，用 stream_aborted 计数如实呈现。
                if aborted:
                    incr_counter(STATS_STREAM_ABORTED)
                    logger.warning("客户端断开，流式中止", extra={
                        "event": "stream_aborted", "session_fp": session_id[:8]})
                if final and final["answer"]:
                    save_exchange(session_id, req.question, final["answer"], query_vector)
                    if final.get("injection_flagged"):
                        incr_counter(STATS_INJECTION_FLAGGED)
                    # 缓存回填：只有"检索非空 + 生成成功"的完整回答才值得缓存
                    # （检空的直通话术不占 LLM 成本，缓存它没有收益）
                    if cache_key and retrieved_contexts:
                        cache_set(cache_key, json.dumps({
                            "answer": final["answer"],
                            "sources": final.get("sources", []),
                            "contexts": retrieved_contexts,
                            "injection_flagged": final.get("injection_flagged", 0),
                        }, ensure_ascii=False), ttl=settings.RESPONSE_CACHE_TTL_SECONDS)
                if final and final.get("usage"):
                    record_usage(session_id=session_id, key_id=key_id,
                                 input_tokens=final["usage"]["input_tokens"],
                                 output_tokens=final["usage"]["output_tokens"])
                if final:
                    logger.info("ask 段级耗时", extra={
                        "event": "ask_segments", "timings": final.get("timings", {})})

        return StreamingResponse(
            _event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    result = ask(req.question, doc_name=req.doc_name, top_k=req.top_k,
                 query_vector=query_vector, history=history,
                 allowed_groups=allowed_groups)
    timings = merge_timings(pre_timings, result.get("timings") or {})
    logger.info("ask 段级耗时", extra={"event": "ask_segments", "timings": timings})
    flagged = result.get("injection_flagged", 0)
    if flagged:
        incr_counter(STATS_INJECTION_FLAGGED)
    if result["answer"]:
        save_exchange(session_id, req.question, result["answer"], query_vector)

    if result["llm_error"]:
        incr_counter(STATS_DEGRADED)
        return {
            "status": "degraded",
            "detail": f"生成失败: {result['llm_error']}",
            "query": req.question,
            "results": result["contexts"],
            "session_id": session_id,
            "injection_flagged": flagged,
            "timings": timings,   # 检索/精排段级照常透出（批次十八：降级也留证据）
        }
    if not result["contexts"]:
        incr_counter(STATS_EMPTY_RETRIEVAL)
    usage_md = result.get("usage")
    if usage_md:
        record_usage(session_id=session_id, key_id=key_id,
                     input_tokens=usage_md["input_tokens"],
                     output_tokens=usage_md["output_tokens"])
    # 缓存回填：与流式同条件（检索非空 + 生成成功才缓存）
    if cache_key and result["answer"] and result["contexts"]:
        cache_set(cache_key, json.dumps({
            "answer": result["answer"],
            "sources": result["sources"],
            "contexts": result["contexts"],
            "injection_flagged": flagged,
        }, ensure_ascii=False), ttl=settings.RESPONSE_CACHE_TTL_SECONDS)
    return {
        "status": "ok",
        "query": req.question,
        "answer": result["answer"],
        "sources": result["sources"],
        "contexts": result["contexts"],
        "session_id": session_id,
        "usage": usage_md,
        "injection_flagged": flagged,
        "rewrites": result.get("rewrites", 0),
        "weak_retrieval": bool(result.get("weak_retrieval")),
        "grade_basis": result.get("grade_basis", ""),
        "timings": timings,   # 段级毫秒（批次十八，ADR-014）：api 前置 embed + 图内各节点
    }


@app.get("/api/usage", dependencies=[Depends(verify_api_key)])
def api_usage(session_id: str = "", x_api_key: str = Header(default="")):
    """token 用量查询。

    ?session_id=x → 同时返回该会话维度；不带参数 → 只返回 key 与全局维度。
    key 维度 = 调用方身份（认证态按 Key 哈希，匿名态聚合在 anon）。
    """
    from storage.usage import get_usage
    return get_usage(session_id=session_id or None, key_id=_caller_key_id(x_api_key))


@app.get("/api/stats", dependencies=[Depends(verify_api_key)])
def api_stats():
    """运行状态：请求 / 降级 / 检空 / 限流拒绝 / 缓存命中 / 注入标记 / 混合降级
    / 改写 / 弱检索（批次七）/ 精排降级（批次八）/ 流式中止（批次十四）
    / LLM 熔断开启与快败、向量化降级（批次十九）计数。
    requests 含本次查询自身；计数器无 TTL，Redis 重启清零。
    """
    from storage.usage import get_stats
    return get_stats()
