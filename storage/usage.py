"""可观测性记账（批次二）：token 用量三维度 + 运行计数器，全部落 Redis。

键设计：
- 用量（前缀 usage:）：usage:session:{sid}:{req|in|out} / usage:key:{key_id}:{...} / usage:global:{...}
  会话/密钥维度键空间无界 → 每次写入刷新 TTL（settings.USAGE_*_TTL_SECONDS），
  活跃即续期、冷数据自然过期；全局维度单键 → 无 TTL（Redis 重启清零——
  记账是可观测层不是财务账本，不承诺持久）
- 计数（前缀 stats:）：请求 / 降级 / 检空 / 限流拒绝 / 缓存命中 / 注入标记 /
  混合降级（批次六）/ 查询改写 / 弱检索（批次七）/ 精排降级（批次八，无 TTL，重启清零）
  / 流式中止（批次十四：SSE 客户端中途断开的流式问答数）
  / LLM 熔断开启与快败、向量化降级（批次十九：供应商故障的显式行为计数）

降级契约：Redis 不可用 → 写入静默跳过、读取返回零值——可观测层绝不影响业务。
"""
import redis

from config.settings import settings
from storage.cache import _get_client, incr_by

# stats 计数键（写入方 = api 层 + retrieval 层自报（hybrid/rerank 降级）+ 熔断器自报
# （批次十九，事实产生层先例），读取方 = get_stats；常量唯一来源在此）
STATS_REQUESTS = "stats:requests"
STATS_DEGRADED = "stats:degraded"
STATS_EMPTY_RETRIEVAL = "stats:empty_retrieval"
STATS_RATE_LIMITED = "stats:rate_limited"
STATS_CACHE_HITS = "stats:cache_hits"                 # 批次四：响应缓存命中次数
STATS_INJECTION_FLAGGED = "stats:injection_flagged"   # 批次四：检索内容标记出疑似指令的请求数
STATS_HYBRID_DEGRADED = "stats:hybrid_degraded"       # 批次六：混合召回全文通道降级次数
STATS_REWRITES = "stats:rewrites"                     # 批次七：查询改写次数（浓缩+补救，按次累加）
STATS_WEAK_RETRIEVAL = "stats:weak_retrieval"         # 批次七：最终仍判弱检索的问答数（质量残差）
STATS_RERANK_DEGRADED = "stats:rerank_degraded"       # 批次八：精排主引擎失败次数（含 auto 下本地兑底前的失败）
STATS_STREAM_ABORTED = "stats:stream_aborted"         # 批次十四：SSE 客户端中途断开的流式问答数
STATS_LLM_BREAKER_OPEN = "stats:llm_breaker_open"         # 批次十九：熔断开启次数（含半开探测失败重开）
STATS_LLM_BREAKER_REJECTED = "stats:llm_breaker_rejected" # 批次十九：熔断开启期间被快败的 LLM 调用数
STATS_EMBED_DEGRADED = "stats:embed_degraded"             # 批次十九：向量化失败显式 503 的请求数

_STAT_NAMES = {
    "requests": STATS_REQUESTS,
    "degraded": STATS_DEGRADED,
    "empty_retrieval": STATS_EMPTY_RETRIEVAL,
    "rate_limited": STATS_RATE_LIMITED,
    "cache_hits": STATS_CACHE_HITS,
    "injection_flagged": STATS_INJECTION_FLAGGED,
    "hybrid_degraded": STATS_HYBRID_DEGRADED,
    "rewrites": STATS_REWRITES,
    "weak_retrieval": STATS_WEAK_RETRIEVAL,
    "rerank_degraded": STATS_RERANK_DEGRADED,
    "stream_aborted": STATS_STREAM_ABORTED,
    "llm_breaker_open": STATS_LLM_BREAKER_OPEN,
    "llm_breaker_rejected": STATS_LLM_BREAKER_REJECTED,
    "embed_degraded": STATS_EMBED_DEGRADED,
}

_ZERO_SNAPSHOT = {"requests": 0, "input_tokens": 0, "output_tokens": 0}


def record_usage(*, session_id: str, key_id: str,
                 input_tokens: int, output_tokens: int) -> bool:
    """记录一次 LLM 调用的 token 用量（三维度同时记，写入即刷新 TTL）。

    :param session_id: 本次问答的会话 ID
    :param key_id: 调用方身份（"key:{哈希}" 或匿名 "anon"）
    :return: 三个维度全部写成功 → True；Redis 降级/零用量 → False
    """
    in_tok = max(0, int(input_tokens))
    out_tok = max(0, int(output_tokens))
    if in_tok + out_tok <= 0:
        return False

    ok = True
    session_base = f"usage:session:{session_id}"
    key_base = f"usage:key:{key_id}"
    for base, ttl in ((session_base, settings.USAGE_SESSION_TTL_SECONDS),
                      (key_base, settings.USAGE_KEY_TTL_SECONDS)):
        ok &= incr_by(f"{base}:req", 1, ttl=ttl) > 0
        ok &= incr_by(f"{base}:in", in_tok, ttl=ttl) > 0
        ok &= incr_by(f"{base}:out", out_tok, ttl=ttl) > 0
    incr_by("usage:global:req", 1)               # 全局维度：单键，无 TTL
    incr_by("usage:global:in", in_tok)
    incr_by("usage:global:out", out_tok)
    return ok


def get_usage(*, session_id: str | None = None, key_id: str = "anon") -> dict:
    """用量快照：session（给了 session_id 才返回）/ key / global 三维度。"""
    return {
        "session": _snapshot(f"usage:session:{session_id}") if session_id else None,
        "key": _snapshot(f"usage:key:{key_id}"),
        "global": _snapshot("usage:global"),
    }


def get_stats() -> dict:
    """运行计数快照：与 api/retrieval/熔断层的计数写入键一一对应。"""
    return {name: _stat(key) for name, key in _STAT_NAMES.items()}


def incr_hybrid_degraded() -> None:
    """混合召回全文通道降级计数（批次六）。

    写入方是 retrieval 层（search_with_rerank）而非 api 层——降级事实在召回层
    产生，api 层拿不到标记；对标 save_document 内部 bump_kb_version 的
    「事实产生层自报计数」先例。Redis 不可用静默（incr_by 降级契约）。
    """
    incr_by(STATS_HYBRID_DEGRADED, 1)


def incr_rerank_degraded() -> None:
    """精排主引擎失败计数（批次八，ADR-006）。

    批次七前精排失败是静默 except（返回召回序、无日志无计数）——精排挂着
    stats 完全看不见。对齐 incr_hybrid_degraded 的「事实产生层自报计数」先例：
    写入方是 retrieval 层（search_with_rerank），语义 = 主引擎未能完成精排
    （api 失败 / local 失败；auto 下本地兜底成功也算主引擎失败，只计一次）。
    Redis 不可用静默（incr_by 降级契约）。
    """
    incr_by(STATS_RERANK_DEGRADED, 1)


def _snapshot(base: str) -> dict:
    """读一个维度的 {requests, input_tokens, output_tokens}。键缺失 → 0。"""
    client = _get_client()
    if client is None:
        return dict(_ZERO_SNAPSHOT)
    try:
        req, tin, tout = client.mget([f"{base}:req", f"{base}:in", f"{base}:out"])
        return {
            "requests": int(req or 0),
            "input_tokens": int(tin or 0),
            "output_tokens": int(tout or 0),
        }
    except (redis.RedisError, TypeError, ValueError):
        return dict(_ZERO_SNAPSHOT)


def _stat(key: str) -> int:
    """读单个计数器（incr_counter 落的是字符串数字）。"""
    from storage.cache import cache_get
    raw = cache_get(key)
    try:
        return int(raw or 0)
    except (TypeError, ValueError):
        return 0
