"""精排实现选择与降级。

RERANK_ENGINE 支持 api、local、auto 三种取值。主引擎失败时记录计数并回退，
最终可以返回原始召回顺序。
"""
from typing import Callable

from config.settings import settings
from utils.logger import get_logger

logger = get_logger("retrieval.rerank_provider")

RerankFn = Callable[[str, list[dict]], list[dict]]
"""精排统一接口（函数契约）：reranker(query, docs, *, top_n) -> list[dict]。"""

# ---- 分别实现（调用时 import 解析：保持测试 patch 面）----

def _api_reranker() -> RerankFn:
    from retrieval.reranker import rerank
    return rerank

def _local_reranker() -> RerankFn:
    from retrieval.local_reranker import rerank_local
    return rerank_local

# ---- 工厂：供应商选择唯一收口 ----

_PROVIDERS = {"api": _api_reranker, "local": _local_reranker}
"""供应商注册表：新增供应商 = 实现同契约函数 + 这里一行（业务层零改动）。"""

def get_reranker(engine: str | None = None) -> RerankFn:
    """精排器工厂：按引擎名返回统一契约的精排函数。

    :param engine: 引擎名（api|local）；None = 取 settings.RERANK_ENGINE。
    :raises ValueError: 未知引擎名（fail-fast，不静默落默认）。
    """
    name = engine or settings.RERANK_ENGINE
    factory = _PROVIDERS.get(name)
    if factory is None:
        raise ValueError(f"未知的精排引擎: {name!r}（可选 {'/'.join(_PROVIDERS)}）")
    return factory()

def rerank_with_fallback(query: str, docs: list[dict], top_n: int) -> list[dict]:
    """精排执行口（业务层唯一入口）：选引擎 → 执行 → 失败按降级链走。

    降级链（语义原样，本层收口）：
    - 主引擎（RERANK_ENGINE 指定）失败 → rerank_degraded 计数 + 日志可观测
      （前是静默降级，起对齐 hybrid_degraded 先例）
    - auto：主引擎（api）失败 → 本地兜底 → 兜底也失败 → 召回序
    - api / local：失败 → 召回序（召回 RRF 序）
    计数口径：只记主引擎失败一次——兜底失败已无再降级对象。
    """
    engine = settings.RERANK_ENGINE
    try:
        return get_reranker(engine)(query, docs, top_n=top_n)
    except Exception as primary_err:
        from storage.usage import incr_rerank_degraded
        incr_rerank_degraded()
        logger.warning("精排失败（engine=%s），降级召回序: %s", engine, primary_err)
        if engine == "auto":
            # 本地兜底（依赖缺失/推理失败时再降召回序——降级链最后一跳）
            try:
                return get_reranker("local")(query, docs, top_n=top_n)
            except Exception as fallback_err:
                logger.warning("本地精排兜底也失败: %s", fallback_err)
        return docs[:top_n]
