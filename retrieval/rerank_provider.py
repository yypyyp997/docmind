"""精排供应商层（批次二十五，ADR-020）：统一接口 + 分别实现 + 工厂 + 降级链。

三层结构（策略模式 + 简单工厂），把批次八留在检索编排层的引擎分流收口到本层：
- 统一接口 = RerankFn 函数契约（精排是无状态操作，函数签名即接口）：
      reranker(query: str, docs: list[dict], top_n: int) -> list[dict]
  输入召回切片列表，输出按相关性重排后的前 top_n 条（字段结构不变）。
- 分别实现（各自模块不动，本层经统一契约引用）：
    retrieval.reranker.rerank          api 实现——DashScope gte-rerank-v2
    retrieval.local_reranker.rerank_local  local 实现——本地 cross-encoder
- 工厂 = get_reranker(engine)：按引擎名返回统一契约的精排函数。
  实现用「调用时 import」解析——测试 monkeypatch retrieval.reranker.rerank /
  retrieval.local_reranker.rerank_local 依然生效（导入期保存引用会把 patch
  前的旧函数焊死，实测教训见 test_circuit_breaker.py 同款注释）。未知引擎
  fail-fast（配置错误立刻暴露，不静默落到默认）。

业务层唯一入口 = rerank_with_fallback()：引擎选择 + auto 降级链 + rerank_degraded
计数全部收口本层——searcher（检索编排层）一行调用，不再出现任何引擎判断。
降级链语义与批次八逐条一致：
    api/local 引擎失败 → 计数 + 日志 → 返回召回序（检索不因精排挂而失败）
    auto 引擎失败     → 本地兜底 → 兜底也失败 → 返回召回序
                      （降级链每一跳都不阻断；计数只记主引擎失败——
                       兜底失败已经是最后一跳，没有再降级的对象）
新增供应商 = 实现一个同契约函数 + 注册一行（业务层零改动）。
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

    降级链（批次八语义原样，本层收口）：
    - 主引擎（RERANK_ENGINE 指定）失败 → rerank_degraded 计数 + 日志可观测
      （批次七前是静默降级，批次八起对齐 hybrid_degraded 先例）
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
