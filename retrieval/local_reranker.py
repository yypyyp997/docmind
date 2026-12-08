"""本地 cross-encoder 精排（批次八，ADR-006）：DashScope 精排服务的降级与离线引擎。

为什么存在：精排是检索链路的外部 API 单点（gte-rerank-v2，cross-encoder 架构的
托管服务）——挂了此前只能静默降级召回序。本模块用本地 cross-encoder（BGE
reranker 系，与 gte-rerank 同族的逐对编码架构）提供两条路径：
- RERANK_ENGINE=auto：API 失败 → 本地兜底（降级不降额）
- RERANK_ENGINE=local：全量本地（离线环境 / 与 API 精排做同尺子对比评估）
默认 api——本地依赖是可选依赖（torch + sentence-transformers，GB 级模型权重），
未安装时 auto 的兜底再降级为召回序，检索绝不因精排挂而失败（批次五前契约）。

依赖边界：lazy import——不装依赖的机器导入本模块不报错，调用到才报带安装指引的
错误；进程内单例（CrossEncoder 加载 GB 级权重，只允许一次）。
CPU 延迟量级：40 对精排秒级——降级态可接受，对比评估跑离线不进线上延迟预算。
"""
from __future__ import annotations

from config.settings import settings


class LocalRerankError(Exception):
    """本地精排失败统一异常：依赖缺失 / 模型加载失败 / 推理异常。"""


_cross_encoder = None   # 进程内单例（None = 未加载）


def _get_ce():
    """加载/复用 CrossEncoder（单例）。依赖缺失 → LocalRerankError 带安装指引。"""
    global _cross_encoder
    if _cross_encoder is None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as e:
            raise LocalRerankError(
                "sentence-transformers 未安装（可选依赖）："
                "pip install sentence-transformers torch 后可用本地精排"
            ) from e
        _cross_encoder = CrossEncoder(settings.RERANK_LOCAL_MODEL, max_length=512)
    return _cross_encoder


def rerank_local(query: str, docs: list[dict], top_n: int = 3) -> list[dict]:
    """本地 cross-encoder 精排：调用契约与 retrieval.reranker.rerank 完全一致。

    :param query: 用户查询
    :param docs: 召回结果列表（必须含 "content" 键）
    :param top_n: 返回条数（不超过 len(docs)）
    :return: 按相关度降序 top_n，每条在原字段外新增 rerank_score（float）
    :raises LocalRerankError: 依赖缺失 / 加载失败 / 推理异常（调用方降级，不阻断）
    """
    if not docs:
        return []
    if len(docs) == 1:
        # 单条无需精排：直通返回，省一次推理（与 API 精排同契约）
        out = dict(docs[0])
        out["rerank_score"] = None
        return [out]
    ce = _get_ce()
    try:
        scores = ce.predict([(query, d["content"]) for d in docs])
    except Exception as e:
        raise LocalRerankError(f"本地精排推理失败: {e}") from e
    ranked = sorted(zip(docs, scores), key=lambda t: float(t[1]), reverse=True)
    return [{**d, "rerank_score": float(s)} for d, s in ranked[:top_n]]
