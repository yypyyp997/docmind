"""本地 CrossEncoder 精排。

sentence-transformers 延迟导入，未安装时会抛出 LocalRerankError。
模型按进程单例加载。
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
