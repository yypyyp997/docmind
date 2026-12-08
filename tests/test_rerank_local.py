"""批次八：本地 cross-encoder 精排（ADR-006）单测——全 mock，不需要装依赖。

真实推理链路（CrossEncoder 加载 + predict）不在单测覆盖内：依赖是可选依赖
（torch + sentence-transformers），单测只锁定调用契约与降级语义；
真机对比评估走 golden_eval --rerank-engine local（应用序列见 ADR-006）。
"""
import sys

import pytest

from retrieval import local_reranker


class FakeCE:
    """CrossEncoder 替身：predict 返回固定分数序列。"""

    def __init__(self, scores):
        self._scores = scores
        self.pairs: list = []

    def predict(self, pairs):
        self.pairs = pairs
        return self._scores[:len(pairs)]


def test_rerank_local_orders_descending(monkeypatch):
    """按分数降序重排 + rerank_score 落为 float（与 API 精排契约一致）。"""
    docs = [{"chunk_id": f"c{i}", "content": f"内容{i}"} for i in range(3)]
    ce = FakeCE([0.1, 0.9, 0.5])
    monkeypatch.setattr(local_reranker, "_get_ce", lambda: ce)
    out = local_reranker.rerank_local("查询", docs, top_n=3)
    assert [r["chunk_id"] for r in out] == ["c1", "c2", "c0"]
    assert [r["rerank_score"] for r in out] == [0.9, 0.5, 0.1]
    assert all(isinstance(r["rerank_score"], float) for r in out)
    assert ce.pairs[0][0] == "查询" and ce.pairs[0][1] == "内容0"   # (query, content) 逐对


def test_rerank_local_truncates_top_n(monkeypatch):
    docs = [{"chunk_id": f"c{i}", "content": f"内容{i}"} for i in range(4)]
    monkeypatch.setattr(local_reranker, "_get_ce", lambda: FakeCE([0.4, 0.3, 0.2, 0.1]))
    out = local_reranker.rerank_local("查询", docs, top_n=2)
    assert [r["chunk_id"] for r in out] == ["c0", "c1"]


def test_rerank_local_empty_and_single():
    """空列表 → 空；单条直通（不打分，None 占位）——与 retrieval.reranker 同契约。"""
    assert local_reranker.rerank_local("查询", [], top_n=3) == []
    single = [{"chunk_id": "c1", "content": "唯一"}]
    out = local_reranker.rerank_local("查询", single, top_n=3)
    assert len(out) == 1
    assert out[0]["rerank_score"] is None
    assert out[0]["content"] == "唯一"


def test_missing_dependency_raises_clear_error(monkeypatch):
    """依赖缺失（部署漏装 sentence-transformers）→ LocalRerankError 带安装指引，
    绝不是裸 ImportError——auto 兜底链靠这个异常类型识别降级方向。"""
    monkeypatch.setattr(local_reranker, "_cross_encoder", None)   # 重置单例
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)   # import → ImportError
    docs = [{"chunk_id": "c1", "content": "a"}, {"chunk_id": "c2", "content": "b"}]
    with pytest.raises(local_reranker.LocalRerankError, match="sentence-transformers"):
        local_reranker.rerank_local("查询", docs, top_n=2)
