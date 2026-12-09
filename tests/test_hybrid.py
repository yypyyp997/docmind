"""批次六：混合召回测试——RRF 融合 / 分词 / 降级契约 / 开关。
批次七：merge_contexts——两轮检索结果合并（补救回环的结果层合并原语）。
批次八：merge_contexts 重设计（后轮优先——ADR-005 跨查询分数不可比）
+ search_with_rerank 精排引擎三态（api/local/auto）与降级计数。
批次十一：allowed_groups 分组权限白名单在召回链路的透传契约（SQL 层收窄）。

分层 mock：hybrid_recall 依赖的 search 与 fulltext_search 全部 monkeypatch
（不连库、不调 embedding/LLM）；settings 开关用 monkeypatch.setattr 即还原。
jieba 是 storage.fulltext 的模块级依赖——跑本文件前需 pip install jieba。
"""
import pytest

from config.settings import settings
from retrieval.hybrid import hybrid_recall, merge_contexts, rrf_fuse
from storage.fulltext import STOPWORDS, tokenize, to_tsvector_text


def V(cid: str, **kw) -> dict:
    """向量通道假结果（与 searcher.search 返回同构）。"""
    return {"chunk_id": cid, "doc_name": "d.md", "content": f"内容{cid}",
            "heading_path": "", "page": None, "distance": 0.1, **kw}


def F(cid: str, **kw) -> dict:
    """全文通道假结果（与 fulltext_search 返回同构）。"""
    return {"chunk_id": cid, "doc_name": "d.md", "content": f"内容{cid}",
            "heading_path": "", "page": None, "fulltext_score": 0.5, **kw}


def _patch_channels(monkeypatch, vec: list[dict], ft: list[dict]) -> None:
    """把 hybrid_recall 的两路依赖替换为假通道（调用时 lazy import → patch 模块属性生效）。"""
    from retrieval import searcher
    from storage import fulltext
    monkeypatch.setattr(searcher, "search", lambda *a, **kw: list(vec))
    monkeypatch.setattr(fulltext, "fulltext_search", lambda *a, **kw: list(ft))


# ---------- rrf_fuse（纯函数）----------

def test_rrf_single_channel_preserves_order():
    assert rrf_fuse([["a", "b", "c"]]) == ["a", "b", "c"]


def test_rrf_two_channels_intersection_ranks_first():
    # a 只在路1排名1；b 在路1排名2 + 路2排名1（两路都召回）→ b 融合分更高
    assert rrf_fuse([["a", "b"], ["b", "c"]])[0] == "b"


def test_rrf_two_channels_union_contains_all():
    out = rrf_fuse([["a", "b"], ["c", "d"]])
    assert sorted(out) == ["a", "b", "c", "d"]


def test_rrf_shared_candidate_beats_any_single_channel_top():
    out = rrf_fuse([["a", "x", "y"], ["b", "x", "z"]])
    assert out.index("x") < out.index("a")
    assert out.index("x") < out.index("b")


def test_rrf_empty_rankings():
    assert rrf_fuse([]) == []
    assert rrf_fuse([[], []]) == []


# ---------- merge_contexts（批次八：后轮优先合并——ADR-005 跨查询分数不可比）----------

def test_merge_second_round_owns_slots():
    """后轮优先（gs-069 形态回归守卫）：二轮 rank3 的金块不被一轮高分噪声挤出。

    批次七的"跨轮精排分取优"在这里会丢金块——一轮 A/B/C 分数 0.9/0.8/0.7，
    二轮金块分数 0.2（查询条件量，跨查询比大小无效）。"""
    a = [V("c1", rerank_score=0.9), V("c2", rerank_score=0.8), V("c3", rerank_score=0.7)]
    b = [V("c1", rerank_score=0.85), V("c2", rerank_score=0.75), V("gold", rerank_score=0.2)]
    out = merge_contexts(a, b, top_k=3)
    assert [r["chunk_id"] for r in out] == ["c1", "c2", "gold"]


def test_merge_dedupes_by_chunk_id_keeps_second_round_entry():
    """共享 chunk 去重并保留后轮条目（分数与最终查询对应）。"""
    a = [V("c1", rerank_score=0.2)]
    b = [V("c1", rerank_score=0.9)]
    out = merge_contexts(a, b, top_k=2)
    assert [r["chunk_id"] for r in out] == ["c1"]
    assert out[0]["rerank_score"] == 0.9


def test_merge_backfills_from_first_when_second_short():
    """后轮不足 top_k → 前轮按序回填空位（改写失败保留原查询时，前轮结果不丢）。"""
    a = [V("c1", rerank_score=0.5), V("c2", rerank_score=0.4), V("c3", rerank_score=0.3)]
    b = [V("c9", rerank_score=0.6)]
    out = merge_contexts(a, b, top_k=3)
    assert [r["chunk_id"] for r in out] == ["c9", "c1", "c2"]


def test_merge_empty_second_keeps_first_order():
    a = [V("c1", rerank_score=0.5), V("c2", rerank_score=0.4)]
    out = merge_contexts(a, [], top_k=2)
    assert [r["chunk_id"] for r in out] == ["c1", "c2"]


def test_merge_truncates_to_top_k():
    """后轮占满槽位时截断到 top_k（前轮不回填——上下文尺寸不变）。"""
    a = [V(f"a{i}") for i in range(4)]
    b = [V(f"b{i}") for i in range(4)]
    out = merge_contexts(a, b, top_k=3)
    assert [r["chunk_id"] for r in out] == ["b0", "b1", "b2"]


def test_merge_missing_scores_are_fine():
    """分数缺失（精排降级形态）不影响合并——批次八起不做任何分数比较。"""
    a = [V("c1")]
    b = [V("c2")]
    out = merge_contexts(a, b, top_k=2)
    assert [r["chunk_id"] for r in out] == ["c2", "c1"]


def test_merge_fallback_key_by_content_when_no_chunk_id():
    """无 chunk_id（测试夹具/降级形态）→ 回退 content 键去重。"""
    a = [{"doc_name": "d.md", "content": "同一段内容", "heading_path": "", "page": None}]
    b = [{"doc_name": "d.md", "content": "同一段内容", "heading_path": "", "page": None,
          "rerank_score": 0.7}]
    out = merge_contexts(a, b, top_k=2)
    assert len(out) == 1
    assert out[0]["rerank_score"] == 0.7


# ---------- tokenize / to_tsvector_text ----------

def test_tokenize_mixed_query_produces_valid_tokens():
    tokens = tokenize("FastAPI 依赖注入系统怎么使用")
    assert tokens, "中英混合查询应产出 token"
    assert all(len(t) >= 2 for t in tokens), "单字符必须被过滤"
    assert all(t not in STOPWORDS for t in tokens), "停用词必须被过滤"
    assert any("fastapi" in t.lower() for t in tokens), "英文术语保留"


def test_tokenize_pure_stopwords_returns_empty():
    # 全停用词/单字符 → 空：hybrid_recall 据此静默跳过全文通道（非降级）。
    # 用例输入只用「怎么」：无论 jieba 切成「怎么」还是「怎」+「么」，
    # 两条路径（停用词 / 长度过滤）都指向空集，不依赖具体分词结果
    assert tokenize("怎么") == []


def test_tokenize_empty_input():
    assert tokenize("") == []
    assert tokenize("   ") == []


def test_to_tsvector_text_is_space_joined():
    text = to_tsvector_text("依赖注入是什么")
    assert isinstance(text, str)
    assert text == " ".join(tokenize("依赖注入是什么"))


# ---------- hybrid_recall（两路 mock）----------

def test_hybrid_fuses_and_marks_sources(monkeypatch):
    _patch_channels(monkeypatch, [V("c1"), V("c2"), V("c3")], [F("c2"), F("c9")])
    out, degraded = hybrid_recall("OAuth2 配置", vector_k=3, fulltext_k=2, fuse_k=3)
    assert degraded is False
    assert out[0]["chunk_id"] == "c2"                    # 两路都召回 → RRF 最前
    assert out[0]["fuse_sources"] == "vf"
    assert any(r["chunk_id"] == "c9" and r["fuse_sources"] == "f" for r in out)
    assert all("vector_rank" in r and "fulltext_rank" in r for r in out)


def test_hybrid_falls_back_when_fulltext_raises(monkeypatch):
    from storage import fulltext

    def boom(*a, **kw):
        raise RuntimeError("pg down")
    _patch_channels(monkeypatch, [V("c1"), V("c2")], [])
    monkeypatch.setattr(fulltext, "fulltext_search", boom)
    out, degraded = hybrid_recall("任意查询")
    assert degraded is True
    assert [r["chunk_id"] for r in out] == ["c1", "c2"]  # 纯向量原序，不阻断
    assert all(r["fuse_sources"] == "v" for r in out)


def test_hybrid_skips_fulltext_when_no_tokens(monkeypatch):
    from storage import fulltext

    called: list[int] = []
    _patch_channels(monkeypatch, [V("c1")], [])
    monkeypatch.setattr(fulltext, "fulltext_search", lambda *a, **kw: called.append(1))
    out, degraded = hybrid_recall("怎么")                 # 全停用词 → 无有效 token
    assert degraded is False                              # 静默跳过，不算降级
    assert called == []
    assert [r["chunk_id"] for r in out] == ["c1"]


def test_hybrid_degrades_when_fulltext_module_unavailable(monkeypatch):
    """分词模块缺失（部署漏装 jieba）也算全文通道失联 → 降级不阻断。"""
    import sys

    from storage import usage

    incr_calls: list[int] = []
    monkeypatch.setattr("retrieval.searcher.search", lambda *a, **kw: [V("c1")])
    monkeypatch.setitem(sys.modules, "storage.fulltext", None)   # 导入即 ImportError
    monkeypatch.setattr(usage, "incr_hybrid_degraded", lambda: incr_calls.append(1))
    out, degraded = hybrid_recall("查询")
    assert degraded is True
    assert [r["chunk_id"] for r in out] == ["c1"]
    assert all(r["fuse_sources"] == "v" for r in out)


def test_hybrid_merges_fields_for_dual_hit(monkeypatch):
    vec = [{"chunk_id": "c1", "doc_name": "d.md", "content": "x", "heading_path": "",
            "page": None, "distance": 0.3}]
    ft = [{"chunk_id": "c1", "doc_name": "d.md", "content": "x", "heading_path": "",
           "page": None, "fulltext_score": 0.7}]
    _patch_channels(monkeypatch, vec, ft)
    out, _ = hybrid_recall("任意", vector_k=1, fulltext_k=1, fuse_k=1)
    assert out[0]["distance"] == 0.3                      # 向量字段保留
    assert out[0]["fulltext_score"] == 0.7                # 全文字段并入


def test_hybrid_fuse_k_truncates_pool(monkeypatch):
    vec = [V(f"c{i}") for i in range(5)]
    _patch_channels(monkeypatch, vec, [])
    out, degraded = hybrid_recall("任意", vector_k=5, fulltext_k=0, fuse_k=3)
    assert degraded is False
    assert len(out) == 3                                  # 融合池截断到 fuse_k


# ---------- 分组权限透传（批次十一 ACL）----------

def test_hybrid_passes_allowed_groups_to_both_channels(monkeypatch):
    """ACL：allowed_groups 原样传给向量与全文两条通道（SQL 层同源收窄）。"""
    from retrieval import searcher
    from storage import fulltext

    captured: dict = {}

    def fake_vec(*a, **kw):
        captured["vec"] = kw
        return [V("c1")]

    def fake_ft(*a, **kw):
        captured["ft"] = kw
        return []
    monkeypatch.setattr(searcher, "search", fake_vec)
    monkeypatch.setattr(fulltext, "fulltext_search", fake_ft)
    hybrid_recall("任意", vector_k=2, fulltext_k=2, fuse_k=2,
                  allowed_groups=["public", "team"])
    assert captured["vec"]["allowed_groups"] == ["public", "team"]
    assert captured["ft"]["allowed_groups"] == ["public", "team"]

def test_hybrid_allowed_groups_default_none(monkeypatch):
    """不传 allowed_groups → 两通道收到 None（现行为，评估 harness 形态）"""
    from retrieval import searcher
    from storage import fulltext

    captured: dict = {}

    def fake_vec(*a, **kw):
        captured["vec"] = kw
        return []

    def fake_ft(*a, **kw):
        captured["ft"] = kw
        return []
    monkeypatch.setattr(searcher, "search", fake_vec)
    monkeypatch.setattr(fulltext, "fulltext_search", fake_ft)
    hybrid_recall("任意", vector_k=1, fulltext_k=1, fuse_k=1)
    assert captured["vec"]["allowed_groups"] is None
    assert captured["ft"]["allowed_groups"] is None

def test_search_with_rerank_passes_allowed_groups(monkeypatch):
    """search_with_rerank → hybrid_recall 的 allowed_groups 透传（混合路径）。"""
    from retrieval import searcher

    captured: dict = {}

    def fake_hybrid(query, **kw):
        captured.update(kw)
        return [V("c1")], False
    monkeypatch.setattr("retrieval.hybrid.hybrid_recall", fake_hybrid)
    monkeypatch.setattr("retrieval.reranker.rerank", lambda q, docs, top_n=3: docs[:top_n])
    monkeypatch.setattr(settings, "HYBRID_ENABLED", True)
    monkeypatch.setattr(settings, "RERANK_ENGINE", "api")
    searcher.search_with_rerank("查询", recall_k=5, top_n=1, allowed_groups=["public"])
    assert captured["allowed_groups"] == ["public"]

def test_search_with_rerank_passes_allowed_groups_fallback(monkeypatch):
    """开关关（纯向量回退路径）同样透传 allowed_groups。"""
    from retrieval import searcher

    captured: dict = {}

    def fake_search(*a, **kw):
        captured.update(kw)
        return [V("c1")]
    monkeypatch.setattr(searcher, "search", fake_search)
    monkeypatch.setattr(settings, "HYBRID_ENABLED", False)
    monkeypatch.setattr(settings, "RERANK_ENGINE", "api")
    monkeypatch.setattr("retrieval.reranker.rerank", lambda q, docs, top_n=3: docs[:top_n])
    searcher.search_with_rerank("查询", recall_k=5, top_n=1, allowed_groups=["team"])
    assert captured["allowed_groups"] == ["team"]


# ---------- search_with_rerank（开关 + 降级计数 + 精排引擎三态，批次八）----------

def test_switch_off_uses_vector_only(monkeypatch):
    from retrieval import searcher

    calls: dict[str, int] = {}

    def fake_search(*a, **kw):
        calls["search"] = calls.get("search", 0) + 1
        return [V("c1")]
    monkeypatch.setattr(searcher, "search", fake_search)
    monkeypatch.setattr(settings, "HYBRID_ENABLED", False)
    monkeypatch.setattr(settings, "RERANK_ENGINE", "api")
    monkeypatch.setattr("retrieval.reranker.rerank", lambda q, docs, top_n=3: docs[:top_n])
    out = searcher.search_with_rerank("查询", recall_k=5, top_n=1)
    assert calls["search"] == 1
    assert out[0]["chunk_id"] == "c1"


def test_degraded_recall_increments_counter(monkeypatch):
    from retrieval import searcher
    from storage import usage

    incr_calls: list[int] = []
    monkeypatch.setattr(searcher, "search", lambda *a, **kw: [V("c1")])
    monkeypatch.setattr("storage.fulltext.fulltext_search",
                        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("down")))
    monkeypatch.setattr(usage, "incr_hybrid_degraded", lambda: incr_calls.append(1))
    monkeypatch.setattr(settings, "HYBRID_ENABLED", True)
    monkeypatch.setattr(settings, "RERANK_ENGINE", "api")
    monkeypatch.setattr("retrieval.reranker.rerank", lambda q, docs, top_n=3: docs[:top_n])
    out = searcher.search_with_rerank("查询", recall_k=5, top_n=1)
    assert incr_calls == [1]                              # 降级自报计数
    assert out[0]["chunk_id"] == "c1"


def test_rerank_pool_keeps_full_vector_recall(monkeypatch):
    """回归守卫（gs-040 实测教训）：精排输入 = 向量∪全文并集（不截断）。

    黄金 chunk 可能在向量通道中段（gs-040：rank 13–17，基线精排从 top20
    捞回第 1）——融合池按 recall_k 截断会被全文候选挤出，精排永远见不到它。
    """
    from retrieval import searcher

    captured: dict = {}

    def fake_hybrid(query, **kw):
        captured.update(kw)
        return [V("c1")], False
    monkeypatch.setattr("retrieval.hybrid.hybrid_recall", fake_hybrid)
    monkeypatch.setattr("retrieval.reranker.rerank", lambda q, docs, top_n=3: docs[:top_n])
    monkeypatch.setattr(settings, "HYBRID_ENABLED", True)
    monkeypatch.setattr(settings, "RERANK_ENGINE", "api")
    searcher.search_with_rerank("查询", recall_k=20, top_n=3)
    assert captured["vector_k"] == 20
    assert captured["fulltext_k"] == settings.FULLTEXT_K
    assert captured["fuse_k"] == 20 + settings.FULLTEXT_K   # 并集 = 不丢向量中段


def test_rerank_api_failure_degrades_with_counter(monkeypatch):
    """精排失败不再静默（批次八，ADR-006）：计数 + 日志 + 降级召回序。

    批次七前这里是裸 except（stats 看不见精排在挂）——观测缺口回归守卫。"""
    from retrieval import searcher
    from storage import usage

    incr_calls: list[int] = []
    monkeypatch.setattr(searcher, "search", lambda *a, **kw: [V("c1"), V("c2")])
    monkeypatch.setattr(settings, "HYBRID_ENABLED", False)
    monkeypatch.setattr(settings, "RERANK_ENGINE", "api")
    monkeypatch.setattr("retrieval.reranker.rerank",
                        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("api down")))
    monkeypatch.setattr(usage, "incr_rerank_degraded", lambda: incr_calls.append(1))
    out = searcher.search_with_rerank("查询", recall_k=5, top_n=1)
    assert incr_calls == [1]                              # 主引擎失败计数
    assert [r["chunk_id"] for r in out] == ["c1"]         # 召回序降级，不阻断


def test_rerank_engine_local_uses_local_reranker(monkeypatch):
    """RERANK_ENGINE=local：全量走本地 cross-encoder（离线/对比评估形态）。"""
    from retrieval import searcher

    monkeypatch.setattr(searcher, "search", lambda *a, **kw: [V("c1"), V("c2")])
    monkeypatch.setattr(settings, "HYBRID_ENABLED", False)
    monkeypatch.setattr(settings, "RERANK_ENGINE", "local")
    monkeypatch.setattr("retrieval.local_reranker.rerank_local",
                        lambda q, docs, top_n=3: [{**d, "rerank_score": 0.9} for d in docs[:top_n]])
    out = searcher.search_with_rerank("查询", recall_k=5, top_n=1)
    assert out[0]["chunk_id"] == "c1"
    assert out[0]["rerank_score"] == 0.9


def test_rerank_engine_auto_falls_back_to_local(monkeypatch):
    """RERANK_ENGINE=auto：API 失败 → 本地兜底成功（降级不降额）；
    主引擎失败计数一次（兜底成功也算主引擎失败，可观测）。"""
    from retrieval import searcher
    from storage import usage

    incr_calls: list[int] = []
    monkeypatch.setattr(searcher, "search", lambda *a, **kw: [V("c1"), V("c2")])
    monkeypatch.setattr(settings, "HYBRID_ENABLED", False)
    monkeypatch.setattr(settings, "RERANK_ENGINE", "auto")
    monkeypatch.setattr("retrieval.reranker.rerank",
                        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("api down")))
    monkeypatch.setattr("retrieval.local_reranker.rerank_local",
                        lambda q, docs, top_n=3: [{**d, "rerank_score": 0.8} for d in docs[:top_n]])
    monkeypatch.setattr(usage, "incr_rerank_degraded", lambda: incr_calls.append(1))
    out = searcher.search_with_rerank("查询", recall_k=5, top_n=1)
    assert incr_calls == [1]
    assert out[0]["rerank_score"] == 0.8                  # 本地兜底结果


def test_rerank_engine_auto_local_fails_too_degrades_to_recall(monkeypatch):
    """auto 降级链最后一跳：API 与本地都失败 → 召回序（检索绝不因精排挂而失败）；
    只计一次（主引擎失败），兜底失败不重复计数。"""
    from retrieval import searcher
    from storage import usage

    incr_calls: list[int] = []
    monkeypatch.setattr(searcher, "search", lambda *a, **kw: [V("c1"), V("c2")])
    monkeypatch.setattr(settings, "HYBRID_ENABLED", False)
    monkeypatch.setattr(settings, "RERANK_ENGINE", "auto")
    monkeypatch.setattr("retrieval.reranker.rerank",
                        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("api down")))
    monkeypatch.setattr("retrieval.local_reranker.rerank_local",
                        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("no deps")))
    monkeypatch.setattr(usage, "incr_rerank_degraded", lambda: incr_calls.append(1))
    out = searcher.search_with_rerank("查询", recall_k=5, top_n=2)
    assert incr_calls == [1]
    assert [r["chunk_id"] for r in out] == ["c1", "c2"]
