"""批次五：评估指标纯函数测试（尺子的尺子）。

golden_eval 顶层仅标准库依赖，本文件不触发 .env / 数据库 / 外部 API。
"""
from evaluation.golden_eval import doc_mrr, doc_recall_at_k, keyword_hit_at_k

R = [{"doc_name": "a/x.md"}, {"doc_name": "b/y.md"}, {"doc_name": "a/z.md"}]


# ---------- doc_recall_at_k ----------

def test_recall_full_hit():
    assert doc_recall_at_k(R, {"a/x.md"}, 3) == 1.0


def test_recall_partial_at_k1():
    assert doc_recall_at_k(R, {"a/x.md", "a/z.md"}, 1) == 0.5


def test_recall_none():
    assert doc_recall_at_k(R, {"nope.md"}, 3) == 0.0


def test_recall_empty_relevant():
    assert doc_recall_at_k(R, set(), 3) == 0.0


def test_recall_k_larger_than_results():
    assert doc_recall_at_k(R[:1], {"a/x.md"}, 5) == 1.0


def test_recall_dedupes_chunks_of_same_doc():
    # 同一文档多个 chunk 同时命中：按文档去重，recall 不超过 1（基线实测教训）
    rs = [{"doc_name": "a/x.md"}, {"doc_name": "a/x.md"}, {"doc_name": "a/x.md"}]
    assert doc_recall_at_k(rs, {"a/x.md"}, 3) == 1.0


def test_recall_dedupes_and_counts_other_doc():
    rs = [
        {"doc_name": "a/x.md"},
        {"doc_name": "a/x.md"},
        {"doc_name": "b/y.md"},
        {"doc_name": "a/x.md"},
    ]
    assert doc_recall_at_k(rs, {"a/x.md", "b/y.md"}, 4) == 1.0


# ---------- doc_mrr ----------

def test_mrr_rank1():
    assert doc_mrr(R, {"a/x.md"}) == 1.0


def test_mrr_rank2():
    assert doc_mrr(R, {"b/y.md"}) == 0.5


def test_mrr_none():
    assert doc_mrr(R, {"nope.md"}) == 0.0


def test_mrr_best_of_multiple():
    # 多个相关文档取最优排名（b/y.md 排 2，a/z.md 排 3 → 0.5）
    assert doc_mrr(R, {"b/y.md", "a/z.md"}) == 0.5


# ---------- keyword_hit_at_k ----------

def test_hit_keyword_in_content():
    rs = [{"doc_name": "d.md", "content": "使用 Depends 注入", "heading_path": ""}]
    assert keyword_hit_at_k(rs, ["Depends"], 1) is True


def test_hit_keyword_in_heading_path():
    rs = [{"doc_name": "d.md", "content": "其他", "heading_path": "依赖注入"}]
    assert keyword_hit_at_k(rs, ["依赖"], 1) is True


def test_hit_miss():
    rs = [{"doc_name": "d.md", "content": "其他", "heading_path": ""}]
    assert keyword_hit_at_k(rs, ["UploadFile"], 1) is False


def test_hit_k_cutoff_excludes():
    rs = [
        {"doc_name": "a.md", "content": "无", "heading_path": ""},
        {"doc_name": "b.md", "content": "含 BackgroundTasks", "heading_path": ""},
    ]
    assert keyword_hit_at_k(rs, ["BackgroundTasks"], 1) is False
    assert keyword_hit_at_k(rs, ["BackgroundTasks"], 2) is True


def test_hit_missing_fields_tolerated():
    # 缺 content/heading_path 的结果不炸（防御：降级路径可能只有 doc_name）
    assert keyword_hit_at_k([{"doc_name": "d.md"}], ["x"], 1) is False
