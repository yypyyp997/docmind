"""批次五：评估指标纯函数测试（尺子的尺子）。

golden_eval 顶层仅标准库依赖，本文件不触发 .env / 数据库 / 外部 API。
"""
from evaluation.golden_eval import (
    doc_mrr,
    doc_recall_at_k,
    keyword_hit_at_k,
    section_hit_at_k,
    section_mrr,
)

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


# ---------- section_hit_at_k / section_mrr（批次十，ADR-007）----------

SEC_HINTS = [{"doc": "a/x.md", "key": "创建依赖项"}]
SEC_RS = [
    {"doc_name": "b/y.md", "heading_path": "别的文档 > 其他"},
    {"doc_name": "a/x.md", "heading_path": "依赖项 > 创建依赖项，或“dependable”"},
    {"doc_name": "a/z.md", "heading_path": "其他"},
]


def test_section_hit_rank2():
    # 排名 2 的 chunk 落在标注小节 → 命中
    assert section_hit_at_k(SEC_RS, SEC_HINTS, 3) is True


def test_section_miss_wrong_section():
    # 文档对了但小节不对 → 不命中（这是本批次要暴露的隐形失败）
    hints = [{"doc": "a/x.md", "key": "不存在的节"}]
    assert section_hit_at_k(SEC_RS, hints, 3) is False


def test_section_miss_wrong_doc():
    hints = [{"doc": "nope.md", "key": "创建依赖项"}]
    assert section_hit_at_k(SEC_RS, hints, 3) is False


def test_section_empty_key_matches_any_chunk_of_doc():
    # 空串 key = 无标题语料的文档级标注：该文档任意 chunk 计命中
    hints = [{"doc": "a/z.md", "key": ""}]
    assert section_hit_at_k(SEC_RS, hints, 3) is True


def test_section_hit_k_cutoff_excludes():
    # a/z.md 排第 3，k=2 时在窗口外；k=3 时命中（key 必须是标题真实子串）
    hints = [{"doc": "a/z.md", "key": "其他"}]
    assert section_hit_at_k(SEC_RS, hints, 2) is False
    assert section_hit_at_k(SEC_RS, hints, 3) is True


def test_section_hit_missing_fields_tolerated():
    assert section_hit_at_k([{"doc_name": "a/x.md"}], SEC_HINTS, 1) is False


def test_section_hit_no_hints():
    # 旧考卷无 section_hints 字段不炸
    assert section_hit_at_k(SEC_RS, None, 3) is False
    assert section_hit_at_k(SEC_RS, [], 3) is False


def test_section_mrr_rank2():
    assert section_mrr(SEC_RS, SEC_HINTS) == 0.5


def test_section_mrr_none():
    assert section_mrr(SEC_RS, [{"doc": "a/x.md", "key": "没有"}]) == 0.0
    assert section_mrr(SEC_RS, None) == 0.0
    assert section_mrr(SEC_RS, []) == 0.0


def test_section_mrr_empty_key_doc_level():
    # 文档级标注的 MRR = 该文档第一个 chunk 的排名倒数（排 3 → 1/3）
    hints = [{"doc": "a/z.md", "key": ""}]
    assert section_mrr(SEC_RS, hints) == 1 / 3
