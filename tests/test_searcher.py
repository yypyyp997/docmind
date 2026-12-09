"""searcher 单测：依赖真实 PG + 真实 embedding（消耗少量额度）。

前置：先跑 scripts/smoke_vector.py 造出「向量冒烟.md」的 3 个 Chunk。
批次十一 ACL：自灌 public/restricted 各一篇，验证 allowed_groups 白名单过滤
（SQL 层分组前缀收窄；无前缀文档在过滤态不可见——fail-safe 语义）。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
load_dotenv()

from retrieval import search
import pytest

from chunking.splitter import Chunk
from storage.db import init_tables
from storage.document_store import save_document,delete_document

@pytest.fixture(scope="module", autouse=True)
def _seed_test_data():
    """模块级：建表 + 灌测试数据 + 结束后清理（自包含，不依赖外部数据）"""
    init_tables()
    chunks = [
        Chunk(content="健身基础\n深蹲是力量训练之王", doc_name="向量冒烟.md", page=1,
              heading_path="健身基础", chunk_index=0),
        Chunk(content="健身基础 > 安全要点\n膝盖对准脚尖，避免内扣", doc_name="向量冒烟.md", page=1,
              heading_path="健身基础 > 安全要点", chunk_index=0),
        Chunk(content="营养饮食\n增肌需要热量盈余和充足蛋白质", doc_name="向量冒烟.md", page=2,
              heading_path="营养饮食", chunk_index=0),
    ]
    save_document("向量冒烟.md", chunks)
    # 批次十一 ACL 夹具：分组前缀文档各一篇（查询词同源，保证同一查询两边都召回）
    save_document("public/ACL测试-公开.md", [
        Chunk(content="权限测试公开资料\n备份数据保留七天", doc_name="public/ACL测试-公开.md",
              page=1, heading_path="权限测试公开资料", chunk_index=0),
    ])
    save_document("restricted/ACL测试-受限.md", [
        Chunk(content="权限测试受限资料\n备份数据保留三十天", doc_name="restricted/ACL测试-受限.md",
              page=1, heading_path="权限测试受限资料", chunk_index=0),
    ])
    yield
    delete_document("public/ACL测试-公开.md")    # 收尾清理（测试库自净）
    delete_document("restricted/ACL测试-受限.md")
    delete_document("向量冒烟.md")     # 收尾清理（测试库自净）


def test_search_finds_semantic_match():
    """语义检索：查"深蹲安全"应命中安全要点域"""
    results = search("深蹲安全注意事项", top_k=3)
    assert len(results) >= 1
    assert any("安全要点" in r["heading_path"] for r in results)
    # distance 越小越相似：结果按距离升序
    dists = [r["distance"] for r in results]
    assert dists == sorted(dists)

def test_metadata_filter_by_doc():
    """metadata filter：限定文档名后只返回该文档的块"""
    results = search("深蹲", top_k=5, doc_name="向量冒烟.md")
    assert all(r["doc_name"] == "向量冒烟.md" for r in results)

def test_empty_query_returns_empty():
    """空查询 → 空结果（不发请求）"""
    assert search("") == []
    assert search("   ") == []

def test_query_vector_reuse_equivalent():
    """向量复用契约：传预计算向量与传文本，检索结果一致"""
    from storage.embedder import embed_texts

    qvec = embed_texts(["深蹲安全注意事项"])[0]
    by_text = search("深蹲安全注意事项", top_k=3)
    by_vector = search("深蹲安全注意事项", top_k=3, query_vector=qvec)
    assert by_vector, "预计算向量路径应有结果"
    assert [r["content"] for r in by_vector] == [r["content"] for r in by_text]


# ---------- 批次十一 ACL：allowed_groups 白名单过滤 ----------

def test_acl_no_filter_returns_both_groups():
    """对照组：不传 allowed_groups（None）→ 两个分组的文档都可见（现行为）"""
    results = search("备份数据保留", top_k=10)
    names = {r["doc_name"] for r in results}
    assert "public/ACL测试-公开.md" in names
    assert "restricted/ACL测试-受限.md" in names

def test_acl_public_group_hides_restricted():
    """public 档：只见 public/ 前缀文档；restricted 与无前缀文档都被过滤"""
    results = search("备份数据保留", top_k=10, allowed_groups=["public"])
    names = {r["doc_name"] for r in results}
    assert "public/ACL测试-公开.md" in names
    assert "restricted/ACL测试-受限.md" not in names

def test_acl_multi_group_any_mechanism():
    """多值白名单 ANY 机制（机制层测试）：列表内任一前缀均可见"""
    results = search("备份数据保留", top_k=10, allowed_groups=["public", "restricted"])
    names = {r["doc_name"] for r in results}
    assert "public/ACL测试-公开.md" in names
    assert "restricted/ACL测试-受限.md" in names

def test_acl_empty_group_list_returns_nothing():
    """空白名单 = 零行（fail-safe 安全语义，不是「不过滤」）"""
    results = search("备份数据保留", top_k=10, allowed_groups=[])
    assert results == []
