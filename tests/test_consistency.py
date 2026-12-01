"""数据一致性契约测试（批次三）：并发入库幂等 + 会话排序固化。

并发用例：线程池直打 storage 层（每线程独立 PG 连接，同文档在文档行锁上
串行化）；向量化 mock（并发 × 真实 API 既慢又烧额度）。
清理策略：只删本模块创建的标记数据（文档名前缀 并发竞态- / 会话前缀 cons-），
经 get_connection 同一条路径清理——数据落在哪个库就清哪个库。
"""
import concurrent.futures

import pytest

from chunking.splitter import Chunk
from storage import chat_store
from storage.db import get_connection, init_tables
from storage.document_store import compute_hash, get_document_chunks, save_document

DOC_PREFIX = "并发竞态-"
SESSION_PREFIX = "cons-"
VEC = [0.1] * 1024


def _mk(doc_name, idx, body):
    return Chunk(content=body, doc_name=doc_name, page=1,
                 heading_path="并发测试", chunk_index=idx)


def _mock_embed(monkeypatch):
    """mock 掉 document_store / chat_store 各自绑定的 embed_texts 引用。"""
    monkeypatch.setattr("storage.document_store.embed_texts",
                        lambda texts: [VEC for _ in texts])
    monkeypatch.setattr("storage.chat_store.embed_texts",
                        lambda texts: [VEC for _ in texts])


@pytest.fixture(scope="module", autouse=True)
def _setup_and_cleanup():
    init_tables()
    yield
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM documents WHERE doc_name LIKE %s",
                        (DOC_PREFIX + "%",))
            cur.execute("DELETE FROM chat_messages WHERE session_id LIKE %s",
                        (SESSION_PREFIX + "%",))
        conn.commit()


# ---------- 并发入库幂等 ----------

class TestConcurrentIngest:
    def test_same_doc_concurrent_writers_last_wins(self, monkeypatch):
        """8 线程并发提交同文档（内容互不相同）：不炸、文档单行、chunk 不重且同版本"""
        _mock_embed(monkeypatch)
        doc = DOC_PREFIX + "多写者"

        def write(i):
            chunks = [_mk(doc, k, f"版本{i}-内容{k}") for k in range(3)]
            return save_document(doc, chunks)

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(write, range(8)))
        assert all(r == 3 for r in results)                 # 无人抛异常（map 会传播）

        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("""SELECT COUNT(*), MAX(total_chunks)
                               FROM documents WHERE doc_name = %s""", (doc,))
                count, total = cur.fetchone()
        assert count == 1 and total == 3                    # 文档单行、计数一致

        got = get_document_chunks(doc)
        assert len(got) == 3                                # chunk 不重复
        versions = {c["content"].split("-")[0] for c in got}
        assert len(versions) == 1                           # 终态一致：全部 chunk 同属一个版本

    def test_same_doc_concurrent_same_hash(self, monkeypatch):
        """并发提交同内容同哈希：部分请求增量跳过，终态仍单份一致"""
        _mock_embed(monkeypatch)
        doc = DOC_PREFIX + "同哈希"
        content_hash = compute_hash("固定内容")

        def write(_i):
            return save_document(doc, [_mk(doc, 0, "固定内容")], content_hash=content_hash)

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(write, range(8)))
        assert all(r in (0, 1) for r in results)            # 写入=1 / 增量跳过=0
        assert any(r == 1 for r in results)                 # 至少一次真实落库
        assert len(get_document_chunks(doc)) == 1

    def test_different_docs_concurrent_isolated(self, monkeypatch):
        """并发提交不同文档：文档行锁按名字隔离，互不串数据"""
        _mock_embed(monkeypatch)

        def write(i):
            doc = f"{DOC_PREFIX}隔离-{i}"
            return doc, save_document(doc, [_mk(doc, 0, f"文档{i}首节"),
                                            _mk(doc, 1, f"文档{i}次节")])

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(write, range(8)))
        for i, (doc, n) in enumerate(results):
            assert n == 2
            got = get_document_chunks(doc)
            assert len(got) == 2
            assert got[0]["content"].startswith(f"文档{i}")   # 无串数据


# ---------- 会话排序契约 ----------

class TestChatOrderingContract:
    def test_pair_order_user_before_assistant(self, monkeypatch):
        """同轮两行同一事务：created_at 相同（NOW()=事务时刻），顺序由 id 兜底"""
        _mock_embed(monkeypatch)
        sid = SESSION_PREFIX + "order-pair"
        assert chat_store.save_exchange(sid, "问1", "答1", None) is True
        rows = chat_store.get_recent(sid, limit=10)          # 新→旧
        assert [r["role"] for r in rows[:2]] == ["assistant", "user"]
        user_row, asst_row = rows[1], rows[0]
        assert user_row["id"] < asst_row["id"]
        assert user_row["created_at"] <= asst_row["created_at"]
        history = chat_store.assemble_history(sid, None)     # 时间升序渲染
        assert [h["role"] for h in history] == ["user", "assistant"]

    def test_sequential_rounds_chronological(self, monkeypatch):
        """多轮顺序保存：装配时间升序，最旧在前、最新在末尾"""
        _mock_embed(monkeypatch)
        sid = SESSION_PREFIX + "order-seq"
        for i in range(2):
            chat_store.save_exchange(sid, f"问{i}", f"答{i}", None)
        history = chat_store.assemble_history(sid, None)
        assert [h["content"] for h in history] == ["问0", "答0", "问1", "答1"]
        assert history[-1]["role"] == "assistant"

    def test_concurrent_saves_no_loss_and_stable_order(self, monkeypatch):
        """同会话并发保存：零丢失、读取确定性、(created_at, id) 全局序成立"""
        _mock_embed(monkeypatch)
        sid = SESSION_PREFIX + "order-concurrent"

        def write(i):
            return chat_store.save_exchange(sid, f"并发问{i}", f"并发答{i}", None)

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            assert all(pool.map(write, range(6)))

        rows = chat_store.get_recent(sid, limit=100)
        assert len(rows) == 12                               # 6 轮 × 2 行，零丢失
        rows_again = chat_store.get_recent(sid, limit=100)
        assert [r["id"] for r in rows] == [r["id"] for r in rows_again]   # 读取确定性

        keys = [(r["created_at"], r["id"]) for r in rows]
        assert keys == sorted(keys, reverse=True)            # (created_at, id) 新→旧严格

        for i in range(6):
            user_row = next(r for r in rows if r["content"] == f"并发问{i}")
            asst_row = next(r for r in rows if r["content"] == f"并发答{i}")
            assert user_row["id"] < asst_row["id"]           # 每轮 user 先于 assistant
            assert user_row["created_at"] <= asst_row["created_at"]


# ---------- 覆盖语义 ----------

class TestOverwriteIdentity:
    def test_overwrite_keeps_document_row_identity(self, monkeypatch):
        """覆盖入库：UPSERT 更新原行（documents.id 稳定），chunk 全量替换"""
        _mock_embed(monkeypatch)
        doc = DOC_PREFIX + "覆盖"
        save_document(doc, [_mk(doc, 0, "第一版")])
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT id FROM documents WHERE doc_name = %s", (doc,))
                first_id = cur.fetchone()[0]
        save_document(doc, [_mk(doc, 0, "第二版")])
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT id, total_chunks FROM documents WHERE doc_name = %s", (doc,))
                second_id, total = cur.fetchone()
        assert second_id == first_id                        # 行身份稳定（UPSERT 语义）
        assert total == 1
        got = get_document_chunks(doc)
        assert len(got) == 1 and "第二版" in got[0]["content"]
