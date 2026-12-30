"""文档与切片存储。

save_document() 在同一个事务里更新文档记录并替换切片，提交后递增知识库版本。
embed_space_ok() 检查库内向量来源是否与当前嵌入配置一致。
"""
import json
from storage.embedder import embed_texts
from storage.cache import bump_kb_version
from storage.db import get_connection, init_tables
from storage.fulltext import to_tsvector_text
from config.settings import settings
from utils.exceptions import StorageError
import hashlib

def compute_hash(text: str) -> str:
    """计算文本的 MD5 哈希（diff 检测用）"""
    return hashlib.md5(text.encode("utf-8")).hexdigest()

def get_stored_hash(doc_name: str) -> str | None:
    """查某文档已存储的哈希。不存在返回 None。"""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT content_hash FROM documents WHERE doc_name = %s", (doc_name,))
            row = cur.fetchone()
    return row[0] if row else None

def embed_space_ok() -> tuple[bool, str]:
    """向量空间对账：库中向量空间与当前嵌入配置是否一致。

    :return: (一致?, 空间说明)。库空 = 无约束恒一致；不一致的调用方
             （searcher）抛 EmbeddingError 带重嵌入指引——fail-fast，
             绝不让云/本地向量混着比出一个看似正常的垃圾排序。
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT DISTINCT embed_provider FROM documents")
            rows = [r[0] for r in cur.fetchall()]
    if not rows:
        return True, "（库空，无空间约束）"
    if len(rows) > 1:
        return False, f"库内空间混杂 {rows}"
    stored = rows[0]
    if stored != settings.EMBED_PROVIDER:
        return False, f"库={stored} 配置={settings.EMBED_PROVIDER}"
    return True, stored

def save_document(doc_name: str, chunks: list, content_hash: str | None = None) -> int:
    """保存文档 + 全部 Chunk + 向量化 + 全文向量（单事务原子化 + 并发安全）。

    流程：入库前先批量向量化（API 失败则整体失败，不产生半截数据——
    向量化在事务外完成，事务内只做纯数据库操作）。
    :param content_hash: 文档内容哈希（可选）。提供时：与已存哈希相同则跳过入库（增量同步）。
    """
    if not chunks:
        raise StorageError("没有任何 Chunk，拒绝入库空文档")
    if content_hash and get_stored_hash(doc_name) == content_hash:
        return 0
    # ---- 向量化（事务外：API 调用慢且可能失败，不该占着事务）----
    texts = [c.content for c in chunks]
    vectors = embed_texts(texts)          # 失败抛 EmbeddingError，事务还没开始
    with get_connection() as conn:
        with conn.cursor() as cur:
            # 文档登记：单条 UPSERT——并发同文档在此排队拿行锁，
            # 冲突路径更新原行（id 稳定），不存在撞 UNIQUE 的窗口。
            # embed_provider：本批向量产自当前配置的嵌入通道
            cur.execute(
                """INSERT INTO documents (doc_name, total_chunks, content_hash, embed_provider)
                   VALUES (%s, %s, %s, %s)
                   ON CONFLICT (doc_name) DO UPDATE
                   SET total_chunks = EXCLUDED.total_chunks,
                       content_hash = EXCLUDED.content_hash,
                       embed_provider = EXCLUDED.embed_provider,
                       ingested_at = NOW()
                   RETURNING id""",
                (doc_name, len(chunks), content_hash, settings.EMBED_PROVIDER),
            )
            doc_id = cur.fetchone()[0]
            # 全量替换 chunk：删旧插新都在文档行锁的保护范围内（本事务 commit 前不释放）
            cur.execute("DELETE FROM chunks WHERE doc_id = %s", (doc_id,))
            for c, vec in zip(chunks, vectors):
                cur.execute(
                    """INSERT INTO chunks
                       (doc_id, chunk_index, heading_path, content, page, extra, embedding, tsv)
                       VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s::vector,
                               to_tsvector('simple', %s))""",
                    (doc_id, c.chunk_index, c.heading_path,
                     c.content, c.page,
                     json.dumps(c.extra, ensure_ascii=False),
                     str(vec),                    # pgvector 接受 "[0.1,2.3,...]" 字符串字面量
                     to_tsvector_text(c.content), # 应用层分词 → tsvector（simple 按空格切）
                    ),
                )
        conn.commit()
    bump_kb_version()          # 提交成功才失效——失败静默（Redis 降级契约）
    return len(chunks)

def list_documents() -> list[dict]:
    """列出全部已入库文档（名称、块数、入库时间、向量空间）。"""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT doc_name, total_chunks, ingested_at, embed_provider "
                "FROM documents ORDER BY ingested_at DESC"
            )
            rows = cur.fetchall()
    return [
        {"doc_name": r[0], "total_chunks": r[1], "ingested_at": str(r[2]),
         "embed_provider": r[3]}
        for r in rows
    ]

def get_document_chunks(doc_name: str) -> list[dict]:
    """取指定文档的全部 Chunk（按章节内序号排序）。"""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT c.chunk_index, c.heading_path, c.content, c.page
                   FROM chunks c JOIN documents d ON c.doc_id = d.id
                   WHERE d.doc_name = %s ORDER BY c.chunk_index""",
                (doc_name,),
            )
            rows = cur.fetchall()
    return [
        {"chunk_index": r[0], "heading_path": r[1], "content": r[2], "page": r[3]}
        for r in rows
    ]

def delete_document(doc_name: str) -> int:
    """删除文档（chunks 级联删除）。返回删除的 Chunk 数。"""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM documents WHERE doc_name = %s RETURNING total_chunks", (doc_name,))
            row = cur.fetchone()
            conn.commit()
    if row:
        bump_kb_version()      # 删除同样失效（文档没了，旧答案可能还引用它）
    return row[0] if row else 0
