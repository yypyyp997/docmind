"""存储层：PostgreSQL 连接管理（连接池）+ 建表。

设计：
- 连接串走 settings.ACTIVE_DATABASE_URL——ENV 决定开发库/测试库，
  与 alembic/env.py 同一开关（接线修正：原先直连 DATABASE_URL，
  测试里事后设 os.environ 对已实例化的 settings 单例无效，本地跑测试
  会把测试数据写进开发库；conftest 现在在 settings 实例化之前设 ENV=test，
  套件统一走测试库）
- （ADR-010）：连接池落地——兑现本模块原 docstring「连接池等上量
  后再优化」的欠条。psycopg_pool 惰性单例（首用创建，进程内复用），
  min/max/借用超时全走 settings；get_connection() 返回统一的 with 上下文，
  退出时提交/回滚语义与原直连完全一致，全仓 25 个调用点零改动
  （scripts/check_db.py 的裸赋值用法已随本批统一为 with）。
  DB_POOL_ENABLED=False 回退每次独立直连（原行为，回滚路径）。
- 池满：借用等待 DB_POOL_TIMEOUT_SECONDS 秒后按连接失败处理（StorageError，
  与原直连失败同一降级出口）——不无限排队，过载快速失败。
- init_tables() 幂等：CREATE TABLE IF NOT EXISTS + ADD COLUMN IF NOT EXISTS，
  跑多少遍表结构都一样（的 tsv 列与 GIN 索引沿用该惯例）
"""
from contextlib import contextmanager

import psycopg
from psycopg_pool import ConnectionPool, PoolTimeout

from config.settings import settings
from utils.exceptions import StorageError

_pool: ConnectionPool | None = None


def _get_pool() -> ConnectionPool | None:
    """惰性单例：池随第一次 get_connection 创建（ENV 进程内固定，不切库）。

    创建失败清空单例并按 StorageError 抛出——与原直连失败同一降级出口。
    """
    global _pool
    if not settings.DB_POOL_ENABLED:
        return None
    if _pool is None:
        try:
            _pool = ConnectionPool(
                conninfo=settings.ACTIVE_DATABASE_URL,
                min_size=settings.DB_POOL_MIN,
                max_size=settings.DB_POOL_MAX,
                timeout=settings.DB_POOL_TIMEOUT_SECONDS,
                name="docmind-pg",
                open=True,
            )
        except Exception as e:
            _pool = None
            raise StorageError(f"连接池初始化失败: {e}") from e
    return _pool


def _reset_pool() -> None:
    """丢弃池单例（测试里改池参数后重建用；进程正常生命周期不需要）。"""
    global _pool
    if _pool is not None:
        try:
            _pool.close()
        except Exception:
            pass
    _pool = None


def pool_stats() -> dict | None:
    """池指标（观测用：/health/deep 透出）。池关闭 → None。"""
    pool = _get_pool()
    if pool is None:
        return None
    try:
        s = pool.get_stats()
    except Exception:
        return None
    return {"pool_size": s.get("pool_size"),
            "pool_available": s.get("pool_available"),
            "requests_waiting": s.get("requests_waiting")}


@contextmanager
def get_connection():
    """返回可 with 的数据库连接上下文：池开启 = 池化连接，关闭 = 独立直连（原行为）。

    事务语义与原 psycopg 连接上下文一致：with 正常退出提交、异常退出回滚
    （调用方自己的显式 commit 不受影响，重复提交无害）。调用方契约：必须用
    with——池化连接的归还靠退出动作，裸赋值拿不到可 close 的连接。
    """
    pool = _get_pool()
    if pool is not None:
        try:
            conn = pool.getconn()
        except PoolTimeout as e:
            raise StorageError(
                f"连接池借用超时（max={settings.DB_POOL_MAX}，"
                f"等待 {settings.DB_POOL_TIMEOUT_SECONDS}s）: {e}") from e
    else:
        try:
            conn = psycopg.connect(settings.ACTIVE_DATABASE_URL)
        except psycopg.OperationalError as e:
            raise StorageError(f"数据库连接失败（服务没起？地址密码对吗？）: {e}") from e
    try:
        yield conn
    except BaseException:
        conn.rollback()
        raise
    else:
        conn.commit()
    finally:
        if pool is not None:
            pool.putconn(conn)
        else:
            conn.close()

def init_tables():
    """建表（幂等）。表结构：
    documents: 文档级元数据，一个文档对应一次 ingest
    chunks:    入库的文本块，通过外键挂在文档下，文档删除时级联删除；
               tsv = 全文检索向量（应用层 jieba 分词写入，GIN 索引）
    chat_sessions: 会话归属（ADR-009：session_id → owner，续会话越权校验）
    chat_messages: 多轮对话消息 + 向量（分层记忆的持久化载体）

    ⚠️ 本函数是全量 schema 的唯一建表入口：CI 与本地新库都只走这里。
    alembic/versions 只服务已有库的增量迁移，补充新表/新列时必须同步两处，
    否则 CI（init_tables）和本地（既有库）会出现表集合不一致。
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            # 销项：新库自动启用 pgvector（幂等；此前新库要手动执行）
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.commit()
            cur.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                     id SERIAL             PRIMARY KEY,
                     doc_name TEXT         UNIQUE NOT NULL,
                     total_chunks          INT NOT NULL DEFAULT 0,
                     content_hash          TEXT,
                     ingested_at           TIMESTAMP DEFAULT NOW()
                )
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS chunks (
                    id           SERIAL PRIMARY KEY,
                    doc_id       INT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    chunk_index  INT NOT NULL,
                    heading_path TEXT NOT NULL DEFAULT '',
                    content      TEXT NOT NULL,
                    page         INT,
                    extra        JSONB DEFAULT '{}',
                    embedding    vector(1024)
                )
            """)
            cur.execute("CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id)")
            cur.execute("ALTER TABLE documents ADD COLUMN IF NOT EXISTS content_hash TEXT")
            cur.execute("ALTER TABLE chunks ADD COLUMN IF NOT EXISTS embedding vector(1024)")
            cur.execute("ALTER TABLE chunks ADD COLUMN IF NOT EXISTS tsv tsvector")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_chunks_tsv ON chunks USING GIN (tsv)")
            # （ADR-020）向量空间戳：documents 行记嵌入来源（cloud/local）。
            # 嵌入模型决定向量语义空间——云 text-embedding-v4 与本地 bge 即使同为
            # 1024 维，空间也互不可比，混用 = 检索静默垃圾结果。ALTER 带 DEFAULT
            # 会把存量行回填 'cloud'（当前库里全是 text-embedding-v4 的向量，正确）。
            # 查询侧校验见 document_store.embed_space_ok / searcher 开头对账。
            cur.execute("ALTER TABLE documents ADD COLUMN IF NOT EXISTS "
                        "embed_provider TEXT NOT NULL DEFAULT 'cloud'")
            # 会话归属 + 多轮消息：此前只存在于 alembic 迁移，CI 改用
            # init_tables 建库后缺这两张表 → chat_store 全线失败（本地旧库有
            # 迁移留下的表，所以本地一直绿）。并入唯一建表入口，幂等补齐。
            cur.execute("""
                CREATE TABLE IF NOT EXISTS chat_sessions (
                    session_id TEXT PRIMARY KEY,
                    owner      TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT NOW()
                )
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS chat_messages (
                    id         SERIAL PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    role       TEXT NOT NULL,
                    content    TEXT NOT NULL,
                    embedding  vector(1024),
                    created_at TIMESTAMP DEFAULT NOW()
                )
            """)
            cur.execute("CREATE INDEX IF NOT EXISTS idx_chat_messages_session "
                        "ON chat_messages(session_id, created_at)")
        conn.commit()
