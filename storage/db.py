"""PostgreSQL 连接管理。

连接通过连接池复用，get_connection() 提供统一的事务上下文。
schema 变更只通过 alembic 迁移完成，init_tables() 保留为既有调用点的兼容入口。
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
    """执行 alembic upgrade head，保留给 ingest 和冒烟脚本等既有调用点。"""
    from pathlib import Path

    from alembic import command
    from alembic.config import Config

    repo_root = Path(__file__).resolve().parents[1]
    cfg = Config(str(repo_root / "alembic.ini"))
    cfg.set_main_option("script_location", str(repo_root / "alembic"))
    command.upgrade(cfg, "head")
