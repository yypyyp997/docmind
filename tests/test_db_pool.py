"""db.py 连接池单测（批次十四，ADR-010）：借还语义、并发锤、上限与超时、kill switch。

真实测试库（ENV=test → docmind_test）；凡改池参数的用例必须先 _reset_pool()
（池单例惰性创建，参数只对新建的池生效）。
"""
from concurrent.futures import ThreadPoolExecutor

import pytest

import storage.db as db
from config.settings import settings
from utils.exceptions import StorageError


@pytest.fixture(autouse=True)
def _fresh_pool():
    """用例前后各重置一次池：参数 monkeypatch 只影响新建的池。"""
    db._reset_pool()
    yield
    db._reset_pool()


def test_pool_borrow_and_return():
    """借用 → SELECT → 归还：连接池基本语义。"""
    with db.get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 1")
            assert cur.fetchone()[0] == 1


def test_pool_reuses_idle_connection(monkeypatch):
    """池复用：max=1 时池里只有一条连接，顺序两次借还必然命中同一后端进程
    （pg_backend_pid 相同 = 连接被复用而非新建；max≥2 时不成立——唯一连接
    被借走时池会后台补新连接保住 min_size，返回顺序不保证）。"""
    monkeypatch.setattr(settings, "DB_POOL_MIN", 1)
    monkeypatch.setattr(settings, "DB_POOL_MAX", 1)
    pids = []
    for _ in range(2):
        with db.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT pg_backend_pid()")
                pids.append(cur.fetchone()[0])
    assert pids[0] == pids[1]


def test_pool_concurrency_hammer():
    """16 线程 × 5 次借还并发：零异常（连接池的核心承诺——并发下不出错不泄漏）。"""
    errors = []

    def _one(i):
        try:
            with db.get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT %s::int", (i,))
                    assert cur.fetchone()[0] == i
        except Exception as e:      # noqa: BLE001 —— 故意收集：线程里抛异常会丢上下文
            errors.append(repr(e))

    with ThreadPoolExecutor(max_workers=16) as ex:
        list(ex.map(_one, range(80)))
    assert errors == []


def test_pool_max_cap_times_out(monkeypatch):
    """池满（max=1 被占住）→ 第二个借用等待超时后按 StorageError 快速失败。"""
    monkeypatch.setattr(settings, "DB_POOL_MIN", 1)
    monkeypatch.setattr(settings, "DB_POOL_MAX", 1)
    monkeypatch.setattr(settings, "DB_POOL_TIMEOUT_SECONDS", 0.3)
    cm = db.get_connection()
    conn1 = cm.__enter__()
    try:
        with pytest.raises(StorageError):
            with db.get_connection() as conn2:
                conn2.execute("SELECT 2")
    finally:
        cm.__exit__(None, None, None)


def test_pool_switch_off_uses_direct_connection(monkeypatch):
    """kill switch 关：走独立直连原行为（SELECT 正常，池统计 = None）。"""
    monkeypatch.setattr(settings, "DB_POOL_ENABLED", False)
    with db.get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 3")
            assert cur.fetchone()[0] == 3
    assert db.pool_stats() is None


def test_health_deep_exposes_pool_stats():
    """/health/deep 透出池指标（pool_size ≥ 1）——池状态可观测。"""
    from api.main import health_deep
    r = health_deep()
    assert r["postgres"] is True
    assert r["pool"] is not None
    assert r["pool"]["pool_size"] >= 1
