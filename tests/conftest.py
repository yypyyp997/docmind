"""pytest 全局夹具：并发防护参数的测试隔离。

限流计数落在真实 Redis（与生产同路径），跨测试累积——默认把限额放大到
套件内永不触发，保证既有端点测试不受批次一影响；限流行为本身由
test_rate_limit.py 用小限额显式测试（用例内自行覆盖这里的放大值）。
"""
import pytest

from config.settings import settings


@pytest.fixture(autouse=True)
def _relax_rate_limits(monkeypatch):
    monkeypatch.setattr(settings, "RATE_LIMIT_ASK_AUTH", 100000)
    monkeypatch.setattr(settings, "RATE_LIMIT_ASK_ANON", 100000)
    monkeypatch.setattr(settings, "RATE_LIMIT_SEARCH", 100000)
