"""pytest 全局夹具：测试库隔离 + 并发防护/响应缓存的测试隔离。

测试库隔离（批次三接线）：必须在 config.settings 实例化之前设 ENV=test——
settings 单例在第一次 import 时就定格（环境变量 > .env），事后再改
os.environ 无效。db.py 已改用 ACTIVE_DATABASE_URL，ENV=test 把整个套件
指到 TEST_DATABASE_URL（本地 .env 与 CI 环境变量均已提供，CI 的
docmind_test 库也已创建并迁移）。

并发防护参数（批次一）：限流计数落在真实 Redis（与生产同路径），跨测试
累积——默认把限额放大到套件内永不触发，保证既有端点测试不受影响；
限流行为本身由 test_rate_limit.py 用小限额显式测试（用例内自行覆盖）。

响应缓存（批次四）：默认关闭——缓存条目跨测试存活会让"相同问题的重复
请求"变成缓存命中，mock 的 LLM 断言（prompt 捕获、调用次数）随之失真；
缓存行为本身由 test_response_cache.py 显式打开逐项测试。
"""
import os

# 顺序是承重墙：先设 ENV，再 import settings（单例只实例化一次）
os.environ.setdefault("ENV", "test")
# 测试与本地 .env 解耦（批次十二）：.env 现在可能配了真实 API_KEY（生产/手动验证
# 用）——环境变量优先于 .env，这里显式钉空 = 套件恒为开发模式；需要认证态的
# 用例自行 monkeypatch api.main.API_KEY（既有认证测试就是这么做的）
os.environ["API_KEY"] = ""

import pytest

from config.settings import settings


@pytest.fixture(autouse=True)
def _isolate_runtime_behaviors(monkeypatch):
    monkeypatch.setattr(settings, "RATE_LIMIT_ASK_AUTH", 100000)
    monkeypatch.setattr(settings, "RATE_LIMIT_ASK_ANON", 100000)
    monkeypatch.setattr(settings, "RATE_LIMIT_SEARCH", 100000)
    monkeypatch.setattr(settings, "RESPONSE_CACHE_ENABLED", False)
