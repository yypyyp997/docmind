"""限流挂载测试：TestClient 端到端 + 真实 Redis（与生产同路径）。

隔离策略：每用例先清 ratelimit:* 键，再用小限额显式触发；
RAG 内部（向量化/检索/LLM）全 mock——限流测试不消耗真实额度。
Redis 不可用时相关用例整体跳过（限流契约依赖 Redis，与生产一致）。
"""
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from api.main import app
from config.settings import settings
from storage import cache

client = TestClient(app)


def _flush_ratelimit_keys():
    """清空限流计数（真实 Redis 不可用 → 跳过用例）。"""
    c = cache._get_client()
    if c is None:
        pytest.skip("Redis 不可用，限流挂载测试跳过")
    for key in c.scan_iter(match="ratelimit:*"):
        c.delete(key)


def _ask(headers=None):
    """打一发 /api/ask（内部全 mock，只让限流依赖真实生效）。"""
    with patch("storage.embedder.embed_texts") as mock_embed, \
         patch("dashscope.MultiModalConversation.call") as mock_llm, \
         patch("retrieval.searcher.search_with_rerank") as mock_search:
        mock_embed.return_value = [[0.1] * 1024]
        mock_search.return_value = [
            {"heading_path": "依赖注入", "content": "FastAPI 依赖注入系统", "page": None,
             "doc_name": "features.md", "distance": 0.2}
        ]
        mock_llm.return_value = MagicMock(
            status_code=200,
            output=MagicMock(choices=[MagicMock(
                message=MagicMock(content=[{"text": "依赖注入是 FastAPI 核心机制 [1]。"}]))]),
        )
        return client.post("/api/ask", json={"question": "依赖注入是什么？"},
                           headers=headers or {})


def _search():
    """打一发 /api/search（检索 mock）。"""
    with patch("retrieval.searcher.search_with_rerank") as mock_search:
        mock_search.return_value = []
        return client.post("/api/search", json={"query": "依赖注入"})


class TestAskRateLimit:
    def test_429_after_anon_quota_with_retry_after(self, monkeypatch):
        """匿名配额耗尽 → 429 + Retry-After（秒）"""
        monkeypatch.setattr(settings, "RATE_LIMIT_ASK_ANON", 2)
        _flush_ratelimit_keys()
        assert _ask().status_code == 200
        assert _ask().status_code == 200
        third = _ask()
        assert third.status_code == 429
        assert third.headers["Retry-After"] == str(settings.RATE_LIMIT_WINDOW_SECONDS)
        assert "频繁" in third.json()["detail"]

    def test_redis_down_passes_through(self, monkeypatch):
        """降级契约：Redis 不可用 → 放行（故障不拦客）"""
        monkeypatch.setattr(cache, "_get_client", lambda: None)
        assert _ask().status_code == 200


class TestSearchRateLimit:
    def test_429_after_search_quota(self, monkeypatch):
        """search 独立配额耗尽 → 429"""
        monkeypatch.setattr(settings, "RATE_LIMIT_SEARCH", 2)
        _flush_ratelimit_keys()
        assert _search().status_code == 200
        assert _search().status_code == 200
        assert _search().status_code == 429


class TestScopeAndIdentity:
    def test_ask_and_search_quota_independent(self, monkeypatch):
        """作用域隔离：ask 配额耗尽不影响 search"""
        monkeypatch.setattr(settings, "RATE_LIMIT_ASK_ANON", 1)
        _flush_ratelimit_keys()
        assert _ask().status_code == 200
        assert _ask().status_code == 429
        assert _search().status_code == 200          # search 独立计数

    def test_auth_mode_uses_key_identity_and_auth_quota(self, monkeypatch):
        """认证模式：匿名请求占 IP 配额（401/429），key 身份独立计数且配额更高"""
        monkeypatch.setattr("api.main.API_KEY", "sk-rl-test")
        monkeypatch.setattr(settings, "RATE_LIMIT_ASK_ANON", 1)
        monkeypatch.setattr(settings, "RATE_LIMIT_ASK_AUTH", 3)
        _flush_ratelimit_keys()
        assert _ask().status_code == 401                     # 无 key：认证失败
        assert _ask().status_code == 429                     # 匿名配额（1）已耗尽
        headers = {"X-API-Key": "sk-rl-test"}
        assert _ask(headers=headers).status_code == 200      # key 身份独立计数
        assert _ask(headers=headers).status_code == 200
        assert _ask(headers=headers).status_code == 200
        assert _ask(headers=headers).status_code == 429      # 认证配额（3）耗尽
