"""批次十九：LLM 供应商熔断测试（ADR-015）。

三层覆盖（mock 约定与 test_agent_graph / test_resilience 一致——不烧钱）：
- 熔断器单元：三态迁移（闭合→开启→半开→闭合/重开）、计数口径、kill switch、
  clock 注入控冷却（零真实等待）、stats 自报接线
- 图层：连续瞬时失败 → 开启 → 后续请求快败（供应商零调用、llm_error 带
  "熔断"语义、检索结果保留）；冷却后探测成功 → 闭合恢复
- api 层：向量化失败显式 503（嵌入不进闸的显式行为面）、health 带熔断状态
"""
from unittest.mock import patch, MagicMock

import pytest
from fastapi.testclient import TestClient

from api.main import app
from config.settings import settings
from storage.embedder import EmbeddingError
from utils.circuit_breaker import CircuitBreaker, CircuitOpenError, get_chat_breaker

client = TestClient(app)

CTX = [
    {"heading_path": "安全要点", "content": "深蹲时膝盖与脚尖方向一致，避免内扣。", "page": 12,
     "doc_name": "fastapi_index.md", "distance": 0.18},
    {"heading_path": "训练频率", "content": "同一肌群训练间隔 48 小时以上。", "page": 15,
     "doc_name": "fastapi_index.md", "distance": 0.22},
]

def _mock_llm(text: str):
    resp = MagicMock()
    resp.status_code = 200
    resp.output.choices = [MagicMock(message=MagicMock(content=[{"text": text}]))]
    resp.usage = None
    return resp

class _FakeClock:
    """可控单调钟：手动拨时间，冷却测试零等待。"""
    def __init__(self):
        self.now = 1000.0
    def __call__(self):
        return self.now
    def advance(self, seconds):
        self.now += seconds

def _mkbreaker(monkeypatch, threshold=5, cooldown=60):
    """带假钟的独立熔断器（单元测试用，不碰共享单例）。

    阈值/冷却/开关都由实现动态读 settings（参数不固化在实例上）——
    经 monkeypatch 驱动（限用例内生效），构造参数传不进去（实测教训）。
    """
    monkeypatch.setattr(settings, "LLM_BREAKER_FAILURE_THRESHOLD", threshold)
    monkeypatch.setattr(settings, "LLM_BREAKER_COOLDOWN_SECONDS", cooldown)
    clock = _FakeClock()
    breaker = CircuitBreaker("test", clock=clock)
    return breaker, clock

def _threshold_1(monkeypatch):
    """把共享熔断器调成一次失败即开（集成测试少绕圈）。"""
    monkeypatch.setattr(settings, "LLM_BREAKER_ENABLED", True)
    monkeypatch.setattr(settings, "LLM_BREAKER_FAILURE_THRESHOLD", 1)
    monkeypatch.setattr(settings, "LLM_BREAKER_COOLDOWN_SECONDS", 60)

# ---------- 熔断器单元 ----------

class TestCircuitBreakerStates:
    def test_opens_after_threshold_consecutive_failures(self, monkeypatch):
        monkeypatch.setattr(settings, "LLM_BREAKER_ENABLED", True)
        breaker, _ = _mkbreaker(monkeypatch, threshold=5)
        for _ in range(4):
            breaker.record_failure(TimeoutError("read timed out"))
        assert breaker.snapshot()["state"] == "closed"        # 未达阈值保持闭合
        breaker.record_failure(TimeoutError("read timed out"))
        snap = breaker.snapshot()
        assert snap["state"] == "open"
        assert snap["consecutive_failures"] == 5
        assert "read timed out" in snap["last_error"]

    def test_allow_raises_while_open(self, monkeypatch):
        monkeypatch.setattr(settings, "LLM_BREAKER_ENABLED", True)
        breaker, _ = _mkbreaker(monkeypatch, threshold=2)      # 两次失败即开
        breaker.record_failure(TimeoutError("t"))
        breaker.record_failure(TimeoutError("t"))
        with pytest.raises(CircuitOpenError, match="熔断"):
            breaker.allow()

    def test_cooldown_elapsed_allows_probe_then_success_closes(self, monkeypatch):
        monkeypatch.setattr(settings, "LLM_BREAKER_ENABLED", True)
        breaker, clock = _mkbreaker(monkeypatch, threshold=2, cooldown=60)
        breaker.record_failure(TimeoutError("t"))
        breaker.record_failure(TimeoutError("t"))
        with pytest.raises(CircuitOpenError):
            breaker.allow()
        clock.advance(61)                                     # 冷却结束
        breaker.allow()                                       # 放行探测（半开）
        assert breaker.snapshot()["state"] == "half_open"
        breaker.record_success()                              # 探测成功 → 闭合
        assert breaker.snapshot()["state"] == "closed"
        assert breaker.snapshot()["consecutive_failures"] == 0
        breaker.allow()                                       # 闭合态恒直通

    def test_half_open_probe_failure_reopens_with_fresh_cooldown(self, monkeypatch):
        monkeypatch.setattr(settings, "LLM_BREAKER_ENABLED", True)
        breaker, clock = _mkbreaker(monkeypatch, threshold=2, cooldown=60)
        breaker.record_failure(TimeoutError("t"))
        breaker.record_failure(TimeoutError("t"))
        clock.advance(61)
        breaker.allow()                                       # 半开
        breaker.record_failure(TimeoutError("t"))             # 探测失败 → 重开
        assert breaker.snapshot()["state"] == "open"
        clock.advance(30)                                     # 新冷却只过了 30s
        with pytest.raises(CircuitOpenError):
            breaker.allow()                                   # 冷却重新计时，仍拒绝
        clock.advance(31)
        breaker.allow()                                       # 新冷却结束 → 放行

    def test_success_resets_consecutive_counter(self, monkeypatch):
        monkeypatch.setattr(settings, "LLM_BREAKER_ENABLED", True)
        breaker, _ = _mkbreaker(monkeypatch, threshold=5)
        for _ in range(3):
            breaker.record_failure(TimeoutError("t"))
        breaker.record_success()                              # 中间成功一次
        for _ in range(3):
            breaker.record_failure(TimeoutError("t"))         # 计数从头攒
        assert breaker.snapshot()["state"] == "closed"        # 3 < 5 不开

    def test_kill_switch_bypasses_everything(self, monkeypatch):
        monkeypatch.setattr(settings, "LLM_BREAKER_ENABLED", False)
        breaker, _ = _mkbreaker(monkeypatch)                  # 开关关：阈值无所谓
        breaker.record_failure(TimeoutError("t"))             # 开关关：不计数
        breaker.record_failure(TimeoutError("t"))
        breaker.allow()                                       # 恒直通
        assert breaker.snapshot()["state"] == "closed"
        assert breaker.snapshot()["consecutive_failures"] == 0

    def test_reset_returns_to_closed(self, monkeypatch):
        monkeypatch.setattr(settings, "LLM_BREAKER_ENABLED", True)
        breaker, _ = _mkbreaker(monkeypatch, threshold=5)
        breaker.record_failure(TimeoutError("t"))
        breaker.record_failure(TimeoutError("t"))
        breaker.reset()
        assert breaker.snapshot() == {"state": "closed", "consecutive_failures": 0,
                                      "cooldown_remaining_seconds": 0.0,
                                      "threshold": 5, "last_error": ""}

class TestBreakerStatsWiring:
    def test_open_and_reject_incr_stats(self, monkeypatch):
        """开启/快败各自进 stats 计数（事实产生层自报，真实 Redis 路径）。"""
        from storage.usage import STATS_LLM_BREAKER_OPEN, STATS_LLM_BREAKER_REJECTED, _stat
        monkeypatch.setattr(settings, "LLM_BREAKER_ENABLED", True)
        breaker, _ = _mkbreaker(monkeypatch, threshold=2)
        open_before = _stat(STATS_LLM_BREAKER_OPEN)
        rejected_before = _stat(STATS_LLM_BREAKER_REJECTED)
        breaker.record_failure(TimeoutError("t"))
        breaker.record_failure(TimeoutError("t"))
        with pytest.raises(CircuitOpenError):
            breaker.allow()
        assert _stat(STATS_LLM_BREAKER_OPEN) == open_before + 1
        assert _stat(STATS_LLM_BREAKER_REJECTED) == rejected_before + 1

# ---------- 图层集成（mock dashscope，不烧钱） ----------

class TestGraphBreakerIntegration:
    @patch("dashscope.MultiModalConversation.call")
    @patch("retrieval.searcher.search_with_rerank")
    def test_breaker_opens_then_fast_fails(self, mock_search, mock_llm_call, monkeypatch):
        """连续瞬时失败 → 开启 → 后续请求秒级快败：零供应商调用、llm_error 带
        "熔断"语义、检索结果保留（degraded 响应的物料在图层就齐了）。"""
        monkeypatch.setattr(settings, "RETRY_ATTEMPTS", 1)     # 每调用 1 次尝试 = 1 次失败
        _threshold_1(monkeypatch)
        mock_search.return_value = CTX
        mock_llm_call.side_effect = TimeoutError("read timed out")
        from agent.graph import ask
        ask("深蹲要注意什么？")                                 # 失败 1 次 → 熔断开启
        ask("深蹲要注意什么？")                                 # 快败（无供应商调用）
        calls = mock_llm_call.call_count
        r3 = ask("深蹲要注意什么？")
        assert "熔断" in r3["llm_error"]
        assert mock_llm_call.call_count == calls               # 快败：供应商零调用
        assert r3["answer"] == ""
        assert len(r3["contexts"]) == 2                        # 检索结果保留

    @patch("dashscope.MultiModalConversation.call")
    @patch("retrieval.searcher.search_with_rerank")
    def test_probe_success_closes_breaker(self, mock_search, mock_llm_call, monkeypatch):
        """冷却结束放探测：探测成功 → 闭合恢复，后续请求正常出答案。"""
        monkeypatch.setattr(settings, "RETRY_ATTEMPTS", 1)
        _threshold_1(monkeypatch)
        breaker = get_chat_breaker()
        clock = _FakeClock()
        monkeypatch.setattr(breaker, "_clock", clock)          # 注入假钟控冷却
        mock_search.return_value = CTX
        mock_llm_call.side_effect = TimeoutError("read timed out")
        from agent.graph import ask
        ask("深蹲要注意什么？")                                 # 失败 → 开启
        assert breaker.snapshot()["state"] == "open"
        clock.advance(61)                                      # 冷却结束
        mock_llm_call.side_effect = None                       # 供应商恢复
        mock_llm_call.return_value = _mock_llm("膝盖对准脚尖 [1]。")
        r2 = ask("深蹲要注意什么？")                            # 探测成功 → 闭合
        assert r2["answer"] == "膝盖对准脚尖 [1]。"
        assert r2["llm_error"] == ""
        assert breaker.snapshot()["state"] == "closed"
        r3 = ask("深蹲要注意什么？")                            # 闭合态正常服务
        assert r3["answer"] == "膝盖对准脚尖 [1]。"

    def test_stream_breaker_fast_fail_yields_error_event(self, monkeypatch):
        """流式形态：熔断开启期 error 事件秒级收尾，供应商零调用。"""
        _threshold_1(monkeypatch)
        breaker = get_chat_breaker()
        breaker.record_failure(TimeoutError("read timed out"))  # 直接触发开启
        assert breaker.snapshot()["state"] == "open"
        with patch("dashscope.MultiModalConversation.call") as mock_llm, \
             patch("retrieval.searcher.search_with_rerank") as mock_search:
            mock_search.return_value = CTX
            from agent.graph import ask_stream
            events = list(ask_stream("深蹲要注意什么？", session_id="s19"))
        assert events[-1]["type"] == "error"
        assert "熔断" in events[-1]["detail"]
        assert mock_llm.call_count == 0                        # 供应商零调用

    def test_deterministic_failure_does_not_trip_breaker(self, monkeypatch):
        """确定性失败（认证/参数类）不计数——那是我们的 bug，不是供应商健康问题。"""
        _threshold_1(monkeypatch)
        breaker = get_chat_breaker()
        with patch("dashscope.MultiModalConversation.call") as mock_llm, \
             patch("retrieval.searcher.search_with_rerank") as mock_search:
            mock_search.return_value = CTX
            mock_llm.side_effect = RuntimeError("API InvalidApiKey: bad key")
            from agent.graph import ask
            r1 = ask("深蹲要注意什么？")
            r2 = ask("深蹲要注意什么？")
        assert "熔断" not in r1["llm_error"] and r1["llm_error"] != ""
        assert "熔断" not in r2["llm_error"]
        assert breaker.snapshot()["state"] == "closed"          # 不开闸

# ---------- api 层：嵌入显式 503 + 健康端点 ----------

class TestEmbedDegraded:
    def test_ask_embed_failure_returns_503(self):
        """供应商向量化故障：ask 显式 503（之前是 500 裸栈）。"""
        with patch("storage.embedder.embed_texts",
                   side_effect=EmbeddingError("向量化失败: code=Throttling")):
            resp = client.post("/api/ask", json={"question": "深蹲", "stream": False})
        assert resp.status_code == 503
        assert "向量化" in resp.json()["detail"]

    def test_search_embed_failure_returns_503(self):
        # patch 目标是 searcher 的模块级绑定（retrieval/searcher.py 顶部 import）——
        # patch storage.embedder.embed_texts 管不到 searcher 已绑定的名字（实测教训）
        with patch("retrieval.searcher.embed_texts",
                   side_effect=EmbeddingError("向量化失败: code=InternalError")):
            resp = client.post("/api/search", json={"query": "深蹲", "top_k": 3})
        assert resp.status_code == 503
        assert "向量化" in resp.json()["detail"]

    def test_health_deep_reports_breaker_state(self):
        """health/deep 增 llm_breaker 字段：状态 + 连续失败数（复位后恒闭合）。"""
        resp = client.get("/health/deep")
        assert resp.status_code == 200
        body = resp.json()
        assert body["llm_breaker"]["state"] == "closed"
        assert body["llm_breaker"]["consecutive_failures"] == 0
