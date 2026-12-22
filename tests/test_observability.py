"""可观测性契约测试（批次二）：request_id 全链路 + usage 三维度记账 + stats 对账。

Redis 计数跨测试累积——涉计数的用例先清 stats:* / usage:* 键；
RAG 内部全 mock（不消耗真实额度）。
批次四：stats 扩为六项（+cache_hits / +injection_flagged），精确字典断言同步。
批次六：stats 扩为七项（+hybrid_degraded，混合召回全文通道降级计数）。
批次七：stats 扩为九项（+rewrites / +weak_retrieval，查询理解计数；mock 路径
单轮直通不触发，两键恒零——计数联动在 api 层，应用序列见 _APPLY_API.md）。
批次八：stats 扩为十项（+rerank_degraded，精排主引擎失败计数；mock 路径
不触发，恒零——触发语义在 retrieval 层，见 test_hybrid.py 引擎用例）。
批次十四：stats 扩为十一项（+stream_aborted，客户端断开止损计数）。
批次十九：stats 扩为十四项（+llm_breaker_open / +llm_breaker_rejected /
+embed_degraded，LLM 熔断与向量化降级计数；mock 路径不触发，三键恒零——
熔断触发语义在 utils.circuit_breaker 与图层接线，见 test_circuit_breaker.py）。
"""
import json
import logging
from logging.handlers import TimedRotatingFileHandler
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

import utils.logger as logger_mod
from api.main import app
from config.settings import settings
from storage import cache, usage
from utils.logger import request_id_var

client = TestClient(app)

CTX = [{"heading_path": "依赖注入", "content": "FastAPI 依赖注入系统", "page": None,
        "doc_name": "features.md", "distance": 0.2}]

USAGE_MD = {"input_tokens": 120, "output_tokens": 45, "total_tokens": 165}

_STATS_ZERO = {"requests": 0, "degraded": 0, "empty_retrieval": 0,
               "rate_limited": 0, "cache_hits": 0, "injection_flagged": 0,
               "hybrid_degraded": 0, "rewrites": 0, "weak_retrieval": 0,
               "rerank_degraded": 0, "stream_aborted": 0,
               "llm_breaker_open": 0, "llm_breaker_rejected": 0,
               "embed_degraded": 0}


def _flush_prefixes(*prefixes):
    """清空指定前缀的 Redis 键（Redis 不可用 → 整用例跳过）。"""
    c = cache._get_client()
    if c is None:
        pytest.skip("Redis 不可用，可观测性测试跳过")
    for prefix in prefixes:
        for key in c.scan_iter(match=prefix + "*"):
            c.delete(key)


def _mm(text, usage=None):
    """多模态端点响应替身（批次七端点迁移）：choices[0].message.content = [{'text': ...}]。"""
    return MagicMock(status_code=200,
                     output=MagicMock(choices=[MagicMock(
                         message=MagicMock(content=[{"text": text}]))]),
                     usage=usage)


def _json_ask(llm_usage=None):
    """打一发 JSON 形态 /api/ask（检索/嵌入/LLM 全 mock）。"""
    with patch("storage.embedder.embed_texts") as m_embed, \
         patch("dashscope.MultiModalConversation.call") as m_llm, \
         patch("retrieval.searcher.search_with_rerank") as m_search:
        m_embed.return_value = [[0.1] * 1024]
        m_search.return_value = CTX
        m_llm.return_value = _mm("依赖注入是 FastAPI 核心机制 [1]。", usage=llm_usage)
        return client.post("/api/ask", json={"question": "依赖注入是什么？"})


def _stream_ask(llm_usage=None):
    """打一发流式 /api/ask（末帧带 usage），返回 SSE 事件列表。"""
    with patch("storage.embedder.embed_texts") as m_embed, \
         patch("dashscope.MultiModalConversation.call") as m_llm, \
         patch("retrieval.searcher.search_with_rerank") as m_search:
        m_embed.return_value = [[0.1] * 1024]
        m_search.return_value = CTX
        m_llm.return_value = iter([_mm("依赖注入"),
                                   _mm("是 FastAPI 核心机制 [1]。", usage=llm_usage)])
        with client.stream("POST", "/api/ask",
                           json={"question": "依赖注入是什么？", "stream": True}) as resp:
            events = [json.loads(line[len("data: "):])
                      for line in resp.iter_lines() if line.startswith("data: ")]
    return events


def _degraded_ask():
    """打一发 LLM 失败的 /api/ask（触发降级路径 + 重试后仍失败）。"""
    with patch("storage.embedder.embed_texts") as m_embed, \
         patch("dashscope.MultiModalConversation.call") as m_llm, \
         patch("retrieval.searcher.search_with_rerank") as m_search:
        m_embed.return_value = [[0.1] * 1024]
        m_search.return_value = CTX
        m_llm.return_value = MagicMock(status_code=500, code="InternalError", message="boom")
        return client.post("/api/ask", json={"question": "依赖注入是什么？"})


def _empty_ask():
    """打一发空检索的 /api/ask（不调 LLM）。"""
    with patch("storage.embedder.embed_texts") as m_embed, \
         patch("dashscope.MultiModalConversation.call") as m_llm, \
         patch("retrieval.searcher.search_with_rerank") as m_search:
        m_embed.return_value = [[0.1] * 1024]
        m_search.return_value = []
        return client.post("/api/ask", json={"question": "完全无关的问题"})


# ---------- request_id 全链路 ----------

class TestRequestId:
    def test_generated_and_unique_per_request(self):
        """无请求头 → 服务生成，且每请求唯一"""
        r1 = client.get("/api/documents")
        r2 = client.get("/api/documents")
        assert r1.headers["X-Request-Id"]
        assert r2.headers["X-Request-Id"]
        assert r1.headers["X-Request-Id"] != r2.headers["X-Request-Id"]

    def test_passthrough_upstream_id(self):
        """上游带了 X-Request-Id → 透传（网关关联场景）"""
        r = client.get("/api/documents", headers={"X-Request-Id": "req-fixed-123"})
        assert r.headers["X-Request-Id"] == "req-fixed-123"

    def test_json_formatter_carries_request_id(self):
        """RequestIdFilter 注入 record → JsonFormatter 平铺成顶层字段"""
        token = request_id_var.set("req-fmt-42")
        try:
            record = logging.LogRecord(name="t", level=logging.INFO, pathname=__file__,
                                       lineno=1, msg="hello", args=(), exc_info=None)
            assert logger_mod.RequestIdFilter().filter(record) is True
            payload = json.loads(logger_mod.JsonFormatter().format(record))
            assert payload["request_id"] == "req-fmt-42"
        finally:
            request_id_var.reset(token)


class TestSetupLogging:
    @pytest.mark.parametrize("fmt", ["console", "json"])
    def test_file_handler_and_filter_attach_in_both_modes(self, monkeypatch, fmt):
        """两种 LOG_FORMAT 下都挂：jsonl 文件 handler（落盘与控制台格式解耦）
        + RequestIdFilter（request_id 全链路）。json 模式曾因缩进缺陷不落盘，本测试固化修正。"""
        handlers_before = logging.getLogger().handlers[:]
        monkeypatch.setattr(logger_mod, "_CONFIGURED", False)
        monkeypatch.setattr(settings, "LOG_FORMAT", fmt)
        try:
            logger_mod.setup_logging()
            root = logging.getLogger()
            assert len(root.handlers) == 2
            file_handlers = [h for h in root.handlers
                             if isinstance(h, TimedRotatingFileHandler)]
            assert len(file_handlers) == 1
            for handler in root.handlers:
                assert any(isinstance(f, logger_mod.RequestIdFilter)
                           for f in handler.filters)
            assert fmt == "json" or "%(request_id)s" in root.handlers[0].formatter._fmt
        finally:
            logging.getLogger().handlers = handlers_before


# ---------- usage 三维度记账 ----------

class TestUsageAccounting:
    def test_json_path_records_three_dimensions(self):
        """LLM 成功 → JSON 响应带 usage；会话/密钥/全局三维度数字一致且 TTL 在续"""
        _flush_prefixes("usage:", "stats:")
        resp = _json_ask(llm_usage=MagicMock(input_tokens=120, output_tokens=45))
        assert resp.status_code == 200
        assert resp.json()["usage"] == USAGE_MD
        sid = resp.json()["session_id"]

        snap = usage.get_usage(session_id=sid, key_id="anon")
        expected = {"requests": 1, "input_tokens": 120, "output_tokens": 45}
        assert snap["session"] == expected
        assert snap["key"] == expected
        assert snap["global"] == expected

        c = cache._get_client()
        assert c.ttl(f"usage:session:{sid}:in") > 0        # 写入即续期
        assert c.ttl("usage:key:anon:in") > 0
        assert c.ttl("usage:global:in") == -1              # 全局维度无 TTL

    def test_usage_endpoint_returns_snapshot(self):
        """GET /api/usage：带 session_id 回会话维度；不带只回 key + 全局"""
        _flush_prefixes("usage:")
        sid = _json_ask(llm_usage=MagicMock(input_tokens=120, output_tokens=45)).json()["session_id"]

        body = client.get("/api/usage", params={"session_id": sid}).json()
        assert body["session"]["requests"] == 1
        assert body["key"]["requests"] == 1
        assert body["global"]["requests"] == 1

        body = client.get("/api/usage").json()
        assert body["session"] is None
        assert body["key"]["input_tokens"] == 120
        assert body["global"]["output_tokens"] == 45

    def test_stream_done_event_carries_usage_and_records(self):
        """流式形态：usage 挂在 done 事件（末帧契约），记账数字一致"""
        _flush_prefixes("usage:")
        events = _stream_ask(llm_usage=MagicMock(input_tokens=30, output_tokens=8))
        assert events[-1]["type"] == "done"
        assert events[-1]["usage"] == {"input_tokens": 30, "output_tokens": 8,
                                       "total_tokens": 38}
        assert usage.get_usage(key_id="anon")["global"]["output_tokens"] == 8
        assert usage.get_usage(key_id="anon")["global"]["requests"] == 1

    def test_stream_usage_uses_final_frame_not_per_frame_sum(self):
        """多模态流式每帧带累计 usage（批次七端点迁移），LangChain 聚合 chunk
        时 usage 逐帧相加——中间帧挂账会把账本加成天价；只有收尾帧
        （finish_reason 非 null）允许挂账。mock 两帧都带 usage，断言取末帧值。"""
        _flush_prefixes("usage:")
        with patch("storage.embedder.embed_texts") as m_embed, \
             patch("dashscope.MultiModalConversation.call") as m_llm, \
             patch("retrieval.searcher.search_with_rerank") as m_search:
            m_embed.return_value = [[0.1] * 1024]
            m_search.return_value = CTX

            def _frame(text, out_tokens, finish):
                return MagicMock(
                    status_code=200,
                    output=MagicMock(choices=[MagicMock(
                        message=MagicMock(content=[{"text": text}]),
                        finish_reason=finish)]),
                    usage=MagicMock(input_tokens=30, output_tokens=out_tokens),
                )

            m_llm.return_value = iter([
                _frame("依赖注入", 4, "null"),                    # 中间帧：累计值，必须忽略
                _frame("是 FastAPI 核心机制 [1]。", 8, "stop"),   # 收尾帧：终值
            ])
            with client.stream("POST", "/api/ask",
                               json={"question": "依赖注入是什么？", "stream": True}) as resp:
                events = [json.loads(line[len("data: "):])
                          for line in resp.iter_lines() if line.startswith("data: ")]
        assert events[-1]["type"] == "done"
        assert events[-1]["usage"] == {"input_tokens": 30, "output_tokens": 8,
                                       "total_tokens": 38}
        assert usage.get_usage(key_id="anon")["global"]["output_tokens"] == 8

    def test_empty_retrieval_records_nothing(self):
        """空检索不调 LLM → usage 为 None，全局 token 零增长"""
        _flush_prefixes("usage:")
        resp = _empty_ask()
        assert resp.status_code == 200
        assert resp.json()["usage"] is None

    def test_degraded_and_retry_still_account(self):
        """重试后仍失败 → status=degraded；usage 不可得（异常路径无 usage 字段）"""
        _flush_prefixes("usage:")
        resp = _degraded_ask()
        assert resp.json()["status"] == "degraded"
        assert "usage" not in resp.json()


# ---------- stats 对账 ----------

class TestStats:
    def test_counters_reconcile_with_requests(self):
        """连续请求后计数逐项对上：请求 / 降级 / 检空 / 限流拒绝 / 缓存命中 / 注入标记
        / 混合降级 / 改写 / 弱检索 / 精排降级 / 流式中止 / LLM 熔断开启与快败 /
        向量化降级（批次十九；mock 路径单轮直通 → 后七键恒零。注：降级 ask 的
        瞬时失败会进熔断器计数，但阈值 5 之下的失败不动 stats）"""
        _flush_prefixes("stats:", "ratelimit:", "resp:")
        _json_ask()
        _json_ask()
        assert usage.get_stats() == {"requests": 2, "degraded": 0,
                                     "empty_retrieval": 0, "rate_limited": 0,
                                     "cache_hits": 0, "injection_flagged": 0,
                                     "hybrid_degraded": 0, "rewrites": 0,
                                     "weak_retrieval": 0, "rerank_degraded": 0,
                                     "stream_aborted": 0, "llm_breaker_open": 0,
                                     "llm_breaker_rejected": 0, "embed_degraded": 0}

        resp = _degraded_ask()                              # 降级计数（重试 1 次后仍失败）
        assert resp.json()["status"] == "degraded"
        _empty_ask()                                        # 检空计数
        assert usage.get_stats() == {"requests": 4, "degraded": 1,
                                     "empty_retrieval": 1, "rate_limited": 0,
                                     "cache_hits": 0, "injection_flagged": 0,
                                     "hybrid_degraded": 0, "rewrites": 0,
                                     "weak_retrieval": 0, "rerank_degraded": 0,
                                     "stream_aborted": 0, "llm_breaker_open": 0,
                                     "llm_breaker_rejected": 0, "embed_degraded": 0}

        monkey_limits = pytest.MonkeyPatch()
        monkey_limits.setattr(settings, "RATE_LIMIT_ASK_ANON", 1)
        try:
            _flush_prefixes("ratelimit:")
            assert _json_ask().status_code == 200           # requests=5
            assert _json_ask().status_code == 429           # requests=6，限流拒绝计数
        finally:
            monkey_limits.undo()
        assert usage.get_stats() == {"requests": 6, "degraded": 1,
                                     "empty_retrieval": 1, "rate_limited": 1,
                                     "cache_hits": 0, "injection_flagged": 0,
                                     "hybrid_degraded": 0, "rewrites": 0,
                                     "weak_retrieval": 0, "rerank_degraded": 0,
                                     "stream_aborted": 0, "llm_breaker_open": 0,
                                     "llm_breaker_rejected": 0, "embed_degraded": 0}

    def test_stats_endpoint_shape(self):
        """GET /api/stats：十四项计数、整数类型（批次八 +rerank_degraded，
        批次十四 +stream_aborted，批次十九 +llm_breaker_open/llm_breaker_rejected/
        embed_degraded）"""
        body = client.get("/api/stats").json()
        assert set(body) == {"requests", "degraded", "empty_retrieval",
                             "rate_limited", "cache_hits", "injection_flagged",
                             "hybrid_degraded", "rewrites", "weak_retrieval",
                             "rerank_degraded", "stream_aborted",
                             "llm_breaker_open", "llm_breaker_rejected",
                             "embed_degraded"}
        assert all(isinstance(v, int) for v in body.values())


# ---------- 降级契约与 cache.incr_by ----------

class TestDegradationAndIncrBy:
    def test_usage_and_stats_degrade_silently_when_no_redis(self, monkeypatch):
        """Redis 不可用：记账静默跳过、查询返回零值——可观测层不影响业务"""
        monkeypatch.setattr(cache, "_get_client", lambda: None)
        assert usage.record_usage(session_id="s", key_id="anon",
                                  input_tokens=10, output_tokens=5) is False
        assert usage.record_usage(session_id="s", key_id="anon",
                                  input_tokens=0, output_tokens=0) is False   # 零用量不记
        assert usage.get_usage(key_id="anon")["global"] == {
            "requests": 0, "input_tokens": 0, "output_tokens": 0}
        assert usage.get_stats() == dict(_STATS_ZERO)

    def test_incr_by_with_ttl_refresh(self):
        """incr_by：按量累加，写入刷新 TTL（会话/密钥维度防冷数据常驻）"""
        c = cache._get_client()
        if c is None:
            pytest.skip("Redis 不可用，跳过")
        c.delete("usage:test:incr")
        assert cache.incr_by("usage:test:incr", 5, ttl=60) == 5
        assert cache.incr_by("usage:test:incr", 3, ttl=60) == 8
        assert c.ttl("usage:test:incr") > 0
        assert cache.incr_by("usage:test:incr", 1) == 9      # 不带 ttl → 只计数
        c.delete("usage:test:incr")
