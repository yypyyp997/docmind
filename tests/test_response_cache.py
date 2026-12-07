"""响应缓存契约测试（批次四）：命中/未命中、键语义（问题+库版本+历史指纹）、
入库失效、TTL、kill switch、降级、SSE 重放、命中后会话照常持久化。

缓存默认被 conftest 关闭（防跨测试污染）——本模块用 autouse 夹具显式打开，
并在前后清空 resp:* 键。检索/嵌入/LLM 全 mock（零成本）。
批次七：带历史的 ask 多一次浓缩调用、检空多一次补救重检（两用例断言同步）；
缓存键语义不变——键用问题原话 + 历史指纹，不用浓缩后的检索式。
"""
import json
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from api.main import app
from config.settings import settings
from storage import cache

client = TestClient(app)

CTX = [{"heading_path": "依赖注入", "content": "FastAPI 依赖注入系统", "page": None,
        "doc_name": "features.md", "distance": 0.2}]


def _mm(text, usage=None):
    """多模态端点响应替身（批次七端点迁移）：choices[0].message.content = [{'text': ...}]。"""
    return MagicMock(status_code=200,
                     output=MagicMock(choices=[MagicMock(
                         message=MagicMock(content=[{"text": text}]))]),
                     usage=usage)


def _flush_keys(*prefixes):
    """setup 阶段用：Redis 不可用 → skip（skip 只属于 setup 语义）。"""
    c = cache._get_client()
    if c is None:
        pytest.skip("Redis 不可用，响应缓存测试跳过")
    for prefix in prefixes:
        for key in c.scan_iter(match=prefix + "*"):
            c.delete(key)


def _cleanup_keys(*prefixes):
    """teardown 阶段用：静默清理，绝不 skip——teardown 里调 pytest.skip 会给
    已通过的用例追加第二个（幽灵）结果，总结果数就会多于收集数
    （test_redis_down_still_answers 的 monkeypatch 在夹具收尾时仍生效）。"""
    c = cache._get_client()
    if c is None:
        return
    for prefix in prefixes:
        for key in c.scan_iter(match=prefix + "*"):
            c.delete(key)


@pytest.fixture(autouse=True)
def _enable_cache_and_clean():
    _flush_keys("resp:", "stats:")          # setup：Redis 不可用即跳过本模块
    monkey_flag = settings.RESPONSE_CACHE_ENABLED
    settings.RESPONSE_CACHE_ENABLED = True
    yield
    settings.RESPONSE_CACHE_ENABLED = monkey_flag
    _cleanup_keys("resp:")                   # teardown：静默，不产生额外结果


def _ask(question, mock_answer="答案A", **extra):
    """打一发 JSON /api/ask（全 mock），返回 (响应, LLM mock)。"""
    with patch("storage.embedder.embed_texts") as m_embed, \
         patch("dashscope.MultiModalConversation.call") as m_llm, \
         patch("retrieval.searcher.search_with_rerank") as m_search:
        m_embed.return_value = [[0.1] * 1024]
        m_search.return_value = CTX
        m_llm.return_value = _mm(mock_answer)
        resp = client.post("/api/ask", json={"question": question, **extra})
    return resp, m_llm


def _stream(question, chunks, session_id=""):
    """打一发流式 /api/ask（全 mock），返回 SSE 事件列表。"""
    payload = {"question": question, "stream": True}
    if session_id:
        payload["session_id"] = session_id
    with patch("storage.embedder.embed_texts") as m_embed, \
         patch("dashscope.MultiModalConversation.call") as m_llm, \
         patch("retrieval.searcher.search_with_rerank") as m_search:
        m_embed.return_value = [[0.1] * 1024]
        m_search.return_value = CTX
        m_llm.return_value = iter(_mm(t) for t in chunks)
        with client.stream("POST", "/api/ask", json=payload) as resp:
            events = [json.loads(line[len("data: "):])
                      for line in resp.iter_lines() if line.startswith("data: ")]
    return events


class TestJsonCache:
    def test_cache_hit_skips_llm_and_counts(self):
        """第二次同问：答案来自缓存（mock 换了答案也不生效）、不调 LLM、usage 为 None"""
        r1, _ = _ask("缓存命中测试问题", mock_answer="答案甲")
        assert r1.json()["answer"] == "答案甲"
        before = client.get("/api/stats").json()["cache_hits"]
        r2, m2 = _ask("缓存命中测试问题", mock_answer="答案乙")
        assert r2.json()["answer"] == "答案甲"            # 命中缓存，mock 答案被无视
        assert r2.json()["usage"] is None                 # 没有 LLM 调用——不造数据
        assert m2.call_count == 0
        assert client.get("/api/stats").json()["cache_hits"] == before + 1

    def test_history_changes_the_key(self):
        """历史进指纹：同问题、带会话历史 → 键不同 → 未命中（多轮正确性）

        批次七：带历史的 ask = 浓缩 + 生成两次 LLM 调用（契约变化，计数同步）；
        缓存键仍用问题原话——浓缩只改检索式，不改键。
        """
        r1, _ = _ask("多轮键测试问题", mock_answer="无历史答案")
        sid = r1.json()["session_id"]
        r2, m2 = _ask("多轮键测试问题", mock_answer="带历史的答案", session_id=sid)
        assert r2.json()["answer"] == "带历史的答案"       # 历史非空 → 必然未命中
        assert m2.call_count == 2                          # 浓缩 1 次 + 生成 1 次

    def test_cache_entry_has_ttl(self):
        """缓存条目带 TTL（时间维度兜底）：0 < ttl <= 配置值"""
        r1, _ = _ask("TTL 测试问题")
        assert r1.status_code == 200
        c = cache._get_client()
        keys = list(c.scan_iter(match="resp:*"))
        assert len(keys) == 1
        ttl = c.ttl(keys[0])
        assert 0 < ttl <= settings.RESPONSE_CACHE_TTL_SECONDS

    def test_kill_switch_disables_caching(self, monkeypatch):
        """RESPONSE_CACHE_ENABLED=False：不写缓存、每次都走 LLM"""
        monkeypatch.setattr(settings, "RESPONSE_CACHE_ENABLED", False)
        r1, _ = _ask("开关测试问题", mock_answer="甲")
        r2, m2 = _ask("开关测试问题", mock_answer="乙")
        assert r2.json()["answer"] == "乙"                # 没有缓存可命中
        assert m2.call_count == 1
        assert not list(cache._get_client().scan_iter(match="resp:*"))

    def test_redis_down_still_answers(self, monkeypatch):
        """降级契约：Redis 不可用 → 缓存整体失效，问答照常（回源 LLM）"""
        monkeypatch.setattr(cache, "_get_client", lambda: None)
        r1, _ = _ask("降级测试问题", mock_answer="甲")
        r2, m2 = _ask("降级测试问题", mock_answer="乙")
        assert r1.status_code == 200
        assert r2.json()["answer"] == "乙"
        assert m2.call_count == 1

    def test_empty_retrieval_answer_not_cached(self):
        """检空直通话术不进缓存（没有 LLM 成本，缓存无收益）：第二次照常检索

        批次七：检空触发一次补救改写（grade 判弱 → rewrite → 重检索一轮），
        dashscope 补 mock 保持零成本契约（原版漏 mock，曾真实调用 API 被限流）；
        检空以终态计 → 第二次检索 2 次（初检 + 补救）。
        """
        with patch("storage.embedder.embed_texts") as m_embed, \
             patch("dashscope.MultiModalConversation.call") as m_llm, \
             patch("retrieval.searcher.search_with_rerank") as m_search:
            m_embed.return_value = [[0.1] * 1024]
            m_search.return_value = []
            m_llm.return_value = _mm("检空不缓存问题")      # 改写原样返回 → 不计次
            r1 = client.post("/api/ask", json={"question": "检空不缓存问题"})
        with patch("storage.embedder.embed_texts") as m_embed, \
             patch("dashscope.MultiModalConversation.call") as m_llm, \
             patch("retrieval.searcher.search_with_rerank") as m_search:
            m_embed.return_value = [[0.1] * 1024]
            m_search.return_value = []                    # 两发都检空——漏了这行 MagicMock 会进响应序列化
            m_llm.return_value = _mm("检空不缓存问题")
            r2 = client.post("/api/ask", json={"question": "检空不缓存问题"})
            assert m_search.call_count == 2               # 批次七：初检 + 补救重检（终态口径）
            assert m_llm.call_count == 1                  # 只有改写调用，生成零调用
        assert r1.json()["answer"] == "知识库中没有相关内容。"
        assert r2.json()["answer"] == "知识库中没有相关内容。"

    def test_hit_persists_exchange_for_future_turns(self):
        """命中后会话照常持久化：否则下一轮历史缺一轮（多轮正确性）"""
        from storage.chat_store import get_recent
        r1, _ = _ask("命中持久化测试问题", mock_answer="缓存答案")
        sid1 = r1.json()["session_id"]
        r2, _ = _ask("命中持久化测试问题", mock_answer="别的答案")   # 命中 → 新会话
        sid2 = r2.json()["session_id"]
        assert sid2 != sid1
        assert r2.json()["answer"] == "缓存答案"
        recent = get_recent(sid2, limit=10)
        assert len(recent) == 2
        assert recent[0]["role"] == "assistant" and recent[0]["content"] == "缓存答案"
        assert recent[1]["role"] == "user" and recent[1]["content"] == "命中持久化测试问题"


class TestVersionInvalidation:
    def test_save_and_delete_bump_kb_version(self, monkeypatch):
        """入库/删除提交成功 → 知识库版本各 +1（storage 层失效锚点）"""
        monkeypatch.setattr("storage.document_store.embed_texts",
                            lambda texts: [[0.1] * 1024 for _ in texts])
        from chunking.splitter import Chunk
        from storage.document_store import delete_document, save_document
        doc = "批次四缓存失效测试文档"
        before = cache.get_kb_version()
        save_document(doc, [Chunk(content="内容", doc_name=doc, page=1,
                                  heading_path="h", chunk_index=0)])
        mid = cache.get_kb_version()
        assert mid == before + 1
        delete_document(doc)
        assert cache.get_kb_version() == mid + 1

    def test_version_bump_invalidates_cached_answer(self):
        """版本变了 → 同问题未命中（旧条目失联，回源重新生成）"""
        r1, _ = _ask("版本失效测试问题", mock_answer="旧版答案")
        assert r1.json()["answer"] == "旧版答案"
        cache.bump_kb_version()
        r2, m2 = _ask("版本失效测试问题", mock_answer="新版答案")
        assert r2.json()["answer"] == "新版答案"
        assert m2.call_count == 1


class TestStreamCache:
    def test_stream_replays_cached_answer_as_single_delta(self):
        """流式命中：按事件契约重放 session → retrieved → delta → done"""
        events1 = _stream("流式缓存测试问题", ["第一轮", "流式答案"])
        assert events1[-1]["type"] == "done"
        assert events1[-1]["answer"] == "第一轮流式答案"
        events2 = _stream("流式缓存测试问题", ["完全", "不同内容"])
        assert [e["type"] for e in events2] == ["session", "retrieved", "delta", "done"]
        deltas = [e["text"] for e in events2 if e["type"] == "delta"]
        assert deltas == ["第一轮流式答案"]               # 单帧全量重放
        assert events2[-1]["answer"] == "第一轮流式答案"
        assert events2[-1]["usage"] is None
        assert events2[-1]["session_id"] == events2[0]["session_id"]
