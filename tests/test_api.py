"""API 层测试：TestClient 全端点覆盖（认证/业务/异常路径）。

依赖：storage 测试隔离已就位（docmind_test 库）+ config.settings（API_KEY 开发模式为空 = 跳过认证）。
注意：API_KEY 非空时需要带 X-API-Key 头——测试通过 monkeypatch 控制 API_KEY 状态。
批次十一 ACL：档位判定矩阵 + 映射钥匙认证 + allowed_groups 透传 + 缓存键档位段。
"""
import os
import uuid

import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock

from api.main import app

client = TestClient(app)

# ---------- 无认证端点 ----------

def test_health():
    """存活探针：无认证 200"""
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"

# ---------- 认证依赖的两种模式 ----------

def test_search_dev_mode_no_auth_required():
    """开发模式（API_KEY 空）：search 无需认证头"""
    resp = client.post("/api/search", json={"query": "深蹲", "top_k": 3})
    assert resp.status_code == 200          # 开发模式放行（真实检索消耗额度）

def test_search_auth_mode_missing_key(monkeypatch):
    """认证模式（API_KEY 非空）：无认证头 → 401"""
    monkeypatch.setattr("api.main.API_KEY", "secret-key-123")
    resp = client.post("/api/search", json={"query": "深蹲"})
    assert resp.status_code == 401

def test_search_auth_mode_wrong_key(monkeypatch):
    """认证模式：错误 Key → 401"""
    monkeypatch.setattr("api.main.API_KEY", "secret-key-123")
    resp = client.post("/api/search", json={"query": "深蹲"},
                       headers={"X-API-Key": "wrong"})
    assert resp.status_code == 401

def test_search_auth_mode_correct_key(monkeypatch):
    """认证模式：正确 Key → 放行"""
    monkeypatch.setattr("api.main.API_KEY", "secret-key-123")
    resp = client.post("/api/search", json={"query": "深蹲"},
                       headers={"X-API-Key": "secret-key-123"})
    assert resp.status_code == 200

# ---------- 批次十一 ACL：档位判定与检索过滤 ----------

class TestACLClearance:
    """批次十一：认证矩阵扩展 + 档位判定 + allowed_groups 透传 + 缓存键档位段。

    开发模式（API_KEY 空）= public 档：dev 不再匿名全量（fail-safe 方向的默认）。
    monkeypatch 直接改 settings 实例属性（与既有认证测试同款手法），测完自动还原。
    """

    def test_caller_clearance_matrix(self, monkeypatch):
        """档位判定矩阵（api.main._caller_clearance）"""
        import api.main as api_main
        monkeypatch.setattr("api.main.API_KEY", "master-key")
        monkeypatch.setattr(api_main.settings, "API_KEY_CLEARANCES",
                            {"team-key-1": "team", "pub-key-1": "public"})
        assert api_main._caller_clearance("master-key") == "restricted"
        assert api_main._caller_clearance("team-key-1") == "team"
        assert api_main._caller_clearance("pub-key-1") == "public"
        assert api_main._caller_clearance("unknown") == "public"      # 未知 fail-safe
        assert api_main._caller_clearance("") == "public"             # 匿名
        assert api_main._caller_clearance("   ") == "public"          # 空白钥匙
        monkeypatch.setattr("api.main.API_KEY", "")
        assert api_main._caller_clearance("") == "public"             # 开发态
        assert api_main._caller_clearance("anything") == "public"
        monkeypatch.setattr(api_main.settings, "ACL_ENABLED", False)
        assert api_main._caller_clearance("master-key") is None       # kill switch

    def test_mapped_key_authenticates_and_maps_group(self, monkeypatch):
        """映射钥匙：可认证（与主钥匙同权）+ 档位映射生效（team → public+team）"""
        import api.main as api_main
        monkeypatch.setattr("api.main.API_KEY", "master-key")
        monkeypatch.setattr(api_main.settings, "API_KEY_CLEARANCES", {"team-key-1": "team"})
        captured: dict = {}

        def fake_search(query, top_k=5, doc_name=None, query_vector=None, allowed_groups=None):
            captured["allowed_groups"] = allowed_groups
            return []
        monkeypatch.setattr("retrieval.searcher.search", fake_search)
        resp = client.post("/api/search", json={"query": "深蹲", "use_rerank": False},
                           headers={"X-API-Key": "team-key-1"})
        assert resp.status_code == 200
        assert captured["allowed_groups"] == ["public", "team"]

    def test_unknown_key_still_rejected_in_auth_mode(self, monkeypatch):
        """映射之外的不知名钥匙仍然 401（认证不放水）"""
        import api.main as api_main
        monkeypatch.setattr("api.main.API_KEY", "master-key")
        monkeypatch.setattr(api_main.settings, "API_KEY_CLEARANCES", {"team-key-1": "team"})
        resp = client.post("/api/search", json={"query": "深蹲"},
                           headers={"X-API-Key": "other-key"})
        assert resp.status_code == 401

    def test_empty_key_header_never_passes_even_if_map_holds_empty(self, monkeypatch):
        """空串守卫：映射含空钥匙也不会让匿名请求过认证（防映射事故放全量）"""
        import api.main as api_main
        monkeypatch.setattr("api.main.API_KEY", "master-key")
        monkeypatch.setattr(api_main.settings, "API_KEY_CLEARANCES", {"": "team"})
        resp = client.post("/api/search", json={"query": "深蹲"})
        assert resp.status_code == 401

    def test_dev_mode_search_passes_public_group(self, monkeypatch):
        """开发模式：search 层收到 public 白名单（不再 None 全量）"""
        captured: dict = {}

        def fake_search(query, top_k=5, doc_name=None, query_vector=None, allowed_groups=None):
            captured["allowed_groups"] = allowed_groups
            return []
        monkeypatch.setattr("retrieval.searcher.search", fake_search)
        resp = client.post("/api/search", json={"query": "深蹲", "use_rerank": False})
        assert resp.status_code == 200
        assert captured["allowed_groups"] == ["public"]

    def test_acl_kill_switch_disables_filtering(self, monkeypatch):
        """ACL_ENABLED=False → 检索层收到 None（kill switch 回现行为）"""
        import api.main as api_main
        monkeypatch.setattr(api_main.settings, "ACL_ENABLED", False)
        captured: dict = {}

        def fake_search(query, top_k=5, doc_name=None, query_vector=None, allowed_groups=None):
            captured["allowed_groups"] = allowed_groups
            return []
        monkeypatch.setattr("retrieval.searcher.search", fake_search)
        resp = client.post("/api/search", json={"query": "深蹲", "use_rerank": False})
        assert resp.status_code == 200
        assert captured["allowed_groups"] is None

    @patch("agent.graph._generate")
    @patch("retrieval.searcher.search_with_rerank")
    def test_ask_dev_mode_passes_public_group(self, mock_search, mock_gen):
        """/api/ask：dev 档位 public → ask 的检索收到 public 白名单"""
        mock_search.return_value = [
            {"heading_path": "依赖注入", "content": "FastAPI 依赖注入系统", "page": None,
             "doc_name": "features.md", "distance": 0.2}]
        mock_gen.return_value = {"context_text": "[1] ...", "answer": "依赖注入是 [1]。",
                                 "llm_error": ""}
        resp = client.post("/api/ask", json={"question": "什么是依赖注入？"})
        assert resp.status_code == 200
        assert mock_search.call_args.kwargs["allowed_groups"] == ["public"]

    @patch("agent.graph._generate")
    @patch("retrieval.searcher.search_with_rerank")
    def test_ask_master_key_no_filter(self, mock_search, mock_gen, monkeypatch):
        """主钥匙 = restricted 全量：检索层收到 None（向后兼容）"""
        monkeypatch.setattr("api.main.API_KEY", "master-key")
        mock_search.return_value = [
            {"heading_path": "依赖注入", "content": "FastAPI 依赖注入系统", "page": None,
             "doc_name": "features.md", "distance": 0.2}]
        mock_gen.return_value = {"context_text": "[1] ...", "answer": "依赖注入是 [1]。",
                                 "llm_error": ""}
        resp = client.post("/api/ask", json={"question": "什么是依赖注入？"},
                           headers={"X-API-Key": "master-key"})
        assert resp.status_code == 200
        assert mock_search.call_args.kwargs["allowed_groups"] is None

    @patch("agent.graph._generate")
    @patch("retrieval.searcher.search_with_rerank")
    def test_cache_key_includes_clearance_segment(self, mock_search, mock_gen, monkeypatch):
        """缓存键带档位段：restricted 与 public 各自独立条目（restricted 不 replay 给低档）"""
        import api.main as api_main
        monkeypatch.setattr(api_main.settings, "RESPONSE_CACHE_ENABLED", True)
        monkeypatch.setattr("storage.cache.cache_get", lambda key: None)
        keys: list[str] = []
        monkeypatch.setattr("storage.cache.cache_set",
                            lambda key, value, ttl=None: keys.append(key))
        mock_search.return_value = [
            {"heading_path": "依赖注入", "content": "FastAPI 依赖注入系统", "page": None,
             "doc_name": "features.md", "distance": 0.2}]
        mock_gen.return_value = {"context_text": "[1] ...", "answer": "依赖注入是 [1]。",
                                 "llm_error": ""}
        # 第一发：开发态（API_KEY 空）= public 档
        client.post("/api/ask", json={"question": "ACL缓存键分档测试问题"})
        # 第二发：主钥匙 = restricted 档
        monkeypatch.setattr("api.main.API_KEY", "master-key")
        client.post("/api/ask", json={"question": "ACL缓存键分档测试问题"},
                    headers={"X-API-Key": "master-key"})
        assert len(keys) == 2
        assert ":public:" in keys[0]
        assert ":restricted:" in keys[1]
        assert keys[0] != keys[1]


# ---------- 校验与异常路径 ----------

def test_search_validation_empty_query():
    """空 query → 422（pydantic 校验）"""
    resp = client.post("/api/search", json={"query": "", "top_k": 3})
    assert resp.status_code == 422

def test_ingest_file_not_found():
    """入库文件不存在 → 404"""
    resp = client.post("/api/ingest", json={"path": r"D:\不存在\fake.md"})
    assert resp.status_code == 404

def test_delete_nonexistent_document():
    """删除不存在的文档 → 404"""
    resp = client.delete("/api/documents/不存在的文档XYZ")
    assert resp.status_code == 404

def test_documents_list_returns_list():
    """文档清单 → 返回列表"""
    resp = client.get("/api/documents")
    assert resp.status_code == 200
    assert isinstance(resp.json(), list)


# ---------- 问答端点（agent 层接入） ----------


class TestAskEndpoint:
    @patch("agent.graph._generate")
    @patch("retrieval.searcher.search_with_rerank")
    def test_ask_ok(self, mock_search, mock_gen):
        """问答成功：answer + sources 结构完整（LLM 与检索全 mock，零成本）。"""
        mock_search.return_value = [
            {"heading_path": "依赖注入", "content": "FastAPI 依赖注入系统", "page": None,
             "doc_name": "features.md", "distance": 0.2}
        ]
        mock_gen.return_value = {"context_text": "[1] ...", "answer": "依赖注入是 [1]。",
                                 "llm_error": ""}
        resp = client.post("/api/ask", json={"question": "什么是依赖注入？"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["answer"] == "依赖注入是 [1]。"
        assert body["sources"][0]["doc_name"] == "features.md"
        assert body["contexts"][0]["heading_path"] == "依赖注入"

    @patch("agent.graph._generate")
    @patch("retrieval.searcher.search_with_rerank")
    def test_ask_llm_failure_degrades(self, mock_search, mock_gen):
        """LLM 失败 → status=degraded + 返回检索切片（降级契约）。"""
        mock_search.return_value = [
            {"heading_path": "中间件", "content": "middleware 内容", "page": None,
             "doc_name": "features.md", "distance": 0.3}
        ]
        mock_gen.return_value = {"context_text": "[1] ...", "answer": "",
                                 "llm_error": "API InternalError: boom"}
        resp = client.post("/api/ask", json={"question": "中间件怎么写？"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "degraded"
        assert "InternalError" in body["detail"]
        assert body["results"][0]["content"] == "middleware 内容"

    def test_ask_validation_empty_question(self):
        """空问题 → 422（pydantic 校验）"""
        resp = client.post("/api/ask", json={"question": ""})
        assert resp.status_code == 422

class TestAskSession:
    """多轮会话：session 回传 + 分层装配历史进提示词（真实 PG，mock 向量化/LLM/检索）。"""

    def _ask(self, question, session_id="", answer="依赖注入是 FastAPI 核心机制"):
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
                    message=MagicMock(content=[{"text": answer + "\n来源: [1]"}]))]),
            )
            body = client.post("/api/ask",
                               json={"question": question, "session_id": session_id}).json()
        return body, mock_llm

    def test_first_call_returns_new_session_id(self):
        body, _ = self._ask("依赖注入是什么？")
        assert body["status"] == "ok"
        assert body["session_id"] != ""

    def test_second_call_with_session_id_sees_history(self):
        """会话回传：第一轮的问答经 PG 持久化后进入第二轮提示词"""
        first, _ = self._ask("依赖注入是什么？")
        sid = first["session_id"]
        second, mock_llm = self._ask("刚才第一句话说了什么？", session_id=sid)
        assert second["session_id"] == sid
        prompt = mock_llm.call_args.kwargs["messages"][0]["content"][0]["text"]
        assert "依赖注入是什么？" in prompt              # 第一轮问题进提示词
        assert "依赖注入是 FastAPI 核心机制" in prompt   # 第一轮回答进提示词

class TestAskStreamEndpoint:
    """stream=true：SSE 真流式契约 + 会话持久化（真实 PG，mock 向量化/LLM 流/检索）。"""

    def _stream(self, question, session_id="", answer="依赖注入是 FastAPI 核心机制"):
        import json as _json
        with patch("storage.embedder.embed_texts") as mock_embed, \
             patch("dashscope.MultiModalConversation.call") as mock_llm, \
             patch("retrieval.searcher.search_with_rerank") as mock_search:
            mock_embed.return_value = [[0.1] * 1024]
            mock_search.return_value = [
                {"heading_path": "依赖注入", "content": "FastAPI 依赖注入系统", "page": None,
                 "doc_name": "features.md", "distance": 0.2}
            ]
            chunks = ["依赖注入", "是 FastAPI 核心机制 [1]。"]
            mock_llm.return_value = iter([
                MagicMock(status_code=200,
                          output=MagicMock(choices=[MagicMock(
                              message=MagicMock(content=[{"text": t}]))]))
                for t in chunks
            ])
            with client.stream("POST", "/api/ask",
                               json={"question": question, "session_id": session_id,
                                     "stream": True}) as resp:
                assert resp.status_code == 200
                assert resp.headers["content-type"].startswith("text/event-stream")
                events = []
                for line in resp.iter_lines():
                    if line.startswith("data: "):
                        events.append(_json.loads(line[len("data: "):]))
        return events, mock_llm

    def test_stream_sse_contract_and_session(self):
        events, _ = self._stream("依赖注入是什么？")
        types = [e["type"] for e in events]
        assert types[0] == "session"
        assert types[1] == "retrieved"
        assert types[-1] == "done"
        deltas = "".join(e["text"] for e in events if e["type"] == "delta")
        assert deltas == "依赖注入是 FastAPI 核心机制 [1]。"
        assert events[-1]["sources"][0]["doc_name"] == "features.md"
        assert events[-1]["session_id"] == events[0]["session_id"] != ""

    def test_stream_second_call_history_enters_prompt(self):
        """流式会话持久化：第一轮经 PG 入库后进入第二轮提示词"""
        first, _ = self._stream("依赖注入是什么？")
        sid = first[-1]["session_id"]
        _, mock_llm = self._stream("刚才第一句话说了什么？", session_id=sid)
        prompt = mock_llm.call_args.kwargs["messages"][0]["content"][0]["text"]
        assert "依赖注入是什么？" in prompt              # 第一轮问题进提示词
        assert "依赖注入是 FastAPI 核心机制" in prompt   # 第一轮回答进提示词


# ---------- 批次十二：会话归属校验（ADR-009） ----------

class TestSessionOwnership:
    """A 钥匙建的会话，B 钥匙续不得（404 不泄露存在性）；自己续正常；
    无归属行的会话（存量旧会话/揑造 ID）fail-closed；开关关 = 现行为。"""

    def _ask(self, question, session_id="", api_key=""):
        with patch("storage.embedder.embed_texts") as mock_embed, \
             patch("dashscope.MultiModalConversation.call") as mock_llm, \
             patch("retrieval.searcher.search_with_rerank") as mock_search:
            mock_embed.return_value = [[0.1] * 1024]
            mock_search.return_value = [
                {"heading_path": "依赖注入", "content": "FastAPI 依赖注入系统", "page": None,
                 "doc_name": "features.md", "distance": 0.2}]
            mock_llm.return_value = MagicMock(
                status_code=200,
                output=MagicMock(choices=[MagicMock(
                    message=MagicMock(content=[{"text": "回答\n来源: [1]"}]))]),
            )
            headers = {"X-API-Key": api_key} if api_key else {}
            return client.post("/api/ask",
                               json={"question": question, "session_id": session_id},
                               headers=headers)

    def test_owner_can_continue_own_session(self, monkeypatch):
        monkeypatch.setattr("api.main.API_KEY", "master-key")
        resp = self._ask("第一问", api_key="master-key")
        assert resp.status_code == 200
        sid = resp.json()["session_id"]
        resp2 = self._ask("第二问", session_id=sid, api_key="master-key")
        assert resp2.status_code == 200

    def test_foreign_key_cannot_continue_others_session(self, monkeypatch):
        """A 建会话，B（另一把有效钥匙）续 → 404（与"不存在"同响应，不泄露存在性）。"""
        import api.main as api_main
        monkeypatch.setattr("api.main.API_KEY", "master-key")
        # B 必须是持有效钥匙的调用方：注册进映射表，让它穿过认证层到达归属校验
        monkeypatch.setattr(api_main.settings, "API_KEY_CLEARANCES", {"other-key": "restricted"})
        sid = self._ask("第一问", api_key="master-key").json()["session_id"]
        resp = self._ask("偷看", session_id=sid, api_key="other-key")
        assert resp.status_code == 404

    def test_session_without_owner_row_is_rejected(self, monkeypatch):
        """无归属行的会话（存量旧会话/揑造 ID）fail-closed → 404"""
        monkeypatch.setattr("api.main.API_KEY", "master-key")
        fake_sid = uuid.uuid4().hex                       # 从未有过的会话 ID
        resp = self._ask("续一个不存在的会话", session_id=fake_sid, api_key="master-key")
        assert resp.status_code == 404

    def test_ownership_switch_off_restores_legacy(self, monkeypatch):
        """kill switch 关：无归属行的会话也能续（现行为回退）"""
        import api.main as api_main
        monkeypatch.setattr("api.main.API_KEY", "master-key")
        monkeypatch.setattr(api_main.settings, "SESSION_OWNERSHIP_ENABLED", False)
        fake_sid = uuid.uuid4().hex
        resp = self._ask("开关关续会话", session_id=fake_sid, api_key="master-key")
        assert resp.status_code == 200

    def test_dev_mode_anon_can_continue_anon_session(self):
        """dev 模式（API_KEY 空）：匿名身份共享——匿名可续匿名会话（文档标注行为）"""
        resp = self._ask("第一问")
        assert resp.status_code == 200
        sid = resp.json()["session_id"]
        resp2 = self._ask("第二问", session_id=sid)
        assert resp2.status_code == 200

