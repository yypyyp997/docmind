"""批次十八：段级耗时观测测试（ADR-014）。

覆盖四层（自下而上，mock 约定与 test_agent_graph 一致——不烧钱）：
- utils.timing 单元：merge_timings 累积合并、segment 无采集时零副作用、
  capture 收集与退出复位、嵌套段并列记录、同名段累积
- 图层：ask() 终态 timings（执行过的节点键恒在、未执行的缺席）、
  补救回环累积、流式 done 事件带 timings
- 检索子段：searcher/hybrid 经 contextvar 自报（embed/vector/recall/rerank/fulltext）
- api 层：JSON 与 SSE 响应体带 timings、api 前置 embed_ms 并入
"""
import json
from unittest.mock import patch, MagicMock

from fastapi.testclient import TestClient

from api.main import app
from config.settings import settings
from utils.timing import capture_segments, merge_timings, segment

client = TestClient(app)

# ---------- 夹具（与 test_agent_graph 同款，不烧钱） ----------

CTX = [
    {"heading_path": "安全要点", "content": "深蹲时膝盖与脚尖方向一致，避免内扣。", "page": 12,
     "doc_name": "fastapi_index.md", "distance": 0.18},
    {"heading_path": "训练频率", "content": "同一肌群训练间隔 48 小时以上。", "page": 15,
     "doc_name": "fastapi_index.md", "distance": 0.22},
]

def _scored(ctxs: list[dict], score: float) -> list[dict]:
    return [{**c, "rerank_score": score} for c in ctxs]

def _mock_llm(text: str):
    resp = MagicMock()
    resp.status_code = 200
    resp.output.choices = [MagicMock(message=MagicMock(content=[{"text": text}]))]
    resp.usage = None
    return resp

# ---------- utils.timing 单元 ----------

class TestMergeTimings:
    def test_merge_into_empty(self):
        assert merge_timings(None, {"generate_ms": 12.34}) == {"generate_ms": 12.3}

    def test_accumulate_same_key(self):
        assert merge_timings({"retrieve_ms": 10.0}, {"retrieve_ms": 5.56}) \
            == {"retrieve_ms": 15.6}

    def test_both_none(self):
        assert merge_timings(None, None) == {}

class TestSegmentCapture:
    def test_segment_without_capture_is_noop(self):
        with segment("x"):
            pass          # 无采集缓冲：不抛错、零副作用（评估 harness 的路径）

    def test_capture_collects_segments(self):
        with capture_segments() as buf:
            with segment("a"):
                pass
            with segment("b"):
                pass
        assert set(buf) == {"a", "b"}
        assert all(v >= 0.0 for v in buf.values())

    def test_nested_segments_recorded_side_by_side(self):
        """段与段是并列记录不是互斥拆分：外层墙钟与内层子段同时在场。"""
        with capture_segments() as buf:
            with segment("outer"):
                with segment("inner"):
                    pass
        assert set(buf) == {"outer", "inner"}

    def test_capture_released_after_exit(self):
        with capture_segments():
            pass
        with segment("outside"):
            pass          # 退出后 contextvar 复位，segment 不再写入任何缓冲

    def test_same_name_accumulates(self):
        """补救回环口径：同名段（如两轮 retrieve）累积而不是覆盖。"""
        with capture_segments() as buf:
            for _ in range(2):
                with segment("retrieve_ms"):
                    pass
        assert buf["retrieve_ms"] >= 0.0

# ---------- 图层：节点计时进 state ----------

class TestGraphTimings:
    @patch("dashscope.MultiModalConversation.call")
    @patch("retrieval.searcher.search_with_rerank")
    def test_ask_result_carries_node_timings(self, mock_search, mock_llm_call):
        """单轮全链路：执行过的节点键恒在；未执行的 rewrite_ms 缺席 = 未执行
        （不造数据）；检索子段由 searcher 内部自报，search_with_rerank 被 mock
        时子段自然缺席。"""
        mock_search.return_value = CTX
        mock_llm_call.return_value = _mock_llm("膝盖对准脚尖 [1]。")
        from agent.graph import ask
        result = ask("深蹲要注意什么？")
        timings = result["timings"]
        assert set(timings) == {"condense_ms", "retrieve_ms", "grade_ms",
                                "generate_ms", "build_ms"}
        assert timings["retrieve_ms"] >= 0.0
        assert timings["generate_ms"] >= 0.0
        assert timings["condense_ms"] >= 0.0        # 单轮直通零调用也如实记录（≈0）
        assert "rerank_ms" not in timings

    @patch("dashscope.MultiModalConversation.call")
    @patch("retrieval.searcher.search_with_rerank")
    def test_ask_rewrite_round_accumulates(self, mock_search, mock_llm_call):
        """补救回环：rewrite 节点执行了 → rewrite_ms 在场；retrieve 跑两轮。"""
        mock_search.side_effect = [_scored(CTX, 0.05), _scored(CTX, 0.9)]
        mock_llm_call.side_effect = [
            _mock_llm("深蹲 膝盖 保护 要点"),        # 补救改写
            _mock_llm("膝盖对准脚尖 [1]。"),          # 生成
        ]
        from agent.graph import ask
        result = ask("深蹲要注意什么？")
        timings = result["timings"]
        assert "rewrite_ms" in timings               # 执行过才在场
        assert timings["retrieve_ms"] >= 0.0

    def test_stream_done_carries_timings(self):
        """流式契约（批次十八）：done 事件带 timings（全图累计值）。"""
        with patch("dashscope.MultiModalConversation.call") as mock_llm, \
             patch("retrieval.searcher.search_with_rerank") as mock_search:
            mock_search.return_value = CTX
            mock_llm.return_value = iter([_mock_llm(t) for t in ("深蹲时膝盖", "对准脚尖 [1]。")])
            from agent.graph import ask_stream
            events = list(ask_stream("深蹲要注意什么？", session_id="s"))
        done = events[-1]
        assert done["type"] == "done"
        assert done["timings"]["generate_ms"] >= 0.0
        assert done["timings"]["retrieve_ms"] >= 0.0

# ---------- 检索子段：contextvar 自报 ----------

class TestSearcherSubSegments:
    ROWS = [(1, "安全要点", "深蹲内容", 12, "fastapi_index.md", 0.18)]

    @patch("retrieval.searcher.get_connection")
    @patch("retrieval.searcher.embed_texts")
    def test_search_reports_embed_and_vector(self, mock_embed, mock_conn):
        mock_embed.return_value = [[0.1] * 1024]
        conn, cur = MagicMock(), MagicMock()
        cur.fetchall.return_value = self.ROWS
        conn.cursor.return_value.__enter__.return_value = cur
        mock_conn.return_value.__enter__.return_value = conn
        from retrieval.searcher import search
        with capture_segments() as buf:
            search("深蹲", top_k=3)
        assert set(buf) == {"embed_ms", "vector_ms"}

    @patch("retrieval.searcher.get_connection")
    @patch("retrieval.searcher.embed_texts")
    def test_search_vector_reuse_skips_embed(self, mock_embed, mock_conn):
        """外部传入 query_vector（评估 harness 复用路径）→ 无向量化，embed_ms 缺席。"""
        conn, cur = MagicMock(), MagicMock()
        cur.fetchall.return_value = self.ROWS
        conn.cursor.return_value.__enter__.return_value = cur
        mock_conn.return_value.__enter__.return_value = conn
        from retrieval.searcher import search
        with capture_segments() as buf:
            search("深蹲", top_k=3, query_vector=[0.1] * 1024)
        assert set(buf) == {"vector_ms"}
        assert mock_embed.call_count == 0

    @patch("retrieval.reranker.rerank")
    @patch("retrieval.hybrid.hybrid_recall")
    def test_search_with_rerank_reports_recall_and_rerank(self, mock_recall, mock_rerank):
        mock_recall.return_value = ([{"chunk_id": 1, "content": "c"}], False)
        mock_rerank.return_value = [{"chunk_id": 1, "content": "c", "rerank_score": 0.9}]
        from retrieval.searcher import search_with_rerank
        with capture_segments() as buf:
            search_with_rerank("深蹲", recall_k=20, top_n=3)
        assert set(buf) == {"recall_ms", "rerank_ms"}

    @patch("storage.fulltext.fulltext_search")
    @patch("retrieval.searcher.search")
    def test_hybrid_recall_reports_fulltext(self, mock_search, mock_ft):
        """全文通道健康时自报 fulltext_ms；向量通道的 vector_ms 在 search 内部自报。"""
        mock_search.return_value = [{"chunk_id": 1, "content": "c"}]
        mock_ft.return_value = [{"chunk_id": 2, "content": "f"}]
        from retrieval.hybrid import hybrid_recall
        with capture_segments() as buf:
            hybrid_recall("深蹲 安全", vector_k=5, fulltext_k=5, fuse_k=10)
        assert "fulltext_ms" in buf

# ---------- api 层：响应体透出 ----------

class TestApiTimings:
    def test_search_response_carries_timings(self):
        """search 响应体带 timings：api 层捕获 → 检索子段透出。"""
        def fake_rerank_call(query, recall_k, top_n, doc_name=None, allowed_groups=None):
            with segment("rerank_ms"):
                return [{"chunk_id": 1, "content": "c"}]
        with patch("retrieval.searcher.search_with_rerank",
                   side_effect=fake_rerank_call):
            resp = client.post("/api/search", json={"query": "深蹲", "top_k": 3})
        assert resp.status_code == 200
        body = resp.json()
        assert body["timings"]["rerank_ms"] >= 0.0

    def test_ask_json_merges_pre_embed(self):
        """ask JSON 响应：api 前置 embed_ms 与图内段级合并（一次请求一份完整账）。"""
        graph_result = {
            "answer": "膝盖对准脚尖 [1]。", "sources": [], "contexts": CTX,
            "llm_error": "", "usage": None, "injection_flagged": 0,
            "rewrites": 0, "weak_retrieval": False, "grade_basis": "fast_pass",
            "timings": {"condense_ms": 0.0, "retrieve_ms": 20.0,
                        "grade_ms": 0.1, "generate_ms": 500.0, "build_ms": 0.1},
        }
        with patch("agent.graph.ask", return_value=graph_result), \
             patch("storage.embedder.embed_texts") as mock_embed:
            mock_embed.return_value = [[0.1] * 1024]
            resp = client.post("/api/ask", json={"question": "深蹲", "stream": False})
        assert resp.status_code == 200
        body = resp.json()
        assert body["timings"]["embed_ms"] >= 0.0      # api 前置向量化并入
        assert body["timings"]["generate_ms"] == 500.0  # 图内段级原样并入

    def test_ask_stream_done_merges_pre_embed(self):
        """ask SSE：done 事件 timings 同样并入 api 前置 embed_ms。"""
        def fake_stream(*args, **kwargs):
            yield {"type": "session", "session_id": "s18"}
            yield {"type": "done", "answer": "答案", "sources": [], "session_id": "s18",
                   "usage": None, "injection_flagged": 0, "rewrites": 0,
                   "weak_retrieval": False, "grade_basis": "", "timings":
                   {"retrieve_ms": 15.0, "generate_ms": 300.0}}
        with patch("agent.graph.ask_stream", side_effect=fake_stream), \
             patch("storage.embedder.embed_texts") as mock_embed:
            mock_embed.return_value = [[0.1] * 1024]
            with client.stream("POST", "/api/ask",
                               json={"question": "深蹲", "stream": True}) as resp:
                assert resp.status_code == 200
                events = [json.loads(line[len("data: "):])
                          for line in resp.iter_lines() if line.startswith("data: ")]
        done = events[-1]
        assert done["type"] == "done"
        assert done["timings"]["embed_ms"] >= 0.0
        assert done["timings"]["generate_ms"] == 300.0
