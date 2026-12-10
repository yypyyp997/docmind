"""Agent 层测试：图的编排正确性（mock LLM，不烧钱）。

测试策略：
- mock retrieval.searcher.search_with_rerank（检索层已被 searcher 测试覆盖）
- mock dashscope.MultiModalConversation.call（生成层不在本层测真实调用）
- 只测 LangGraph 的编排契约：节点串联、条件边回环、状态传递、引用解析、降级路径

批次七（查询理解）mock 约定：
- ask() 路径 dashscope 按「调用序」分流（side_effect 列表 = 执行顺序：浓缩/仲裁/
  改写在前、生成在后）；流式用 kwargs.get("stream") 分流——只有生成走 _stream，
  查询理解恒为非流式 _generate（无流式回调，不进 messages 事件流）
- 失败注入用 Exception("... down")：不命中瞬时故障标记 → 不重试，直接走降级
  分支（不会放大调用次数，与 call_with_retry 的故障分类契约一致）
- 契约变化点：检索空 → grade 判弱 → 触发一次补救改写。原「完全不调 LLM」
  变为「生成调用为零、改写调用一次」——两个空检索用例按新契约更新

批次八（检索质量仲裁）mock 约定：
- grade 两级信号：分数带夹具按边界留余量选值（0.05=fast_fail、0.3=边缘带、
  0.9=fast_pass），避免依赖 settings 默认值的边界比较
- 边缘带触发仲裁响应替身 _arbiter(answerable)：JSON 契约
  {"answerable": bool, "reason": str}；调用序中仲裁与浓缩/改写同为非流式
- grade_basis 是「最终一次 grade」的判定依据——补救回环后会被二轮判定覆盖，
  断言以终态为准

批次九（判定可复现性）mock 约定：
- 仲裁调用锁定 temperature=0（payload 断言）；生成调用不带温度键（端点默认）
  ——判定与生成的采样策略分层由专属用例固化（gs-048 探针：默认温度下
  同一输入三次判定 [True, False, False]，评估尺子带采样噪声）

批次十一（ACL）mock 约定：
- allowed_groups 进初始 state 并透传 search_with_rerank：默认 None（不过滤，
  评估 harness 数字不变的对照保证），显式传入时原样透传（kwargs 捕获断言）

批次十三（margin 快过）mock 约定：
- 异分数夹具 _vari（zip 逐位打分）——现有 _scored 统一分 = 分差 0，margin 天然
  不触发，既有边缘带用例语义不变；边界用例以浮点原值注入阈值钉 >= 语义
"""
from unittest.mock import patch, MagicMock

from config.settings import settings

### --- 夹具：构造可控的检索结果与 LLM 响应 ---

CTX = [
    {"heading_path": "安全要点", "content": "深蹲时膝盖与脚尖方向一致，避免内扣。", "page": 12,
     "doc_name": "fastapi_index.md", "distance": 0.18},
    {"heading_path": "训练频率", "content": "同一肌群训练间隔 48 小时以上。", "page": 15,
     "doc_name": "fastapi_index.md", "distance": 0.22},
]

_HISTORY = [
    {"role": "user", "content": "深蹲要注意什么？"},
    {"role": "assistant", "content": "膝盖对准脚尖，循序渐进 [1]。"},
]

def _scored(ctxs: list[dict], score: float) -> list[dict]:
    """给检索结果统一打精排分（grade 快速通道/边缘带的输入）。"""
    return [{**c, "rerank_score": score} for c in ctxs]

def _mock_llm(text: str, usage=None):
    """构造 dashscope 多模态端点响应替身（usage 可选：usage_metadata 记账用例）。

    响应形态（批次七端点迁移）：choices[0].message.content = [{'text': ...}]。"""
    resp = MagicMock()
    resp.status_code = 200
    resp.output.choices = [MagicMock(message=MagicMock(content=[{"text": text}]))]
    resp.usage = usage
    return resp

def _arbiter(answerable: bool, usage=None):
    """仲裁响应替身（批次八）：输出契约 {"answerable": bool, "reason": str}。"""
    return _mock_llm('{"answerable": %s, "reason": "判定理由"}'
                     % ("true" if answerable else "false"), usage=usage)

### --- 用例 ---

class TestGraphBuild:
    def test_build_graph_compiles(self):
        """图能构建并编译（节点/边契约正确）。"""
        from agent.graph import build_graph
        graph = build_graph()
        assert graph is not None

class TestAskFlow:
    @patch("dashscope.MultiModalConversation.call")
    @patch("retrieval.searcher.search_with_rerank")
    def test_ask_full_flow(self, mock_search, mock_llm_call):
        """完整链路：检索 2 条 → LLM 带引用回答 → sources 解析正确。"""
        mock_search.return_value = CTX
        mock_llm_call.return_value = _mock_llm(
            "深蹲时膝盖应与脚尖方向一致 [1]。同一肌群训练间隔 48 小时以上 [2]。\n来源: [1] [2]"
        )
        from agent.graph import ask
        result = ask("深蹲要注意什么？")
        assert result["answer"].startswith("深蹲")
        assert result["llm_error"] == ""
        assert [s["ref"] for s in result["sources"]] == [1, 2]
        assert result["sources"][0]["doc_name"] == "fastapi_index.md"
        assert result["sources"][0]["page"] == 12
        assert result["rewrites"] == 0                  # 单轮直通：无浓缩无补救
        assert result["weak_retrieval"] is False        # 无精排分 → fail-open 不判弱
        assert result["grade_basis"] == "no_score_fail_open"   # 判定依据可追溯（批次八）

    @patch("dashscope.MultiModalConversation.call")
    @patch("retrieval.searcher.search_with_rerank")
    def test_ask_empty_retrieval_skips_generate_llm(self, mock_search, mock_llm_call):
        """空检索：补救改写原样返回 → 二轮仍空 → 生成 LLM 零调用，直接诚实话术。

        批次七契约：检空触发 grade→rewrite（一次改写调用），改写原样返回不计次；
        生成调用始终为零（省钱+零幻觉）。
        """
        mock_search.return_value = []
        mock_llm_call.return_value = _mock_llm("完全无关的问题")   # 改写结果 == 原查询
        from agent.graph import ask
        result = ask("完全无关的问题")
        assert result["answer"] == "知识库中没有相关内容。"
        assert result["sources"] == []
        assert result["rewrites"] == 0
        assert result["weak_retrieval"] is True                    # 两轮都空，残差可见
        assert result["grade_basis"] == "empty"                    # 空检索快速通道（不吃 LLM）
        assert mock_llm_call.call_count == 1                       # 只有改写调用
        assert mock_llm_call.call_args.kwargs["model"] == settings.REWRITE_MODEL
        assert mock_search.call_count == 2                         # 初检 + 补救一轮

    @patch("dashscope.MultiModalConversation.call")
    @patch("retrieval.searcher.search_with_rerank")
    def test_ask_llm_failure_sets_error(self, mock_search, mock_llm_call):
        """LLM 失败 → llm_error 非空，answer 为空（调用方决定降级）。"""
        mock_search.return_value = CTX
        mock_llm_call.return_value = MagicMock(status_code=500, code="InternalError", message="boom")
        from agent.graph import ask
        result = ask("深蹲要注意什么？")
        assert result["answer"] == ""
        assert "InternalError" in result["llm_error"]
        assert result["sources"] == []


class TestACLPassThrough:
    """批次十一 ACL：allowed_groups 进初始 state 并透传检索层（None = 不过滤）。"""

    @patch("dashscope.MultiModalConversation.call")
    @patch("retrieval.searcher.search_with_rerank")
    def test_ask_passes_allowed_groups_to_retrieval(self, mock_search, mock_llm_call):
        """显式传入：ask → 初始 state → 检索节点原样透传（kwargs 捕获）"""
        mock_search.return_value = CTX
        mock_llm_call.return_value = _mock_llm("膝盖对准脚尖 [1]。")
        from agent.graph import ask
        ask("深蹲要注意什么？", allowed_groups=["public", "team"])
        assert mock_search.call_args.kwargs["allowed_groups"] == ["public", "team"]

    @patch("dashscope.MultiModalConversation.call")
    @patch("retrieval.searcher.search_with_rerank")
    def test_ask_default_allowed_groups_is_none(self, mock_search, mock_llm_call):
        """默认不传 → 检索层收到 None（现行为；评估 harness 数字不变的对照保证）"""
        mock_search.return_value = CTX
        mock_llm_call.return_value = _mock_llm("膝盖对准脚尖 [1]。")
        from agent.graph import ask
        ask("深蹲要注意什么？")
        assert mock_search.call_args.kwargs["allowed_groups"] is None

    def test_stream_passes_allowed_groups_to_retrieval(self):
        """流式入口同样透传（事件契约不变）"""
        with patch("dashscope.MultiModalConversation.call") as mock_llm, \
             patch("retrieval.searcher.search_with_rerank") as mock_search:
            mock_search.return_value = CTX
            mock_llm.return_value = iter([_mock_llm(t) for t in ("深蹲时膝盖", "对准脚尖 [1]。")])
            from agent.graph import ask_stream
            events = list(ask_stream("深蹲要注意什么？", session_id="s",
                                     allowed_groups=["public"]))
        assert mock_search.call_args.kwargs["allowed_groups"] == ["public"]
        assert events[-1]["type"] == "done"


class TestQueryUnderstanding:
    """批次七：condense + grade + rewrite 条件边回环（ADR-003 触发器 1 启用）。"""

    @patch("dashscope.MultiModalConversation.call")
    @patch("retrieval.searcher.search_with_rerank")
    def test_ask_condense_updates_search_query(self, mock_search, mock_llm_call):
        """多轮浓缩：追问经 LCEL 链改写成独立检索式——检索用浓缩式，生成仍用原话。"""
        condensed = "深蹲安全要点 膝盖方向"
        mock_search.return_value = CTX
        mock_llm_call.side_effect = [
            _mock_llm(condensed),                                   # 第 1 次：浓缩
            _mock_llm("膝盖与脚尖方向一致 [1]。\n来源: [1]"),        # 第 2 次：生成
        ]
        from agent.graph import ask
        result = ask("那第二点展开说说", history=_HISTORY)
        assert mock_search.call_count == 1
        assert mock_search.call_args.args[0] == condensed           # 检索用浓缩式
        assert result["search_query"] == condensed
        assert result["rewrites"] == 1
        assert mock_llm_call.call_count == 2
        prompt = mock_llm_call.call_args.kwargs["messages"][0]["content"][0]["text"]  # 最后一次调用 = 生成
        assert "那第二点展开说说" in prompt                          # 生成提示词仍是用户原话

    @patch("dashscope.MultiModalConversation.call")
    @patch("retrieval.searcher.search_with_rerank")
    def test_ask_single_turn_skips_condense(self, mock_search, mock_llm_call):
        """单轮零浓缩：直通零额外调用，检索用原话（成本有界的第一层）。"""
        mock_search.return_value = CTX
        mock_llm_call.return_value = _mock_llm("膝盖对准脚尖 [1]。")
        from agent.graph import ask
        result = ask("深蹲要注意什么？")
        assert mock_llm_call.call_count == 1                        # 仅生成
        assert mock_search.call_args.args[0] == "深蹲要注意什么？"
        assert result["rewrites"] == 0
        assert result["search_query"] == "深蹲要注意什么？"

    @patch("dashscope.MultiModalConversation.call")
    @patch("retrieval.searcher.search_with_rerank")
    def test_ask_weak_retrieval_triggers_rewrite_and_merge(self, mock_search, mock_llm_call):
        """弱检索补救：深度噪声分（fast_fail）→ 改写重检索 → 后轮优先合并（批次八）。

        0.05 < GRADE_EDGE_LOW：快速否决不吃 LLM；二轮 0.9 fast_pass。
        合并契约（批次八）：后轮拥有槽位——同 chunk 保留后轮条目（分数与最终查询对应）。
        """
        mock_search.side_effect = [_scored(CTX, 0.05), _scored(CTX, 0.9)]
        mock_llm_call.side_effect = [
            _mock_llm("深蹲 膝盖 保护 要点"),                        # 第 1 次：补救改写
            _mock_llm("膝盖对准脚尖 [1]。\n来源: [1]"),              # 第 2 次：生成
        ]
        from agent.graph import ask
        result = ask("深蹲要注意什么？")
        assert mock_search.call_count == 2
        assert mock_search.call_args_list[0].args[0] == "深蹲要注意什么？"
        assert mock_search.call_args_list[1].args[0] == "深蹲 膝盖 保护 要点"
        assert len(result["contexts"]) == 2                         # 同 chunk 去重，不叠加
        assert result["contexts"][0]["rerank_score"] == 0.9         # 后轮条目（不再取优）
        assert result["weak_retrieval"] is False
        assert result["grade_basis"] == "fast_pass"                 # 终态判定依据（二轮）
        assert result["rewrites"] == 1
        assert result["rewrite_rounds"] == 1

    @patch("dashscope.MultiModalConversation.call")
    @patch("retrieval.searcher.search_with_rerank")
    def test_ask_rewrite_round_bounded(self, mock_search, mock_llm_call, monkeypatch):
        """轮数有界：两轮都判弱（边缘带仲裁都答"不能"）→ 恰好初检 + 1 次补救；
        弱信号保留可见，grade_basis = 二轮判定依据。"""
        monkeypatch.setattr(settings, "REWRITE_MAX_ROUNDS", 1)
        mock_search.side_effect = [_scored(CTX, 0.3), _scored(CTX, 0.3)]
        mock_llm_call.side_effect = [
            _arbiter(False),                                        # 一轮仲裁：不能回答
            _mock_llm("深蹲 膝盖 保护 要点"),                        # 补救改写
            _arbiter(False),                                        # 二轮仲裁：仍不能
            _mock_llm("膝盖对准脚尖 [1]。"),                         # 生成
        ]
        from agent.graph import ask
        result = ask("深蹲要注意什么？")
        assert mock_search.call_count == 2
        assert result["weak_retrieval"] is True                     # 两轮都弱 → 残差透出
        assert result["grade_basis"] == "arbiter:insufficient"
        assert result["rewrite_rounds"] == 1
        assert result["rewrites"] == 1
        assert result["answer"] == "膝盖对准脚尖 [1]。"

    @patch("dashscope.MultiModalConversation.call")
    @patch("retrieval.searcher.search_with_rerank")
    def test_ask_rewrite_llm_failure_keeps_original_query(self, mock_search, mock_llm_call):
        """改写失败：保留原查询再检索一轮（轮次照耗、不计改写），问答不阻断。"""
        mock_search.side_effect = [_scored(CTX, 0.05), _scored(CTX, 0.9)]
        mock_llm_call.side_effect = [
            Exception("rewrite down"),                              # 非瞬时 → 不重试
            _mock_llm("膝盖对准脚尖 [1]。\n来源: [1]"),
        ]
        from agent.graph import ask
        result = ask("深蹲要注意什么？")
        assert mock_search.call_count == 2
        assert mock_search.call_args_list[1].args[0] == "深蹲要注意什么？"   # 二轮仍原查询
        assert result["rewrites"] == 0
        assert result["rewrite_rounds"] == 1                        # 轮次照常消耗
        assert result["answer"] == "膝盖对准脚尖 [1]。\n来源: [1]"

    @patch("dashscope.MultiModalConversation.call")
    @patch("retrieval.searcher.search_with_rerank")
    def test_ask_kill_switch_disables_query_understanding(self, mock_search, mock_llm_call,
                                                          monkeypatch):
        """kill switch：开关关 + 有历史 → 零浓缩；grade 不评估（低分也不触发补救）。"""
        monkeypatch.setattr(settings, "AGENTIC_REWRITE_ENABLED", False)
        mock_search.return_value = _scored(CTX, 0.05)               # 低分：开关关时不评估
        mock_llm_call.return_value = _mock_llm("膝盖对准脚尖 [1]。\n来源: [1]")
        from agent.graph import ask
        result = ask("深蹲要注意什么？", history=_HISTORY)
        assert mock_search.call_count == 1
        assert mock_search.call_args.args[0] == "深蹲要注意什么？"   # 历史不进检索
        assert mock_llm_call.call_count == 1                        # 仅生成
        assert result["weak_retrieval"] is False
        assert result["grade_basis"] == ""                          # 未评估 → 无判定依据
        assert result["rewrites"] == 0

    @patch("dashscope.MultiModalConversation.call")
    @patch("retrieval.searcher.search_with_rerank")
    def test_ask_condense_failure_degrades_to_original(self, mock_search, mock_llm_call):
        """浓缩失败：保留原问题继续（降级不阻断），答案照常产出。"""
        mock_search.return_value = CTX
        mock_llm_call.side_effect = [
            Exception("condense down"),                             # 非瞬时 → 不重试
            _mock_llm("膝盖对准脚尖 [1]。\n来源: [1]"),
        ]
        from agent.graph import ask
        result = ask("那第二点展开说说", history=_HISTORY)
        assert mock_search.call_args.args[0] == "那第二点展开说说"   # 原问题检索
        assert result["rewrites"] == 0
        assert result["search_query"] == "那第二点展开说说"
        assert result["answer"] == "膝盖对准脚尖 [1]。\n来源: [1]"

    @patch("dashscope.MultiModalConversation.call")
    @patch("retrieval.searcher.search_with_rerank")
    def test_ask_usage_merged_across_calls(self, mock_search, mock_llm_call):
        """usage 合并：LangGraph 回传是覆盖不是增量——浓缩 + 生成 token 相加不丢账。"""
        mock_search.return_value = CTX
        mock_llm_call.side_effect = [
            _mock_llm("深蹲安全要点 膝盖方向",
                      usage=MagicMock(input_tokens=10, output_tokens=5)),
            _mock_llm("膝盖对准脚尖 [1]。",
                      usage=MagicMock(input_tokens=100, output_tokens=50)),
        ]
        from agent.graph import ask
        result = ask("那第二点展开说说", history=_HISTORY)
        assert result["usage"] == {"input_tokens": 110, "output_tokens": 55,
                                   "total_tokens": 165}

class TestRetrievalGrade:
    """批次八：两级检索质量评估（快速通道 + 边缘带 LLM 仲裁，ADR-005）。"""

    @patch("dashscope.MultiModalConversation.call")
    @patch("retrieval.searcher.search_with_rerank")
    def test_edge_band_arbiter_answerable_blocks_rewrite(self, mock_search, mock_llm_call):
        """边缘带 + 仲裁"能回答"→ 不改写（gs-041 回归守卫：金块在场但分数低，
        批次七阈值把它误判弱，改写反而把金块挤出 top3）。"""
        mock_search.return_value = _scored(CTX, 0.3)
        mock_llm_call.side_effect = [
            _arbiter(True),                                         # 第 1 次：仲裁
            _mock_llm("膝盖对准脚尖 [1]。\n来源: [1]"),              # 第 2 次：生成
        ]
        from agent.graph import ask
        result = ask("深蹲要注意什么？")
        assert mock_search.call_count == 1                          # 无补救回环
        assert result["rewrites"] == 0
        assert result["weak_retrieval"] is False
        assert result["grade_basis"] == "arbiter:answerable"
        assert mock_llm_call.call_count == 2                        # 仲裁 + 生成
        assert mock_llm_call.call_args_list[0].kwargs["model"] == settings.REWRITE_MODEL
        arbiter_prompt = mock_llm_call.call_args_list[0].kwargs["messages"][0]["content"][0]["text"]
        assert "深蹲时膝盖与脚尖方向一致" in arbiter_prompt          # 仲裁看到了检索内容
        assert "深蹲要注意什么" in arbiter_prompt

    @patch("dashscope.MultiModalConversation.call")
    @patch("retrieval.searcher.search_with_rerank")
    def test_arbiter_call_locked_temperature_generate_default(self, mock_search, mock_llm_call):
        """批次九：仲裁调用锁定 temperature=0（判定可复现），生成调用不带温度键。

        gs-048 探针实测：默认温度下同一输入三次判定 [True, False, False]——
        评估尺子带采样噪声。判定类锁 0，生成类保持端点默认（采样策略分层）。"""
        mock_search.return_value = _scored(CTX, 0.3)
        mock_llm_call.side_effect = [
            _arbiter(True),                                         # 第 1 次：仲裁
            _mock_llm("膝盖对准脚尖 [1]。"),                         # 第 2 次：生成
        ]
        from agent.graph import ask
        result = ask("深蹲要注意什么？")
        assert result["grade_basis"] == "arbiter:answerable"
        arbiter_kwargs = mock_llm_call.call_args_list[0].kwargs
        assert arbiter_kwargs["temperature"] == 0                   # 仲裁锁温（判定可复现）
        assert "temperature" not in mock_llm_call.call_args_list[1].kwargs  # 生成不锁（端点默认）

    @patch("dashscope.MultiModalConversation.call")
    @patch("retrieval.searcher.search_with_rerank")
    def test_edge_band_arbiter_insufficient_triggers_rewrite(self, mock_search, mock_llm_call):
        """边缘带 + 仲裁"不能回答"→ 改写补救；仲裁 token 照记（合并账本）。"""
        mock_search.side_effect = [_scored(CTX, 0.3), _scored(CTX, 0.9)]
        mock_llm_call.side_effect = [
            _arbiter(False, usage=MagicMock(input_tokens=10, output_tokens=5)),
            _mock_llm("深蹲 膝盖 保护 要点"),
            _mock_llm("膝盖对准脚尖 [1]。",
                      usage=MagicMock(input_tokens=100, output_tokens=50)),
        ]
        from agent.graph import ask
        result = ask("深蹲要注意什么？")
        assert mock_search.call_count == 2
        assert mock_llm_call.call_count == 3                        # 仲裁 + 改写 + 生成
        assert result["rewrites"] == 1
        assert result["weak_retrieval"] is False
        assert result["grade_basis"] == "fast_pass"                 # 终态 = 二轮判定（0.9 快速通过）
        assert result["usage"] == {"input_tokens": 110, "output_tokens": 55,
                                   "total_tokens": 165}             # 仲裁 + 生成合并记账

    @patch("dashscope.MultiModalConversation.call")
    @patch("retrieval.searcher.search_with_rerank")
    def test_fast_pass_skips_arbiter(self, mock_search, mock_llm_call):
        """高分快速通道：max ≥ GRADE_PASS_HIGH → 不判弱且不吃仲裁调用。"""
        mock_search.return_value = _scored(CTX, 0.9)
        mock_llm_call.return_value = _mock_llm("膝盖对准脚尖 [1]。")
        from agent.graph import ask
        result = ask("深蹲要注意什么？")
        assert mock_search.call_count == 1
        assert mock_llm_call.call_count == 1                        # 仅生成，仲裁零调用
        assert result["weak_retrieval"] is False
        assert result["grade_basis"] == "fast_pass"
        assert result["rewrites"] == 0

    @patch("dashscope.MultiModalConversation.call")
    @patch("retrieval.searcher.search_with_rerank")
    def test_arbiter_failure_falls_back_to_threshold(self, mock_search, mock_llm_call):
        """仲裁失败回退批次七阈值语义（已知基线，不新造行为）：0.3 < 0.35 → 判弱。
        两轮仲裁都失败 → 终态 grade_basis 可追溯（arbiter_error_fallback）。"""
        mock_search.side_effect = [_scored(CTX, 0.3), _scored(CTX, 0.3)]
        mock_llm_call.side_effect = [
            Exception("arbiter down"),                              # 一轮仲裁失败
            _mock_llm("深蹲 膝盖 保护 要点"),                        # 补救改写
            Exception("arbiter down"),                              # 二轮仲裁失败
            _mock_llm("膝盖对准脚尖 [1]。"),                         # 生成
        ]
        from agent.graph import ask
        result = ask("深蹲要注意什么？")
        assert mock_search.call_count == 2
        assert mock_llm_call.call_count == 4
        assert result["weak_retrieval"] is True                     # 阈值回退判定 0.3 < 0.35
        assert result["grade_basis"] == "arbiter_error_fallback"
        assert result["rewrite_rounds"] == 1

    @patch("dashscope.MultiModalConversation.call")
    @patch("retrieval.searcher.search_with_rerank")
    def test_arbiter_switch_off_uses_threshold(self, mock_search, mock_llm_call, monkeypatch):
        """仲裁开关关：边缘带回批次七纯阈值判定（0.3 < 0.35 → 判弱补救），
        快速通道不受影响（0.9 照样 fast_pass）——A/B 归因的对照形态。"""
        monkeypatch.setattr(settings, "GRADE_ARBITER_ENABLED", False)
        mock_search.side_effect = [_scored(CTX, 0.3), _scored(CTX, 0.9)]
        mock_llm_call.side_effect = [
            _mock_llm("深蹲 膝盖 保护 要点"),                        # 补救改写（无仲裁调用）
            _mock_llm("膝盖对准脚尖 [1]。"),                         # 生成
        ]
        from agent.graph import ask
        result = ask("深蹲要注意什么？")
        assert mock_llm_call.call_count == 2                        # 改写 + 生成，仲裁零调用
        assert result["rewrites"] == 1
        assert result["weak_retrieval"] is False
        assert result["grade_basis"] == "fast_pass"                 # 二轮 0.9 快速通道


class TestGradeMargin:
    """批次十三：边缘带 margin 快过（ADR-005 升级触发器 1 结案）。

    相对信号补绝对分数的缺：边缘带内 top1-top2 分差 ≥ GRADE_MARGIN_MIN →
    检索“拿得准”，免仲裁直接判好（fast_pass_margin，零 LLM）。阈值 0.10 由
    62 条金标准离线重跑校准（快过 9 例三代存档逐例零结果差）；分数并列
    （分差 0）= 拿不准，照走仲裁。GRADE_MARGIN_ENABLED 关 = 批次八行为；
    GRADE_ARBITER_ENABLED 关 = 批次七行为复现档，margin 惰性。"""

    def _vari(self, scores):
        """异分数夹具（现有 _scored 只打统一分，margin 需要分差）。"""
        return [dict(c, rerank_score=s) for c, s in zip(CTX + CTX, scores)]

    @patch("dashscope.MultiModalConversation.call")
    @patch("retrieval.searcher.search_with_rerank")
    def test_margin_fast_pass_skips_arbiter(self, mock_search, mock_llm_call):
        """边缘带 + 分差 ≥ 0.10 → 直接判好，仲裁零调用（触发器 1 的省调用目标）。"""
        mock_search.return_value = self._vari([0.30, 0.12, 0.10])
        mock_llm_call.return_value = _mock_llm("膝盖对准脚尖 [1]。")
        from agent.graph import ask
        result = ask("深蹲要注意什么？")
        assert mock_search.call_count == 1
        assert mock_llm_call.call_count == 1                        # 仅生成，仲裁零调用
        assert result["weak_retrieval"] is False
        assert result["grade_basis"] == "fast_pass_margin"
        assert result["rewrites"] == 0

    @patch("dashscope.MultiModalConversation.call")
    @patch("retrieval.searcher.search_with_rerank")
    def test_margin_below_threshold_goes_to_arbiter(self, mock_search, mock_llm_call):
        """边缘带 + 分差不足 → 照走仲裁（0.05 分差拿不准，不改判定面）。"""
        mock_search.return_value = self._vari([0.30, 0.25])
        mock_llm_call.side_effect = [
            _arbiter(True),                                         # 仲裁：能回答
            _mock_llm("膝盖对准脚尖 [1]。"),                         # 生成
        ]
        from agent.graph import ask
        result = ask("深蹲要注意什么？")
        assert mock_llm_call.call_count == 2                        # 仲裁 + 生成
        assert result["grade_basis"] == "arbiter:answerable"

    @patch("dashscope.MultiModalConversation.call")
    @patch("retrieval.searcher.search_with_rerank")
    def test_margin_boundary_equal_passes(self, mock_search, mock_llm_call, monkeypatch):
        """边界语义 ≥：分差恰等于 GRADE_MARGIN_MIN → 快过。

        阈值用 0.30-0.20 的浮点原值注入，钉住 >= 语义而不赌浮点运气。"""
        monkeypatch.setattr(settings, "GRADE_MARGIN_MIN", 0.30 - 0.20)
        mock_search.return_value = self._vari([0.30, 0.20])
        mock_llm_call.return_value = _mock_llm("膝盖对准脚尖 [1]。")
        from agent.graph import ask
        result = ask("深蹲要注意什么？")
        assert result["grade_basis"] == "fast_pass_margin"
        assert mock_llm_call.call_count == 1

    @patch("dashscope.MultiModalConversation.call")
    @patch("retrieval.searcher.search_with_rerank")
    def test_single_score_no_margin_goes_to_arbiter(self, mock_search, mock_llm_call):
        """单条结果无第二名 → 无 margin 信号 → 照走仲裁（不赌孤证）。"""
        mock_search.return_value = self._vari([0.30])
        mock_llm_call.side_effect = [
            _arbiter(True),
            _mock_llm("膝盖对准脚尖 [1]。"),
        ]
        from agent.graph import ask
        result = ask("深蹲要注意什么？")
        assert result["grade_basis"] == "arbiter:answerable"
        assert mock_llm_call.call_count == 2

    @patch("dashscope.MultiModalConversation.call")
    @patch("retrieval.searcher.search_with_rerank")
    def test_margin_duplicate_top_scores_goes_to_arbiter(self, mock_search, mock_llm_call):
        """分数并列（top1 = top2）→ 分差 0 = 拿不准 → 照走仲裁。"""
        mock_search.return_value = self._vari([0.30, 0.30, 0.10])
        mock_llm_call.side_effect = [
            _arbiter(True),
            _mock_llm("膝盖对准脚尖 [1]。"),
        ]
        from agent.graph import ask
        result = ask("深蹲要注意什么？")
        assert result["grade_basis"] == "arbiter:answerable"

    @patch("dashscope.MultiModalConversation.call")
    @patch("retrieval.searcher.search_with_rerank")
    def test_margin_switch_off_keeps_arbiter(self, mock_search, mock_llm_call, monkeypatch):
        """kill switch 关：分差再大也照走仲裁（批次八行为原样）。"""
        monkeypatch.setattr(settings, "GRADE_MARGIN_ENABLED", False)
        mock_search.return_value = self._vari([0.30, 0.12])
        mock_llm_call.side_effect = [
            _arbiter(True),
            _mock_llm("膝盖对准脚尖 [1]。"),
        ]
        from agent.graph import ask
        result = ask("深蹲要注意什么？")
        assert result["grade_basis"] == "arbiter:answerable"
        assert mock_llm_call.call_count == 2

    @patch("dashscope.MultiModalConversation.call")
    @patch("retrieval.searcher.search_with_rerank")
    def test_margin_inert_when_arbiter_switch_off(self, mock_search, mock_llm_call, monkeypatch):
        """仲裁开关关 = 批次七行为复现档：margin 惰性（分差 0.18 也不触发，
        0.3 落阈值判定 < 0.35 → 判弱补救）——A/B 归因基线不被污染。"""
        monkeypatch.setattr(settings, "GRADE_ARBITER_ENABLED", False)
        mock_search.side_effect = [self._vari([0.30, 0.12]), _scored(CTX, 0.9)]
        mock_llm_call.side_effect = [
            _mock_llm("深蹲 膝盖 保护 要点"),                        # 补救改写（无仲裁）
            _mock_llm("膝盖对准脚尖 [1]。"),                         # 生成
        ]
        from agent.graph import ask
        result = ask("深蹲要注意什么？")
        assert result["grade_basis"] == "fast_pass"                 # 二轮 0.9 快速通道
        assert result["rewrites"] == 1
        assert mock_llm_call.call_count == 2                        # 改写 + 生成，仲裁零调用

class TestMultiTurn:
    @patch("dashscope.MultiModalConversation.call")
    @patch("retrieval.searcher.search_with_rerank")
    def test_ask_history_enters_prompt(self, mock_search, mock_llm_call):
        """多轮：装配好的历史进入生成提示词（模型能看见上文）；检索侧的浓缩
        由 TestQueryUnderstanding.test_ask_condense_updates_search_query 覆盖"""
        mock_search.return_value = CTX
        mock_llm_call.return_value = _mock_llm("好的 [1]。\n来源: [1]")
        from agent.graph import ask
        ask("第二点展开说说", history=_HISTORY)
        prompt = mock_llm_call.call_args.kwargs["messages"][0]["content"][0]["text"]
        assert "深蹲要注意什么？" in prompt        # 上文的问题在
        assert "循序渐进" in prompt                # 上文的回答在

    @patch("dashscope.MultiModalConversation.call")
    @patch("retrieval.searcher.search_with_rerank")
    def test_ask_no_history_prompt_has_placeholder(self, mock_search, mock_llm_call):
        """单轮：无历史 → 历史段为占位文本（向后兼容契约）"""
        mock_search.return_value = CTX
        mock_llm_call.return_value = _mock_llm("好的 [1]。\n来源: [1]")
        from agent.graph import ask
        ask("深蹲要注意什么？")
        assert "（无，本轮为会话首轮）" in mock_llm_call.call_args.kwargs["messages"][0]["content"][0]["text"]

class TestAskStream:
    def _stream(self, question="深蹲要注意什么？", history=None, session_id="s1",
                chunks=("深蹲时膝盖", "对准脚尖 [1]。")):
        with patch("dashscope.MultiModalConversation.call") as mock_llm, \
             patch("retrieval.searcher.search_with_rerank") as mock_search:
            mock_search.return_value = CTX
            mock_llm.return_value = iter([_mock_llm(t) for t in chunks])
            from agent.graph import ask_stream
            events = list(ask_stream(question, history=history, session_id=session_id))
        return events

    def test_event_sequence_contract(self):
        """事件契约：session → retrieved → delta×N → done，增量拼接 == 全量"""
        events = self._stream()
        types = [e["type"] for e in events]
        assert types[0] == "session"
        assert types[1] == "retrieved"
        assert "delta" in types
        assert types[-1] == "done"
        deltas = "".join(e["text"] for e in events if e["type"] == "delta")
        done = events[-1]
        assert deltas == done["answer"] == "深蹲时膝盖对准脚尖 [1]。"
        assert done["sources"][0]["ref"] == 1              # 引用解析与图路径同源
        assert done["grade_basis"] == "no_score_fail_open" # 判定依据进 done（批次八）

    def test_stream_session_event_first(self):
        events = self._stream(session_id="sess-1")
        assert events[0] == {"type": "session", "session_id": "sess-1"}

    def test_stream_empty_retrieval_skips_generate_llm(self):
        """空检索：补救改写原样返回 → 二轮仍空 → 生成 LLM 零调用，weak_retrieval 进 done"""
        with patch("dashscope.MultiModalConversation.call") as mock_llm, \
             patch("retrieval.searcher.search_with_rerank") as mock_search:
            mock_search.return_value = []
            mock_llm.return_value = _mock_llm("任意问题")   # 改写原样返回
            from agent.graph import ask_stream
            events = list(ask_stream("任意问题", session_id="s"))
        assert [e["type"] for e in events] == ["session", "retrieved", "retrieved", "delta", "done"]
        assert "知识库中没有相关内容。" in events[-2]["text"]
        assert events[-1]["weak_retrieval"] is True
        assert events[-1]["grade_basis"] == "empty"
        assert events[-1]["rewrites"] == 0

    def test_stream_llm_error_yields_error_event(self):
        """LLM 失败 → error 事件收尾，无 done"""
        with patch("dashscope.MultiModalConversation.call") as mock_llm, \
             patch("retrieval.searcher.search_with_rerank") as mock_search:
            mock_search.return_value = CTX
            mock_llm.return_value = iter([
                MagicMock(status_code=500, code="InternalError", message="boom")
            ])
            from agent.graph import ask_stream
            events = list(ask_stream("深蹲要注意什么？", session_id="s"))
        assert events[-1]["type"] == "error"
        assert "InternalError" in events[-1]["detail"]
        assert not any(e["type"] == "done" for e in events)

    def test_stream_rewrite_event_contract(self):
        """批次七事件契约：rewrite（source=condense|corrective）在对应 retrieved 前；
        补救回环下 retrieved 多次；done 带 rewrites / weak_retrieval / grade_basis。
        回归守卫：浓缩/改写/仲裁链已 bind(stream=False)——其 token 不得混进 delta
        （泄漏时 delta 会先于 rewrite 事件出现，序列断言先炸）。"""
        with patch("dashscope.MultiModalConversation.call") as mock_llm, \
             patch("retrieval.searcher.search_with_rerank") as mock_search:
            mock_search.side_effect = [_scored(CTX, 0.05), _scored(CTX, 0.9)]
            seq = {"n": 0}

            def fake_llm(*args, **kwargs):
                if kwargs.get("stream"):        # 只有生成走流式
                    return iter(_mock_llm(t) for t in ("膝盖对准脚尖，", "循序渐进 [1]。"))
                seq["n"] += 1                   # 非流式：第 1 次=浓缩，第 2 次=补救改写
                return _mock_llm("深蹲安全要点 膝盖方向" if seq["n"] == 1
                                 else "深蹲 膝盖 保护")
            mock_llm.side_effect = fake_llm
            from agent.graph import ask_stream
            events = list(ask_stream("那第二点展开说说", history=_HISTORY, session_id="s7"))
        types = [e["type"] for e in events]
        assert types == ["session", "rewrite", "retrieved", "rewrite",
                         "retrieved", "delta", "delta", "done"]
        assert events[1]["source"] == "condense"
        assert events[1]["query"] == "深蹲安全要点 膝盖方向"
        assert events[3]["source"] == "corrective"
        assert events[3]["query"] == "深蹲 膝盖 保护"
        done = events[-1]
        assert done["rewrites"] == 2                            # 浓缩 + 补救
        assert done["weak_retrieval"] is False
        assert done["grade_basis"] == "fast_pass"               # 二轮 0.9 快速通道
        assert done["answer"] == "膝盖对准脚尖，循序渐进 [1]。"   # 全量 = 生成 token，无浓缩/改写文本混入
        assert "".join(e["text"] for e in events if e["type"] == "delta") == done["answer"]
