# ADR 004 · 查询理解层（condense + grade + rewrite）与离线质量闸门

日期：2026-12-06 ｜ 状态：已接受

## 背景
批次六后检索层（混合召回 + 精排）recall@3=0.871，对基线严格不劣。但检索层评估
harness 喂的是干净查询，测不出真实用户问题的两类缺口：① 多轮指代追问按字面检索
——"第二点展开说说"拿去检索必然跑偏，历史只进生成提示词、不进检索；② 口语化/
同义查询首趟弱检索无补救——synonym 切片 @3=0.70、全文通道泛词占坑是同一类病
（用户的话 ≠ 检索引擎的话）。批次七需要决定：查询理解层怎么做、运行时补救回路
的边界在哪、生成质量用什么闸门。

## 备选方案
a. 线性链换 LCEL（RunnableSequence 管道）承担编排
b. StateGraph 条件边循环 + 节点内 LCEL 子链（浓缩/改写）
c. RAG-Fusion always-on：每题生成 N 个查询变体、全量检索后 RRF 融合
d. 内联 Self-RAG 自检：生成后 LLM judge 判忠实度，不忠实则再生成

## 决策
选 b，配离线质量闸门：

1. **编排保持 LangGraph，条件边在本批启用**（ADR-003 升级触发器 1 按计划触发）：
   prepare_query → retrieve → grade →（weak 且有额度 → rewrite → retrieve）→ generate。
   控制流仍在代码里（启发式评估器 + 固定轮数上限驱动），是受控 workflow 不是
   自由 agent 循环——升级到自主工具序列仍按 003 触发器 2 另立 ADR。
2. **节点内部的线性子任务用 LCEL 子链**（prompt | 轻模型 | 取响应）：浓缩/改写是
   教科书形状的线性管道；图的地方用图（有状态、有回路、有观测），链的地方用链。
   LCEL 无状态，表达不了回环与状态——a 被否。
3. **grade 用启发式不用 LLM**：空结果或 max(rerank_score) < 阈值（0.35，批次六
   实测金块 0.63 vs 噪声 0.19-0.30 的分界）判弱；fail-open——精排降级无分数信号
   就不判弱。每次检索加一次 judge 的延迟成本不值得，rerank_score 已是现成质量信号。
4. **成本有界三件套**：AGENTIC_REWRITE_ENABLED（kill switch，关 = 批次六行为原样）
   + REWRITE_MAX_ROUNDS=1 + REWRITE_MODEL 轻模型（成本分层；模型名走 settings 配置，
   qwen-turbo 2026-10 下线后换装现役命名：主力 QA_MODEL=qwen3.7-plus、
   轻模型 REWRITE_MODEL=qwen3.7-flash）。模型调用统一走 multimodal-generation
   端点 + enable_thinking=False——现役 3.6/3.7/3.8 代唯一可达端点（文本 Generation
   端点报 url error），关思考实测省 ~25 倍输出 token（批次七探针）。
   浓缩/改写的 token 与生成合并记账（所有 LLM 调用进账本）。改写失败保留原查询
   继续——降级不阻断主链路。
5. **Self-RAG 自检放离线不进运行时**（d 被否）：内联自检 = 每次回答双倍生成成本；
   质量闸门建在 agentic_eval.py——真实链路 ask() + judge_faithfulness（002 三态
   judge）出「检索命中 + 忠实度 + 两腿健康率」融合报告（批次五的承诺兑现）。
6. **多轮结果在结果层合并**：按 chunk_id 去重、rerank_score 取优、上限 top_k，
   不加 rerank 调用，searcher/reranker 接口不动（批次六契约延续）。

## 取舍记录
- c（RAG-Fusion always-on）被否的真因是成本形状：硬查询有收益、简单查询纯浪费；
  条件触发（弱才补救）把额外成本只花在需要的题上。
- condense 只在多轮触发（单轮零调用）：多轮指代是真实缺口（黄金集测不到它），
  单轮查询浓缩收益存疑——不为对称性付调用成本。
- golden_set 增补 coreference 切片（difficulty 新枚举值）测指代消解；golden_eval
  跳过多轮用例——62 条固定查询基线保持跨批次可比，两把尺子各管一个口径。
- 提示词层防御延伸到查询理解：浓缩/改写提示词声明历史与查询中的指令性文本视为
  普通资料——改写结果决定检索方向，被指令劫持 = 检索被劫持（与批次四双层防御同构）。

## 升级触发器
1. coreference/补救回路的收益被评估证实后，若多跳问题（需要分解成子问题链）成为
   真实场景 → 评估多跳分解（当前黄金集无用例，不预设）。
2. 内联自检的成本结构变化（轻量 judge 模型成熟、或按风险采样）→ 重新评估 d。
3. 模型自主决定工具调用序列的场景出现 → 按 ADR-003 触发器 2 另立 ADR。
