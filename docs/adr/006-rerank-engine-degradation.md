# ADR 006 · 精排引擎三态与本地 cross-encoder 降级路径

日期：2026-12-07 ｜ 状态：已接受

## 背景
精排 = DashScope gte-rerank-v2（cross-encoder 架构的托管服务），是检索链路的
外部单点。批次八盘点发现两个问题：

1. **降级静默**：`search_with_rerank` 的精排失败分支是裸 `except` —— 返回召回序、
   无日志无计数。对照同函数里全文通道降级有 `hybrid_degraded` 计数的先例，
   精排挂着 stats 完全看不见（生产系统应该有而没有的观测）。
2. **本地形态缺失**："项目有没有 cross-encoder" 的答案只是"以 API 形态存在"。
   本地/自托管形态没有——离线环境、API 配额耗尽、以及"API 精排 vs 本地精排"
   的同尺子对比评估都没有路径。

## 备选方案
a. 只补观测（计数 + 日志），不动引擎
b. a + 本地 cross-encoder 降级引擎（三态开关）
c. 在 API 精排后再过一遍本地 CE（第三段精排）

## 决策
选 b：

1. **RERANK_ENGINE 三态**（默认 `api`，零行为变化）：`api` = 现行为原样；
   `local` = 全量本地 cross-encoder（离线/对比评估/演示）；`auto` = API 失败 →
   本地兜底 → 召回序（降级链每一跳都不阻断，生产推荐值）。
2. **本地引擎 `retrieval/local_reranker.py`**：sentence-transformers CrossEncoder
   （默认 BAAI/bge-reranker-base，中英双语；多语言可换 v2-m3），进程内单例加载，
   调用契约与 `retrieval.reranker.rerank` 完全一致（content 逐对打分 →
   rerank_score → 降序 top_n；空列表/单条直通同款）。
3. **可选依赖边界**：torch + sentence-transformers 不进项目依赖；lazy import——
   未安装时导入本模块不报错，调用时抛带安装指引的 LocalRerankError；
   `auto` 在依赖缺失时兜底再降级为召回序。单测全 mock，CI/他人机器不需要装。
4. **补观测**：`stats:rerank_degraded` 计数 + warning 日志——语义 = 主引擎未能
   完成精排（api 失败 / local 失败；auto 下本地兜底成功也算主引擎失败，只计一次），
   对齐 `incr_hybrid_degraded` 的「事实产生层自报计数」先例。
5. **对比评估**：`golden_eval --mode rerank --rerank-engine local` 用同一把尺子
   （黄金集 62 条）跑本地引擎 → API vs 本地的 recall/MRR/耗时对比表，数据落
   evaluation/results/ 存档。顺带检验一个开放问题：本地 CE 的分数分布是否比
   API 分数更能分开"金块在场/缺席"——若能，grade 快速通道带宽还有校准空间。

## 取舍记录
- c 被否：API 精排后再过一遍本地 CE 是冗余算力、无信息增益——两个引擎解决的问题
  是"谁来做精排"，不是"做几遍"。
- 默认 `api` 而非 `auto`：本地依赖默认未装，auto 的兜底对多数部署不可用；
  依赖装好后建议切 auto（README/本 ADR 注明）。
- CPU 延迟（40 对秒级）只存在于降级态与离线评估，不进线上延迟预算——降级态
  本来就意味着 API 不可用，用户在等的不是"快"是"有结果"。

## 升级触发器
1. 对比评估显示本地 CE 质量接近 API → 生产默认切 auto（省 API 精排成本）。
2. 批量离线入库/重建索引场景出现 → local 引擎承载离线精排。

## 验证记录（2026-12-08，黄金集 62 条同尺子对比，GPU 推理）

| 指标 | api（gte-rerank-v2） | local（bge-reranker-base） |
|---|---|---|
| recall@3 | 0.871 | 0.871（打平） |
| recall@5 | 0.927 | **0.944** |
| recall@10 | 0.952 | **0.960** |
| MRR | **0.822** | 0.812 |
| hit@3 | **0.952** | 0.919 |

逐例 7:7 互换（无系统性偏向）；切片 langchain 本地 +0.09、mcp 本地 −0.10，
其余全平。结论：本地免费引擎召回覆盖打平/反超、头部排序略输——
**默认维持 api（头部质量），auto 保韧性，local 承载离线/对比**，三态各管一段。

分离度开放问题（决策 5）：**答案为否，且反向加固 ADR-005**。本地 CE 分数
比 API 更不可分——金块在场 min 0.174 / 中位 0.975，缺席 max 0.997（sigmoid
输出挤在 0.9-1.0，动态范围比 API 还小）；阈值扫描 0.5-0.9 全段假阳压倒真弱。
结论不是“gte-rerank 分数差”，而是**逐对相关分这类信号天然不编码“top-k
充分性”**——精排分管排序、LLM 仲裁管充分性，职责不可合并。

### 追加验证（2026-12-08 下午，v2-m3 多语言版 + 端到端认证 + 容器）

**v2-m3 加入对比（golden 62，rerank 模式，GPU）：**

| 指标 | api gte-rerank-v2 | local base | local v2-m3 |
|---|---|---|---|
| recall@3 | 0.871 | 0.871 | **0.895** |
| recall@5 | 0.927 | 0.944 | **0.952** |
| recall@10 | 0.952 | 0.960 | 0.952 |
| MRR | 0.822 | 0.812 | **0.850** |
| hit@3 | **0.952** | 0.919 | 0.919 |

v2-m3 三项超 api；mcp 域 0.80→1.00（+0.20，语言覆盖假设证实——mcp 用例
en 目标，多语言模型补齐）；docker 域 0.67→0.50（gs-049/054 退化）。逐例
10:5 互换，自有回退例 gs-034（base 1.00→v2m3 0.00）。**local 模式建议
RERANK_LOCAL_MODEL=BAAI/bge-reranker-v2-m3**（settings 默认保持 base：
轻量回退；换模型需重跑分离度检验重标带宽）。

**端到端认证（agentic 72 条，RERANK_ENGINE=local + GRADE_PASS_HIGH=0.98）：**
recall@3 0.882→0.903、MRR 0.817→0.831、faithful 0.986→1.000、两腿 0.861→0.889、
rewrites 28→24、weak 6=6——四条验收线在本地引擎下全部通过，零回归。
grade 调用省 29%（arbiter 48→34：本地分数饱和使 38 例直接 fast_pass）。
gs-041（仲裁假阴）与 gs-069（合并挤金块）在本口径下修复：饱和分 ≥0.98
直接 fast_pass，金块在场不经仲裁、不改写。faithful 翻转 1 例：gs-053
检索掉出→改判真实元陈述（编造→诚实拒答，安全侧改善）。weak 成员仅
3/6 重合——弱检索检出与引擎分数分布耦合，触发率（8%）稳定。
注：GRADE_PASS_HIGH=0.98 是 base 分数分布的配套校准（sigmoid 饱和区），
默认 0.5 在 local 引擎下会把饱和高分全部放行，等价于关闭 grade。

**容器验证（stats 十键，docker compose up -d --build api）：** 十键齐全；
5 连发 + 第 6 次 429：requests +7、rate_limited +1、cache_hits +4、
**rerank_degraded +0**（容器内精排健康），其余键 +0。批次七遗留的
容器验一并完成。


