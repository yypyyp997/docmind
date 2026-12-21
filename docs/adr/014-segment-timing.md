# ADR 014 · 段级耗时观测（一次请求里 检索/精排/生成 各多少毫秒）

日期：2026-12-21 ｜ 状态：已接受（批次十八）

## 背景

可观测性三层证据链缺中间层：批次十四 bench_load 给出端到端分位数
（search p50 ~580ms / ask p50 量级），批次十六 pg_stat_statements 给出 SQL 层
账本（向量检索主查询平均 15ms、DB 占 ask 总耗时 ~3%），但"一次 ask 请求里
检索、精排、生成各占多少毫秒"答不上来——进程内分段是黑盒。生产看重清单
把"段级耗时"列为第二层（看得见）最大缺口：延迟治理、容量标定、成本归因
都建立在"知道每段花多少"之上。

## 备选方案

a. 节点计时包装器 + contextvar 子段自报（选定）——与 usage 记账同构，零签名变更
b. LangGraph callbacks 回放节点耗时——深入框架回调内部，跨版本脆弱
c. searcher 返回值携带 timings——破坏函数签名，评估 harness 与全部调用方跟着改
d. 逐请求开火焰图/profiler——排障工具不适合常驻生产路径（开销与噪音）

## 决策

1. **两条数据通道，各管一段**：
   - 状态通道（图内节点）：六个节点统一经 `_timed_node` 包装，墙钟毫秒写进
     `state["timings"]` 累积——与 usage 记账同一个不变量（LangGraph 回传是
     整体覆盖不是增量，先读 state 再合并，否则前序节点丢账）；
   - contextvar 通道（检索子段）：`utils.timing.segment()` 由 retrieval 层
     自报（embed_ms/vector_ms/fulltext_ms/recall_ms/rerank_ms），
     `capture_segments()` 谁捕获谁受益——searcher/hybrid 函数签名不变，
     评估 harness 与直连调用方零影响（无人捕获时 segment() 空转零副作用）；
   - api 层捕获并入：api 前置的查询向量化（embed_ms）在本层 capture 后与
     图内段级合并进响应——不并入的话 sum(段级) 比端到端少一截，证据链对不上账。
2. **透出契约（timings 字段）**：
   - JSON 响应体与 SSE done 事件都带 `timings`；/api/search 同样带（纯基建
     端点，它的分段就是"检索与精排各占多少"的直接答案）；
   - 键名固定：embed_ms / vector_ms / fulltext_ms / recall_ms / rerank_ms /
     condense_ms / retrieve_ms / grade_ms / rewrite_ms / generate_ms / build_ms；
   - **缺键 = 未执行，不是 0**（单轮无补救 → rewrite_ms 缺席；向量复用 →
     embed_ms 缺席）——如实呈现，不造数据；
   - 同名键累积：补救回环下 retrieve_ms = 两轮之和；
   - 段是并列记录不是互斥拆分：retrieve_ms ⊇ recall_ms + rerank_ms，
     recall_ms ⊇ vector_ms + fulltext_ms——父段是墙钟，子段是其内一段；
   - 每次问答落一条 `ask_segments` 日志（JSON 路径同步落，流式在 finally 落）。
3. **不设 kill switch**：纯观测、零行为变更、开销亚毫秒级（perf_counter 两次
   + 字典写入）——开关是给"改变行为"的代码准备的，观测字段不需要。
4. **压测同步升级**：bench_load 采集响应体 timings，每档并发输出段级
   p50/p95（按 p50 降序前 6 段）——段级观测直接可用在负载形态下；旧版服务
   无该字段时自动跳过（向后兼容）。

## 取舍记录

- 方案 b/c 被否：b 依赖 LangGraph 回调内部结构（版本升级即碎）；c 是破坏性
  签名变更，为观测改七处调用方不值得——contextvar 是标准库原语且项目已有
  request_id_var 先例。
- 全节点包装而非只包 LLM 节点：grade 快速通道 μs 级，但"执行过的节点键恒在"
  让 sum(段级) 与端到端的差值只剩 api 前置+序列化+网络——账能对上才有归因力。
- condense_ms 单轮 ≈0 照记：节点执行了就是执行了，直通成本如实呈现。
- 未做：REST 响应头暴露段级（X-Segment-Timings）——响应体已带，头是冗余面。

## 验证记录（2026-12-21，快照演练 + 全套测试）

- ast 静态自检：7 卡全过；交叉核对抓到检索子段段名缺 `_ms` 后缀的键名不一致
  （修正后 11 个段名与 timing.py 契约表逐一命中）。
- robocopy 快照演练（卡片覆盖进仓库快照 + venv pytest）：全套 **303 passed +
  1 skipped**（基线 285+1，新增 18 用例全过；唯一 warning 为既有 psycopg_pool
  析构噪音，与本次无关）。演练当场抓出 3 个接线 bug 并在交付前修复：
  ① embed_ms 包在赋值外——向量复用路径也记 0ms，违反"缺键=未执行"；
  ② api 层只开缓冲没人写入——前置向量化必须自己套 segment()；
  ③ SSE 合并结果只写进 final 变量、yield 的仍是原始 event——客户端收不到。
- 实测口径（2026-12-21 live 探针，应用卡 + 重启栈后，单次采样非分位数）：三种
  响应形态全通，契约逐项兑现——search 带 embed/recall/vector/fulltext/rerank
  五段（无图节点键）；ask JSON 与 SSE done 带全节点键 + 子段 + api 前置 embed
  合并；rewrite_ms 有无如实区分未触发/触发；condense_ms 单轮 0.0 照记。
  ask JSON 合计 3237ms（generate 1666.9 / grade 751.8 边缘带仲裁 / retrieve 301.0
  / api 前置 embed 189.7，recall 27.5 ≈ vector 22.0 + fulltext 4.5 零残差——向量
  复用无重嵌）；ask SSE 合计 4137.9ms 含补救回环（rewrite 699.6 / retrieve 540.9
  与 rerank 355.5 两轮累积 / embed 266.0 = api 前置 + 二轮重嵌同键累积，recall
  185.0 含二轮重嵌 ~146ms）；search 合计 1425.3ms 为重启后首请求，recall 801.3
  含一次性冷启动（jieba 分词词典首次加载 ~450ms 落 recall 不落 fulltext_ms——
  口径注记：tokenize 在段外包，稳态 <5ms，不值得为此重发卡）。
  vector_ms 22-32ms 与 ADR-012 SQL 账本（平均 15 / 最大 53ms）同量级，进程内
  与库内双源对账一致；LLM 段（generate+grade+rewrite）占 ask 端到端 67-75%
  ——延迟与成本治理主对象是 LLM 调用次数与档位，不是检索基建（ADR-012 的
  "DB 占 3%" 在 ask 口径下的对应面）。

## 升级触发器

- rerank_ms p50 持续 >200ms → 精排引擎治理（ADR-006 三态切换 / 缓存）；
- generate_ms 占端到端 >80% 且 p95 超 SLO → 模型分层（生成换更轻档）或全流式引导；
- retrieve_ms 与 slow_queries（ADR-012）SQL 层对账出现数量级差 → 进程内
  开销治理（连接池等待、嵌入重试），DB 侧触发线见 ADR-012；
- sum(段级) 与端到端差值持续 >500ms → api 前置与序列化层排查（历史装配、缓存探测）。
