# ADR 010 · 数据面企业化：PG 连接池 + 流式止损记账 + 负载基准

日期：2026-12-11 ｜ 状态：已接受（批次十四；验证补记 2026-12-12）

## 背景

批次十二/十三收官后检索质量线定档，转向企业级基建对标（标准：生产系统应该有
而没有的东西）。数据面三项实测缺口：

1. **连接无界**：get_connection 每次 psycopg.connect（全仓 25 调用点），并发 16 =
   16 个 PG 后端同时起、用完即弃——连接建立成本、PG 侧 fork 成本、TIME_WAIT 堆积
   全部随并发线性放大；db.py docstring 自挂欠条「连接池等上量后再优化——记录在案」。
2. **断开止损不可观测**：断开探针实证（SSE 收到 session→retrieved→delta 后客户端
   断开 → 8 秒后 chat_messages 0 行）——图随生成器链 GeneratorExit 中止、LLM 不白烧
   （LangGraph/生成器链传导生效，这是既有事实），但 api 层无日志无计数器：用户中途
   关页面这件事在系统里"从未发生"。
3. **无基准数字**："单机够用"没有证据；向量索引要不要建（hnsw/ivfflat）全凭猜测。

## 备选方案

a. 维持直连（单机够用论）
b. SQLAlchemy 引擎自带连接池
c. psycopg_pool.ConnectionPool 惰性单例 + get_connection 换芯（选定）
d. 流式取消做到 LangGraph 节点级（LLM 调用可中断）

## 决策

1. **psycopg_pool 惰性单例（选 c）**：首用创建（ENV 进程内固定，不切库），
   min=1 / max=8 / 借用超时 5s 全走 settings（DB_POOL_ENABLED/MIN/MAX/TIMEOUT_SECONDS）。
   DB_POOL_ENABLED=False 回退每次独立直连（原行为 = 回滚路径，kill switch）。
2. **get_connection 统一 with 上下文，25 调用点零改动**：池开 = pool.connection()
   语义同构（退出提交/回滚、close=归还）；池关 = 直连现行为。摸底发现的唯一
   例外 scripts/check_db.py 裸赋值一并规范为 with。池满（借用等待超时）→
   StorageError 快速失败——与原连接失败同一降级出口，不无限排队。
3. **流式止损止于 api 层记账**：`_event_stream` 捕 GeneratorExit（aborted 标记后
   re-raise）→ finally 收尾：断开记 warning 日志（event=stream_aborted，session_fp
   前 8 位）+ incr_counter(STATS_STREAM_ABORTED)；save_exchange/cache_set/record_usage
   仅在拿到完整答案时执行（半截答案不进记忆）。断开请求的 usage 记不到（dashscope
   只在收尾块给 usage）——断开的代价 = 已生成部分不可回收，用计数如实呈现。
4. **并发正确性测试进套件**：池借还 / 同后端复用（max=1 确定性设计）/ 16 线程锤 /
   池满超时 / kill switch 回退 / 健康端点吐池指标；chat_store 并发登记（仅首个
   owner 生效）与并发写（8 线程 8 轮 = 16 行无丢失）。池参数 monkeypatch 的用例
   必须 _reset_pool()（单例惰性创建，参数只对新建池生效）。
5. **基准进仓库**：scripts/bench_load.py——/api/search（纯基建：PG+Redis+池）
   并发 1/4/8/16 × n=24，/api/ask 端到端采样（真 LLM，唯一后缀防缓存命中）；
   --gap-seconds 62 给限流窗口留重置；--pg-sampling 采样 PG 连接（numbackends/
   sessions）。口径：跨档比较看 p50/p95/错误率；判读文案写明统计视图盲区
   （见验证记录 6）。
6. **向量索引：不建（本轮决策）**。实测三证据：4903 行 hnsw 构建 0.8s、建立后
   优化器不选（带 JOIN 查询 p50 56ms 与顺序扫描持平）；enable_seqscan=off 强制
   仍无索引路径——当前查询形态（`c.embedding <=> %s::vector` 文本参数强转，
   与 retrieval/searcher.py:47,62 生产形态一致）生成不出 hnsw 扫描路径；强制后
   p50 依旧 56ms。结论：当前行数顺序扫描够用，建索引是纯维护成本。
   **触发线**：chunks ~5 万行或 search p95 明显劣化时重测，届时先修查询形态
   （typed 参数/注册 vector 适配器，去掉 ::text 强转）再评估。

### 明确不做（单机边界，如实写）

- HA/备份/读写分离：单机 compose 部署的边界，触发线 = 真实多用户上量；
- per-key 配额管理面板：三把钥匙的静态档位（ADR-008）够用；
- LangGraph 节点级取消（选 d 被否）：探针实证图已随断开中止，api 层记账即可，
  深度由证据定不过度设计；
- 向量索引（理由见决策 6）。

## 取舍记录

- b（SQLAlchemy）被否：为池引入整套 ORM 依赖面，psycopg_pool 是 psycopg 官方
  同族实现，换芯面最小（一个文件 + 一个声明）。
- 池满语义选"快速失败"而非"无限排队"：过载时 5 秒内明确报错进降级统计，
  优于请求堆积雪崩；DB_POOL_TIMEOUT_SECONDS 可调。
- 流式 usage 断开丢失接受：dashscope 协议限制（usage 在收尾块），记账止损
  的目标是不丢"事件"，不是省"已烧 token"——后者本来就不可能追回。
- 基准的跨天对比局限如实接受：嵌入 API（外部）占 search 请求 70%+ 时长，
  其并发行为按日波动；池的结构收益以连接证据与测试为准（见验证记录 5）。

## 验证记录（2026-12-11/12）

1. **测试**：ast 9/9；快照 pytest **285 passed + 1 skipped**（批次十三基线 277+1
   + 池 6 例 + chat_store 并发 2 例）；用户仓库复跑同绿（2026-12-12，
   285/1/1 warning——psycopg_pool `__del__` 在解释器回收期的 `cannot join
   current thread` 为上游已知 GC 噪音，不阻断，仅出现在并发锤用例后）。
2. **池行为实证（pg_stat_activity，2026-12-12）**：API 容器重建后池 5 条常驻
   连接（idle，client_addr=172.18.0.2），backend_start 与压测档位一一对应
   （03:47:23×2 / 03:48:41 / 03:49:49 / 03:50:56），此后零流失零排队
   （pool_available=5, requests_waiting=0）——96+ 请求由 5 条连接服务，
   直连同量约 100 条。池在 min~max 间按需生长、不预占，符合设计。
3. **断开探针（2026-12-11，批次十四前期）**：SSE 收 session→retrieved→delta
   后断开 → 8 秒后 chat_messages 0 行（save_exchange 未执行）→ 图随生成器
   链中止，LLM 不白烧；宽窗口日志无"答案组装完成"。本批补记账后该事件
   可观测（日志 + stream_aborted 计数）。
4. **基准（池前 2026-12-11 / 池后 2026-12-12，全部零错误）**：
   - search p50/p95（ms）：并发 1：445/560 → 609/754；并发 4：495/733 → 852/1058；
     并发 8：579/889 → 1230/1530；并发 16：1118/1265 → 2825/2896
   - ask p50/p95（ms）：并发 1：3091/3678 → 3121/4026；并发 2：3177/4248 → 2990/3292
   - **口径声明**：跨天对比，非同小时 A/B。ask（LLM 主导）跨天 ±6% 稳定 →
     机器与外部服务基本面稳定；search 增量集中在中高并发档，与 16 路并发
     嵌入调用的外部 API 行为强相关（嵌入占请求 70%+ 时长，DB 相位仅
     ~50-60ms——池排队在 max=8 下的理论增广为毫秒级，解释不了秒级差）。
     池的收益判断以验证记录 2 的连接证据为准，不做跨天延迟归因。
     如需严格 A/B：.env 置 DB_POOL_ENABLED=false → force-recreate → 同小时
     复跑 → 还原（两次重建，五分钟）。
5. **观测盲区（方法论，对照实验 2026-12-11）**：存活几十毫秒的短命会话对
   pg_stat_activity 与 pg_stat_database 计数均不可见——同款直连路径自建
   （连接→查询→提交→关闭 ~15ms/条 × 20）0 捕获，1s 长连接 30 捕获；
   sessions 计数延迟数十秒至分钟级跳变。判"有没有连库"的可靠手段：
   docker pause 冻结 PG 看请求是否挂死（完全可逆）、容器内 /proc/net/tcp
   数 :5432 TIME_WAIT、pg_postmaster_start_time() 比对实例身份。已固化进
   bench_load.py 判读文案；池化连接常驻，统计视图可见，验收口径 =
   numbackends 稳定区间 + 累计新建接近 0。
6. **可观测性接线**：/health/deep 新增 pool 字段（pool_size/pool_available/
   requests_waiting）；stream_aborted 进 /api/stats（十一项计数）。

## 升级触发器

1. 真实多用户上量：PG 后端数逼近 DB_POOL_MAX 或 requests_waiting 常态 > 0
   → 调 max → pgBouncer → 读写分离（按序，不过度设计）。
2. search p95 持续 > 2× 本文基线（同小时 A/B 复核确认后）→ 走决策 6 的
   索引路线（先修 ::vector 查询形态）。
3. stream_aborted 计数显著增长 → 客户端断连治理（提前终止信号 / 断路）。
