# ADR 008 · 检索侧分组权限执行（档位 ACL + 缓存键档位隔离）

日期：2026-12-09 ｜ 状态：已接受

## 背景

1. **注释与实现脱节**（批次十代码审计发现）：`scripts/ingest_docs.py` 设计要点写着
   「批次八 ACL 按该前缀鉴权」，但全仓 grep 无任何 ACL 实现——语料按 public/team/
   restricted 三目录分组入库，检索层却从未按调用方收窄：认证 = 单 API_KEY 等值，
   通过即全量可见（含 restricted/ 两篇敏感文档：事故复盘、审批单；考卷 7 题答案
   正来自 restricted）；API_KEY 未配置时匿名 = 全量；响应缓存键不含调用方维度。
2. **企业级缺口**：文档权限隔离（谁能看到哪些文档）是生产 RAG 的准入级要求——
   「生产系统应该有而没有的东西」清单第二项（第一项是会话越权校验，本批明确不做，
   另立批次）。
3. 语料侧前提已具备：入库脚本强制分组前缀（doc_name 首段 = public|team|restricted），
   分组信息天然携带在 doc_name 里，SQL 层一个 split_part 即可取用。

## 备选方案

a. 检索后过滤：检索照旧全量，结果层按前缀丢弃——实现最小，但计数失真
   （LIMIT 后丢弃导致条数不足）、两通道融合池被污染、召回分布泄漏
b. 应用层参数化白名单（本 ADR）：allowed_groups 传入检索层，SQL WHERE 收窄
c. PostgreSQL 行级安全（RLS）：按连接角色隔离——隔离最彻底，但连接池单角色
   假设要推翻，psycopg 连接管理复杂化，超出当前单人项目的合理复杂度（过度设计）

## 决策

选 b，六件事：

1. **档位模型**：public < team < restricted（CLEARANCE_ORDER）；groups_for_clearance
   纯函数档位→白名单：public→[public]、team→[public,team]、restricted 满档→
   None（不过滤，主钥匙与 MCP 第一方向后兼容）；未知档位 fail-safe 归 public。
   ACL_ENABLED 总开关（kill switch，关 = 现行为全量）。
2. **钥匙模型**：主 API_KEY 不变（= restricted 满档全量）；新增 API_KEY_CLEARANCES
   映射（{"完整key": 档位}），映射钥匙与主钥匙同权通过认证、同权参与限流/记账
   哈希（不再混 anon 桶）；validator 拒绝空钥匙与非法档位（启动即报错）；
   匿名/开发态 = public（dev 不再匿名全量——fail-safe 方向的默认变化，已向
   用户标注：.env 配了钥匙则生产行为不变）。
3. **SQL 层收窄**：向量与全文两通道同源执行 `split_part(d.doc_name,'/',1) = ANY(%s)`
   （psycopg list→PG 数组）；空列表 = 零行（安全语义，`is not None` 判空）；
   检索前过滤而非检索后丢弃——条数与融合池语义不被权限破坏。
4. **全链路接线**：agent.ask/ask_stream → search_with_rerank → hybrid_recall →
   search/fulltext_search 全参数透传（QAState 加 allowed_groups 字段）；
   api.ask/search 按调用方档位传参；MCP server 满档全量（第一方调用方，行为
   不变、信任决策显式化）；评估 harness 不传参（None = 不过滤——双口径基线
   数字不变的对照保证）。
5. **缓存键加档位段**：`resp:{kb版本}:{clearance}:{digest}`——restricted 缓存的
   答案不能 replay 给低档位调用方；旧条目键失配自然失效，TTL 兜底，无迁移。
6. **测试**：settings 校验器与纯函数 10 例、searcher 真库白名单 4 例（自灌
   public/restricted 各一篇，含空白名单=零行）、hybrid/search_with_rerank 透传
   4 例、agent 透传 3 例、api 认证矩阵+档位矩阵+缓存键段 9 例。

## 明确不做

- 会话越权（session_id 无调用方归属校验——真实存在的相邻缺口，另立批次）
- 段落级权限、多租户（当前语料三分组已覆盖实际需求）
- PostgreSQL RLS（备选 c，复杂度不成比例）

## 验证记录（2026-12-09）

1. ast 13/13 过；pytest 全量 **263 passed + 1 skipped**（批次十基线 233+1 + 新增
   30 用例全绿）。
2. 设计修正一处（测试驱动）：初稿 restricted 档映射为三元白名单，主钥匙因此
   看不到无前缀文档（api_ingest 以 path.name 入库的文档）——违背向后兼容承诺；
   改为 restricted 满档 → None（不过滤），MCP 与主钥匙行为与批次十完全一致
   （test_mcp_server 全绿为证）。
3. 对照对账（批次十一评估，存档 golden_after_b11/agentic_after_b11）：检索层五项
   硬指标逐项复现（recall@3 0.871、hit@3 0.9516、section_hit@3 0.6452、
   section_mrr 0.5467、recall@5/10 不变），62 例中 60 例逐例一致，2 例为排序
   微动噪声（gs-025 第 4/5 名相邻换位，MRR -0.0008；gs-053 十名文档全同、
   仅块级标题路径顺序变化，指标零影响）——None 路径 SQL 与批次十逐字相同，
   微动归因服务端打分/排序抖动，与 ACL 无关；端到端 recall@3 0.8542 精确
   一致，其余指标变化归因浓缩措辞采样抖动（24/72 例措辞变化，双侧翻转净
   微正：gs-053 翻好、gs-061 翻坏、gs-015 faithful 翻回，weak 11→8，仲裁
   不足 11→8）；双线 section 交叉不一致 0 例。「只加权限不动检索」验收成立。
