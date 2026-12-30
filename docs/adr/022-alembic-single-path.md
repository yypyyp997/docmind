# ADR-022：alembic 单一迁移路径——建表双轨收敛

**日期**：2026-12-30 ｜ **状态**：已采纳 ｜ **关联**：ADR-009（会话归属，chat 两表）、ADR-020（模型通道本地化，embed_provider 列）

## 背景

schema（表结构）的写入长期双轨并存：alembic 迁移链（早期引入，共三份）+ `storage/db.py` 的 `init_tables` 全量建表语句，靠 docstring 里「补充新表/新列时必须同步两处」的人肉纪律维持一致。纪律必然漏——2026-12-28 起 CI（持续集成）连红四次，拆开是两层漂移叠加：

1. **alembic 侧滞后**：`documents.embed_provider`（ADR-020 空间戳）、`chunks.tsv` 全文检索列与 GIN（通用倒排索引）只改了 init_tables，迁移链没有——CI 按迁移链建出的库缺列，pytest（Python 测试框架）查表即红；
2. **init_tables 侧滞后**：`chat_sessions` / `chat_messages` 两张表只存在于 alembic 迁移——CI 建表切到 init_tables 后新库又缺表（提交 35ba4bb 并入修复，本地旧库有迁移留下的表所以一直绿）。

本地恒绿的原因：本地库是历史长出来的，两边漂移的缺口恰好被旧库状态补上；CI 每次全新空库，每次都暴露。第三处漂移顺带现形：`chunks.extra` 实际是 alembic 建的 `json`，init_tables 声明的 `JSONB`（二进制 JSON 类型）从未落地。结论：双轨并存 = 漂移是必然事件，人肉同步不可作为防线。

## 备选

- a. **init_tables 单一入口，alembic 退役**——维护最省、改动最小，但：迁移历史不可回放；列改名 / 删列 / 数据回填没有正规载体；与团队生产的通用习惯脱节（作品集的工程训练目标落空）；
- b. **alembic 单一路径，init_tables 壳化（选定）**；
- c. **维持双轨 + 同步纪律**——即本次事故的根因模式，排除。

## 决策

1. 所有 schema 变更只通过新增 alembic 迁移文件发生；代码 / 脚本 / 手工 psql（PG 命令行客户端）直接写 DDL（数据定义语言）一律禁止；
2. `init_tables` 壳化：函数保留但内部零 DDL，转手执行 `alembic upgrade head`（alembic 命令 API）——ingest / 冒烟脚本共 4 处调用点零改动，物理收敛到单一迁移路径；脚本位置用绝对路径注入，任意工作目录可运行；
3. 追赶迁移 `e7f1a2b3c4d5` 补齐三处漂移（`embed_provider TEXT NOT NULL DEFAULT 'cloud'` / `chunks.tsv` + GIN 索引 / `extra` 统一 JSONB），全部 IF NOT EXISTS（不存在才执行）守卫——同一份迁移在缺列的全新库（CI）与已有列的存量库（本地）上都安全；
4. CI 建表步骤回归 alembic 双库 upgrade——CI 两个库每次运行都是全新空库，等于迁移链完备性随每次 push（推送）被全链路验证，漂移从此由机器裁决而非人肉记忆；
5. 迁移文件手写、`downgrade`（回滚）全写：项目无 ORM（对象关系映射）模型（`target_metadata = None`），autogenerate（迁移自动生成）不可用——如实承认这一约束，迁移与回滚都人工负责。

## 实施期验证

本地双库 upgrade 秒完成（存量列被守卫跳过，符合预期）；pytest 基线不变；`chunks.extra` 复查为 jsonb。CI 对收敛提交的裁决见 Actions 记录（全新空库按迁移链建库 + 全量测试）。

## 取舍

- 换来：单一真相源且物理不可绕过（壳内无 DDL，绕行无入口）；迁移历史可回放可回滚；schema 变更纪律与生产团队同款；
- 付出：每次 schema 微调多写一份迁移文件——本项目 schema 变更低频（22 份 ADR 周期里仅数次），成本可接受；无 ORM 支撑自动生成，迁移手写，靠 CI 全新库当裁判兜底。

## 升级触发器

迁移历史超过约 30 份且早期历史干扰阅读 → 基线重建（squash（压缩合并历史））+ 存量库 stamp（版本盖章）；出现大表数据回填需求 → 评估分批迁移（操作分批 + 断点续跑），不把大回填塞进单条迁移。
