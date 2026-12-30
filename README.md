# DocMind · 企业文档智能问答

[![CI](https://github.com/yypyyp997/docmind/actions/workflows/ci.yml/badge.svg)](https://github.com/yypyyp997/docmind/actions/workflows/ci.yml)

面向企业文档场景的 RAG（检索增强生成）智能问答系统：多格式文档解析 → 结构感知切分 → 混合检索（向量 + 全文）→ 精排重排 → 引用溯源回答。数据面企业化——分组权限（public / team / restricted 三档 ACL，见 ADR-008）、会话归属校验（跨钥匙续会话拒绝，见 ADR-009）、PG 连接池与流式断开止损（见 ADR-010）；质量面评估驱动——62 条黄金集固定口径回归、RAGAS 学术框架对照、每项关键选型一份 ADR（架构决策记录）。

**核心数字**（均有存档可查，出处见「评估」与 `docs/adr/`）：

| 维度 | 数字 | 出处 |
|---|---|---|
| 测试基线 | 331 passed + 1 skipped（约 28s） | `pytest`，测试钉 mock 档零外部依赖 |
| 检索质量 | rerank 口径 hit@3 = 0.92、MRR = 0.79（62 条黄金集） | `evaluation/results/` 存档 |
| 尺子可信度 | 自研指标与 RAGAS 方向一致率 95.2% | ADR-013 |
| 容量基线 | 云端 search 40.8 req/s @ p50 926ms；本地 5.3 req/s @ p50 6.0s | ADR-016 / ADR-020 |
| 灾备恢复 | 真删主库全链路重建 44s | ADR-018 演练实测 |
| 通道可切换 | 生成 / 嵌入 / 精排三通道各自云端 ↔ 本地一行切换 | ADR-020 |

技术栈：LangGraph · PostgreSQL + pgvector · Redis · FastAPI · Alembic（数据库迁移）· DashScope（云端通道）· Ollama + bge 系列模型（本地通道）· MCP · Docker

> 前作：[fitness_rag_agent](https://github.com/yypyyp997/fitness_rag_agent)（健身领域 RAG / Agent，22 条踩坑复盘）。本项目沿用其验证过的工程方法论（编排分层 / 降级防线 / 评估驱动 / 提示词防注入），在文档领域从零落地企业级技术栈。

## 演示

```powershell
# 部署后浏览器打开（TLS 自签证书：点「高级 → 继续访问」）
https://localhost:8443/app/     # 本机调试面 http://127.0.0.1:8001/app/
```

演示页能力：流式回答（SSE 逐字输出）、引用来源折叠面板、分段耗时条形图（查询向量化 / 检索 / 精排 / 生成各段毫秒）、三通道档位徽标。多轮追问基于会话续接（`session_id`），指代消解按分层规则处理（内容锚定优先于笼统时序，见 ADR-021）。

## 架构总览

```mermaid
flowchart LR
    C[浏览器演示页 / curl] --> X[Caddy TLS 反代 8443<br/>+ 本机调试面 8001]
    X --> A[FastAPI<br/>认证 / 限流 / 缓存 / 熔断]

    subgraph P[检索编排 LangGraph]
        Q[查询浓缩<br/>多轮指代消解] --> H[混合召回<br/>向量 + 全文融合]
        H --> R[精排重排<br/>cross-encoder]
        R --> G[质量仲裁<br/>弱检索判定]
        G --> AN[生成<br/>引用溯源 + 防注入]
    end

    A --> P
    P --> PG[(PostgreSQL + pgvector<br/>chunks / 文档 / 会话)]
    P --> RD[(Redis<br/>缓存 / 计数 / 限流)]
    P -.模型通道.-> M[生成 / 嵌入 / 精排<br/>云端 DashScope 或<br/>本地 Ollama + bge 系列]
```

- **编排层**（`agent/graph.py`）：LangGraph 状态图，节点 = 查询浓缩 / 混合召回 / 精排 / 仲裁 / 生成；控制流归属代码而非模型自由循环，agent 化挂升级触发器（ADR-003）；
- **检索层**（`retrieval/`）：两阶段——召回 20（pgvector 语义 + jieba 全文融合）→ cross-encoder 精排 10；精排引擎三态（api / local / auto 降级链）工厂收口（ADR-006 / ADR-020）；
- **存储层**（`storage/`）：PG 连接池（借用超时 + 封顶，ADR-010）、Redis 缓存与限流（静默降级保护）、会话归属校验（ADR-009）；
- **模型通道**（`agent/chat_models.py` / `storage/embedder.py` / `retrieval/rerank_provider.py`）：生成、嵌入、精排三通道各自「统一接口 → 云端 / 本地实现 → 工厂收口」，`.env` 一行切档；嵌入通道带空间戳防线（切通道不重嵌入 = 显式 503 拒答，杜绝静默劣化）。

## 快速开始

前置：Python 3.11+、Docker Desktop；（可选，切本地通道）Ollama + NVIDIA GPU。

```powershell
# 1. 环境
git clone https://github.com/yypyyp997/docmind.git
cd docmind
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt

# 2. 配置（参照 .env 分区注释；密钥 / 数据库 / Redis / 限流五区）
Copy-Item ENV_模板.env .env    # 填入 DASHSCOPE_API_KEY 等必填项

# 3. 起容器（PG + Redis + api + Caddy）
docker compose up -d --build

# 4. 语料入库（docs/kb 208 文件：FastAPI / Docker / LangChain / MCP / pgvector 技术文档
#    + 企业内部规范与复盘样例，public/team/restricted 三档权限）
$env:HF_ENDPOINT = "https://hf-mirror.com"
.venv\Scripts\python.exe scripts\ingest_docs.py --yes

# 5. 建表（alembic 迁移链：开发库 + 测试库；ingest 入库时也会自动建，这里显式补测试库）
python -m alembic upgrade head
$env:ENV = "test"; python -m alembic upgrade head; Remove-Item Env:ENV

# 6. 测试与评估
.venv\Scripts\python.exe -m pytest -q                                        # 331 passed + 1 skipped
.venv\Scripts\python.exe evaluation\golden_eval.py --mode both --tag first   # 检索回归存档
```

模型通道默认全云端（`cloud / cloud / api`）；切本地见「运维 → 模型通道本地化」。

## 评估

三层尺子，评估驱动迭代（方法论见 ADR-002），工具在 [evaluation/](evaluation/)：

- **检索层**：`golden_eval.py`——62 条黄金集固定查询口径（跨版本可比），双管线（vector / rerank）对照，recall@k / MRR / 小节级双口径，逐例与汇总存档 `evaluation/results/`；
- **忠实度**：`faithfulness.py`（自研整体判定，日常用）+ `ragas_eval.py`（RAGAS 逐断言对照，外部效度基准；两者方向一致率 95.2%，拒答场景自研口径更合理——ADR-013）；
- **端到端**：`agentic_eval.py`——真实链路问答 + 检索命中 + 忠实度两腿健康率。

CI（持续集成）：每次 push 自动跑 pytest 门禁（`.github/workflows/ci.yml`，PG / Redis 服务容器 + mock 档，全程零密钥），构建门禁先行验证镜像可构建；建库走 alembic 迁移链——两个库每次都是全新空库，迁移链完备性随每次 push（推送）被全链路验证（ADR-022）。分数退化信号以存档对照为准（偏离 > 0.02 回本地核实）。

## 运维

### 备份与恢复（ADR-011）

- 备份：`python scripts/backup_db.py`——pg_dump 自定义格式 + manifest 清单记 SHA-256 + 语料同刻打包 + GFS 分代保留（日 7 / 周 4 / 月 2；`--list` 查库存）。**备份即演练**：每份备份落盘即自动恢复到临时库逐表对账；
- 恢复：`python scripts/restore_db.py backups/<文件>.dump`（先验清单、恢复到临时验证库逐表对账、通过后自动清理）；覆盖本尊库加 `--target docmind --yes`（双确认；覆盖前自动备份当前状态作安全网）；
- 自动化：任务计划每日 03:30 跑 `scripts/backup_daily.ps1`（失败弹系统通知，状态看 `logs/backup_last_status.txt`）。

### 监控（ADR-012 / ADR-014）

- 慢查询：`python scripts/slow_queries.py`（pg_stat_statements 总览 + 三榜：累计 / 平均 / 频次）；库与容器资源巡检：`python scripts/db_health.py --out`（七段体检 + 五条红线，退出码可接告警，能发现防线被拆）；
- 段级耗时：`/api/ask` 与 `/api/search` 响应带 `timings`（检索 / 精排 / 生成 / 向量化各段毫秒，缺键 = 该段未执行），演示页直接可视化；压测汇总 `python scripts/bench_load.py --mode ask --levels 1,2 --n 6 --gap-seconds 62`。

### 可用性防线（ADR-015 / ADR-017 / ADR-019）

- **LLM 供应商熔断**：连续瞬时失败快败 + 冷却半开探测，故障期秒级降级（JSON 形态 status=degraded 带检索结果 / SSE 形态 error 事件）；向量化失败显式 503 + 计数；观测 `/health/deep` 与 `/api/stats`；
- **网络边界**：四端口（PG / Redis / API / Caddy）只绑 `127.0.0.1`，TLS 唯一入口 8443（Caddy tls internal 自签，真域名改 Caddyfile 一行），Redis 强制密码（未设置拒启动），宿主机直连一律写 `127.0.0.1`——写 `localhost` 会先试 IPv6 被静默丢包（实测 8s vs 0.03s）；
- **数据库防线**：服务端超时三件套（单语句 30s / 挂死事务回收 60s / 锁等待 5s）+ 四容器内存限额 + 慢查询自杀线——OOM 只死自己不陪葬；
- **镜像版本化**：运行版本 = `.env` 的 `API_IMAGE_TAG`（git 短哈希）——`scripts/deploy.ps1` 部署、`scripts/rollback.ps1` 秒级回滚（镜像在盘直接切，不重新构建）。

### 灾备演练（ADR-018）

`python scripts/drill_disaster_recovery.py --confirm-gone`——七阶段全链路（授权真删主库 → 重建 → 逐字节对账），实测 44s 全绿；季度跑一次。

### 模型通道本地化（ADR-020）

- 三通道开关在 `.env` 第一区（切档速查注释）：全云端 `cloud / cloud / api`；全本地 `local / local / local`；只切生成 = 改 `LLM_PROVIDER` 一行，改完 `docker compose up -d --force-recreate api`；
- **嵌入切档必须全量重嵌入**（空间戳防线，失配 = 503 带指引）：`python scripts/ingest_docs.py --rebuild --yes`；
- 模型下载一律走国内镜像站：容器 compose 已设 `HF_ENDPOINT`，宿主机 `setx HF_ENDPOINT "https://hf-mirror.com"`（官方源大文件传输会卡死）；
- 本地档显存账本（实测）：qwen3:8b 6.4GB + 嵌入 1.3GB + 精排 1.1GB ≈ 8.8GB / 16GB；api 容器内存限额 4g 防 CUDA 回退 CPU 时 OOM；
- 容量语义变化：云端 40.8 req/s（过载 503 快败、熔断接住）→ 本地 5.3 req/s（过载排队慢答不失败），个位数并发负载够用；升级触发器（单通道回云 / 推理加速 / judge 可配置化）见 ADR-020。

### schema 变更流程（ADR-022）

- 唯一路径 = 新增 alembic 迁移文件（`alembic/versions/`，手写 upgrade / downgrade（回滚）；项目无 ORM（对象关系映射）模型，autogenerate（迁移自动生成）不可用）；
- 应用：`python -m alembic upgrade head`（开发库）；测试库先设 `$env:ENV="test"` 再执行同命令。`storage/db.py` 的 init_tables 已壳化为 alembic 转发入口，ingest / 冒烟脚本零改动走同一路径；
- 禁区：任何代码 / 脚本 / 手工 psql（PG 命令行客户端）直接写 DDL（数据定义语言）——CI 每次按迁移链在全新空库建表，绕过迁移的改动会被 CI 判红。

## 设计决策

关键选型一份 ADR 一条记录（背景 / 备选 / 决策 / 取舍 / 验证 / 升级触发器），全量 22 份见 [docs/adr/](docs/adr/)（附索引与状态表）。精选：

| ADR | 主题 | 一句话结论 |
|---|---|---|
| [002](docs/adr/002-evaluation-design.md) | 评估设计 | 评估先行：黄金集 + 三层尺子，每期基线对照 |
| [003](docs/adr/003-orchestration-shape.md) | 编排形态 | workflow 起步，控制流归代码，agent 化挂触发器 |
| [005](docs/adr/005-retrieval-quality-arbitration.md) | 检索质量仲裁 | 边缘带分数可回答性判定，弱检索显式暴露不硬答 |
| [006](docs/adr/006-rerank-engine-degradation.md) | 精排引擎降级 | 三态工厂 + auto 降级链，引擎可换尺不换 |
| [008](docs/adr/008-retrieval-acl.md) | 检索 ACL | 三档分组权限 + 透传 + 缓存键带档位段 |
| [010](docs/adr/010-connection-pool-and-concurrency.md) | 连接池与并发 | 池借用超时 + 容量标定，配置不靠猜 |
| [013](docs/adr/013-ragas-comparison.md) | RAGAS 对照 | 自研尺子与学术框架 95.2% 方向一致 |
| [016](docs/adr/016-capacity-baseline.md) | 容量基线 | 安全运营区 / 软退化区 / 结构顶 / 外部顶，全部实测 |
| [018](docs/adr/018-disaster-recovery-drill.md) | 灾备演练 | 真删主库七阶段全链路演练，44s 恢复 |
| [020](docs/adr/020-model-channel-localization.md) | 模型通道本地化 | 三通道工厂 + 空间戳防线 + 本地容量基线 |
| [022](docs/adr/022-alembic-single-path.md) | 迁移路径收敛 | 建表双轨收敛为 alembic 单一路径，CI 全新库即完备性裁判 |

## 已知局限（诚实记录）

- MD / PDF 解析不处理围栏代码块：代码块内的 `#` 行会被误判为标题（候选方案：解析器加围栏状态开关）；
- PDF 表格提取为退化文本：pypdf 基础提取不保留表格结构（升级项 pdfplumber，首版接受）；
- 扫描件 / 图片型 PDF 无文本层：直接抛 ParsingError（多模态方案暂缓，语料暂无此类内容）；
- DOCX 表格内容静默丢失：`doc.paragraphs` 不含表格（候选：tables 处理补齐）；
- 中文样式名兼容性：仅适配 "Heading N" / "标题 N" / "Title" 三种样式名，其他视为正文；
- MCP 宿主兼容性：部分宿主面板显示 offline（宿主适配问题），但 server 经官方 mcp SDK 客户端全协议验证通过（握手 / 发现 / 调用全通）；
- 检索单元为章节内片段（标题分章、超长章节再切段带 overlap）：小节级检索单元评估后明确不做——长章节嵌入稀释风险 + 全量重嵌成本，目标面实测仅 14/72 且部分为排名墙已定档；如需补救，候选为检索后小节聚合扩展（不动切分不重嵌，见 ADR-005 修订记录）；
- 演示页认证为 API Key 输入 + localStorage（浏览器本地存储，演示形态），公网多用户需换登录态。

## 路线图

- [x] 文档解析层（PDF / DOCX / MD：文本 + 标题层级；表格为已知边界）
- [x] 切分与入库（存储层 + pgvector 语义检索）
- [x] 检索层（混合检索 + metadata filter + 查询理解）
- [x] 精排两阶段（对照评估首轮打平——小库天花板，已记录）
- [x] Redis（缓存 / 限流 / 计数器 + 静默降级保护）
- [x] MCP 工具进程化（三工具 + 客户端全协议验证）
- [x] RAGAS 对照评估（方向一致率 95.2%）
- [x] 生产加固与灾备（网络边界 / 备份自动化 / 镜像版本化 / 灾备演练 / 数据库防线）
- [x] 模型通道本地化（三通道可切 + 空间戳防线 + 本地容量基线）
- [x] 演示前端（原生单页 + 流式可视化 + 分段耗时面板）
- [ ] 多模态扩展（图片描述 / 语音——触发器驱动，语料出现该类内容再立项）
