# DocMind · 企业文档智能问答
[![CI](https://github.com/yypyyp997/docmind/actions/workflows/ci.yml/badge.svg)](https://github.com/yypyyp997/docmind/actions/workflows/ci.yml)

面向企业文档场景的 RAG + Agent 智能问答系统：多格式文档解析 → 结构感知切分 → 向量检索（pgvector）→ 重排 → 引用溯源回答，检索侧分组权限（public/team/restricted 档位 ACL，见 ADR-008）、会话归属校验（跨钥匙续会话拒绝，见 ADR-009），数据面企业化：PG 连接池（并发下连接复用与封顶）与流式断开止损记账（见 ADR-010）。

技术栈：LangGraph · PostgreSQL + pgvector · Redis（后期） · DashScope（qwen-max / text-embedding-v4 / gte-rerank）· MCP（后期） · Docker

> 前作：[fitness_rag_agent](https://github.com/yypyyp997/fitness_rag_agent)（健身领域 RAG/Agent，22 条踩坑复盘）。本项目沿用其验证过的工程方法论（编排分层 / 降级防线 / 评估驱动 / 提示词防注入），在文档领域从零落地企业级技术栈。

## 已知局限（Phase 1，诚实记录）
- MD/PDF 解析不处理围栏代码块：代码块内的 # 行会被误判为标题（计划：解析器加围栏状态开关）
- PDF 表格提取为退化文本：pypdf 基础提取无法保留表格结构（升级项：pdfplumber；首版接受）
- 扫描件/图片型 PDF 无文本层：直接抛 ParsingError（多模态方案在 Phase 6）
- DOCX 表格内容静默丢失：doc.paragraphs 不含表格（Phase 2 前补充 tables 处理）
- 中文样式名兼容性：仅适配 "Heading N"/"标题 N"/"Title" 三种样式名，其他样式视为正文
- MCP 宿主兼容性：AutoClaw 面板显示 offline（宿主适配问题），但 server 经官方 mcp SDK 客户端全协议验证通过（握手/发现/调用全通）；Claude Desktop 接入待测
- 测试库隔离：新建数据库需手动启用 pgvector 扩展（CREATE EXTENSION vector）——计划并入 init_tables 自动化
- 检索单元为章节内片段（标题分章、超长章节再切段带 overlap）：小节检索单元（整章节为检索单位）评估后明确不做——长章节嵌入稀释风险 + 全量重嵌与十三批基线重置成本，目标面实测仅 14/72 且部分为排名墙已定档；如需补救，候选为检索后小节聚合扩展（不动切分/不重嵌，见 ADR-005 修订记录）

## 路线图
- [x] Phase 0 骨架与立项
- [x] Phase 1 文档解析层（PDF/DOCX/MD：文本+标题层级；表格为已知边界）
- [x] Phase 2 切分 / pgvector 入库（存储层+向量列；pgvector 语义检索已通）
- [x] Phase 3 检索层（语义检索 + metadata filter；LangGraph 问答编排待接）
- [x] Phase 4 rerank 两阶段（gte-rerank；对照评估首轮 80%/80% 打平——小库天花板，已记录）
- [x] Phase 5 Redis（缓存 / 限流 / 计数器 + 静默降级保护）
- [ ] Phase 6 多模态扩展（图片描述 / ASR 音频）
- [x] Phase 7 MCP 工具进程化（三工具 + 客户端全协议验证）
- [x] Phase 8 RAGAS 对照评估（批次十七，ADR-013：方向一致率 95.2%）

## 设计决策（ADR）
见 [docs/adr/](docs/adr/) —— 每个关键选型一份决策记录（背景 / 决策 / 代价）。

## 快速开始（解析层已可用）
```python
from ingest.factory import get_parser

blocks = get_parser("sample_docs/手册.pdf").parse("sample_docs/手册.pdf")
for b in blocks:
    print(f"[{b.kind}] {b.doc_name} p{b.page}: {b.content[:50]}...")
```
完整链路已可用：**演示前端** `https://localhost:8443/app/`（本机调试面 `http://127.0.0.1:8001/app/`；首次输入 API Key，选型见 ADR-021）——流式回答 + 引用来源 + 分段耗时全可视化；API 形态见下方运维节的认证与端点说明。

## 评估
见 [evaluation/](evaluation/) —— 评估驱动迭代，每期基线对照。三层尺子：
- 检索层：golden_eval（recall@k / MRR / 小节双口径，黄金集 62 条固定口径）
- 忠实度：faithfulness（自研整体判定，日常用）+ ragas_eval（RAGAS 逐断言版对照，外部效度基准；ADR-013：方向一致率 95.2%，拒答场景自研更合理）
- 端到端：agentic_eval（真实链路 ask() + 检索命中 + 忠实度两腿健康率）

## 运维
数据备份与恢复见 ADR-011（备份即演练：每份备份落盘即自动恢复到临时库逐表对账，清单记 SHA-256 与演练状态）：
- 备份：`python scripts/backup_db.py`（pg_dump 自定义格式 + manifest 清单 + 语料 docs/kb 同刻打包 + GFS 分代保留 日7/周4/月2；`--list` 查库存）
- 恢复：`python scripts/restore_db.py backups/<文件>.dump`（先验清单 SHA-256，恢复到临时验证库，行数+内容指纹逐表对账，通过后自动清理）
- 覆盖本尊库：`python scripts/restore_db.py backups/<文件>.dump --target docmind --yes`（双确认；覆盖前自动备份当前状态作安全网；需先停 API 容器）

慢查询监控见 ADR-012（pg_stat_statements 账本 + 500ms 慢查询日志，双层互补）：
- 报告：`python scripts/slow_queries.py`（总览 + 三榜：累计/平均/频次，行尾标注 慢/溢/IO；`--reset` 开新测量窗口）
- 注意：统计数据在库内存，容器重启即清零——要留档在清零/重启前把报告落文件

段级耗时观测见 ADR-014（进程内分段，补齐 端到端 bench_load ↔ SQL 层 slow_queries 的中间层）：
- /api/ask 与 /api/search 响应体（SSE 在 done 事件）带 `timings` 字段：检索/精排/生成/向量化各段毫秒，缺键 = 该段未执行；每次问答落一条 ask_segments 日志
- 压测汇总：`python scripts/bench_load.py --mode ask --levels 1,2 --n 6 --gap-seconds 62` 每档并发输出段级 p50/p95

LLM（大语言模型）供应商熔断见 ADR-015（连续瞬时失败快败 + 冷却半开探测，故障期秒级降级，不再分钟级白等）：
- 生成熔断：JSON（文本数据交换格式）形态 → status=degraded 带检索结果（秒级）；SSE（服务器推送事件）形态 → error 事件（秒级）
- 向量化失败：显式 503 状态码 + embed_degraded 计数（不再 500 裸栈）
- 观测：`/health/deep` 的 `llm_breaker` 字段（三态 / 连续失败数 / 冷却剩余秒）；`/api/stats` 增 llm_breaker_open / llm_breaker_rejected / embed_degraded 三计数
- 参数（.env 可调，动态生效）：LLM_BREAKER_ENABLED（kill switch）/ LLM_BREAKER_FAILURE_THRESHOLD（默认 5）/ LLM_BREAKER_COOLDOWN_SECONDS（默认 60）

容量基线见 ADR-016（v3 压测实测 + 服务端逐档对账，数字为准不靠推断）：
- 安全运营区：≤16 并发零退化（search p95≤1.1s / ask p95≤4.2s）；17-64 软退化零错误；本地结构顶 = 单进程同步端点 + AnyIO 线程池 40，外部顶 = 供应商嵌入配额（search L64 实证 4×503 被熔断体系吸收）
- 负载基准：`python scripts/bench_load.py --mode ask --levels 1,4,8,16 --n 32 --probe --gap-seconds 62 --out auto`（高档位先放大限流，测完还原；`--probe` 顺带记录池排队与熔断快照；高档位数字必须带服务端对账读——工具自身曾是瓶颈的教训见 ADR-016）
- 升级触发器：吞吐贴平台 / embed_degraded 常态化 / 池排队常态 / p95 超预算 → 各自动作见 ADR-016（配置不预先调）

网络边界与 TLS（传输层安全）入口见 ADR-017 卡1（批次二十一）：
- 四端口（PG/Redis/API/Caddy）只绑 127.0.0.1；Redis（内存键值数据库）密码来自 .env 的 REDIS_PASSWORD（未设置拒启动）；宿主机直连串一律写 127.0.0.1——写 localhost 会先试 IPv6（第六版互联网协议）被静默丢包（实测 8s vs 0.03s，ADR-017 教训 2）
- TLS 入口 `https://localhost:8443`（Caddy tls internal 自签；真域名部署=改 docker/Caddyfile 一行）；8001 为本机调试面，公网部署删除
- Redis 持久化（卡2）：appendonly 每秒刷盘（最多丢 1 秒写入）+ 具名卷 redis_data
- 备份自动化（卡3）：任务计划每日 03:30 跑 `scripts/backup_daily.ps1`（日志 `logs/backup_daily.log`、最近结果 `logs/backup_last_status.txt`、失败弹系统通知）；手动立即备份也跑它
- 镜像版本化（卡4）：运行版本由 .env 的 API_IMAGE_TAG（git 短哈希）决定——部署 `powershell -File scripts\deploy.ps1`；回滚 `powershell -File scripts\rollback.ps1`（无参数回上一版，`-Target <哈希>` 指定；秒级不重新构建）；CI 增 image 构建门禁作业（只构建不推送）

灾备演练见 ADR-018（批次二十二）：
- 演练剧本：`python scripts/drill_disaster_recovery.py --confirm-gone`（七阶段全链路；--confirm-gone 授权真删主库，api 必须先停）；季度跑一次
- 恢复：临时验证库 `python scripts/restore_db.py backups/<文件>.dump`；覆盖本尊 `--target docmind --yes`（先停 api；源库已不存在时自动跳过安全网——灾难分支见 ADR-018 教训 1）
- 演练实测（2026-12-24）：44s 全链路七阶段全 PASS（32.5MB dump + 语料 208 文件逐字节一致 + 重建 34.1s）

数据库稳定性防线见 ADR-019（批次二十三）：
- 服务端超时三件套（statement_timeout（单条语句超时）30s / 挂死事务回收 60s / 锁等待 5s）compose（容器编排）装配；容器内存限额四容器全配——OOM（内存溢出）只死自己不陪葬
- 资源巡检：`python scripts/db_health.py --out`（七段体检 + 五条红线，退出码可接告警；能发现防线被拆）
- 与慢查询监控（ADR-012）分工：slow_queries 管语句健康，db_health 管库与容器健康

模型通道本地化见 ADR-020（批次二十五，欠费事故驱动的灾备能力）：
- 三通道开关在 `.env` 第一区（切档速查）：全云端 `cloud/cloud/api`；全本地 `local/local/local`（当前）；只切生成 = 改 `LLM_PROVIDER` 一行。改完生效：`docker compose up -d --force-recreate api`
- **嵌入切档必须全量重嵌入**（空间戳防线，失配 = 503 带指引）：`python scripts/ingest_docs.py --rebuild --yes`
- 模型下载一律走国内镜像站：容器 compose 已设 `HF_ENDPOINT`（HuggingFace 端点镜像）；宿主机 `setx HF_ENDPOINT "https://hf-mirror.com"`（对新终端生效）——官方源大文件传输会卡死（教训 1）
- GPU（图形处理器）档显存账本（实测）：qwen3:8b 6.4GB + 嵌入 1.3GB + 精排 1.1GB ≈ 8.8GB / 16GB；api 容器 `mem_limit: 4g` 防 CUDA 回退 CPU 时 OOM（内存溢出）
- 容量基线变化：本地通道 search 吞吐 5.3 req/s（p50 6.0s，单卡 GPU 推理串行化排队）vs 云端 40.8 req/s（ADR-016）；故障形态从 503 快败变为慢而不败；个位数并发负载够用，升级触发器见 ADR-020
- 评估与冒烟判读三防：响应缓存 TTL（存活时间）600s 内「秒回」= 缓存命中；首次请求长等待 = 模型冷加载（非挂死，看 timings 段级）；长跑前 `powercfg /change standby-timeout-ac 0` 防睡眠中断
