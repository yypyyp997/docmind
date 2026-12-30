# DocMind

[![CI](https://github.com/yypyyp997/docmind/actions/workflows/ci.yml/badge.svg)](https://github.com/yypyyp997/docmind/actions/workflows/ci.yml)

DocMind 是一个面向内部文档的 RAG 问答系统。支持多种格式的文档解析、结构化切分、向量与全文混合检索、精排和带引用的回答；同时实现了文档分组权限、会话归属校验、响应缓存、限流、模型故障降级和运行观测。

项目采用单机 Docker Compose 部署，适合作为个人作品和本地演示环境，不按高可用或大规模生产集群设计。

## 功能

- 文档解析：Markdown、PDF、DOCX、TXT，以及图片、音频、视频的多模态解析
- 切分与入库：按标题结构切分，保留页码和章节路径；支持增量入库与全量重建
- 检索：pgvector 向量召回 + jieba/tsvector 全文召回，使用 RRF 融合，再经过精排
- 问答：LangGraph 编排，支持多轮查询改写、弱检索判断、补救改写和引用解析
- 流式输出：`/api/ask?stream=true` 使用 SSE，前端展示回答、来源和分段耗时
- 权限：`public / team / restricted` 三档文档分组，检索时在 SQL 层过滤
- 会话：多轮历史存储、语义召回与会话归属校验
- 可靠性：请求重试、LLM 熔断、精排与全文通道降级、响应缓存、限流
- 模型通道：生成、嵌入、精排各自支持云端与本地实现，通过配置切换
- 运维：备份恢复、灾备演练、慢查询报告、健康巡检和压测脚本
- MCP：提供检索、问答、文档清单和统计四个工具

## 架构

```mermaid
flowchart LR
    C[浏览器或 curl] --> X[Caddy TLS :8443 / 本机 API :8001]
    X --> A[FastAPI<br/>认证 / 限流 / 缓存 / 会话校验]

    subgraph P[LangGraph 问答编排]
        Q[查询浓缩] --> H[混合召回]
        H --> R[精排]
        R --> G[检索质量判断]
        G --> AN[生成与引用解析]
    end

    A --> P
    P --> PG[(PostgreSQL + pgvector<br/>文档 / 切片 / 会话)]
    P --> RD[(Redis<br/>缓存 / 限流 / 计数)]
    P -.模型通道.-> M[生成 / 嵌入 / 精排<br/>DashScope 或本地模型]
```

主链路：

```text
POST /api/ask
  -> 认证、限流、会话归属
  -> 问题向量化
  -> 装配历史与权限档位
  -> 响应缓存探测
  -> prepare_query -> retrieve -> grade -> (rewrite -> retrieve) -> generate -> build_answer
  -> 保存会话、记录用量、缓存结果
```

## 技术栈

- Python 3.11、FastAPI、Pydantic
- LangGraph、LangChain Core
- PostgreSQL 16 + pgvector、Alembic、psycopg 3 / psycopg_pool
- Redis 7
- DashScope（云端模型）、Ollama + sentence-transformers（本地模型）
- MCP、Docker Compose、Caddy
- pytest、GitHub Actions

## 快速开始

前置条件：Python 3.11、Docker Desktop。切换本地模型时还需要 Ollama 和可用的 GPU。

```powershell
git clone https://github.com/yypyyp997/docmind.git
cd docmind

python -m venv .venv
.venv\Scripts\pip install -r requirements.txt

Copy-Item .env.example .env
# 编辑 .env，至少填写 DASHSCOPE_API_KEY、REDIS_PASSWORD；容器部署建议设置 API_KEY

docker compose up -d --build

# 入库（会自动执行 alembic upgrade head 创建开发库表）
.venv\Scripts\python.exe scripts\ingest_docs.py

# 测试库迁移
$env:ENV = "test"
.venv\Scripts\python.exe -m alembic upgrade head
Remove-Item Env:ENV

# 测试
.venv\Scripts\python.exe -m pytest -q
```

启动后访问：

- 演示页面：`https://localhost:8443/app/`（自签证书需要手动信任）
- 本机 API：`http://127.0.0.1:8001`
- 接口文档：`http://127.0.0.1:8001/docs`

常用接口：

| 接口 | 说明 |
|---|---|
| `GET /health` | 存活检查，返回当前模型通道 |
| `GET /health/deep` | 检查 PostgreSQL、Redis、连接池和熔断状态 |
| `POST /api/search` | 检索，不调用生成模型 |
| `POST /api/ask` | 问答，`stream=false` 返回 JSON，`stream=true` 返回 SSE |
| `POST /api/ingest` | 解析并入库单个文件 |
| `GET /api/documents` | 文档列表 |
| `DELETE /api/documents/{doc_name}` | 删除文档及其切片 |
| `GET /api/usage` | Token 用量 |
| `GET /api/stats` | 运行计数 |

## 测试与评估

当前本地测试基线约为 331 passed + 1 skipped。部分用例会调用真实的 DashScope 接口，需要有效的 API Key；数据库、Redis 和测试库需先启动并完成迁移。

```powershell
# 全量测试
.venv\Scripts\python.exe -m pytest -q

# 检索层评估（62 条固定问题）
.venv\Scripts\python.exe evaluation\golden_eval.py --mode both --tag local

# 忠实度评估与端到端评估
.venv\Scripts\python.exe evaluation\agentic_eval.py --tag local
```

在当前语料（约 208 篇文档、62 条评估问题）和单机环境下，精排管线的 hit@3 约为 0.92、MRR 约为 0.79。评估结果默认写入 `evaluation/results/`，该目录不进入仓库。

CI 在每次 push 时执行以下检查：

1. 启动 PostgreSQL（pgvector）和 Redis 服务容器；
2. 安装 `requirements.txt` 中的依赖；
3. 创建 `docmind_test`，并对开发库和测试库执行 `alembic upgrade head`；
4. 运行全量 pytest；
5. 构建 Docker 镜像。

## 数据库迁移

schema 变更只通过 `alembic/versions/` 下的迁移文件完成。`storage/db.py` 中的 `init_tables()` 已改名为兼容壳，内部执行 `alembic upgrade head`，保留给入库脚本和冒烟测试使用。

```powershell
# 开发库
.venv\Scripts\python.exe -m alembic upgrade head

# 测试库
$env:ENV = "test"
.venv\Scripts\python.exe -m alembic upgrade head
Remove-Item Env:ENV
```

不要在代码、脚本或手工 psql 中直接执行 DDL，否则 CI 在空库上按迁移链建表时会失败。

## 模型通道

`.env` 中有三个独立开关：

```text
LLM_PROVIDER=cloud|local
EMBED_PROVIDER=cloud|local
RERANK_ENGINE=api|local|auto
```

- `cloud` / `api`：使用 DashScope；
- `local`：生成走 Ollama，嵌入和精排走本地 sentence-transformers；
- `auto`：精排优先调用 API，失败后尝试本地模型，最后回退到召回顺序。

切换嵌入通道后必须全量重建向量，否则查询侧会检测到 `documents.embed_provider` 与当前配置不一致并返回 503：

```powershell
.venv\Scripts\python.exe scripts\ingest_docs.py --rebuild --yes
```

## 设计文档

关键设计决策记录在 [`docs/adr/`](docs/adr/)，包括检索质量评估、权限模型、会话归属、连接池、熔断、模型通道本地化和数据库迁移路径等。代码中的注释尽量只保留实现约束，较长的背景和取舍放在 ADR 中。

## 已知限制

- Markdown 解析不识别代码块中的 `#` 标题；
- PDF 表格只能提取为普通文本，扫描件没有文本层；
- DOCX 只读取段落，不读取表格；
- PDF 解析目前返回首个有文本的页面，多页文档需要修复后重新评估（见 `ingest/pdf_parser.py`）；
- 检索单元是章节内片段，不做小节级检索；
- 测试数据规模较小，容量结论仅适用于当前单机环境；
- 演示页使用 localStorage 保存 API Key，公网部署需要换成登录态。

## 相关项目

[fitness_rag_agent](https://github.com/yypyyp997/fitness_rag_agent)：健身领域的 RAG 与 ReAct Agent 项目，使用 Chroma、SQLite、FastAPI 和 Streamlit。
