# ADR-020：模型通道本地化——三通道统一接口 + 空间戳防线 + 本地容量基线

**日期**：2026-12-28 ｜ **状态**：已采纳 ｜ **关联**：ADR-015（LLM 熔断）、ADR-016（容量基线）、ADR-017（生产加固）、ADR-019（数据库防线）

## 背景

批二十四 soak（长稳压测）因供应商欠费挂起期间，DashScope（阿里云百炼）停服暴露了致命的单点依赖：生成、嵌入、精排三个模型通道全部绑定云端供应商，欠费 = 全站不可用，连评估和压测都零输出。本地化不是省钱手段（顺带省钱），是**灾备能力**：三通道各自可在云端/本地之间切换，云端欠费或限流时全链路可降级到本机运行。

现状问题：
- 生成逻辑焊死在 graph（编排图）里（约 407 行供应商细节内联）；
- 嵌入/精排各自硬编码，切通道要改多处代码；
- 嵌入通道切换会静默产出另一个向量空间的向量——库里的旧向量与配置的新模型失配，检索质量无声劣化，**无防线**；
- 容器跑 CPU 档，宿主机 GPU（图形处理器，16GB 显存）闲置。

## 备选

- a. 只给 LLM（大语言模型）加开关，嵌入/精排维持云端——欠费事故下嵌入仍不可用，检索直接瘫，不够；
- b. 引入 LangChain 统一抽象全量替换——生成通道可用其 `BaseChatModel`，但嵌入/精排造轮子收益低、patch 面全动，过度设计；
- c. **三通道各自「统一接口 → 分别实现 → 工厂收口」+ 业务层门面保持原契约（选定）**——策略模式 + 简单工厂，改动面收口在工厂与实现模块，业务层调用点零变化，测试 patch 面保住。

## 决策（6 条）

1. **三通道统一接口 + 工厂收口**：
   - 生成：接口 = LangChain `BaseChatModel`；实现 = `_QwenChatModel`（DashScope 多模态端点）/ `_LocalChatModel`（Ollama 的 OpenAI 兼容端点，SSE（服务器推送事件）解析 + usage 末帧挂账）；工厂 = `agent/chat_models.py::make_llm()`；graph 只 import `make_llm`，净删 407 行供应商细节。
   - 嵌入：接口 = `EmbeddingProvider`（抽象基类，embed() + provider_id()）；实现 = `DashScopeEmbedding` / `LocalEmbedding`（归一化 + 1024 维校验）；工厂 = `storage/embedder.py::get_embedding_provider()`（进程内单例）；门面 = `embed_texts()` 契约不变。
   - 精排：接口 = `RerankFn` 函数契约；实现 = `retrieval/reranker.py`（云端 API（应用程序接口））/ `retrieval/local_reranker.py`（本地 cross-encoder，交叉编码器）；工厂 + 降级链 = `retrieval/rerank_provider.py::get_reranker()` + `rerank_with_fallback()`（auto 档 = API 失败 → 本地 → 召回序，`rerank_degraded` 计数收口）。
   - 开关：`.env` 的 `LLM_PROVIDER` / `EMBED_PROVIDER` / `RERANK_ENGINE` 三键，cloud/local/api 取值，分区注释带切档速查。

2. **空间戳防线（嵌入通道一致性）**：`documents.embed_provider` 列（NOT NULL DEFAULT 'cloud' 回填存量行）记录每行向量产自哪个通道；查询入口 `embed_space_ok()` 对账库内通道戳与当前配置，失配抛 `EmbeddingError` 带重嵌入指引，api 层转 503（服务暂不可用状态码）——**把无声劣化变成有声快败**。hybrid_recall（混合召回）两路径都经 `searcher.search` 单一收口拦截。切换嵌入通道后必须全量重嵌入：`python scripts/ingest_docs.py --rebuild --yes`。

3. **GPU 档**：容器内嵌入 + 精排模型跑 GPU（torch 装 cu128 版 + compose `gpus: all`），LLM 永远在宿主机 Ollama 的 GPU 上（与此开关无关）。显存账本（实测）：qwen3:8b 6.4GB（含 16k 上下文 KV 缓存）+ 嵌入 bge-large-zh-v1.5 1.3GB + 精排 bge-reranker-base 1.1GB ≈ **8.8GB / 16GB**，余量充足。防线：api 容器 `mem_limit: 4g`（CUDA（计算统一设备架构）回退 CPU 时权重进内存约 3.2GB，3g 会 OOM（内存溢出），取余量）。

4. **模型分发**：`hf_cache` 具名卷挂容器 `/root/.cache/huggingface`（权重持久化，重建容器/换镜像不重下）；容器与宿主机一律 `HF_ENDPOINT=https://hf-mirror.com`（国内直连 huggingface.co 官方源大文件传输卡死，教训见下）；容器内模型用 `docker exec` 预下载（3.8GB 就位）。

5. **测试分档（deployment tier ≠ test tier）**：`tests/conftest.py` 在 settings 实例化前钉 `LLM_PROVIDER=cloud`、`EMBED_PROVIDER=cloud`、`RERANK_ENGINE=api`——业务测试恒测业务逻辑（供应商全 mock，不被本地模型拖慢/污染）；本地通道行为由 `tests/test_providers.py` 传输层打桩覆盖（10 用例：三工厂分派断言、假 httpx 请求体/SSE/usage 末帧、嵌入维度契约）。真链路归 runbook（操作手册）冒烟。基线：**328 passed + 1 skipped**。

6. **评估尺子不随通道切换**：faithfulness（忠实度）judge（评审模型）保持云端主力模型——历史分数全部出自云端 judge，换本地 8B 当 judge 等于换尺子，跨版本回归失去可比性。judge 通道可配置化挂升级触发器，不为一次评估动代码。

## 验证记录

- **pytest**：328 passed + 1 skipped（28.44s），含新增 test_providers 10 用例。
- **端到端冒烟**（本地全链路首答）：冷加载 148s（其中 embed 段 97.7s = 权重首次进显存，属冷加载非故障）；热路径段级 generate_ms 12.8s（8B 真生成）/ rerank_ms 6.8s（冷）/ 嵌入热后毫秒级；`ollama ps` 显示 qwen3:8b 100% GPU。判读要点：**响应缓存 TTL（存活时间）600s 会造成「秒回」假象、冷加载会造成「挂起」假象——判读先看 timings 段级数据**。
- **检索回归**（黄金集 62 条，对比基线 = 批十三后存档 golden_after_b13）：
  - rerank 管线（线上实际口径）：MRR 0.8222 → 0.7866（-0.036）、hit@3 0.9516 → 0.9194（-2 条）、recall@10 0.9516 → 0.9597（微升）；
  - vector 管线（纯向量，嵌入模型切换的主要暴露面）：MRR 0.7345 → 0.7119、hit@3 0.9032 → 0.8065（约 -6 条）、recall@10 0.9194 → 0.9274（微升）。
  - 判读：嵌入模型 text-embedding-v4 → bge-large-zh-v1.5 整体换血语境下，rerank 口径 -2 条 hit@3 温和可控；vector 口径的 hit@3 降幅是语义空间差异的正常暴露。观察项：1-2 天看 `grade_basis` 分布与 `weak_retrieval` 频率，误判增多 → `RERANK_ENGINE=auto` 过渡或金标准重校准。
- **soak 容量基线（本地通道首份，正式 900s）**：4823 请求，**0 错误 0 降级**；30 个窗口 p50（第 50 百分位延迟）5.7-6.3s 全程稳定无劣化趋势；api 容器 RSS（常驻内存）1967 → 1976MB（+9MB，无泄漏）；PG（PostgreSQL 数据库）连接池活动数峰值 9、累计新建 0；Redis 平稳；熔断全程 closed。

## 容量语义变化（本地基线 vs 云端基线）

| 口径 | 云端（ADR-016） | 本地（本 ADR） |
|---|---|---|
| search 吞吐 | L64 40.8 req/s（p50 926ms） | 并发 32 → **5.3 req/s**（p50 5.96s） |
| 外部顶 | 供应商嵌入配额（L64 见 4×503 快败） | **单卡 GPU 推理串行化**（段级 embed 3.6s / recall 3.6s / rerank 2.3s 全部排队秒级；DB 侧 vector 18ms / fulltext 2ms 不是瓶颈） |
| 过载形态 | 503 快败，熔断秒级接住 | 排队变慢但**不失败**（0 错误） |
| 自洽校验 | — | Little 定律：32 并发 ÷ 6.0s ≈ 5.3 req/s，与实测一致 |

结论：本地化把容量上限从 40.8 req/s 换到 5.3 req/s，同时把故障形态从「快败可降级」换成「慢但不败」。作品集/演示/评估负载（个位数并发）完全够用；真实多用户负载按触发器升级。

## 取舍

- 换来：欠费/限流/断网下的全链路可用、评估与压测零成本、供应商细节从业务层剥离（graph 净删 407 行）。
- 付出：单实例吞吐下降约 8 倍（触发器可回 cloud 或加速）；嵌入模型切换带来 rerank 口径 -2 条 hit@3（观察项跟踪）；显存占用 8.8GB。
- 不做（过度设计禁用）：嵌入结果缓存、动态批处理（dynamic batch）、多实例水平扩展、judge 本地化——全部挂触发器，数据说话再动。

## 升级触发器

1. 检索质量：`grade_basis` 分布恶化 / `weak_retrieval` 频率上升持续 1-2 天 → `RERANK_ENGINE=auto` 过渡（云端精排 + 本地降级）或金标准重校准；
2. 容量：持续流量 > 5 req/s（吞吐平台）→ 优先 `EMBED_PROVIDER=cloud` 单通道回云（嵌入是吞吐顶），或模型加速（ONNX Runtime 推理引擎 / 动态批处理）；uvicorn 多 workers 对 GPU 串行化收益有限，不作首选；
3. judge 通道：长期零成本评估成为真需求 → faithfulness 走 `make_llm()` 工厂可配置化；
4. 显存：总占用 > 14GB → 精排回 CPU 或换小模型（bge-reranker-base 已是轻量档）。

## 关键教训（本轮五颗雷）

1. **HF 官方源国内直连大文件卡死**：元请求（模型信息）通、权重传输断续——容器和宿主机**两处**都要设 `HF_ENDPOINT=https://hf-mirror.com`（宿主机 `setx` 只对新终端生效，当前会话要手动补 `$env:HF_ENDPOINT`）；
2. **`docker compose build` 不做 = 容器跑旧镜像**：改代码 + `up -d` 只是重建容器，镜像里的代码还是旧的（env 注入 ≠ 代码更新）——改代码必 build；
3. **`localhost` 回环 IPv6 静默丢包**：`.env` 的 `DATABASE_URL` 漏改行（批二十一教训的漏网之鱼），宿主机脚本 PoolTimeout（连接池超时）——一律写 `127.0.0.1`；
4. **开发库与测试库迁移分开跑**：`init_tables()` 幂等但按连接串各管各库，测试库跑过 ≠ 开发库就绪（`UndefinedColumn` 教训）；
5. **长跑两类假象**：响应缓存 TTL 内「秒回」是缓存命中不是快；模型冷加载「长时间 GPU 零占用」是加载不是挂死——判读一律以段级 timings 与 `ollama ps` 为准。外加：机器睡眠中断长跑 → 压测前 `powercfg /change standby-timeout-ac 0`（交流供电待机超时设为永不）。
