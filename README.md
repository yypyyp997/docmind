# DocMind · 企业文档智能问答
[![CI](https://github.com/yypyyp997/docmind/actions/workflows/ci.yml/badge.svg)](https://github.com/yypyyp997/docmind/actions/workflows/ci.yml)

面向企业文档场景的 RAG + Agent 智能问答系统：多格式文档解析 → 结构感知切分 → 向量检索（pgvector）→ 重排 → 引用溯源回答，检索侧分组权限（public/team/restricted 档位 ACL，见 ADR-008）与会话归属校验（跨钥匙续会话拒绝，见 ADR-009）。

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

## 路线图
- [x] Phase 0 骨架与立项
- [x] Phase 1 文档解析层（PDF/DOCX/MD：文本+标题层级；表格为已知边界）
- [x] Phase 2 切分 / pgvector 入库（存储层+向量列；pgvector 语义检索已通）
- [x] Phase 3 检索层（语义检索 + metadata filter；LangGraph 问答编排待接）
- [x] Phase 4 rerank 两阶段（gte-rerank；对照评估首轮 80%/80% 打平——小库天花板，已记录）
- [x] Phase 5 Redis（缓存 / 限流 / 计数器 + 静默降级保护）
- [ ] Phase 6 多模态扩展（图片描述 / ASR 音频）
- [x] Phase 7 MCP 工具进程化（三工具 + 客户端全协议验证）
- [ ] Phase 8 RAGAS 对照评估

## 设计决策（ADR）
见 [docs/adr/](docs/adr/) —— 每个关键选型一份决策记录（背景 / 决策 / 代价）。

## 快速开始（解析层已可用）
```python
from ingest.factory import get_parser

blocks = get_parser("sample_docs/手册.pdf").parse("sample_docs/手册.pdf")
for b in blocks:
    print(f"[{b.kind}] {b.doc_name} p{b.page}: {b.content[:50]}...")
```
完整链路（检索问答）Phase 3 后补充。

## 评估
见 [evaluation/](evaluation/) —— 评估驱动迭代，每期基线对照（Phase 3 后补充）。
