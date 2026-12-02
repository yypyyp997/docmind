# 语料来源台账（SOURCES）

> 本目录为 DocMind 企业研发知识库的演示语料。上游文档版权归各源项目所有，仅用于内部演示与作品集，遵循各项目原始许可；自写规范为团队原创内容。

## 目录结构与分组

```
docs/kb/
  public/      全员可见 —— 自写制度规范 4 篇
  team/        研发内部 —— 上游技术文档 5 域共 198 篇
               （fastapi-cn 126 + langchain-en 15 + mcp-en 20 + docker-en 36 + pgvector-en 1）
  restricted/  受限 —— 自写复盘/审批 2 篇
  licenses/    上游许可副本（fastapi 域以源仓库 LICENSE 为准）
  SOURCES.md   本台账
```

## 外部来源

| 域 | 来源仓库 | commit | 许可 | 取用范围 |
|---|---|---|---|---|
| fastapi-cn | github.com/tiangolo/fastapi 中文文档 | 拉取于 2026-11（本地副本无 git 元数据） | 以源仓库 LICENSE 为准 | 126 篇全量，已迁至 team/fastapi-cn/ |
| langchain-en | github.com/langchain-ai/langchain（openwiki/） | f52d748 | MIT | concepts 7 + workflows 6 + reference 2（streaming / mcp-integration）；LangGraph 文档已并入本仓库 openwiki 体系 |
| mcp-en | github.com/modelcontextprotocol/modelcontextprotocol（docs/docs/2026-07-28） | d1671b8 | Apache-2.0（specification 部分；项目正由 MIT 向 Apache-2.0 过渡，非规范文档为 CC-BY-4.0） | 最新稳定版 spec 精选 20 篇（协议/概念/构建/安全），.mdx 统一转 .md |
| docker-en | github.com/docker/docs（content/） | 22e60f8 | Apache-2.0 | get-docker 2 + compose 26 + agentic-platform 8 |
| pgvector-en | github.com/pgvector/pgvector（README） | 3f4f1be | PostgreSQL License | README 全文 |

## 自写语料

| 文档 | 分组 | 说明 |
|---|---|---|
| 规范-提示词与检索内容安全.md | public | 团队原创 |
| 规范-值班与故障响应手册摘要.txt | public | 团队原创 |
| 规范-知识库入库与运营管理.docx | public | 团队原创（标题样式承载章节结构，供解析器识别 heading_path） |
| 规范-AI应用服务发布与灰度.pdf | public | 团队原创 |
| 复盘-2026-11测试库污染开发库事件.md | restricted | 团队原创（真实事件复盘） |
| 审批-响应缓存功能上线审批单.md | restricted | 团队原创 |

## 策展原则

1. 只收概念、教程、指南与制度文档；自动生成的 API reference 与 release notes 不入库。
2. 每域 15-30 篇子集，总量约 200 篇、千级 Chunk——够评估出结论，又不让黄金集标注工作量爆炸。
3. 文件名全局唯一：外部文档加域前缀（mcp-、docker-compose- 等）；doc_name 以相对 docs/kb 的路径落库。
4. 拉取/策展日期：2026-12-02（fastapi-cn 除外，2026-11）。
