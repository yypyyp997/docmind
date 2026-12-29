# ADR-021：演示前端——原生单页挂载，不用 Streamlit / 构建链

**日期**：2026-12-28 ｜ **状态**：已采纳 ｜ **关联**：ADR-014（段级耗时）、ADR-020（模型通道本地化）

## 背景

项目验收面全程是 curl + JSON（数据交换格式）：26 个 ADR（架构决策记录）、328 测试、灾备演练、容量基线，面试官打开只能看到端点文档——30 秒内看不懂项目是什么。作品集短板不在技术纵深，在演示可见性。

## 备选

- a. **Streamlit**——Python 全栈开发快，但：独立进程 + 第二端口（部署面翻倍）；流式走自家桥接不是真 SSE（服务器推送事件）；X-API-Key 认证头要绕路；社区读出「数据 demo」而非「工程交付」；
- b. **React/Vue + 构建链**——组件框架 + npm（包管理器）+ 打包器对单页是过度设计，违背规模不越界；
- c. **原生 HTML+CSS+JS 三文件，FastAPI StaticFiles 挂载（选定）**。

## 决策

1. 单页三文件（index.html / app.js / style.css），api 容器 `app.mount("/app", StaticFiles(..., html=True))` 挂载——`COPY . .` 自动进镜像，Dockerfile 零改动，8443（Caddy）/ 8001 两面同源直达，零 CORS（跨源资源共享）；
2. 流式 = `fetch` + ReadableStream 手解 SSE 帧（`data: {json}\n\n`）——EventSource（浏览器原生 SSE 客户端）只支持 GET，而 /api/ask 是 POST 体；手解本身就是对流式契约的展示；
3. 事件分派复用后端五类帧：session（会话续接）/ retrieved（候选数）/ delta（流式追加）/ done（引用 sources + timings 分段条形）/ error；
4. 认证 = 页面输入 API Key 存 localStorage（浏览器本地存储），演示零摩擦；生产应换真登录（已知局限记录）；
5. /health 增三通道档位键（llm_provider / embed_provider / rerank_engine，无敏感信息）——顶栏徽标可视化 ADR-020 成果；
6. 引用来源与分段耗时默认折叠（`<details>/<summary>` 原生元素，三角箭头指示展开）——回答正文占主体；
7. 顺带销项：init_tables 自动 `CREATE EXTENSION IF NOT EXISTS vector`（新库/灾备重建不再手动启用扩展）。

## 实施期新增修复（验收实测暴露）

1. **反代转发头信任**（Dockerfile CMD）：StaticFiles 目录重定向（/app → /app/）的 Location 用 api 自认知协议拼接——Caddy 终结 TLS（传输层安全）后以 http 转发，uvicorn（服务器）默认不信任 `X-Forwarded-Proto`（转发协议头）→ 重定向丢 https 撞 TLS 端口。修复：`--proxy-headers --forwarded-allow-ips "*"`（compose 内网全可信，宿主入口 127.0.0.1 绑定 + Caddy 边界不变）。
2. **多轮指代分层规则**（CONDENSE_SYSTEM_PROMPT）：查询浓缩节点解析「上面那点」指代时无规则约束——8B 模型指到更早轮次，检索上下文先错、生成被锚定放大。修复：分情形判定表——内容锚定指代（带名词/序号）按内容在整段历史精确匹配 > 笼统时序指代（无内容锚）指最近一轮 > 混合情形序号优先。首轮无历史时强指令兜底（绝不编造，说明新会话）。

## 取舍

- 换来：零依赖零构建链、部署即自带界面、后端全部契约（流式帧/会话/档位/耗时）原样可视化；
- 付出：手写 DOM 渲染无组件化（页面复杂度上升时升 React，挂触发器）；API Key 放浏览器 localStorage（演示形态接受，生产不可）。

## 升级触发器

页面需要路由/多视图/状态复杂化 → 上构建链（Vite + 框架）；需要公网真实用户 → 认证换登录 + Key 下服务端。
