# ADR-017: 生产上线加固（批次二十一）

日期：2026-12-24　状态：已采纳　关联：ADR-010（连接池）、ADR-011（备份）、ADR-015（LLM 熔断）、ADR-016（容量基线）

## 背景

生产看重清单五项在批次二十后剩两处缺口：**安全的传输与网络层为零**（API 裸 HTTP、PG/Redis 端口裸奔无密码）、**交付运维的镜像构建小缺口**（CI 不构建镜像、版本恒为 0.1、无回滚手段）；数据丢失维度还差"最后一步"（Redis 无持久化、备份靠人手动触发）。本批一次补齐四件（P0 三件套 + 镜像版本化），原则：企业级思想完整、单机规模不越界（过度设计禁用）。

## 备选

a. Kubernetes（容器编排）/ 多可用区——规模不支持，做了反而是反面教材，放弃；
b. 引入 Prometheus/Grafana 全套监控——单机规模下 /api/stats + 结构化日志 + 任务计划通知已覆盖，列触发器，放弃；
c. CI 构建并推送 registry（镜像仓库）——单机部署无远程拉取需求，列触发器，放弃；
d. **采纳：端口收口 + Redis 鉴权持久化 + TLS 反代 + 备份自动化 + 本地镜像版本化**。

## 决策（按卡）

1. **卡1 网络边界**：四个端口（PG 15432 / Redis 16379 / API 8001 / Caddy 8443）全部只绑 127.0.0.1——宿主机之外够不着；Redis 强制 requirepass（密码来自 .env 的 REDIS_PASSWORD，未设置直接拒启动——fail-fast，防 API 带空密码连接后进入本进程内永久降级）；新增 Caddy 做 TLS 终结，tls internal 自签为本机/演示形态，真域名部署=改 Caddyfile 一行（站点地址换域名、删 tls internal）自动签发续期；边缘不做限流（应用层已按密钥分档，双口径互相打架）；8001 保留为本机调试面，公网部署时删除。
2. **卡2 Redis 持久化**：appendonly（AOF 每秒 fsync，最多丢 1 秒写入）+ 具名卷 redis_data——此前持久化靠"运气"（镜像自带 VOLUME 的匿名卷 + RDB 快照，重建恰好被沿用），down -v / 换机 / 卷清理任一发生即清零；用量账本、统计计数、熔断状态从此落盘。
3. **卡3 备份自动化**：backup_daily.ps1 包装 backup_db.py（内置落盘即恢复逐表对账）→ 日志 + 状态标记（backup_last_status.txt）→ 失败弹 Windows 原生系统通知（零外部依赖）；Windows 任务计划每日 03:30 + StartWhenAvailable（错过补跑）。
4. **卡4 镜像版本化**：运行版本由 .env 的 API_IMAGE_TAG（git 短哈希）决定——deploy.ps1（构建 + 切换 + 部署历史）与 rollback.ps1（无参数回历史上一版、-Target 指定；镜像在盘秒级切回，本地没有该镜像则拒绝不悄悄重建）；CI 增加 image 构建门禁作业（只构建不推送）；.dockerignore 补 logs/backups（备份目录以 ~33MB/天增长，不进构建上下文）。

## 实测教训（3 条，比决策更值钱）

1. **Caddy 纯端口地址不签证书**：站点地址 `:8443` 没有主机名 → 内部 CA 无签发对象 → 握手必败（服务端 alert 80、日志零签发记录）。站点地址必须带主机名（localhost:8443）。
2. **回环绑定收窄触发 IPv6 连接黑洞**：0.0.0.0 收窄为 127.0.0.1 后 ::1 不再监听；libpq 按 localhost 先试 ::1，Windows 对其静默丢包（不是快速拒绝），实测 localhost 连接 8.02s vs 127.0.0.1 0.03s——**宿主机侧连接串一律显式 127.0.0.1**（.env 的 REDIS_URL/TEST_DATABASE_URL 已改）；curl 类 Happy Eyeballs（双栈并行）客户端不受影响，libpq 类串行客户端必中招。
3. **PowerShell 5.1 的 `*>>` 重定向默认写 UTF-16LE**：与 UTF-8 日志行混成双编码文件（隔字符空格特征）——捕获子进程输出用「逐行管道 + Add-Content -Encoding UTF8」，并统一 Console 编码与 PYTHONIOENCODING。

## 取舍

- 只做单机形态：registry / 多 worker / 监控全套均为触发器项（见下）；
- 备份通知用系统 toast 而非 IM webhook：本机单用户场景够用，通路零依赖零配置；要手机推送时接 webhook 即可；
- 部署脚本不内嵌测试：门禁在 CI（push 即测全量），deploy 只对已提交代码负责，未推送的提交会在脚本内提示"CI 未验证"。

## 验证记录

- 卡1：四端口 127.0.0.1 LISTENING（netstat 实证）；Redis 无密码 NOAUTH 拒绝 / 带密码 PONG；https://localhost:8443/health 返回 200 + 三安全头；全链路 TLS 检索返回真实结果；全量 pytest 318 passed + 1 skipped（4 分 51 秒，基线恢复，期间修复教训 2 的连接黑洞）。
- 卡2：AOF 三件套落盘（base/incr/manifest）；重启演练标记键存活（第 1 次探测命中）；api 与 redis 自动重连。
- 卡3：三次真实备份全成功（32.5MB dump + 语料 zip + SHA-256 清单 + 22 表恢复对账全一致，约 60 秒/次），180 小时过期备份债清零；通知通路测试弹窗发出；任务计划 docmind-daily-backup 注册 Ready、首跑 2026-12-25 03:30。
- 卡4：用户四步演练全绿（部署 bd1ce35 → 回滚切 0.1 → 切回新版，docker ps 的 IMAGE 列实时可见版本切换）；CI 侧 image 作业待 push 后 Actions 验证。

## 升级触发器（5 条）

1. 多机/远程部署需求出现 → CI 加镜像推送 + 服务器按 tag 拉取部署；
2. 备份失败需要离机可知 → 系统通知换/加 IM webhook 推送；
3. 流量上量（ADR-016 触发器 1 生效）→ workers 扩容时一并复评 TLS 层超时参数；
4. Redis 用量数据需要 SQL 层分析 → 用量定期落 PG；
5. 迁移 Linux 服务器 → 任务计划换 cron，其余结构不动。
