# ADR 009 · 会话归属校验（chat_sessions + 续会话 404 + kill switch）

日期：2026-12-10 ｜ 状态：已接受

## 背景

1. 批次八代码审计时已发现、批次十一明确「另立批次」的相邻缺口：`storage/chat_store.py`
   docstring 承诺「跨会话是隐私边界」，实现上 session_id 却是唯一凭证——
   get_recent / recall_messages / assemble_history 全部只按 session_id 过滤，无归属
   校验。拿到别人的 session_id（日志泄漏 / 网络抓包 / 前端误传）即可续他人会话：
   读到其历史问题（召回进提示词），还会把新问答写进该会话。
2. 「生产系统应该有而没有的东西」清单第一项；批次十一多钥匙体系让「另一个调用方」
   真实存在——API_KEY_CLEARANCES 映射钥匙与主钥匙同权通过认证，任何有效钥匙都能
   续任何会话，隐私边界名存实亡。
3. chat_messages 表只有消息行（session_id 列），无会话归属元数据——归属必须落新表。

## 备选方案

a. chat_messages 加 owner 列：消息行粒度重复归属（每行冗余），存量回填要 UPDATE 全表
b. 新表 chat_sessions（本 ADR）：session_id 主键 + owner + created_at，一行一会话，
   主键即查询索引；归属查询一次主键命中
c. Redis 存会话归属：引入 TTL，归属过期即拒绝服务——记忆类元数据与消息同库（PG）
   一致性更好；Redis 会话存储本就是「后期」项，现在引入属于过度设计

## 决策

选 b，五件事：

1. **归属登记**：chat_sessions（session_id TEXT PK / owner TEXT NOT NULL /
   created_at TIMESTAMP default NOW()）；迁移 7f3a9c1d2e4b（down_revision
   b7e2c9d4a1f5）。
2. **owner 口径**：`_caller_key_id(x_api_key)`（"key:哈希" / "anon"）——与限流 /
   记账同身份口径，不发明新东西。dev 模式（API_KEY 空）匿名共享 "anon" 身份
   （单机调试可接受，文档标注）。
3. **api_ask 单点接线**（阻塞 / 流式 / 缓存重放三路径共用此段）：key_id 提前；
   续会话（req.session_id 非空）先验 `get_session_owner(req.session_id) != key_id`
   → 404（与「不存在」同响应，不泄露会话存在性）；校验放在 embedding 之前——
   被拒请求不花模型调用；新会话 bind_session_owner 登记，续会话重复登记幂等
   不覆盖（已有归属永不被改写）。
4. **fail-closed 语义**：查无归属行（存量旧会话 / 捏造 ID）= None = 拒绝；存储
   失败 = None = 拒绝（宁可作废不可越权）；bind 失败放行本轮（延续「记忆缺失不炸
   主链路」契约，代价该会话后续不可续，一次性会话）+ 日志告警。
   SESSION_OWNERSHIP_ENABLED 总开关（kill switch，关 = 现行为）。
5. **明确的行为变化（已确认接受）**：升级后存量旧会话全部不可续（fail-closed，
   一次性影响——续会话 404，新开会话即恢复）；dev 模式匿名共享身份。

明确不做：usage 记账 session 维度、会话 TTL、匿名按 IP 区分（当前场景不需要）。

## 验证记录（2026-12-10）

1. ast 8/8 过；pytest 全量 **270 passed + 1 skipped**（批次十一基线 263+1 + 新增
   7 用例：chat_store bind/get 2 例 + api TestSessionOwnership 5 例——owner 自续
   200、外钥匙续 404、无归属行 404、开关关回退 200、dev anon 续 anon 200）。
   测试库迁移先行（ENV=test alembic upgrade head）。
2. 设计修正两处（测试驱动）：
   a. test_acl_settings 两用例在「用户 .env 已配真实映射表」的环境下失败——pytest
      收集阶段其他测试模块的 load_dotenv() 把 .env 灌进进程环境变量，环境变量
      优先级高于 pydantic-settings 一切源（对 dict 值还按键与 init kwargs 合并）；
      修法 = `_env_file=None`（脱离文件）+ `monkeypatch.delenv`（摘环境变量）两道
      一起拆，才算与本地环境真正解耦。
   b. api 越权测试初稿 B 钥匙未注册进 API_KEY_CLEARANCES，被认证层 401 拦下——
      没走到归属校验，测的是假路径；修正为 monkeypatch 注册 B 为有效映射钥匙，
      穿过认证层真实验证 404。
3. 行为不变性：不传 session_id 的新问答主链路零改动（唯一新增 = 一次幂等 INSERT）；
   评估 harness 传写死 history、不走 chat_store，评估基线不受影响。
