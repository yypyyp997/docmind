"""DocMind 配置中心：.env 驱动（pydantic-settings），占位符默认值 + env_file 加载。

设计原则：
- 占位符默认值没问题——问题从来是「.env 是否被加载」
- model_config 的 env_file 是生命线：没有它 pydantic-settings 不读 .env，
  全部字段回退默认值（占位符密码 → 认证失败连环坑的真正根因）
- DASHSCOPE_API_KEY 用 SecretStr：日志打印自动掩码；
  模块取真实值必须 .get_secret_value()（str() 会拿到掩码）
- 双库支持：DATABASE_URL（开发）+ TEST_DATABASE_URL（测试），ENV 切换
- 全项目配置唯一来源：任何模块禁止私自 os.getenv / load_dotenv
- 回环连接串默认 127.0.0.1 而非 localhost（批次二十一卡 1 教训：回环收窄后
  ::1 不再监听，libpq 按 localhost 先试 IPv6 被静默丢包，实测 8.02s vs 0.03s）
"""
from pathlib import Path

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """DocMind 全局配置。字段名 = 环境变量名 = .env 的键名。"""

    # ---- 模型服务（外部密钥 + 模型选型）----
    DASHSCOPE_API_KEY: SecretStr = SecretStr("")       # .env 里有值则覆盖
    # 模型名一律走配置不写死——qwen-turbo 2026-10 下线事故的教训。
    # 端点约束（批次七探针实测）：现役 qwen 3.6/3.7/3.8 代全部只支持多模态端点，
    # 文本 Generation 端点报 InvalidParameter url error；调用形态见 agent.graph。
    # 价格（元/百万 token）：qwen3.7-plus 2/8、qwen3.7-flash 0.2/0.8、
    # qwen3.7-max 12/36；qwen-max 2.4/9.6（旧线，约 2027-03 下线）
    QA_MODEL: str = "qwen3.7-plus"          # 主力模型：生成 + 忠实度 judge
    REWRITE_MODEL: str = "qwen3.7-flash"    # 浓缩/改写/仲裁轻模型（成本分层：轻任务用便宜快模型）

    # ---- 模型通道开关（批次二十五，ADR-020：本地/云双通道）----
    # 三条通道各自独立开关，云（DashScope）↔ 本地随时切换、可只切一条：
    # - LLM_PROVIDER：生成/浓缩/改写/仲裁的聊天模型。local 档统一用
    #   LLM_LOCAL_MODEL 单模型（QA/REWRITE 的成本分层在本地档合并——显存只驻留
    #   一个 LLM，本地 token 不要钱，分层的意义只剩延迟）；cloud 档沿用上面两行。
    # - EMBED_PROVIDER：查询与文档向量化。⚠️ 嵌入模型决定向量语义空间——切开关
    #   后库里旧向量立即失配（searcher 空间戳校验拦截，不静默出垃圾结果），
    #   必须跟一次全量重嵌入：python scripts/ingest_docs.py --rebuild --yes。
    #   两个档位模型都是 1024 维（vector(1024) 列约束）。
    # - RERANK_ENGINE：api|local|auto（批次八已有，此处不再新增）。⚠️ 本地
    #   bge-reranker 的分数尺度与 gte-rerank 不同，grade 带宽阈值按 gte 校准——
    #   切 local 后观察 grade_basis 分布，必要时金标准离线重跑重校准。
    LLM_PROVIDER: str = Field("cloud", pattern="^(cloud|local)$")
    LLM_BASE_URL: str = "http://127.0.0.1:11434/v1"   # Ollama（本地模型运行器）OpenAI 兼容端点
    LLM_LOCAL_MODEL: str = "qwen3:8b"                 # Ollama 模型名（ollama pull qwen3:8b）
    EMBED_PROVIDER: str = Field("cloud", pattern="^(cloud|local)$")
    EMBED_LOCAL_MODEL: str = "BAAI/bge-large-zh-v1.5"  # 1024 维中文嵌入，与 text-embedding-v4 对齐

    # ---- 数据库（占位符默认值：.env 加载后必被覆盖）----
    DATABASE_URL: str = "postgresql://docmind:***@127.0.0.1:15432/docmind"
    TEST_DATABASE_URL: str = "postgresql://docmind:***@127.0.0.1:15432/docmind_test"
    ENV: str = "dev"                         # "dev" = 开发库 / "test" = 测试库
    DB_POOL_ENABLED: bool = True             # PG 连接池总开关（批次十四，兑现 db.py 欠条；关 = 每次独立直连，原行为）
    DB_POOL_MIN: int = Field(1, ge=0)        # 池最小连接数（惰性开局，不预占）
    DB_POOL_MAX: int = Field(8, ge=1)        # 池最大连接数（并发封顶：超过排队，超时按连接失败处理）
    DB_POOL_TIMEOUT_SECONDS: float = Field(5, ge=0.1)  # 借用等待超时：池满等这么久，快速失败不无限排队

    # ---- Redis ----
    REDIS_URL: str = "redis://127.0.0.1:16379/0"

    # ---- API 服务 ----
    API_KEY: SecretStr = SecretStr("")       # 空 = 开发模式（API 跳过认证）
    API_KEY_CLEARANCES: dict[str, str] = Field(default_factory=dict)
    # 多钥匙档位映射（批次十一 ACL，ADR-008）：{"<完整key>": "public|team|restricted"}。
    # 映射钥匙同样可用于认证（verify_api_key 双源）；主 API_KEY 不在映射内默认
    # restricted（全量，向后兼容）；匿名/开发态 = public。.env 示例（JSON）：
    # API_KEY_CLEARANCES={"k-team":"team","k-pub":"public"}
    ACL_ENABLED: bool = True                 # 检索分组权限总开关（kill switch：关 = 任何调用方全量可见，现行为）
    SESSION_OWNERSHIP_ENABLED: bool = True   # 会话归属校验总开关（批次十二，ADR-009；关 = 现行为：任何调用方可续任意会话）
    DOCS_BASE_DIR: str = str(Path(__file__).resolve().parent.parent / "docs" / "official")

    # ---- 日志 ----
    LOG_LEVEL: str = "INFO"  # DEBUG / INFO / WARNING / ERROR
    LOG_FORMAT: str = "console"  # console = 人类可读 / json = 结构化（生产）
    LOG_DIR: str = str(Path(__file__).resolve().parent.parent / "logs")
    LOG_FILE_JSONL: str = "docmind.jsonl"  # 落盘文件（始终 JSON 行，采集系统直接可解析）
    LOG_ROTATION_BACKUP_COUNT: int = 14  # 按天轮转保留份数

    # ---- 检索参数 ----
    SEARCH_TOP_K: int = 3
    RECALL_K: int = 20

    # ---- 混合检索（批次六：向量 + PG 全文 RRF）----
    HYBRID_ENABLED: bool = True             # 混合召回总开关（kill switch：怀疑全文通道拖累即关，回纯向量）
    FULLTEXT_K: int = Field(10, ge=1)       # 全文通道召回宽度（RRF 融合池另一半）

    # ---- 查询理解（批次七：condense + grade + rewrite）----
    AGENTIC_REWRITE_ENABLED: bool = True    # 查询理解总开关（kill switch：关 = 批次六行为原样，评估/计数都不产生）
    REWRITE_MAX_ROUNDS: int = Field(1, ge=0)  # 补救改写轮数上限（0 = 只浓缩不补救；有界是成本底线）

    # ---- 检索质量仲裁（批次八：ADR-005）----
    # 批次七诊断：max 精排分与「金块是否在场」几乎无关（金块在场最低 0.153 /
    # 缺席最高 0.665，分数由域/语言/措辞主导）——单一阈值 0.35 档假阳:真弱 =
    # 24:4，扫描 0.20-0.40 无一档可用，调参无解。改两级信号：快速通道用分数
    # 带宽（两端不吃 LLM），边缘带交 LLM 仲裁。
    GRADE_ARBITER_ENABLED: bool = True      # 边缘带 LLM 仲裁开关（关 = 纯阈值判定，批次七行为，A/B 归因用）
    GRADE_PASS_HIGH: float = Field(0.5, ge=0, le=1)    # 快速通过上限：max 精排分 ≥ 此值不判弱（不吃 LLM）
    GRADE_EDGE_LOW: float = Field(0.10, ge=0, le=1)    # 快速否决下限：max 精排分 < 此值直接判弱（深度噪声，不吃 LLM）
    GRADE_MARGIN_ENABLED: bool = True       # 边缘带 margin 快过开关（批次十三，ADR-005 触发器 1 结案；关 = 全部边缘带走仲裁，批次八行为）
    GRADE_MARGIN_MIN: float = Field(0.10, ge=0, le=1)  # 快过分差：边缘带内 top1-top2 ≥ 此值免仲裁（62 条金标准离线重跑校准：快过 9 例三代存档逐例零结果差）
    RETRIEVAL_GRADE_THRESHOLD: float = Field(0.35, ge=0, le=1)  # 阈值判定：批次八起仅作仲裁失败回退 / 仲裁关闭时的判定（批次六校准前提已被批次七数据推翻，保留为已知基线）

    # ---- 精排引擎（批次八：ADR-006）----
    RERANK_ENGINE: str = Field("api", pattern="^(api|local|auto)$")
    # api=DashScope gte-rerank（默认，零行为变化）/ local=全量本地 cross-encoder
    # （离线/对比评估）/ auto=API 失败降级本地再降召回序（生产推荐值）
    RERANK_LOCAL_MODEL: str = "BAAI/bge-reranker-base"
    # 本地精排模型（中英双语；多语言场景可换 BAAI/bge-reranker-v2-m3）。
    # 可选依赖：torch + sentence-transformers 不进项目依赖——未安装时导入不报错，
    # 调用报清晰指引，auto 的本地兜底再降级为召回序（见 retrieval/local_reranker.py）

    # ---- 多轮对话（分层记忆装配参数）----
    CHAT_RECENT_TURNS: int = 2  # 短窗轮数：最近 N 轮原文无条件进提示词
    CHAT_RECALL_TOP_K: int = 4  # 更早历史的语义召回条数
    CHAT_CONTEXT_BUDGET_CHARS: int = 6000  # 历史装配的字符预算（从新到旧装，超了即停）

    # ---- 并发防护（批次一：限流 + 超时 + 重试）----
    RATE_LIMIT_ASK_AUTH: int = Field(10, ge=1)         # /api/ask 认证态：每窗口请求次数
    RATE_LIMIT_ASK_ANON: int = Field(5, ge=1)          # /api/ask 匿名态：每窗口请求次数
    RATE_LIMIT_SEARCH: int = Field(30, ge=1)           # /api/search：每窗口请求次数
    RATE_LIMIT_WINDOW_SECONDS: int = Field(60, ge=1)   # 限流窗口（秒）
    RETRY_ATTEMPTS: int = Field(2, ge=1)               # 瞬时故障总尝试次数（含首次；2 = 最多重试 1 次）
    RETRY_BASE_DELAY: float = Field(0.5, ge=0)         # 首次重试等待秒数（指数退避基数）
    LLM_TIMEOUT_SECONDS: int = Field(60, ge=1)         # LLM 单次调用超时（秒；流式 = chunk 间空闲超时）
    EMBED_TIMEOUT_SECONDS: int = Field(15, ge=1)       # 向量化单批次超时（秒）

    # ---- LLM 供应商熔断（批次十九：ADR-015）----
    # 批次十八实测：LLM 段占 ask 端到端 67-75%——供应商故障期每个请求独立重试
    # 最长烧 2×60s，熔断把"供应商不可用"变成全进程共享状态：连续瞬时失败达
    # 阈值即快败（显式降级秒级返回），冷却结束放一次探测。嵌入/精排不进闸
    # （嵌入快败显式 503、精排有本地兜底），扩展触发线见 ADR-015。
    LLM_BREAKER_ENABLED: bool = True                    # 熔断总开关（kill switch：关 = 批次十八前行为，失败只走重试+降级）
    LLM_BREAKER_FAILURE_THRESHOLD: int = Field(5, ge=1) # 连续瞬时失败阈值（按尝试计：打满重试的失败调用计 2）
    LLM_BREAKER_COOLDOWN_SECONDS: int = Field(60, ge=1) # 开启后冷却秒数（结束放探测：成功闭合，失败重开并重新计时）

    # ---- 可观测性（批次二：用量记账 TTL）----
    USAGE_SESSION_TTL_SECONDS: int = Field(604800, ge=1)    # 会话维度计数 TTL（7 天，写入刷新）
    USAGE_KEY_TTL_SECONDS: int = Field(2592000, ge=1)       # 密钥维度计数 TTL（30 天，写入刷新）

    # ---- 注入防线 + 响应缓存（批次四）----
    RESPONSE_CACHE_ENABLED: bool = True     # 响应缓存总开关（生产 kill switch：怀疑缓存投毒即关）
    RESPONSE_CACHE_TTL_SECONDS: int = Field(600, ge=1)  # 响应缓存条目过期（秒；版本失效之外的时间兜底）

    @field_validator("DASHSCOPE_API_KEY", "API_KEY", mode="before")
    @classmethod
    def _strip_secret_whitespace(cls, v):
        """剥离密钥首尾空白——CI Secret/手工粘贴常带行尾换行，
        带换行的 key 放不进 HTTP 头（requests 抛 InvalidHeader）。"""
        return v.strip() if isinstance(v, str) else v

    @field_validator("API_KEY_CLEARANCES", mode="before")
    @classmethod
    def _validate_clearances(cls, v):
        """钥匙档位映射校验：空钥匙拒绝（空串可被匿名利用），档位枚举白名单。"""
        if not isinstance(v, dict):
            return v        # 非 dict 交给 pydantic 的类型解析报错
        for k, level in v.items():
            if not str(k).strip():
                raise ValueError("API_KEY_CLEARANCES 的钥匙不能为空串")
            if level not in CLEARANCE_ORDER:
                raise ValueError(f"档位必须是 {'/'.join(CLEARANCE_ORDER)} 之一，得到 {level!r}")
        return v

    @property
    def ACTIVE_DATABASE_URL(self) -> str:
        """当前生效的连接串：ENV 决定开发库还是测试库。"""
        return self.TEST_DATABASE_URL if self.ENV == "test" else self.DATABASE_URL

    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parent.parent / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


CLEARANCE_ORDER = ("public", "team", "restricted")   # 语料分组档位：低 → 高，高层级包含低层级全部可见范围


def groups_for_clearance(clearance: str | None) -> list[str] | None:
    """档位 → 可见分组前缀白名单（检索 SQL 过滤用；None = 不过滤）。

    层级包含：team 档可见 public+team；restricted 满档 = 全量不过滤（返回
    None）——主钥匙与 MCP 第一方调用向后兼容批次十一前行为（无前缀文档也可见）。
    未知档位按最低档 public 处理——fail-safe：权限判断出错宁可少看不可多看
    （批次十一，ADR-008）。
    """
    if clearance is None or clearance == "restricted":
        return None
    try:
        idx = CLEARANCE_ORDER.index(clearance)
    except ValueError:
        idx = 0
    return list(CLEARANCE_ORDER[: idx + 1])


settings = Settings()
