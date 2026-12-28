"""embedding 向量化供应商层（批次二十五，ADR-020）：统一接口 + 分别实现 + 工厂。

三层结构（策略模式 + 简单工厂），入口契约不变（searcher / api / ingest_docs /
评估 harness 全部调用点零改动）：
- 统一接口 = EmbeddingProvider（抽象基类）：embed(texts) → 等长 1024 维向量列表，
  失败抛 EmbeddingError——这就是嵌入通道的全部契约。
- 分别实现：
    DashScopeEmbedding  cloud 实现——DashScope text-embedding-v4（批次二实现
                        搬进类，批量/重试/校验语义逐条不变）
    LocalEmbedding      local 实现——sentence-transformers 本地模型（默认
                        BAAI/bge-large-zh-v1.5，1024 维与云通道对齐，
                        vector(1024) 列两通道通用），输出归一化（bge 系检索
                        用法标准姿势；余弦距离 <=> 对归一化不敏感，排序语义一致）
- 工厂 = get_embedding_provider()：按 settings.EMBED_PROVIDER 返回实现实例
  （进程内单例缓存——local 实例持有 GB 级模型权重，必须单例；cloud 无状态
  同样缓存，口径统一）。业务层只 import embed_texts 门面，不知道供应商是谁；
  新增供应商 = 加一个实现类 + 注册一行，业务层零改动。

⚠️ 空间警告：两个实现的模型即使同为 1024 维，向量语义空间也互不可比——
切 EMBED_PROVIDER 后必须全量重嵌入（scripts/ingest_docs.py --rebuild --yes）。
库中每行 documents.embed_provider 记录向量来源，查询侧对账 fail-fast
（document_store.embed_space_ok / searcher 开头），不静默混用。

cloud 实现契约（批次二原样）：
- 批量规则：DashScope 单次请求最多 10 条文本，超过自动分批。
- 失败契约：API 异常/状态码非 200/维度不符 → EmbeddingError（带原因）。
- 可靠性：单批次「调用 + 校验」为重试单元——瞬时失败（超时/限流/5xx）
  有限重试（指数退避），确定性失败（Key 缺失/维度不符）不重试；嵌入幂等
  （同文本 → 同向量），重试安全。超时经 request_timeout 按次覆盖
  （EMBED_TIMEOUT_SECONDS；已核 SDK 源码 base_api.py kwargs.pop("request_timeout")）。
  测试替换约定：patch storage.embedder.dashscope 或模块级 _call_embedding，
  实现运行时查找同名——与既有测试惯例一致。

local 实现契约（批次二十五）：
- 依赖边界：lazy import——不装依赖的机器导入本模块不报错，调用到才报带安装
  指引的错误（与 retrieval/local_reranker 同惯例）；模型进程内单例
  （GB 级权重只加载一次），device 自动选 CUDA（5060 Ti）否则 CPU。
- 维度校验同云实现：模型输出非 1024 维 = 确定性失败（配错模型立刻暴露）。
"""
from abc import ABC, abstractmethod

import dashscope
from config.settings import settings
from utils.logger import get_logger
from utils.resilience import call_with_retry

logger = get_logger("storage.embedder")

EMBED_DIM=1024
MODEL="text-embedding-v4"
BATCH_LIMIT=10

_local_model = None   # 本地嵌入模型进程内单例（None = 未加载）

class EmbeddingError(Exception):
    """向量化失败的统一异常：Key 缺失/接口失败/维度不符/依赖缺失都用它。"""

# ---- 统一接口 ----

class EmbeddingProvider(ABC):
    """嵌入供应商统一接口（抽象基类）。业务层经 embed_texts 门面间接使用它，
    不直接接触任何实现类——供应商形态（SDK / HTTP / 本地权重）对业务不可见。"""

    provider_id: str = ""    # 空间戳标识（cloud/local），写进 documents.embed_provider

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """批量向量化：与 texts 等长的 1024 维向量列表；失败抛 EmbeddingError。"""

# ---- cloud 实现 ----

def _call_embedding(batch:list[str], batch_no:int, total:int, api_key:str)->list[list[float]]:
    """cloud 单批次向量化：调用 + 状态码校验 + 维度校验（call_with_retry 的重试单元）。

    维度不符是确定性失败（is_transient_failure 判 False）→ 不重试直接抛。
    """
    resp=dashscope.TextEmbedding.call(
        model=MODEL,
        input=batch,
        dimension=EMBED_DIM,
        api_key=api_key,
        request_timeout=settings.EMBED_TIMEOUT_SECONDS,
    )
    if resp.status_code!=200:
        raise EmbeddingError(
            f"向量化失败(批次{batch_no}/{total}):"
            f"code={resp.code} message={resp.message}"
        )
    items=sorted(resp.output["embeddings"],key=lambda e:e["text_index"])
    batch_vectors=[item["embedding"] for item in items]
    for v in batch_vectors:
        if len(v)!=EMBED_DIM:
            raise EmbeddingError(
                f"返回的向量维度异常:期望{EMBED_DIM}维,实际{len(v)}维"
            )
    return batch_vectors

class DashScopeEmbedding(EmbeddingProvider):
    """cloud 实现：DashScope text-embedding-v4（批次二实现原样搬进类，语义零变化）。"""

    provider_id = "cloud"

    def embed(self, texts:list[str])->list[list[float]]:
        api_key = settings.DASHSCOPE_API_KEY.get_secret_value()
        if not api_key:
            raise EmbeddingError("DASHSCOPE_API_KEY 未设置（.env / settings），无法向量化")
        batches=[texts[i:i+BATCH_LIMIT] for i in range(0,len(texts),BATCH_LIMIT)]
        vectors:list[list[float]]=[]
        for batch_no,batch in enumerate(batches,start=1):
            # lambda 默认参数绑定：捕获当轮 batch/batch_no（避开循环变量晚绑定）
            batch_vectors=call_with_retry(
                lambda b=batch, bn=batch_no: _call_embedding(b, bn, len(batches), api_key),
                on_retry=lambda attempt, exc, bn=batch_no: logger.warning(
                    "嵌入批次 %s 瞬时失败，第 %s 次重试: %s", bn, attempt, exc),
            )
            vectors.extend(batch_vectors)
        if len(vectors)!=len(texts):
            raise EmbeddingError(
                f"向量数量与输入不一致: 传入{len(texts)}条，返回{len(vectors)}条"
            )
        return vectors

# ---- local 实现 ----

def _get_local_model():
    """加载/复用本地嵌入模型（单例）。依赖缺失 → EmbeddingError 带安装指引。"""
    global _local_model
    if _local_model is None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise EmbeddingError(
                "sentence-transformers 未安装（可选依赖）："
                "pip install sentence-transformers torch 后可用本地嵌入"
                "（GPU 加速需 CUDA 版 torch，安装命令见 ADR-020/runbook）"
            ) from e
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("加载本地嵌入模型 %s（device=%s）",
                    settings.EMBED_LOCAL_MODEL, device)
        _local_model = SentenceTransformer(settings.EMBED_LOCAL_MODEL, device=device)
    return _local_model

class LocalEmbedding(EmbeddingProvider):
    """local 实现：sentence-transformers 加载本地模型，输出归一化 + 维度校验。"""

    provider_id = "local"

    def embed(self, texts: list[str]) -> list[list[float]]:
        model = _get_local_model()
        vectors = model.encode(texts, normalize_embeddings=True,
                               batch_size=32, show_progress_bar=False).tolist()
        for v in vectors:
            if len(v) != EMBED_DIM:
                raise EmbeddingError(
                    f"本地模型 {settings.EMBED_LOCAL_MODEL} 输出 {len(v)} 维 ≠ {EMBED_DIM}"
                    f"——与 vector({EMBED_DIM}) 列不兼容：换 1024 维模型（如"
                    f"BAAI/bge-large-zh-v1.5 / BAAI/bge-m3）或改表结构重入库")
        return vectors

# ---- 工厂：供应商选择唯一收口 ----

_PROVIDERS: dict[str, type[EmbeddingProvider]] = {
    "cloud": DashScopeEmbedding,
    "local": LocalEmbedding,
}
"""供应商注册表：新增供应商 = 加一个实现类 + 这里一行（业务层零改动）。"""

_instances: dict[str, EmbeddingProvider] = {}

def get_embedding_provider() -> EmbeddingProvider:
    """嵌入供应商工厂：按 settings.EMBED_PROVIDER 返回实现实例（进程内单例缓存）。

    local 实例持有 GB 级模型权重，进程内必须单例；cloud 无状态同样缓存——
    口径统一，调用方零感知。未知供应商 fail-fast（配置错误立刻暴露）。
    """
    name = settings.EMBED_PROVIDER
    if name not in _PROVIDERS:
        raise EmbeddingError(
            f"未知的嵌入供应商: {name!r}（可选 {'/'.join(_PROVIDERS)}）")
    if name not in _instances:
        _instances[name] = _PROVIDERS[name]()
    return _instances[name]

def embed_texts(texts:list[str])->list[list[float]]:
    """批量向量化文本（统一入口门面，全仓调用点契约不变）。

    :param texts: 文本列表（cloud 通道每条建议 ≤ 1000 字，超长会被 API 截断）
    :return: 与 texts 等长的向量列表，每个向量是 1024 个浮点数
    :raises EmbeddingError: 依赖/Key 缺失 / 请求失败（瞬时失败重试后仍失败）/
                            维度不符 / 库内向量空间失配（见 searcher 对账）
    """
    if not texts:
        return []
    return get_embedding_provider().embed(texts)
