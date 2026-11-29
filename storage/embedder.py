"""embedding 向量化：调 DashScope text-embedding-v4，文本 → 1024 维向量。

批量规则：DashScope 单次请求最多 25 条文本，超过自动分批。
失败契约：API 异常/状态码非 200/维度不符 → EmbeddingError（带原因）。
可靠性：单批次「调用 + 校验」为重试单元——瞬时失败（超时/限流/5xx）
有限重试（指数退避），确定性失败（Key 缺失/维度不符）不重试；嵌入幂等
（同文本 → 同向量），重试安全。超时经 request_timeout 按次覆盖
（EMBED_TIMEOUT_SECONDS；已核 SDK 源码 base_api.py kwargs.pop("request_timeout")）。
"""
import dashscope
from config.settings import settings
from utils.logger import get_logger
from utils.resilience import call_with_retry

logger = get_logger("storage.embedder")

EMBED_DIM=1024
MODEL="text-embedding-v4"
BATCH_LIMIT=10

class EmbeddingError(Exception):
    """向量化失败的统一异常：Key 缺失/接口失败/维度不符都用它。"""

def _call_embedding(batch:list[str], batch_no:int, total:int, api_key:str)->list[list[float]]:
    """单批次向量化：调用 + 状态码校验 + 维度校验（call_with_retry 的重试单元）。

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

def embed_texts(texts:list[str])->list[list[float]]:
    """批量向量化文本。
    :param texts: 文本列表（每条建议 ≤ 1000 字，超长会被 API 截断）
    :return: 与 texts 等长的向量列表，每个向量是 1024 个浮点数
    :raises EmbeddingError: API Key 缺失 / 请求失败（瞬时失败重试后仍失败）/ 返回维度不符
    """
    if not texts:
        return []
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
