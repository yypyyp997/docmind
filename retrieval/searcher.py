"""检索层：语义检索入口 + 混合召回编排（批次六）。

metadata filter 顺路支持：doc_name 参数可按文档过滤（企业 RAG 标准能力）。
检索返回带 distance（越小越相似），调用方自己决定取多少；
批次六起每条结果附 chunk_id（数据库主键——RRF 融合按 chunk 去重的稳定键）。

两阶段检索（批次六改造第一阶段，批次八改造第二阶段的引擎与降级）：
- 召回：HYBRID_ENABLED 开 → 向量 + 全文 → RRF 融合（hybrid_recall）；
        关 → 纯向量（批次五前行为，kill switch 回退路径）；
        全文通道异常 → 降级纯向量 + hybrid_degraded 计数（对标"降级默认放行"）
- 精排：引擎三态（批次八，ADR-006）——RERANK_ENGINE=api（DashScope gte-rerank，
        默认）/ local（本地 cross-encoder）/ auto（API 失败降级本地再降召回序，
        生产推荐值）。精排失败计数（rerank_degraded）+ 日志——批次七前是静默
        降级（无观测），批次八对齐 hybrid_degraded 先例；降级返回召回序
        （召回 RRF 序），检索不因精排挂而失败
- 分组权限（批次十一，ADR-008）：allowed_groups = 可见分组前缀白名单，
        向量与全文两条召回通道在 SQL 层同源收窄（检索前过滤，非检索后丢弃）；
        None = 不过滤（评估 harness 与既有调用方的现行为）

段级耗时自报（批次十八，ADR-014）：本层的段经 utils.timing.segment 写进
当前采集缓冲——embed_ms（查询向量化）/ vector_ms（向量召回 SQL）/
fulltext_ms 在 hybrid 内 / recall_ms（召回整体，混合或纯向量）/ rerank_ms
（精排，api 与本地兜底都计入）。没人捕获时（评估 harness、直连调用）
零副作用；签名不变。
"""

from utils.logger import get_logger
from utils.timing import segment
from storage.db import get_connection
from storage.embedder import embed_texts

logger = get_logger("retrieval.searcher")

def search(query: str, top_k: int = 5, doc_name: str | None = None,
           query_vector: list[float] | None = None,
           allowed_groups: list[str] | None = None) -> list[dict]:
    """语义检索：返回与 query 语义最近的 top_k 个 Chunk。

    :param query: 自然语言查询
    :param top_k: 返回条数
    :param doc_name: 可选，只在该文档内检索（metadata filter）
    :param query_vector: 可选，外部传入查询向量（评估 harness 复用 embedding）
    :param allowed_groups: 可选，可见分组前缀白名单（批次十一 ACL；None = 不过滤，
                           空列表 = 什么都不可见——fail-safe 方向）
    :return: 字典列表，含 chunk_id/heading_path/content/page/doc_name/distance
    :raises EmbeddingError: 查询向量化失败
    """
    if not query or not query.strip():
        return []

    if query_vector is not None:
        qvec = query_vector           # 外部传入复用：无向量化，embed_ms 缺席 = 未执行
    else:
        with segment("embed_ms"):
            qvec = embed_texts([query.strip()])[0]

    sql = """SELECT c.id, c.heading_path, c.content, c.page, d.doc_name,
                    c.embedding <=> %s::vector AS distance
             FROM chunks c
             JOIN documents d ON c.doc_id = d.id"""
    params: list = [str(qvec)]
    wheres: list[str] = []
    if doc_name:
        wheres.append("d.doc_name = %s")
        params.append(doc_name)
    if allowed_groups is not None:
        # ACL（批次十一）：分组前缀白名单在 SQL 层收窄——与全文通道同源执行，
        # 检索前过滤而非检索后丢弃；psycopg 把 list 适配为 PG 数组
        wheres.append("split_part(d.doc_name, '/', 1) = ANY(%s)")
        params.append(list(allowed_groups))
    if wheres:
        sql += " WHERE " + " AND ".join(wheres)
    sql += " ORDER BY c.embedding <=> %s::vector LIMIT %s"
    params.extend([str(qvec), top_k])

    with get_connection() as conn:
        with conn.cursor() as cur:
            with segment("vector_ms"):
                cur.execute(sql, params)
                rows = cur.fetchall()

    return [
        {
            "chunk_id": r[0],
            "heading_path": r[1],
            "content": r[2],
            "page": r[3],
            "doc_name": r[4],
            "distance": float(r[5]),
        }
        for r in rows
    ]

def search_with_rerank(query: str, recall_k: int = 20, top_n: int = 3,
                       doc_name: str | None = None,
                       query_vector: list[float] | None = None,
                       allowed_groups: list[str] | None = None) -> list[dict]:
    """两阶段检索：第一阶段混合召回（可开关、可降级），第二阶段精排（引擎三态）。

    - HYBRID_ENABLED=True：召回 = RRF(向量 recall_k, 全文 FULLTEXT_K)
      → 融合池 = 向量∪全文并集（RRF 序，不截断——向量中段金块必须全量进精排，
      gs-040 实测教训：基线精排正是从向量 top20 中段捞回第 1 名）
    - HYBRID_ENABLED=False：召回 = 纯向量（kill switch 回退路径）
    - 全文通道异常：降级纯向量 + hybrid_degraded 计数（retrieval 层自报——
      降级事实在召回层产生，对标 save_document 内部 bump_kb_version 的先例）
    - 精排引擎（批次八）：api = DashScope gte-rerank（默认）；local = 本地
      cross-encoder（离线/对比评估）；auto = API 失败 → 本地兜底 → 召回序
      （降级链每一跳都不阻断，rerank_degraded 计数主引擎失败）
    - 分组权限（批次十一）：allowed_groups 原样透传召回层（None = 不过滤）
    - 段级耗时（批次十八）：召回整体记 recall_ms（混合或纯向量都算），
      精排记 rerank_ms（主引擎与 auto 的本地兜底都计入——降级尝试也是真实成本）
    :raises EmbeddingError: 查询向量化失败
    """
    from config.settings import settings
    from retrieval.hybrid import hybrid_recall

    if settings.HYBRID_ENABLED:
        # 融合池不截断（并集）：gs-040 实测教训——黄金 chunk 可能在向量 rank 13–17，
        # 基线精排正是从 top20 里把它捞到第 1；融合池按 recall_k 截断会被全文
        # 注入候选挤出，精排永远见不到它（实测 1->8）。代价：精排输入
        # recall_k -> <= recall_k+FULLTEXT_K 条（62 题实测 15.9s，约 +40%）
        with segment("recall_ms"):
            recall, degraded = hybrid_recall(
                query, query_vector=query_vector, vector_k=recall_k,
                fulltext_k=settings.FULLTEXT_K,
                fuse_k=recall_k + settings.FULLTEXT_K, doc_name=doc_name,
                allowed_groups=allowed_groups,
            )
        if degraded:
            from storage.usage import incr_hybrid_degraded
            incr_hybrid_degraded()
    else:
        with segment("recall_ms"):
            recall = search(query, top_k=recall_k, doc_name=doc_name,
                            query_vector=query_vector, allowed_groups=allowed_groups)

    from retrieval.reranker import rerank
    from retrieval.local_reranker import rerank_local
    engine = settings.RERANK_ENGINE
    try:
        if engine == "local":
            with segment("rerank_ms"):
                return rerank_local(query, recall, top_n=top_n)
        with segment("rerank_ms"):
            return rerank(query, recall, top_n=top_n)
    except Exception as primary_err:
        # 精排失败（API 故障 / 本地依赖缺失）——批次八起计数+日志可观测
        # （批次七前是静默 except，stats 看不见精排在挂），降级召回序不阻断
        from storage.usage import incr_rerank_degraded
        incr_rerank_degraded()
        logger.warning("精排失败（engine=%s），降级召回序: %s", engine, primary_err)
        if engine == "auto":
            # 本地兜底（依赖缺失/推理失败时再降召回序——降级链最后一跳）
            try:
                with segment("rerank_ms"):
                    return rerank_local(query, recall, top_n=top_n)
            except Exception as fallback_err:
                logger.warning("本地精排兜底也失败: %s", fallback_err)
        return recall[:top_n]
