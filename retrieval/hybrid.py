"""混合召回（批次六）：向量 + 全文两路召回 → RRF 融合 → 交 rerank 精排。

RRF（Reciprocal Rank Fusion，k=60）是业界默认融合公式（Elasticsearch hybrid
同款）：score(d) = Σ 1/(k + rank_i(d))——只要排名不要分数，免归一化免调参。

降级契约（对标"降级默认放行"）：全文通道异常或查询无有效 token 时退化为纯向量
召回，绝不阻断检索；降级事实由调用方计数（storage.usage.incr_hybrid_degraded）。

融合键 = chunk_id（数据库主键，稳定唯一）；融合结果附 vector_rank / fulltext_rank /
fuse_sources 诊断字段，评估与排障可见哪一路贡献了结果。

merge_contexts（批次七）：多轮检索结果的合并原语——补救回路两轮都各自精排过，
合并即取两轮中的较优者，不再额外调 rerank。
"""
from __future__ import annotations

RRF_K = 60  # RRF 平滑常数：业界默认；k 越大，单通道内排名差异对融合分影响越平缓


def rrf_fuse(rankings: list[list[str]], k: int = RRF_K) -> list[str]:
    """多路排名 → RRF 融合序（纯函数，无 IO——可测性是第一设计约束）。

    :param rankings: 每路一个候选键列表（相关度降序，键在单路内唯一）
    :param k: RRF 平滑常数
    :return: 融合后的候选键序列（按融合分数降序；两路都召回的候选天然靠前）
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking, 1):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


def merge_contexts(first: list[dict], second: list[dict], top_k: int) -> list[dict]:
    """两轮检索结果合并（纯函数）：按 chunk 去重、rerank_score 取优、截断 top_k。

    批次七补救回路用：第一轮（弱检索）与改写后的第二轮结果合并——最终上下文
    尺寸不变（top_k），构成 = 两轮中的较优者。
    - 去重键 = chunk_id（批次六起的数据库主键）；缺失时回退 content 文本
      （测试夹具/降级路径的兼容形态）
    - 分数缺失（精排降级路径无 rerank_score）按最低分处理：有分数者优先；
      同分保持先见顺序（第一轮结果在前——sorted 稳定性）
    """
    best: dict[str, dict] = {}
    for results in (first, second):
        for r in results:
            cid = r.get("chunk_id")
            key = f"id:{cid}" if cid is not None else f"c:{r.get('content')!r}"
            score = r.get("rerank_score")
            score = float(score) if isinstance(score, (int, float)) else -1.0
            if key not in best or score > best[key]["_score"]:
                best[key] = {**r, "_score": score}
    ordered = sorted(best.values(), key=lambda d: d["_score"], reverse=True)
    return [{k: v for k, v in d.items() if k != "_score"} for d in ordered[:top_k]]


def hybrid_recall(
    query: str,
    *,
    query_vector: list[float] | None = None,
    vector_k: int = 20,
    fulltext_k: int = 10,
    fuse_k: int = 20,
    doc_name: str | None = None,
) -> tuple[list[dict], bool]:
    """混合召回：返回 (召回结果, 是否降级)。

    - 全文通道（导入/分词/SQL 任一环节故障）→ 降级纯向量（degraded=True，调用方计数）
    - 查询无有效 token（全停用词/单字符）→ 全文静默跳过（degraded=False，
      单路 RRF = 原序——不是降级，是查询对全文通道天然无需求）
    - 两路都召回的 chunk 按 chunk_id 合并字段（向量 dict 优先保留 distance，
      补 fulltext_score），融合池取前 fuse_k 交精排
    """
    from retrieval.searcher import search

    vec_results = search(
        query, top_k=vector_k, doc_name=doc_name, query_vector=query_vector
    )
    # 全文通道整段纳入降级契约（导入 + 分词 + SQL）：分词库缺失/故障与 SQL
    # 故障同属"全文通道失联"——降级纯向量 + hybrid_degraded 计数可观测，
    # 绝不 500 用户请求（对标"限流降级=放行"的故障方向约定）
    try:
        from storage.fulltext import fulltext_search, tokenize
        tokens = tokenize(query)
        if not tokens:
            for r in vec_results:
                r["fuse_sources"] = "v"
            return vec_results, False      # 查询对全文通道天然无需求，不算降级
        ft_results = fulltext_search(tokens, k=fulltext_k, doc_name=doc_name)
    except Exception:
        for r in vec_results:
            r["fuse_sources"] = "v"
        return vec_results, True

    vec_rank = {r["chunk_id"]: i for i, r in enumerate(vec_results, 1)}
    ft_rank = {r["chunk_id"]: i for i, r in enumerate(ft_results, 1)}
    fused = rrf_fuse([list(vec_rank), list(ft_rank)])[:fuse_k]

    pool: dict[str, dict] = {r["chunk_id"]: dict(r) for r in ft_results}
    for r in vec_results:
        pool[r["chunk_id"]] = {**pool.get(r["chunk_id"], {}), **r}

    out: list[dict] = []
    for cid in fused:
        r = dict(pool[cid])
        v, f = vec_rank.get(cid), ft_rank.get(cid)
        r["vector_rank"] = v
        r["fulltext_rank"] = f
        r["fuse_sources"] = ("v" if v else "") + ("f" if f else "")
        out.append(r)
    return out, False
