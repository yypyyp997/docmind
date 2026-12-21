"""混合召回（批次六）：向量 + 全文两路召回 → RRF 融合 → 交 rerank 精排。

RRF（Reciprocal Rank Fusion，k=60）是业界默认融合公式（Elasticsearch hybrid
同款）：score(d) = Σ 1/(k + rank_i(d))——只要排名不要分数，免归一化免调参。

降级契约（对标"降级默认放行"）：全文通道异常或查询无有效 token 时退化为纯向量
召回，绝不阻断检索；降级事实由调用方计数（storage.usage.incr_hybrid_degraded）。

融合键 = chunk_id（数据库主键，稳定唯一）；融合结果附 vector_rank / fulltext_rank /
fuse_sources 诊断字段，评估与排障可见哪一路贡献了结果。

merge_contexts（批次八重设计，ADR-005）：补救回路两轮结果的合并原语——批次七的
"跨轮精排分取优"被评估推翻（rerank_score 是查询条件量，跨查询比大小无效，
gs-069 二轮 rank3 金块被一轮高分噪声挤出）；改为后轮优先：补救轮拥有槽位、
原轮回填空位，不再做任何跨轮分数比较。

段级耗时自报（批次十八，ADR-014）：全文通道记 fulltext_ms（向量化与向量 SQL
在 searcher.search 内部自报，召回整体墙钟 recall_ms 由调用方 searcher 记）。
"""
from __future__ import annotations

from utils.timing import segment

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
    """两轮检索结果合并（纯函数，批次八：后轮优先）。

    批次八诊断（ADR-005）：rerank_score 是查询条件量——跨查询比大小无效
    （同一查询池里金块在场最低 0.153 / 缺席最高 0.665；gs-069 二轮 rank3 的
    金块被一轮高分噪声按"分数取优"挤出）。合并策略改为：
    - 后轮优先：补救轮的结果拥有槽位（一轮已被判弱才触发改写——信任方向一致；
      "取优合并"建立在分数可比的错误前提上）
    - 前轮回填：后轮不足 top_k 时按前轮顺序补空位（改写失败保留原查询时，结果不丢）
    - 去重键 = chunk_id（数据库主键）；缺失时回退 content 文本
      （测试夹具/降级路径的兼容形态）；共享 chunk 保留后轮条目
      （分数与最终查询对应，后续 grade 快速通道看到的是补救轮的分数）
    分数语义：合并集内的 rerank_score 混有两轮查询的打分——只作 grade 快速通道
    的带宽信号与存档观测，不再做跨轮比较（仲裁负责真正的质量判定）。
    """
    def _key(r: dict) -> str:
        cid = r.get("chunk_id")
        return f"id:{cid}" if cid is not None else f"c:{r.get('content')!r}"

    merged: dict[str, dict] = {}
    order: list[str] = []
    for results in (second, first):          # 后轮拥有槽位，前轮回填空位
        for r in results:
            k = _key(r)
            if k not in merged:
                merged[k] = r
                order.append(k)
    return [merged[k] for k in order[:top_k]]


def hybrid_recall(
    query: str,
    *,
    query_vector: list[float] | None = None,
    vector_k: int = 20,
    fulltext_k: int = 10,
    fuse_k: int = 20,
    doc_name: str | None = None,
    allowed_groups: list[str] | None = None,
) -> tuple[list[dict], bool]:
    """混合召回：返回 (召回结果, 是否降级)。

    - 全文通道（导入/分词/SQL 任一环节故障）→ 降级纯向量（degraded=True，调用方计数）
    - 查询无有效 token（全停用词/单字符）→ 全文静默跳过（degraded=False，
      单路 RRF = 原序——不是降级，是查询对全文通道天然无需求）
    - 两路都召回的 chunk 按 chunk_id 合并字段（向量 dict 优先保留 distance，
      补 fulltext_score），融合池取前 fuse_k 交精排
    - 分组权限（批次十一）：allowed_groups 同源传给向量与全文两条通道，
      SQL 层收窄；None = 不过滤（现行为）
    """
    from retrieval.searcher import search

    vec_results = search(
        query, top_k=vector_k, doc_name=doc_name, query_vector=query_vector,
        allowed_groups=allowed_groups,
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
        with segment("fulltext_ms"):
            ft_results = fulltext_search(tokens, k=fulltext_k, doc_name=doc_name,
                                          allowed_groups=allowed_groups)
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
