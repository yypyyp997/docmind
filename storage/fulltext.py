"""全文检索通道（批次六）：jieba 应用层分词 → PG tsvector('simple') + GIN。

为什么分词在应用层：云托管 PG（RDS 类）装不了 zhparser/pg_jieba 等第三方中文
分词扩展，应用层分词 + tsvector('simple') 是该约束下的企业标准方案——PG 只负责
存储与 GIN 索引，分词质量由应用层控制（jieba 词典后续可加领域词）。

查询与入库共用同一个 tokenize——两侧词表一致性是全文召回正确性的前提。
"""
from __future__ import annotations

import jieba

from storage.db import get_connection

# 查询侧停用词：最小高频虚词集（高精度优先，宁可少滤不可误滤实词）；
# 单字符（的了是在…）已被长度过滤拦下。索引侧不做停用词过滤——
# ts_rank 对高频虚词区分度低，过滤收益主要在查询侧防垃圾召回。
STOPWORDS = frozenset({
    "怎么", "怎样", "什么", "为什么", "这个", "那个", "哪些", "哪个",
    "可以", "应该", "需要", "还是", "的话", "以及", "并且", "是不是",
})

MAX_QUERY_TOKENS = 8  # 查询 token 截断：防超长查询拖垮 tsquery 与召回质量


def tokenize(text: str) -> list[str]:
    """jieba 搜索引擎模式分词，过滤单字符与停用词。

    单字符过滤：中文实词绝大多数 >= 2 字，单字符几乎全是虚词/标点残留；
    已知取舍：牺牲单字中文词的命中（英文缩写 RAG/MCP 等长度 >= 2 不受影响）。
    """
    if not text or not text.strip():
        return []
    return [
        t
        for t in (s.strip() for s in jieba.cut_for_search(text))
        if len(t) >= 2 and t not in STOPWORDS
    ]


def to_tsvector_text(content: str) -> str:
    """入库侧：content → 分词拼接文本（PG 侧 to_tsvector('simple', ...) 按空格切）。"""
    return " ".join(tokenize(content))


def fulltext_search(
    tokens: list[str], k: int = 10, doc_name: str | None = None,
    allowed_groups: list[str] | None = None,
) -> list[dict]:
    """全文通道：tsv @@ (token1 || token2 || ...) 任一命中，ts_rank 降序取 top k。

    OR 语义（召回优先：任一词命中即候选，多词命中被 ts_rank 自然排前）；
    token 经 plainto_tsquery 安全 lexize——特殊字符无注入/语法风险。
    :param tokens: tokenize 产物（原样透传即可，函数内截断与清洗）
    :param doc_name: 可选，按文档过滤（与向量通道同款 metadata filter）
    :param allowed_groups: 可选，可见分组前缀白名单（批次十一 ACL；与向量通道
                           同源执行——None = 不过滤，空列表 = 什么都不可见）
    :return: 与 search() 同构的字典列表（chunk_id/heading_path/content/page/
             doc_name + fulltext_score），按相关性降序
    :raises psycopg.Error: SQL 失败（调用方按降级契约处理，不在此吞异常）
    """
    tokens = [t for t in tokens if t][:MAX_QUERY_TOKENS]
    if not tokens:
        return []
    or_expr = " || ".join(["plainto_tsquery('simple', %s)"] * len(tokens))
    where = f"WHERE c.tsv @@ ({or_expr})"
    params: list = list(tokens) + list(tokens)
    if doc_name:
        where += " AND d.doc_name = %s"
        params.append(doc_name)
    if allowed_groups is not None:
        # ACL（批次十一）：与向量通道同源的 SQL 层白名单收窄
        where += " AND split_part(d.doc_name, '/', 1) = ANY(%s)"
        params.append(list(allowed_groups))
    sql = f"""
        SELECT c.id, c.heading_path, c.content, c.page, d.doc_name,
               ts_rank(c.tsv, ({or_expr})) AS score
        FROM chunks c JOIN documents d ON c.doc_id = d.id
        {where}
        ORDER BY score DESC
        LIMIT %s
    """
    params.append(k)
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
    return [
        {
            "chunk_id": r[0],
            "heading_path": r[1],
            "content": r[2],
            "page": r[3],
            "doc_name": r[4],
            "fulltext_score": float(r[5]),
        }
        for r in rows
    ]
