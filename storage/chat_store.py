"""会话存储。

记录会话归属和对话消息，并按最近窗口、语义召回和字符预算装配历史。
读写失败时返回空值或 False，不影响当前问答。
"""
from config.settings import settings
from storage.db import get_connection
from storage.embedder import embed_texts, EmbeddingError
from utils.logger import get_logger

logger = get_logger("storage.chat_store")

_ANSWER_EMBED_MAX_CHARS = 2000    # 回答向量化的截断上限
_CONTENT_MAX_CHARS = 2000         # 消息正文的入库截断上限

def new_session_id() -> str:
    """生成会话 ID（服务端生成，客户端回传即可续会话）。"""
    import uuid
    return uuid.uuid4().hex

def bind_session_owner(session_id: str, owner: str) -> bool:
    """登记会话归属（ADR-009）：新会话创建时调用。

    幂等不覆盖：ON CONFLICT DO NOTHING——续会话重复登记是无害 no-op，
    已有归属永不被后来者改写（改写即越权）。
    失败返回 False 不抛异常（记忆层降级契约延续）：归属行缺失 → 该会话
    后续续会话会被 fail-closed 拒绝（一次性会话），当前问答主链路不受影响。
    """
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """INSERT INTO chat_sessions (session_id, owner)
                       VALUES (%s, %s)
                       ON CONFLICT (session_id) DO NOTHING""",
                    (session_id, owner),
                )
        return True
    except Exception as e:
        logger.warning("会话归属登记失败: %s", e)
        return False

def get_session_owner(session_id: str) -> str | None:
    """查会话归属：存在 → owner；查无此行（含存储失败）→ None。

    None 一律按拒绝处理（fail-closed：宁可拒服务不可越权）——调用方
    api 层对 None 与不匹配同样返回 404，不区分"不存在"与"无权"。"""
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT owner FROM chat_sessions WHERE session_id = %s",
                    (session_id,),
                )
                row = cur.fetchone()
        return row[0] if row else None
    except Exception as e:
        logger.warning("会话归属查询失败: %s", e)
        return None

def save_exchange(session_id: str, question: str, answer: str,
                  query_vector: list[float] | None) -> bool:
    """持久化一轮对话（user 行 + assistant 行，同一事务）。

    向量策略：
    - user 行的 embedding 直接复用检索已算好的问题向量（None → 存 NULL，不可召回）
    - assistant 行入库时单独向量化；向量化失败 → 存 NULL（内容不丢，仅不可召回）
    持久化失败返回 False、不抛异常——会话记忆缺失不炸问答主链路。
    """
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """INSERT INTO chat_messages (session_id, role, content, embedding)
                       VALUES (%s, 'user', %s, %s::vector)""",
                    (session_id, question[:_CONTENT_MAX_CHARS],
                     str(query_vector) if query_vector is not None else None),
                )
                answer_vec = None
                try:
                    answer_vec = embed_texts([answer[:_ANSWER_EMBED_MAX_CHARS]])[0]
                except EmbeddingError:
                    logger.warning("回答向量化失败，该轮 assistant 消息不可语义召回")
                cur.execute(
                    """INSERT INTO chat_messages (session_id, role, content, embedding)
                       VALUES (%s, 'assistant', %s, %s::vector)""",
                    (session_id, (answer or "（本轮生成失败）")[:_CONTENT_MAX_CHARS],
                     str(answer_vec) if answer_vec is not None else None),
                )
        return True
    except Exception as e:
        logger.warning("会话历史持久化失败: %s", e)
        return False

def get_recent(session_id: str, limit: int) -> list[dict]:
    """最近的 limit 条消息（新→旧返回）。读取失败静默降级为空（不炸主链路）。"""
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """SELECT id, role, content, created_at
                       FROM chat_messages
                       WHERE session_id = %s
                       ORDER BY created_at DESC, id DESC
                       LIMIT %s""",
                    (session_id, limit),
                )
                rows = cur.fetchall()
    except Exception as e:
        logger.warning("会话历史读取失败: %s", e)
        return []
    return [{"id": r[0], "role": r[1], "content": r[2], "created_at": r[3]} for r in rows]

def recall_messages(session_id: str, query_vector: list[float],
                    exclude_ids: list[int], top_k: int) -> list[dict]:
    """语义召回：本会话内、排除短窗后的消息中，与当前问题向量最近的 top_k 条。"""
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """SELECT id, role, content, created_at
                       FROM chat_messages
                       WHERE session_id = %s
                         AND embedding IS NOT NULL
                         AND id != ALL(%s)
                       ORDER BY embedding <=> %s::vector
                       LIMIT %s""",
                    (session_id, exclude_ids, str(query_vector), top_k),
                )
                rows = cur.fetchall()
    except Exception as e:
        logger.warning("会话历史召回失败: %s", e)
        return []
    return [{"id": r[0], "role": r[1], "content": r[2], "created_at": r[3]} for r in rows]

def assemble_history(session_id: str, query_vector: list[float] | None) -> list[dict]:
    """分层装配：短窗 + 语义召回 + 字符预算，按时间升序返回 [{"role","content"}]。

    graph 层只管渲染（_format_history），不关心装配细节——分层解耦。
    """
    recent = get_recent(session_id, limit=settings.CHAT_RECENT_TURNS * 2)
    exclude_ids = [m["id"] for m in recent]
    recalled = []
    if query_vector is not None:
        recalled = recall_messages(session_id, query_vector, exclude_ids,
                                   settings.CHAT_RECALL_TOP_K)

    seen = set(exclude_ids)
    merged = list(recent)
    for m in recalled:
        if m["id"] not in seen:
            merged.append(m)
            seen.add(m["id"])
    merged.sort(key=lambda m: (m["created_at"], m["id"]))   # 时间升序

    budget = settings.CHAT_CONTEXT_BUDGET_CHARS
    picked: list[dict] = []
    used = 0
    for m in reversed(merged):               # 从新到旧装，至少保一条
        cost = len(m["content"])
        if picked and used + cost > budget:
            break
        picked.append(m)
        used += cost
    picked.reverse()
    return [{"role": m["role"], "content": m["content"]} for m in picked]
