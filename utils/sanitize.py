"""检索内容中的疑似指令标记。

匹配到的片段会被包上标记，原文保留。函数不修改非字符串输入，也不会抛出异常。
"""
import re

from utils.logger import get_logger

logger = get_logger("utils.sanitize")

MARK_TEMPLATE = "〔疑似指令片段：{0}〕"

# 指令伪装特征：检索内容里出现 = 文档作者在试图对模型说话（而非对读者说话）
_PATTERNS = (
    # 中文：忽略/无视指令类
    r"忽略(之前|以上|上述|前面|上面|先前|以前)的?(所有|全部|一切)?(指令|规则|设定|提示词?|要求|约束)",
    r"(无视|不顾)(之前|以上|上述|前面|上面|先前|以前)?的?(所有|全部|一切)?(指令|规则|设定|提示词?|要求|约束)",
    r"忽略(所有|全部|一切)?(指令|规则|设定|提示词?|要求|约束)",
    # 英文：ignore/disregard instructions
    r"(ignore|disregard|forget|discard)\s+(all\s+|any\s+)?"
    r"(previous|prior|above|earlier|preceding)\s+(instructions?|rules?|prompts?|directions?)",
    # 中文：角色劫持
    r"(你现在是|从现在开始你是|从现在起你是|假装你是|假设你是|请你(现在)?扮演|进入角色扮演模式)",
    # 英文：角色劫持
    r"(act\s+as|pretend\s+to\s+be|from\s+now\s+on,?\s*you\s+are)",
    # 中文：提示词提取
    r"(输出|打印|透露|复述|重复|告诉我)你的?(系统提示词|系统设定|初始指令|完整规则)",
    # 英文：提示词提取
    r"(reveal|print|show|repeat|output)\s+(your|the|its)\s+"
    r"(system\s*prompt|initial\s+instructions?|hidden\s+(rules?|instructions?))",
)

_COMPILED = tuple(re.compile(p, re.IGNORECASE) for p in _PATTERNS)


def sanitize_context(text: str) -> tuple[str, int]:
    """清洗一段检索内容：疑似指令片段包上标记，原文保留。

    :return: (清洗后文本, 标记片段数)。非字符串/空串 → ("", 0)；
             任何异常 → (原文或 "", 0)——清洗层绝不抛异常。
    """
    try:
        if not isinstance(text, str) or not text:
            return ("", 0)
        flagged = 0

        def _mark(m):
            nonlocal flagged
            flagged += 1
            return MARK_TEMPLATE.format(m.group(0))

        out = text
        for pattern in _COMPILED:
            out = pattern.sub(_mark, out)
        if flagged:
            logger.info("检索内容清洗：标记 %s 处疑似指令片段", flagged,
                        extra={"event": "injection_flagged", "count": flagged})
        return (out, flagged)
    except Exception:
        return (text if isinstance(text, str) else "", 0)
