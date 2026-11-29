"""瞬时故障韧性层：故障分类 + 有限重试（指数退避）。

设计契约：
- 只重试「瞬时故障」：网络超时/连接类错误、限流（Throttling/429）、服务端 5xx
- 不重试「确定性失败」：认证失败/参数错误/维度不符——重试只会再失败一次；
  未知失败默认不重试（宁可少试一次，不可重试确定性失败）
- 幂等才重试（调用方责任）：嵌入（同文本→同向量）、LLM 非流式生成（只读）
  是幂等的；流式生成不重试——断流重发会让客户端收到重复 token
- 重试单元由调用方圈定：把「调用 + 状态码校验」一起放进闭包——dashscope
  对限流/5xx 返回的是非 200 响应对象而非异常，不圈进去就漏掉最该重试的场景
"""
from time import sleep as _sleep
from typing import Callable, TypeVar

import requests

from config.settings import settings

T = TypeVar("T")

# 确定性失败标记（优先判定：命中即不重试）
_NON_TRANSIENT_MARKERS = (
    "invalidapikey", "invalid_api_key", "invalid api key",
    "unauthorized", "forbidden", "accessdenied",
    "invalidparameter", "invalid_parameter",
    "notfound", "not found",
    "维度异常", "未设置",
)
# 瞬时失败标记（网络/超时/限流/服务端故障）
_TRANSIENT_MARKERS = (
    "timeout", "timed out", "readtimeout", "connecttimeout",
    "throttl", "ratelimit", "rate limit", "ratequota",
    "429", "500", "502", "503", "504",
    "internalerror", "internal error", "servererror", "server error",
    "busy", "unavailable", "connection", "network",
)


def is_transient_failure(exc: BaseException) -> bool:
    """判定一次失败是否值得重试：类型快速通道 + 消息标记扫描，未知 → False。"""
    # 类型快速通道：requests 与 socket 层的网络类异常必为瞬时
    if isinstance(exc, (requests.exceptions.Timeout, requests.exceptions.ConnectionError,
                        TimeoutError, ConnectionError)):
        return True
    text = f"{exc.__class__.__name__}: {exc}".lower()
    if any(marker in text for marker in _NON_TRANSIENT_MARKERS):
        return False
    return any(marker in text for marker in _TRANSIENT_MARKERS)


def call_with_retry(
    fn: Callable[[], T],
    *,
    attempts: int | None = None,
    base_delay: float | None = None,
    on_retry: Callable[[int, Exception], None] | None = None,
    sleep: Callable[[float], None] | None = None,
) -> T:
    """执行 fn()，瞬时失败按指数退避有限重试（默认参数走 settings）。

    - attempts：总尝试次数（含首次）；settings.RETRY_ATTEMPTS=2 即最多重试 1 次
    - 第 n 次失败后等待 base_delay * 2^(n-1) 秒再试
    - on_retry(attempt, exc)：重试前回调（调用方用来打日志）
    - sleep：等待函数注入点（测试用）；生产走 time.sleep
    - 非瞬时失败或次数用尽 → 抛出最后一次异常，由调用方按各自契约降级
    """
    if attempts is None:
        attempts = settings.RETRY_ATTEMPTS
    if base_delay is None:
        base_delay = settings.RETRY_BASE_DELAY
    if attempts < 1:
        raise ValueError(f"attempts 必须 >= 1，收到 {attempts}")
    wait = sleep or _sleep
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:
            if attempt >= attempts or not is_transient_failure(exc):
                raise
            if on_retry:
                on_retry(attempt, exc)
            wait(base_delay * (2 ** (attempt - 1)))
    raise AssertionError("unreachable: 循环内必 return 或 raise（attempts >= 1）")
