"""分段耗时采集。

图节点通过 state["timings"] 累加耗时，检索子段通过 contextvar 上报。
没有采集器时 segment() 为空操作，未执行的分段不会出现在结果里。
"""
import time
from contextvars import ContextVar

_current: ContextVar[dict | None] = ContextVar("segment_timings", default=None)

def merge_timings(base: dict | None, add: dict | None) -> dict:
    """段级耗时合并（累积语义）：同名键相加，保留 1 位小数。

    与 usage 记账同一个不变量：LangGraph 节点回传是整体覆盖不是增量，
    后写方必须先读 state 里的累计值再合并自己的，否则前序节点丢账。
    """
    out = dict(base or {})
    for key, ms in (add or {}).items():
        out[key] = round(out.get(key, 0.0) + ms, 1)
    return out

class segment:
    """计时一段代码并把毫秒写进当前采集缓冲（无缓冲时空转，零副作用）。

    用法（retrieval 层自报子段）：
        with segment("rerank"):
            results = rerank(query, recall, top_n=top_n)
    嵌套安全：段与段之间是并列记录不是互斥拆分——recall_ms 包含的
    vector_ms 会同时出现（recall 是墙钟，vector 是其中一段）。
    """

    def __init__(self, name: str):
        self._name = name

    def __enter__(self) -> "segment":
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        ms = (time.perf_counter() - self._t0) * 1000
        buf = _current.get()
        if buf is not None:
            buf[self._name] = round(buf.get(self._name, 0.0) + ms, 1)
        return False        # 异常照常传播（计时从不吞错）

class capture_segments:
    """开始采集：with 块内所有 segment() 的写入进同一个 dict，退出即停。

    用法（采集方，通常是调用 retrieval 层的节点/端点）：
        with capture_segments() as sub:
            results = search_with_rerank(query, ...)
        # sub == {"recall_ms": ..., "rerank_ms": ...}（子段键缺席 = 未执行）
    异常安全：with 块抛异常时 contextvar 照常复位（已采到的段留在
    buffer 里供调用方取用），异常本身照常向上传播。
    """

    def __init__(self):
        self.buffer: dict[str, float] = {}
        self._token = None

    def __enter__(self) -> dict[str, float]:
        self._token = _current.set(self.buffer)
        return self.buffer

    def __exit__(self, exc_type, exc, tb) -> bool:
        _current.reset(self._token)
        return False
