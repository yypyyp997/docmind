"""段级耗时采集（批次十八，ADR-014）：一次请求里 检索/精排/生成/向量化 各花多少毫秒。

为什么要有这一层：批次十四给出端到端分位数（bench_load 的 p50/p95），批次十六
给出 SQL 层账本（pg_stat_statements），中间的进程内分段是黑盒——"一次 ask
请求 1.1 秒，检索/精排/生成各占多少"答不上来。本模块补中间层，三层证据链对齐：
    bench_load（端到端） ↔ timings（进程内段级） ↔ slow_queries（SQL 层）

两条通道，各管一段：
- 状态通道（图内节点）：agent.graph 的 _timed_node 包装器把每个节点的墙钟时间
  写进 state["timings"]（累积合并）——与 usage 记账同构（节点回传 + 先读后并，
  LangGraph 回传是整体覆盖不是增量）。
- contextvar 通道（检索子段）：retrieval 层内部（向量化/向量召回/全文召回/
  精排）由本模块的 segment() 自报，谁捕获谁受益——searcher 的函数签名不变，
  评估 harness 与直连调用方零影响（没人捕获时 segment() 是无副作用的空转）。

契约（响应体 / SSE done 事件 / 日志 extra 的 timings 字段）：
- 键名固定：embed_ms（查询向量化）/ vector_ms（向量召回 SQL）/ fulltext_ms
  （全文召回）/ recall_ms（召回整体）/ rerank_ms（精排）/ condense_ms（查询
  浓缩节点）/ retrieve_ms（检索节点）/ grade_ms（质量判定节点）/ rewrite_ms
  （补救改写节点）/ generate_ms（生成节点）/ build_ms（引用组装节点）
- 执行过的节点键恒在；未执行的键缺席 = 未执行（不是 0）——如实呈现，不造数据
  （单轮不触发补救时 rewrite_ms 缺席；浓缩被 kill switch 关闭时……节点仍执行，
  condense_ms ≈ 0 照记）
- 单位毫秒、保留 1 位小数；补救回环下同名键累积（retrieve_ms = 两轮之和）
- 段与段是并列记录不是互斥拆分：recall_ms 是召回整体墙钟，其内的 vector_ms /
  fulltext_ms 同时出现——retrieve_ms ⊇ recall_ms + rerank_ms，不是相加关系
- 不设 kill switch：纯观测、零行为变更、开销亚毫秒级（perf_counter 两次 +
  字典写入）；开关是给"改变行为"的代码准备的，观测字段不需要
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
