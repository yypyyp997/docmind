"""LLM 供应商熔断器（批次十九，ADR-015）：连续瞬时失败后快败，冷却后半开探测。

为什么要有这一层（批次十八实测：LLM 段占 ask 端到端 67-75%）：供应商故障期，
现状是每个请求独立走完重试（RETRY_ATTEMPTS × LLM_TIMEOUT_SECONDS，最长
2×60s），延迟爆炸、线程池被拖住、供应商被持续敲打。熔断器把"供应商不可用"
从每请求独立发现变成全进程共享的三态状态机：

    CLOSED（闭合）→ 连续瞬时失败 ≥ 阈值 → OPEN（开启：快败 + 冷却计时）
    OPEN → 冷却结束 → HALF_OPEN（半开：放行探测请求）
    HALF_OPEN → 探测成功 → CLOSED；探测失败 → 回 OPEN（冷却重新计时）

契约：
- 挂点在 _QwenChatModel（agent.graph）——聊天类调用（生成/浓缩/改写/仲裁）
  全部经此收口，一处接线全覆盖；JSON 与流式两种形态都过闸
- 失败计数 = 瞬时失败按尝试计（is_transient_failure 判 True 的每次失败计 1；
  一次打满 RETRY_ATTEMPTS=2 的失败调用计 2，阈值 5 ≈ 连续 2-3 个失败调用触发）；
  确定性失败（认证/参数类）不计——那是我们的 bug，不是供应商健康问题；
  任一次成功：CLOSED 下清零计数，HALF_OPEN 下闭合熔断
- 快败行为（显式降级，秒级返回）：JSON 形态 → 节点既有降级契约转 llm_error →
  status=degraded 带检索结果；SSE → error 事件。调用方无需新增处理分支
- 观测面：开启/拒绝两个 stats 计数（事实产生层自报，对标精排降级先例）+
  snapshot() 进 /api/health/deep + 日志事件 circuit_opened / circuit_rejected /
  circuit_half_open / circuit_recovered
- kill switch：LLM_BREAKER_ENABLED=False → allow/record 全部直通（批次十八前行为）
- 单进程内存态：api 容器重启即复位；半开期并发探测都放行（任一失败即重开）——
  多副本部署本就如此，单进程不值得为此加单探测闸
- 嵌入（TextEmbedding）与精排（gte-rerank）不进本熔断器：嵌入单次调用天然快败
  （2×15s 上限）且 api 层显式 503；精排有本地 cross-encoder 兜底（ADR-006 三态）。
  扩展触发线见 ADR-015
"""
import threading
import time

from config.settings import settings
from utils.logger import get_logger

logger = get_logger("utils.circuit_breaker")

# 三态常量（snapshot 对外统一用英文字符串，运维/采集系统好解析）
_CLOSED = "closed"
_OPEN = "open"
_HALF_OPEN = "half_open"
_STATE_NAMES = {_CLOSED: "closed", _OPEN: "open", _HALF_OPEN: "half_open"}

def _stat_incr(which: str) -> None:
    """熔断计数自报（对标 incr_rerank_degraded 的"事实产生层自报"先例）。

    Redis 不可用时 incr_by 内部已静默跳过（降级契约）；这里的 try 兜住
    import 与意外异常——观测计数绝不影响熔断本身。
    """
    try:
        from storage.cache import incr_by
        from storage.usage import (STATS_LLM_BREAKER_OPEN,
                                   STATS_LLM_BREAKER_REJECTED)
        key = (STATS_LLM_BREAKER_OPEN if which == "open"
               else STATS_LLM_BREAKER_REJECTED)
        incr_by(key, 1)
    except Exception:
        pass

class CircuitOpenError(RuntimeError):
    """熔断开启期间的拒绝信号：消息自解释，调用方按既有降级契约处理。"""

class CircuitBreaker:
    """线程安全的三态熔断器（进程内单例，参数走 settings 动态读取）。

    参数动态读取而非构造时固化：kill switch 与阈值改动即时生效，
    测试 monkeypatch settings 即可驱动，无需重建实例。
    clock 可注入（测试控冷却，零真实等待）；生产用 time.monotonic
    （单调钟，不受系统对时/跳变影响）。
    """

    def __init__(self, name: str, clock=time.monotonic):
        self._name = name
        self._clock = clock
        self._lock = threading.Lock()
        self._state = _CLOSED
        self._consecutive_failures = 0
        self._opened_at = 0.0          # 最近一次进入 OPEN 的单调时刻
        self._last_error = ""          # 触发最近一次开启的原因（观测用）

    # ---- 参数（动态读 settings）----

    def _enabled(self) -> bool:
        return bool(settings.LLM_BREAKER_ENABLED)

    def _threshold(self) -> int:
        return max(1, int(settings.LLM_BREAKER_FAILURE_THRESHOLD))

    def _cooldown(self) -> float:
        return max(1.0, float(settings.LLM_BREAKER_COOLDOWN_SECONDS))

    # ---- 主接口 ----

    def allow(self) -> None:
        """调用前置闸：开启且冷却未到 → CircuitOpenError（快败，不烧供应商）。

        冷却已到 → 转 HALF_OPEN 放行本次探测（去向由 record_* 决定）。
        开关关 → 恒直通。
        """
        if not self._enabled():
            return
        with self._lock:
            if self._state == _OPEN:
                elapsed = self._clock() - self._opened_at
                if elapsed < self._cooldown():
                    remaining = self._cooldown() - elapsed
                    _stat_incr("rejected")
                    logger.warning("熔断快败（%s）：冷却剩余 %.0fs", self._name, remaining,
                                   extra={"event": "circuit_rejected", "breaker": self._name,
                                          "cooldown_remaining": round(remaining, 1)})
                    raise CircuitOpenError(
                        f"LLM 服务熔断中（连续瞬时失败已达阈值，冷却剩余 {remaining:.0f} 秒）")
                self._state = _HALF_OPEN
                logger.info("熔断冷却结束，放行探测（%s）", self._name,
                            extra={"event": "circuit_half_open", "breaker": self._name})

    def record_failure(self, exc: BaseException) -> None:
        """记录一次瞬时失败（按尝试计；确定性失败由调用方过滤后再传）。

        CLOSED：连续失败 +1，达阈值 → OPEN（冷却计时开始）；
        HALF_OPEN：探测失败 → 立即回 OPEN（冷却重新计时）；
        开关关 → 不计数。
        """
        if not self._enabled():
            return
        with self._lock:
            self._last_error = f"{exc.__class__.__name__}: {exc}"[:200]
            self._consecutive_failures += 1
            if (self._state == _HALF_OPEN
                    or self._consecutive_failures >= self._threshold()):
                was = _STATE_NAMES[self._state]
                self._state = _OPEN
                self._opened_at = self._clock()
                _stat_incr("open")
                logger.warning(
                    "熔断开启（%s）：连续瞬时失败 %s 次（原状态 %s），冷却 %.0fs。最近失败: %s",
                    self._name, self._consecutive_failures, was,
                    self._cooldown(), self._last_error,
                    extra={"event": "circuit_opened", "breaker": self._name,
                           "consecutive_failures": self._consecutive_failures,
                           "last_error": self._last_error})

    def record_success(self) -> None:
        """记录一次成功：CLOSED 下清零连续计数；HALF_OPEN 下闭合熔断。"""
        if not self._enabled():
            return
        with self._lock:
            if self._state == _HALF_OPEN:
                self._state = _CLOSED
                self._consecutive_failures = 0
                logger.info("熔断恢复（%s）：探测成功，恢复闭合", self._name,
                            extra={"event": "circuit_recovered", "breaker": self._name})
            else:
                self._consecutive_failures = 0

    def snapshot(self) -> dict:
        """观测快照（/api/health/deep 用）：状态 + 连续失败数 + 冷却剩余秒。"""
        with self._lock:
            remaining = 0.0
            if self._state == _OPEN:
                remaining = max(0.0, self._cooldown() - (self._clock() - self._opened_at))
            return {
                "state": _STATE_NAMES[self._state],
                "consecutive_failures": self._consecutive_failures,
                "cooldown_remaining_seconds": round(remaining, 1),
                "threshold": self._threshold(),
                "last_error": self._last_error,
            }

    def reset(self) -> None:
        """复位到闭合态（测试隔离用；conftest autouse 夹具每用例前调用）。"""
        with self._lock:
            self._state = _CLOSED
            self._consecutive_failures = 0
            self._opened_at = 0.0
            self._last_error = ""

_chat_breaker = CircuitBreaker("llm-chat")

def get_chat_breaker() -> CircuitBreaker:
    """聊天类调用的共享熔断器（生成/浓缩/改写/仲裁四类同一供应商，单闸）。"""
    return _chat_breaker
