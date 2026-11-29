"""resilience 单测：瞬时故障分类 + 有限重试（sleep 注入，零真实等待）。"""
import pytest
import requests

from utils.resilience import call_with_retry, is_transient_failure


class TestIsTransientFailure:
    def test_network_failures_are_transient(self):
        """requests / socket 层超时与连接错误 → 瞬时"""
        assert is_transient_failure(TimeoutError("read timed out")) is True
        assert is_transient_failure(ConnectionError("conn refused")) is True
        assert is_transient_failure(requests.exceptions.Timeout("t")) is True
        assert is_transient_failure(requests.exceptions.ConnectionError("c")) is True

    def test_throttling_and_5xx_are_transient(self):
        """限流 / 服务端故障（dashscope 非 200 抛出的 RuntimeError）→ 瞬时"""
        assert is_transient_failure(RuntimeError("API Throttling.RateQuota: 请求过快")) is True
        assert is_transient_failure(RuntimeError("API InternalError: boom")) is True
        assert is_transient_failure(RuntimeError("API ServiceUnavailable: 繁忙")) is True

    def test_deterministic_failures_are_not_transient(self):
        """认证 / 参数 / 维度类确定性失败 → 不重试"""
        assert is_transient_failure(RuntimeError("API InvalidApiKey: bad key")) is False
        assert is_transient_failure(RuntimeError("API InvalidParameter: prompt 无效")) is False
        assert is_transient_failure(ValueError("返回的向量维度异常:期望1024维,实际768维")) is False
        assert is_transient_failure(RuntimeError("DASHSCOPE_API_KEY 未设置")) is False

    def test_unknown_failure_defaults_to_not_transient(self):
        """未知失败默认不重试（宁可少试一次，不可重试确定性失败）"""
        assert is_transient_failure(ValueError("boom")) is False


class TestCallWithRetry:
    def _flaky(self, fail_times, exc=None):
        """构造前 fail_times 次抛异常、之后返回调用次数的 fn（附调用计数）。"""
        state = {"calls": 0}
        exc = exc or TimeoutError("t")

        def fn():
            state["calls"] += 1
            if state["calls"] <= fail_times:
                raise exc
            return state["calls"]

        return fn, state

    def test_recovers_after_transient_failure(self):
        """瞬时失败一次 → 重试成功，等待首档退避"""
        fn, state = self._flaky(fail_times=1)
        sleeps = []
        assert call_with_retry(fn, attempts=3, base_delay=0.5,
                               sleep=sleeps.append) == 2
        assert state["calls"] == 2
        assert sleeps == [0.5]

    def test_exhausts_attempts_then_raises_last_exception(self):
        """瞬时失败打满次数 → 抛最后一次异常，fn 恰好被调 attempts 次"""
        fn, state = self._flaky(fail_times=99)
        with pytest.raises(TimeoutError):
            call_with_retry(fn, attempts=3, base_delay=0.5, sleep=lambda s: None)
        assert state["calls"] == 3

    def test_non_transient_failure_raises_immediately(self):
        """确定性失败 → 不重试，fn 只被调一次"""
        fn, state = self._flaky(fail_times=99, exc=RuntimeError("API InvalidApiKey: bad"))
        with pytest.raises(RuntimeError):
            call_with_retry(fn, attempts=3, base_delay=0.5, sleep=lambda s: None)
        assert state["calls"] == 1

    def test_on_retry_receives_attempt_and_exc(self):
        """on_retry 回调收到（第几次尝试, 异常）"""
        fn, _ = self._flaky(fail_times=1)
        seen = []
        out = call_with_retry(fn, attempts=2, base_delay=0.5, sleep=lambda s: None,
                              on_retry=lambda a, e: seen.append((a, str(e))))
        assert out == 2
        assert seen == [(1, "t")]

    def test_backoff_is_exponential(self):
        """退避序列 = base * 2^(n-1)：0.5 → 1.0 → 2.0"""
        fn, _ = self._flaky(fail_times=99)
        sleeps = []
        with pytest.raises(TimeoutError):
            call_with_retry(fn, attempts=4, base_delay=0.5, sleep=sleeps.append)
        assert sleeps == [0.5, 1.0, 2.0]
