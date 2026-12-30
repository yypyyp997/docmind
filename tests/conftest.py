"""pytest 公共配置。

在导入 settings 前设置 ENV 和模型通道，避免测试访问开发库或调用本地模型。
每个用例前放大限流、关闭响应缓存并复位熔断器。
"""
import os

# 顺序是承重墙：先设 ENV，再 import settings（单例只实例化一次）
os.environ.setdefault("ENV", "test")
# 测试与本地 .env 解耦：.env 现在可能配了真实 API_KEY（生产/手动验证
# 用）——环境变量优先于 .env，这里显式钉空 = 套件恒为开发模式；需要认证态的
# 用例自行 monkeypatch api.main.API_KEY（既有认证测试就是这么做的）
os.environ["API_KEY"] = ""
# 模型通道钉云端 mock 档：.env 的三开关是部署档位，不是测试档位——
# 套件里所有 LLM mock 都打在 dashscope.MultiModalConversation.call 上，嵌入/精排
# 的既有测试同样以云端通道为前提。若放任 .env 的 local 档流进来，make_llm 会真发
# HTTP 到 Ollama、嵌入会真加载本地模型——测试变真推理，几分钟都不够跑。
# 本地通道的行为验证属于部署验证（RUNBOOK 冒烟/回归），不进单测。
os.environ["LLM_PROVIDER"] = "cloud"
os.environ["EMBED_PROVIDER"] = "cloud"
os.environ["RERANK_ENGINE"] = "api"

import pytest

from config.settings import settings


@pytest.fixture(autouse=True)
def _isolate_runtime_behaviors(monkeypatch):
    monkeypatch.setattr(settings, "RATE_LIMIT_ASK_AUTH", 100000)
    monkeypatch.setattr(settings, "RATE_LIMIT_ASK_ANON", 100000)
    monkeypatch.setattr(settings, "RATE_LIMIT_SEARCH", 100000)
    monkeypatch.setattr(settings, "RESPONSE_CACHE_ENABLED", False)
    # 熔断器复位（ADR-015）：单例状态不跨用例携带
    from utils.circuit_breaker import get_chat_breaker
    get_chat_breaker().reset()
