"""模型通道供应商层测试（批次二十五）：工厂分派 + 本地实现传输层打桩。

设计要点（为什么这些测试不"跟随 .env 档位"）：
- 业务测试（test_agent_graph / test_api 等）恒走云端 mock 档（conftest 钉死）——
  测的是业务逻辑（图流转/降级/计数/缓存/限流），供应商层被 mock 替换，
  一个真实请求都不发，换任何供应商都不影响这套测试
- 本文件管供应商层自己：工厂分派是否正确（cloud/local 各返回哪个实现）
  + 本地实现的行为验证（传输层打桩，同样不发真请求）——真链路（真打 Ollama /
  真跑本地模型）属于部署冒烟（RUNBOOK §6.1 / §6.4），不进单测
"""
import contextlib

import numpy as np
import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from agent.chat_models import _LocalChatModel, _QwenChatModel, make_llm
from config.settings import settings
from retrieval.rerank_provider import get_reranker
from storage.embedder import (
    DashScopeEmbedding,
    EmbeddingError,
    LocalEmbedding,
    get_embedding_provider,
)

# ---- 工厂分派：三条通道，cloud/local 各返回正确实现 ----

def test_make_llm_cloud_defaults_to_qa_model():
    llm = make_llm()
    assert isinstance(llm, _QwenChatModel)
    assert llm.model_name == settings.QA_MODEL

def test_make_llm_light_model_uses_rewrite_model():
    assert make_llm(settings.REWRITE_MODEL).model_name == settings.REWRITE_MODEL

def test_make_llm_local_merges_to_single_model(monkeypatch):
    monkeypatch.setattr(settings, "LLM_PROVIDER", "local")
    llm = make_llm(settings.REWRITE_MODEL)          # 轻模型名被忽略（本地档单模型合并）
    assert isinstance(llm, _LocalChatModel)
    assert llm.model_name == settings.LLM_LOCAL_MODEL
    assert llm.base_url == settings.LLM_BASE_URL

def test_make_llm_unknown_provider_fails_fast(monkeypatch):
    monkeypatch.setattr(settings, "LLM_PROVIDER", "magic")
    with pytest.raises(ValueError, match="magic"):
        make_llm()

def test_embedding_factory_dispatch(monkeypatch):
    assert isinstance(get_embedding_provider(), DashScopeEmbedding)
    monkeypatch.setattr(settings, "EMBED_PROVIDER", "local")
    assert isinstance(get_embedding_provider(), LocalEmbedding)
    monkeypatch.setattr(settings, "EMBED_PROVIDER", "magic")
    with pytest.raises(EmbeddingError, match="magic"):
        get_embedding_provider()

def test_rerank_factory_dispatch(monkeypatch):
    assert get_reranker().__name__ == "rerank"           # 默认 api 实现
    assert get_reranker("local").__name__ == "rerank_local"
    with pytest.raises(ValueError, match="magic"):
        get_reranker("magic")

# ---- 本地聊天实现：传输层打桩（不发真请求，验证请求体 / SSE 解析 / 记账） ----

class _FakeResp:
    """OpenAI 兼容端点非流式响应桩。"""
    status_code = 200

    def __init__(self, body):
        self._body = body

    def json(self):
        return self._body

class _FakeClient:
    def __init__(self):
        self.calls = []

    def post(self, url, json=None, timeout=None):
        self.calls.append({"url": url, "json": json, "timeout": timeout})
        return _FakeResp({"choices": [{"message": {"content": "  你好  "}}],
                          "usage": {"prompt_tokens": 10, "completion_tokens": 5}})

def test_local_chat_generate_sends_openai_body(monkeypatch):
    fake = _FakeClient()
    monkeypatch.setattr("agent.chat_models._http_client", fake)
    llm = _LocalChatModel(model_name="qwen3:8b", base_url="http://x:11434/v1")
    resp = llm.invoke([SystemMessage("系统规则"), HumanMessage("问题")])
    assert resp.content == "你好"                       # 首尾空白已剥
    assert resp.usage_metadata == {"input_tokens": 10, "output_tokens": 5,
                                   "total_tokens": 15}
    call = fake.calls[0]
    assert call["url"] == "http://x:11434/v1/chat/completions"
    assert call["json"]["model"] == "qwen3:8b"
    assert call["json"]["stream"] is False
    assert call["json"]["messages"] == [{"role": "system", "content": "系统规则"},
                                        {"role": "user", "content": "问题"}]

class _FakeStreamResp:
    status_code = 200

    def __init__(self, lines):
        self._lines = lines

    def iter_lines(self):
        yield from self._lines

class _FakeStreamClient:
    def __init__(self, lines):
        self._lines = lines

    def stream(self, method, url, json=None, timeout=None):
        return contextlib.nullcontext(_FakeStreamResp(self._lines))

def test_local_chat_stream_usage_only_on_final_frame(monkeypatch):
    lines = [
        'data: {"choices":[{"delta":{"content":"你"}}]}',
        'data: {"choices":[{"delta":{"content":"好"},"finish_reason":"stop"}],'
        '"usage":{"prompt_tokens":3,"completion_tokens":2}}',
        "data: [DONE]",
    ]
    monkeypatch.setattr("agent.chat_models._http_client", _FakeStreamClient(lines))
    llm = _LocalChatModel(model_name="qwen3:8b", base_url="http://x:11434/v1")
    chunks = list(llm._stream([HumanMessage("问题")]))
    assert [c.message.content for c in chunks] == ["你", "好"]
    # usage 只挂收尾帧：LangChain 聚合 chunk 逐帧相加，中间帧挂账会把账本加成天价
    assert chunks[0].message.usage_metadata is None
    assert chunks[1].message.usage_metadata == {"input_tokens": 3, "output_tokens": 2,
                                                "total_tokens": 5}

# ---- 本地嵌入实现：模型打桩（不加载真实权重，验证契约） ----

class _FakeEncoder:
    def __init__(self, dim):
        self._dim = dim

    def encode(self, texts, **kwargs):
        return np.ones((len(texts), self._dim), dtype="float32")

def test_local_embedding_shape(monkeypatch):
    monkeypatch.setattr("storage.embedder._local_model", _FakeEncoder(1024))
    vectors = LocalEmbedding().embed(["甲", "乙"])
    assert len(vectors) == 2 and all(len(v) == 1024 for v in vectors)

def test_local_embedding_wrong_dim_fails_fast(monkeypatch):
    monkeypatch.setattr("storage.embedder._local_model", _FakeEncoder(768))
    with pytest.raises(EmbeddingError, match="768"):
        LocalEmbedding().embed(["甲"])