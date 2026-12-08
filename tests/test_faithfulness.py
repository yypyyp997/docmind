"""faithfulness 轻量版单测：真实 LLM 判定 + Key 缺失契约。真实调用消耗少量额度。

批次八：元陈述豁免（gs-041 教训）——judge 曾把"知识库中没有相关内容"判成
编造断言；规则 4 显式豁免覆盖范围说明，真实调用用例固化该边界。
"""

import pytest

from evaluation.faithfulness import judge_faithfulness

def test_faithful_answer():
    """忠实回答：断言被 context 支持 → faithful=True"""
    result = judge_faithfulness(
        question="深蹲要注意什么",
        context="深蹲时膝盖要对准脚尖方向，避免内扣，循序渐进加重。",
        answer="深蹲要注意膝盖对准脚尖，避免内扣，重量循序渐进增加。",
    )
    assert result["faithful"] is True

def test_hallucinated_answer():
    """幻觉回答：编造数据 → faithful=False"""
    result = judge_faithfulness(
        question="深蹲要注意什么",
        context="深蹲时膝盖要对准脚尖方向，避免内扣，循序渐进加重。",
        answer="深蹲每组要做30次，负重必须达到体重的2倍，否则无效。",
    )
    assert result["faithful"] is False
    assert len(result["unsupported_claims"]) >= 1

def test_meta_statement_not_hallucination():
    """元陈述豁免（批次八，gs-041 教训）：回答声明"参考内容未涵盖某话题"
    是覆盖范围说明，不是编造——judge 不得判 False、不得列出编造点。"""
    result = judge_faithfulness(
        question="深蹲时应该佩戴护膝吗",
        context="深蹲时膝盖要对准脚尖方向，避免内扣，循序渐进加重。",
        answer="参考内容中没有关于护膝的说明，知识库未涵盖该话题。",
    )
    assert result["faithful"] is True
    assert result["unsupported_claims"] == []

def test_missing_key_contract(monkeypatch):
    """Key 缺失 → faithful=None（评估器故障不污染结果）"""
    from pydantic import SecretStr

    from config.settings import settings
    monkeypatch.setattr(settings, "DASHSCOPE_API_KEY", SecretStr(""))
    result = judge_faithfulness("q", "c", "a")
    assert result["faithful"] is None
