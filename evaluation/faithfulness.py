"""忠实度评估（轻量版）：LLM-as-judge 判定回答是否被检索内容支持。

这是 RAGAS faithfulness 指标的简化实现（整体判定而非逐断言拆解）。
配合 9.22 的反幻觉行为契约使用：契约保证"格式上的不编造"，
faithfulness 量化"语义上的支持度"。
批次七：judge 模型改为 settings.QA_MODEL（与生成同主力，可配置），调用走
multimodal-generation 端点（现役 qwen 3.6/3.7/3.8 代唯一可达端点，文本端点报
url error）并关闭思考（judge 是判定任务，思维链只烧 token）——
qwen-turbo 下线事故后模型名一律走配置，不再写死。
批次八（gs-041 教训）：judge 把"知识库中没有相关内容"这类元陈述判成了编造
断言——判定对象是内容断言，对上下文覆盖范围的说明不算编造，规则 4 显式豁免。
批次九：judge 调用锁定 temperature=0（与仲裁链同款，判定可复现）——评估尺子
不再带采样噪声（gs-048 探针：默认温度下同一输入判定会翻转，[True, False, False]）。
"""
import json
import dashscope
from config.settings import settings
FAITHFULNESS_PROMPT = """你是评估专家。判断【回答】是否被【参考内容】支持。

判定规则：
1. 回答中的每个事实性断言，必须在参考内容中有依据
2. 回答超出参考内容的编造内容（数据、事实、结论）= 不忠实
3. 回答中的通用建议（如"循序渐进训练"）不算编造
4. 回答中"知识库中没有相关内容/参考内容未涵盖"类的陈述，是对上下文覆盖范围的
   说明（元陈述），不算编造——判定对象是内容断言，不是覆盖范围说明
5. 只输出 JSON，格式：{{"faithful": true/false, "unsupported_claims": ["编造点1", ...]}}

【问题】{question}
【参考内容】{context}
【回答】{answer}

只输出 JSON："""

def judge_faithfulness(question: str, context: str, answer: str) -> dict:
    """LLM-as-judge 忠实度判定。返回 {"faithful": bool, "unsupported_claims": [...]}。

    异常契约：LLM 调用失败或 JSON 解析失败 → 返回 {"faithful": None, "error": "..."}
    （None 表示"评估失败"，与 False（确认不忠实）区分——评估器自身故障不能污染评估结果）
    """
    api_key = settings.DASHSCOPE_API_KEY.get_secret_value()
    if not api_key:
        return {"faithful": None, "error": "DASHSCOPE_API_KEY 未设置"}

    prompt = FAITHFULNESS_PROMPT.format(
        question=question, context=context[:3000], answer=answer[:2000]
    )
    try:
        resp = dashscope.MultiModalConversation.call(
            model=settings.QA_MODEL,
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            api_key=api_key,
            enable_thinking=False,
            temperature=0,   # 判定锁温（批次九）：评估尺子可复现
        )
        if resp.status_code != 200:
            return {"faithful": None, "error": f"API {resp.code}: {resp.message}"}
        text = "".join(
            i.get("text", "") for i in resp.output.choices[0].message.content
            if isinstance(i, dict)
        ).strip()
        # 提取 JSON（LLM 可能在前后加说明文字，找第一个 { 到最后一个 }）
        start, end = text.find("{"), text.rfind("}") + 1
        parsed = json.loads(text[start:end])
        return {
            "faithful": bool(parsed.get("faithful")),
            "unsupported_claims": parsed.get("unsupported_claims", []),
        }
    except (json.JSONDecodeError, KeyError, IndexError) as e:
        return {"faithful": None, "error": f"响应解析失败: {e}"}
    except Exception as e:
        return {"faithful": None, "error": str(e)[:200]}
