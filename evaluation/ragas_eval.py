"""RAGAS 对照评估（批次十七，ADR-013）：业界标准框架 × 自研尺子，同样本对照。

为什么值得对照（Phase 8 承诺）：自研 evaluation/faithfulness.py 是 RAGAS
faithfulness（忠实度）的"简化实现"——整体判定，不逐断言拆解。两把尺子量同一批
样本：(问题, 检索内容, 回答) 三元组完全相同、裁判模型相同（settings.QA_MODEL）、
温度同锁 0——分数接近则自研简化版可信；系统性偏差则本身是结论（自研口径要修，
或 RAGAS 判定在国内模型上有适配问题）。

指标（两个；黄金集无参考答案文本，凡需要 reference 字段的指标如实不做）：
- faithfulness（忠实度）：RAGAS 版逐断言拆解（先拆断言再逐条判定），
  对照自研版整体判定（judge_faithfulness）。
- answer_relevancy（答案相关度）：由答案反向生成问题 + 嵌入相似度（自研没有的
  新维度；strictness=3，每样本反向生成 3 问取均值）。
- context_precision / context_recall 不跑：实测二者必填字段都含 reference
  （参考答案文本），黄金集只有相关文档标注没有答案文本；用 LLM 合成参考答案会
  引入偏差——如实缺位，不做（ADR-013 记录）。

对照公平性三要素：同一批三元组 / 同一裁判模型 / 同一温度。RAGAS 侧经 DashScope
（阿里云百炼）OpenAI 兼容端点：qwen3.7 系必须带 enable_thinking=False 且
max_tokens 给足——实测不给则思考吃掉输出预算，判定静默返回空（2026-12-21 冒烟）。

链路：in-process ask()（与 agentic_eval 同源同口径，真实链路含查询理解与仲裁）
→ 三元组 → 自研 judge 逐例 → RAGAS evaluate() 批量 → 对照表 + 分歧样本明细。

口径：黄金集单轮 62 条（difficulty=coreference 的多轮 10 条跳过，与 golden_eval
固定查询口径一致）。成本：每条 1 次生成 + 1 次自研 judge + RAGAS 判定若干次
（全部 settings.QA_MODEL）+ 反向问题嵌入（text-embedding-v4）——先 --limit 3
试跑再全量。

依赖：ragas==0.4.4（可选依赖，2026-12-21 手动安装；本脚本用经典
LangchainLLMWrapper 路线，ragas 1.0 将移除该路线——升级前先迁移本脚本）。
存档 evaluation/results/ragas_<tag>_<ts>.jsonl（逐例轻量；分歧样本带全文归因证据）。

用法（仓库根，venv python）：
    python evaluation/ragas_eval.py --limit 3        # 试跑 3 条（几毛钱）
    python evaluation/ragas_eval.py                  # 单轮 62 条全量
    python evaluation/ragas_eval.py --tag baseline   # 存档标签
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# ragas 0.4.4：顶层指标类走经典路线（collections 新路线要求 InstructorLLM 封装）；
# ragas 内部的弃用警告在此抑制。升级 ragas 1.0 前本脚本需要迁移（见 docstring）。
warnings.filterwarnings("ignore", category=DeprecationWarning, module="ragas")

GOLDEN_PATH = ROOT / "evaluation" / "golden_set.jsonl"
RESULTS_DIR = ROOT / "evaluation" / "results"
DASHSCOPE_COMPAT_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"
EMBED_MODEL = "text-embedding-v4"   # 与 storage/embedder.py 同款（RAGAS 侧走兼容端点）


def build_judge():
    """裁判 LLM 与嵌入：全走 settings 现役配置，不写死模型名（qwen-turbo 下线教训）。"""
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from config.settings import settings

    key = settings.DASHSCOPE_API_KEY.get_secret_value()
    judge = ChatOpenAI(
        model=settings.QA_MODEL, base_url=DASHSCOPE_COMPAT_BASE, api_key=key,
        temperature=0,                          # 判定可复现（与自研 judge 同款纪律）
        max_tokens=2048,                        # 逐断言 JSON 输出可能长
        extra_body={"enable_thinking": False},  # qwen3.7 系：关思考防吃预算（实测空判）
        timeout=120, max_retries=1,
    )
    embedder = OpenAIEmbeddings(
        model=EMBED_MODEL, base_url=DASHSCOPE_COMPAT_BASE, api_key=key,
        check_embedding_ctx_length=False,       # 兼容端点不吃本地 token 截断检查
    )
    return LangchainLLMWrapper(judge), LangchainEmbeddingsWrapper(embedder)


def build_metrics(llm, embeddings):
    """两把 RAGAS 指标：忠实度（逐断言）+ 答案相关度（反向问题 ×3）。"""
    from ragas.metrics import Faithfulness, AnswerRelevancy
    return [Faithfulness(llm=llm), AnswerRelevancy(llm=llm, embeddings=embeddings)]


def run_case(case: dict) -> dict:
    """单条：真实链路 ask() → 三元组 + 检索侧元数据（口径与 agentic_eval 同源）。"""
    from agent.graph import ask

    result = ask(case["query"], history=case.get("history") or [])
    contexts = result.get("contexts") or []
    return {
        "id": case["id"],
        "domain": case["domain"],
        "difficulty": case["difficulty"],
        "query": case["query"],
        "doc_names": [c.get("doc_name") for c in contexts],
        "contents": [c.get("content") for c in contexts],
        "answer": result.get("answer") or "",
        "context_text": result.get("context_text") or "",
        "llm_error": result.get("llm_error", ""),
        "self_faithful": None,          # 自研 judge 分数，后面回填
        "unsupported_claims": [],
        "ragas_faithfulness": None,     # RAGAS 分数，批量后回填
        "ragas_answer_relevancy": None,
    }


def self_judge(rows: list[dict]) -> None:
    """自研 faithfulness 逐例打分（整体判定版，evaluation/faithfulness.py）。"""
    from evaluation.faithfulness import judge_faithfulness

    for r in rows:
        if not (r["answer"] and r["context_text"]):
            continue
        verdict = judge_faithfulness(r["query"], r["context_text"], r["answer"])
        r["self_faithful"] = verdict.get("faithful")
        r["unsupported_claims"] = (verdict.get("unsupported_claims") or [])[:5]
        if verdict.get("error"):
            r["self_judge_error"] = verdict["error"]


def ragas_score(rows: list[dict], llm, embeddings) -> list[str]:
    """RAGAS 批量打分；返回问题清单（评分缺失 = NaN，raise_exceptions=False 静默失败）。"""
    from ragas import evaluate
    from ragas.dataset_schema import EvaluationDataset

    metrics = build_metrics(llm, embeddings)
    scored = [r for r in rows if r["answer"] and r["contents"]]
    skipped = len(rows) - len(scored)
    if skipped:
        print(f"  [ragas] 跳过 {skipped} 条（无回答或无检索内容，多为 llm_error 样本）")
    if not scored:
        return ["没有可评分样本（全部 llm_error？）"]

    dataset = EvaluationDataset.from_list([
        {"user_input": r["query"],
         "retrieved_contexts": r["contents"],
         "response": r["answer"]}
        for r in scored
    ])
    result = evaluate(dataset, metrics=metrics, llm=llm, embeddings=embeddings,
                      raise_exceptions=False, show_progress=True)
    df = result.to_pandas()

    errs = []
    for i, r in enumerate(scored):
        for col, key in (("faithfulness", "ragas_faithfulness"),
                         ("answer_relevancy", "ragas_answer_relevancy")):
            val = df.iloc[i][col] if col in df.columns else None
            if val is None or (isinstance(val, float) and math.isnan(val)):
                errs.append(f"{r['id']}: {col} 评分缺失（判定调用失败？）")
            else:
                r[key] = round(float(val), 4)
    return errs


def agreement(rows: list[dict]):
    """两把尺子对照：均值 + 交叉表 + 分歧样本清单。"""
    both = [r for r in rows
            if r["ragas_faithfulness"] is not None and r["self_faithful"] is not None]
    if not both:
        return {"n_scored": 0, "note": "没有同时拿到两把尺子分数的样本"}, []

    def bucket(v: float) -> str:
        return "高(≥0.8)" if v >= 0.8 else ("中(0.5-0.8)" if v >= 0.5 else "低(<0.5)")

    cross: dict[str, int] = {}
    for r in both:
        self_s = ("True" if r["self_faithful"] is True
                  else "False" if r["self_faithful"] is False else "None")
        k = f"ragas={bucket(r['ragas_faithfulness'])} × 自研={self_s}"
        cross[k] = cross.get(k, 0) + 1

    # 分歧 = 结论相反：自研判不忠实但 RAGAS 高分，或自研判忠实但 RAGAS 低分
    disagree = [r for r in both
                if (r["self_faithful"] is False and r["ragas_faithfulness"] >= 0.8)
                or (r["self_faithful"] is True and r["ragas_faithfulness"] < 0.5)]

    n_rel = sum(1 for r in both if r["ragas_answer_relevancy"] is not None)
    summary = {
        "n_scored": len(both),
        "ragas_faithfulness_avg": round(
            sum(r["ragas_faithfulness"] for r in both) / len(both), 4),
        "ragas_answer_relevancy_avg": round(
            sum(r["ragas_answer_relevancy"] for r in both
                if r["ragas_answer_relevancy"] is not None) / n_rel, 4) if n_rel else None,
        "self_faithful_true_rate": round(
            sum(1 for r in both if r["self_faithful"] is True) / len(both), 4),
        "cross_table": cross,
        "disagree_n": len(disagree),
    }
    return summary, disagree


def save_archive(rows: list[dict], summary: dict, disagree: list[dict],
                 tag: str, meta: dict) -> Path:
    """逐例轻量 + 分歧带全文证据 + 汇总，写 evaluation/results/（gitignore 目录）。"""
    RESULTS_DIR.mkdir(exist_ok=True)
    ts = time.strftime("%Y%m%d-%H%M%S")
    path = RESULTS_DIR / f"ragas_{tag}_{ts}.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"type": "case",
                                "id": r["id"], "query": r["query"],
                                "domain": r["domain"], "difficulty": r["difficulty"],
                                "doc_names": r["doc_names"],
                                "answer": r["answer"][:500],
                                "ragas_faithfulness": r["ragas_faithfulness"],
                                "ragas_answer_relevancy": r["ragas_answer_relevancy"],
                                "self_faithful": r["self_faithful"],
                                "unsupported_claims": r["unsupported_claims"],
                                "llm_error": r["llm_error"]},
                               ensure_ascii=False) + "\n")
        for r in disagree:   # 分歧样本：全文证据进存档（归因不再靠重跑，批次八教训同源）
            f.write(json.dumps({"type": "disagreement",
                                "id": r["id"], "query": r["query"],
                                "answer": r["answer"], "context_text": r["context_text"],
                                "ragas_faithfulness": r["ragas_faithfulness"],
                                "self_faithful": r["self_faithful"],
                                "unsupported_claims": r["unsupported_claims"]},
                               ensure_ascii=False) + "\n")
        f.write(json.dumps({"type": "summary", **summary, **meta},
                           ensure_ascii=False) + "\n")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description="RAGAS 对照评估（批次十七，ADR-013）")
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 条（试跑）")
    parser.add_argument("--tag", default="run", help="存档文件名标签")
    parser.add_argument("--no-save", action="store_true", help="不写存档（试跑用）")
    args = parser.parse_args()

    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")

    cases = [
        json.loads(line)
        for line in GOLDEN_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cases = [c for c in cases if c.get("difficulty") != "coreference"]  # 单轮固定口径
    if args.limit:
        cases = cases[: args.limit]
    print(f"黄金集单轮 {len(cases)} 条 · 真实链路 ask() · "
          f"RAGAS(faithfulness+answer_relevancy) × 自研 judge 对照")

    t0 = time.time()
    rows: list[dict] = []
    for i, case in enumerate(cases, 1):
        row = run_case(case)
        rows.append(row)
        print(f"  [{i:>3}/{len(cases)}] {case['id']} "
              f"docs={len(row['doc_names'])} answer_len={len(row['answer'])} "
              f"{'!! llm_error: ' + row['llm_error'][:60] if row['llm_error'] else ''}")
    print(f"链路执行完成，耗时 {time.time() - t0:.1f}s；开始两把尺子打分 ...")

    self_judge(rows)
    llm, embeddings = build_judge()
    ragas_errs = ragas_score(rows, llm, embeddings)
    for e in ragas_errs:
        print(f"  !! {e}")

    summary, disagree = agreement(rows)
    print(f"\n[ragas 对照] n={summary.get('n_scored')}  "
          f"RAGAS 忠实度均值={summary.get('ragas_faithfulness_avg')}  "
          f"自研忠实率={summary.get('self_faithful_true_rate')}  "
          f"RAGAS 答案相关度均值={summary.get('ragas_answer_relevancy_avg')}")
    print(f"  交叉表: {summary.get('cross_table')}")
    print(f"  分歧样本: {summary.get('disagree_n')} 条"
          + ("（全文证据已入存档 disagreement 行）" if disagree else ""))
    print(f"  耗时 {time.time() - t0:.1f}s")

    if not args.no_save:
        meta = {"tag": args.tag, "n_cases": len(cases),
                "judge_model": None, "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
        try:
            from config.settings import settings
            meta["judge_model"] = settings.QA_MODEL
        except Exception:
            pass
        path = save_archive(rows, summary, disagree, args.tag, meta)
        print(f"\n存档: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
