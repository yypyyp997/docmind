"""端到端评估 harness（批次七）：真实链路 ask() + 忠实度 judge 的融合报告。

回答批次五的承诺：检索层有 golden_eval（固定查询、检索层口径），但「检索命中 +
生成忠实度」两腿健康度此前没有尺子——本 harness 走真实链路：
ask() 全图执行（批次七起查询理解——浓缩/改写——在评估口径内；批次八起两级
grade 仲裁也在口径内）
→ 检索命中：doc 级 recall / MRR（复用 golden_eval 指标纯函数，口径同源）
→ 忠实度：judge_faithfulness（002 三态 judge；None = 评估失败，不污染判定）
→ 两腿健康 = recall@3 == 1.0 且 faithful is True

多轮用例（difficulty=coreference，golden_set.jsonl 可选 history 字段）：带 history
跑真实链路，测「浓缩后检索」的端到端效果——批次七 before/after 的主看点。

批次八（可观测补齐，ADR-005）：逐例存档新增 rerank_scores（与 ranked_docs 对位）
与 grade_basis（判定依据）——批次七诊断时因存档没有分数被迫离线重跑 72 条精排；
汇总新增 grade 决策分布，触发率/仲裁量的复盘不再靠手写脚本。

批次十（ADR-007）：逐例存档新增 heading_paths（与 ranked_docs 对位）与
section_hit@3 / section_mrr（小节级双口径，标注来自 golden_set.section_hints）——
「文档对了但小节错了」不再隐形；doc 级口径不变，历史可比。

成本：每条 1 次生成 + 1 次 judge（主力 settings.QA_MODEL）+ coreference 10 条浓缩
+ 弱检索补救与边缘带仲裁（REWRITE_MODEL 轻模型）；--no-judge 只测检索腿省一半；
--limit 试跑。存档 evaluation/results/agentic_<tag>_<ts>.jsonl（gitignore 目录），
逐例带 search_query / rewrites / grade_basis / answer——改写前后的查询对比与判定
依据是归因的核心证据。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

GOLDEN_PATH = ROOT / "evaluation" / "golden_set.jsonl"
RESULTS_DIR = ROOT / "evaluation" / "results"
K_LIST = (3, 5, 10)


def run_case(case: dict, judge: bool) -> dict:
    """跑单条：真实链路 ask() → 检索指标（复用 golden_eval 纯函数）→ 忠实度 judge。"""
    from agent.graph import ask
    from evaluation.golden_eval import doc_mrr, doc_recall_at_k, section_hit_at_k, section_mrr

    relevant = set(case["relevant_doc_names"])
    result = ask(case["query"], history=case.get("history") or [])
    contexts = result.get("contexts") or []

    row = {
        "id": case["id"],
        "mode": "agentic",
        "domain": case["domain"],
        "lang_target": case["lang_target"],
        "difficulty": case["difficulty"],
        "has_history": bool(case.get("history")),
        "search_query": result.get("search_query", ""),   # 改写前后的对比证据
        "rewrites": result.get("rewrites", 0),
        "weak_retrieval": bool(result.get("weak_retrieval")),
        "grade_basis": result.get("grade_basis", ""),     # 判定依据（批次八）
        "ranked_docs": [r.get("doc_name") for r in contexts],
        "rerank_scores": [r.get("rerank_score") for r in contexts],  # 与 ranked_docs 对位（批次八）
        "heading_paths": [r.get("heading_path") for r in contexts],  # 与 ranked_docs 对位（批次十）
        "section_hit@3": section_hit_at_k(contexts, case.get("section_hints"), 3),
        "section_mrr": section_mrr(contexts, case.get("section_hints")),
        "first_relevant_rank": next(
            (j for j, r in enumerate(contexts, 1) if r.get("doc_name") in relevant), None),
        "mrr": doc_mrr(contexts, relevant),
        "answer": (result.get("answer") or "")[:500],
        "llm_error": result.get("llm_error", ""),
        "faithful": None,
        "unsupported_claims": [],
    }
    for k in K_LIST:
        row[f"recall@{k}"] = doc_recall_at_k(contexts, relevant, k)

    if judge and result.get("answer") and contexts:
        from evaluation.faithfulness import judge_faithfulness
        verdict = judge_faithfulness(
            case["query"], result.get("context_text") or "", result["answer"])
        row["faithful"] = verdict.get("faithful")
        row["unsupported_claims"] = (verdict.get("unsupported_claims") or [])[:5]
        if verdict.get("error"):
            row["judge_error"] = verdict["error"]
    return row


def _avg(rows: list[dict], key: str) -> float:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return sum(vals) / len(vals) if vals else 0.0


def _slice_avg(sub: list[dict]) -> dict:
    """切片汇总：检索腿（recall/MRR）+ 忠实腿（三态判定）+ 两腿健康率 + 补救动作量
    + grade 决策分布（批次八）。"""
    judged = [r for r in sub if r.get("faithful") is not None]
    healthy = sum(1 for r in sub
                  if r.get("recall@3") == 1.0 and r.get("faithful") is True)
    return {
        "n": len(sub),
        "recall@3": round(_avg(sub, "recall@3"), 4),
        "recall@10": round(_avg(sub, "recall@10"), 4),
        "mrr": round(_avg(sub, "mrr"), 4),
        "faithful_true_rate": round(
            sum(1 for r in judged if r["faithful"] is True) / len(judged), 4) if judged else 0.0,
        "judge_fail": len(sub) - len(judged),
        "both_healthy_rate": round(healthy / len(sub), 4) if sub else 0.0,
        "rewrites_total": sum(r.get("rewrites", 0) or 0 for r in sub),
        "weak_total": sum(1 for r in sub if r.get("weak_retrieval")),
        "grade_basis_counts": dict(Counter(
            r.get("grade_basis") or "none" for r in sub)),
        "section_hit@3": round(
            sum(1 for r in sub if r.get("section_hit@3")) / len(sub), 4) if sub else 0.0,
        "section_mrr": round(_avg(sub, "section_mrr"), 4),
    }


def summarize(rows: list[dict]) -> dict:
    """总体 + 切片（domain / lang_target / difficulty / has_history）。"""
    summary = {"overall": _slice_avg(rows)}
    for dim in ("domain", "lang_target", "difficulty", "has_history"):
        summary[dim] = {
            str(val): _slice_avg([r for r in rows if r.get(dim) == val])
            for val in sorted({r.get(dim) for r in rows}, key=str)
        }
    return summary


def print_summary(summary: dict) -> None:
    o = summary["overall"]
    print(f"\n[agentic] 总体 n={o['n']}  recall@3={o['recall@3']:.3f}  MRR={o['mrr']:.3f}  "
          f"faithful={o['faithful_true_rate']:.3f}  两腿健康={o['both_healthy_rate']:.3f}  "
          f"rewrites={o['rewrites_total']}  weak={o['weak_total']}  judge_fail={o['judge_fail']}  "
          f"section_hit@3={o['section_hit@3']:.3f}  section_mrr={o['section_mrr']:.3f}")
    print(f"  [agentic] grade 决策分布: {o.get('grade_basis_counts', {})}")
    for dim in ("difficulty", "has_history", "lang_target", "domain"):
        for val, s in summary[dim].items():
            print(f"  {dim}={val:<12} n={s['n']:>3}  recall@3={s['recall@3']:.2f}  mrr={s['mrr']:.2f}  "
                  f"faithful={s['faithful_true_rate']:.2f}  两腿={s['both_healthy_rate']:.2f}  "
                  f"rewrites={s['rewrites_total']}  weak={s['weak_total']}")


def save_archive(rows: list[dict], summaries: dict, tag: str) -> Path:
    """逐例明细 + 汇总写 evaluation/results/（该目录已 gitignore，存档不进仓库）。"""
    RESULTS_DIR.mkdir(exist_ok=True)
    ts = time.strftime("%Y%m%d-%H%M%S")
    path = RESULTS_DIR / f"agentic_{tag}_{ts}.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"type": "case", **r}, ensure_ascii=False) + "\n")
        f.write(json.dumps({"type": "summary", "mode": "agentic", **summaries},
                           ensure_ascii=False) + "\n")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description="端到端融合报告 harness（批次七）")
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 条（试跑）")
    parser.add_argument("--tag", default="run", help="存档文件名标签")
    parser.add_argument("--no-save", action="store_true", help="不写存档（试跑用）")
    parser.add_argument("--no-judge", action="store_true",
                        help="跳过忠实度 judge（只测检索腿，省一半 LLM 调用）")
    args = parser.parse_args()

    from dotenv import load_dotenv
    load_dotenv()

    cases = [
        json.loads(line)
        for line in GOLDEN_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit:
        cases = cases[: args.limit]
    print(f"黄金集 {len(cases)} 条 · 真实链路 ask() · judge={'on' if not args.no_judge else 'off'}")

    rows: list[dict] = []
    t0 = time.time()
    for i, case in enumerate(cases, 1):
        row = run_case(case, judge=not args.no_judge)
        rows.append(row)
        print(f"  [{i:>3}/{len(cases)}] {case['id']} rank={row['first_relevant_rank'] or '-'} "
              f"recall@3={row['recall@3']:.2f} faithful={row['faithful']} "
              f"rewrites={row['rewrites']} weak={row['weak_retrieval']} "
              f"basis={row['grade_basis'] or '-'}")
        if row["llm_error"]:
            print(f"        !! llm_error: {row['llm_error'][:80]}")

    summaries = summarize(rows)
    print_summary(summaries)
    print(f"  [agentic] 耗时 {time.time() - t0:.1f}s")

    if not args.no_save:
        path = save_archive(rows, summaries, args.tag)
        print(f"\n存档: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
