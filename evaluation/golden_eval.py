"""检索评估 harness（批次五）：黄金集驱动的检索层评估——评估先行，当批次六的尺子。

黄金集：evaluation/golden_set.jsonl（批次七起含多轮用例，本 harness 自动跳过——
固定查询口径（62 条）保持跨批次可比；多轮用例走 agentic_eval 的端到端口径）
指标（doc 级判定：结果 chunk 的 doc_name 落在标注相关文档集合内即命中）：
- recall@k:  top-k 覆盖的相关文档比例（多相关文档按比例计分）
- MRR:       第一个相关文档排名（1 起）的倒数，全序计算
- hit@3:     top3 的 content+heading_path 含任一标注关键词（兼容 ADR-002 口径）
双管线对照：vector（纯向量 top10）/ rerank（召回 20 + 精排 10）。
embedding 全量批量一次，两条管线复用同一查询向量——embedding 调用数与管线数无关。
切片汇总：总体 + 按 domain / lang_target / difficulty，逐例与汇总存档 evaluation/results/。

批次八：--rerank-engine 覆盖精排引擎（ADR-006 对比评估）——同一把尺子（黄金集 62
条）跑 api 精排与本地 cross-encoder 精排，出 recall/MRR/耗时对比表；local 需已安装
sentence-transformers（可选依赖，见 retrieval/local_reranker.py）。

批次十：小节级标注（ADR-007）——golden_set 可选 section_hints 字段（每条 {"doc",
"key"}，key 为标题关键字子串，空串 = 无标题语料的文档级标注），逐例与汇总新增
section_hit@3 / section_mrr 双口径指标，存档新增 heading_paths（与 ranked_docs
对位）。doc 级口径与历史完全一致，两套分数并存互不替代。

用法：
    python evaluation/golden_eval.py                     # 双管线全量 + 存档
    python evaluation/golden_eval.py --mode vector       # 只跑单管线
    python evaluation/golden_eval.py --limit 5           # 试跑前 5 条
    python evaluation/golden_eval.py --tag baseline      # 存档标签（批次六 before 用 baseline）
    python evaluation/golden_eval.py --mode rerank --rerank-engine local --tag rerank_local
                                                         # 本地 cross-encoder 对比跑（ADR-006）
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

GOLDEN_PATH = ROOT / "evaluation" / "golden_set.jsonl"
RESULTS_DIR = ROOT / "evaluation" / "results"
K_LIST = (3, 5, 10)
K_MAX = max(K_LIST)
RECALL_K = 20  # rerank 两阶段召回宽度（与线上 search_with_rerank 默认一致）


# ---------- 指标纯函数（顶层仅标准库依赖，可独立于项目环境测试）----------

def doc_recall_at_k(results: list[dict], relevant: set[str], k: int) -> float:
    """doc 级 recall@k：top-k 覆盖的相关文档比例（同一文档多个 chunk 只计一次）。

    陷阱记录：top-k 里的是 chunk 不是文档，同一文档多 chunk 同时命中时
    必须按 doc_name 去重，否则 recall 会超过 1（基线实测 vector recall@10=4.6
    的教训——chunk 计数当文档计数）。
    """
    if not relevant:
        return 0.0
    hit_docs = {r.get("doc_name") for r in results[:k] if r.get("doc_name") in relevant}
    return len(hit_docs) / len(relevant)


def doc_mrr(results: list[dict], relevant: set[str]) -> float:
    """doc 级 MRR：第一个相关文档排名（1 起）的倒数；未命中 0；多相关取最优排名。"""
    for i, r in enumerate(results, 1):
        if r.get("doc_name") in relevant:
            return 1.0 / i
    return 0.0


def keyword_hit_at_k(results: list[dict], keywords: list[str], k: int) -> bool:
    """ADR-002 口径 hit@k：top-k 的 content+heading_path 含任一关键词即命中。"""
    for r in results[:k]:
        blob = (r.get("content") or "") + (r.get("heading_path") or "")
        if any(kw in blob for kw in keywords):
            return True
    return False


def section_hit_at_k(results: list[dict], section_hints: list[dict] | None, k: int) -> bool:
    """section 级 hit@k（批次十）：top-k 里存在落在标注小节内的 chunk 即命中。

    hint = {"doc": 文档名, "key": 标题关键字}；chunk 命中条件 = doc_name 相同且
    key 是其 heading_path 的子串。key 为空串 = 该文档无标题结构，任意 chunk 计
    命中——语义退化为 doc 级，是对值班手册等无标题语料的诚实标注（ADR-007）。
    """
    hints = {(h.get("doc"), h.get("key") or "") for h in section_hints or []}
    if not hints:
        return False
    for r in results[:k]:
        hp = r.get("heading_path") or ""
        if any(r.get("doc_name") == d and key in hp for d, key in hints):
            return True
    return False


def section_mrr(results: list[dict], section_hints: list[dict] | None) -> float:
    """section 级 MRR（批次十）：第一个落在标注小节内的 chunk 排名（1 起）倒数；未命中 0。"""
    hints = {(h.get("doc"), h.get("key") or "") for h in section_hints or []}
    if not hints:
        return 0.0
    for i, r in enumerate(results, 1):
        hp = r.get("heading_path") or ""
        if any(r.get("doc_name") == d and key in hp for d, key in hints):
            return 1.0 / i
    return 0.0


# ---------- 评估主流程（检索依赖 lazy import，测试环境不触发 .env/DB/API）----------

def load_golden() -> list[dict]:
    cases = [
        json.loads(line)
        for line in GOLDEN_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not cases:
        raise SystemExit(f"黄金集为空: {GOLDEN_PATH}")
    # 多轮用例（批次七起，带 history）是端到端口径的题，检索层口径的题面必须是
    # 固定查询——跳过以保持 62 条基线的跨批次可比性（批次七 before/after 对照依赖）
    multi = [c["id"] for c in cases if c.get("history")]
    if multi:
        print(f"跳过多轮用例 {len(multi)} 条（检索层口径固定查询，多轮走 agentic_eval）")
        cases = [c for c in cases if not c.get("history")]
    return cases


def run_mode(
    mode: str,
    cases: list[dict],
    qvecs: list[list[float]],
    k_list: tuple[int, ...],
) -> list[dict]:
    """跑单条管线；embedding 由调用方批量提供，本函数只做检索与打分。"""
    from retrieval.searcher import search, search_with_rerank

    rows: list[dict] = []
    for i, c in enumerate(cases, 1):
        relevant = set(c["relevant_doc_names"])
        qvec = qvecs[i - 1]
        if mode == "vector":
            results = search(c["query"], top_k=K_MAX, query_vector=qvec)
        elif mode == "rerank":
            results = search_with_rerank(c["query"], recall_k=RECALL_K, top_n=K_MAX, query_vector=qvec)
        else:
            raise ValueError(f"未知模式: {mode}")
        rank = next(
            (j for j, r in enumerate(results, 1) if r["doc_name"] in relevant), None
        )
        row = {
            "id": c["id"],
            "mode": mode,
            "domain": c["domain"],
            "lang_target": c["lang_target"],
            "difficulty": c["difficulty"],
            "ranked_docs": [r["doc_name"] for r in results],
            "first_relevant_rank": rank,
            "mrr": doc_mrr(results, relevant),
            "hit@3": keyword_hit_at_k(results, c["keywords"], 3),
            "heading_paths": [r.get("heading_path") for r in results],  # 与 ranked_docs 对位（批次十）
            "section_hit@3": section_hit_at_k(results, c.get("section_hints"), 3),
            "section_mrr": section_mrr(results, c.get("section_hints")),
        }
        for k in k_list:
            row[f"recall@{k}"] = doc_recall_at_k(results, relevant, k)
        rows.append(row)
        print(f"  [{i:>3}/{len(cases)}] {c['id']} rank={rank if rank else '-'} mrr={row['mrr']:.2f}")
    return rows


def _avg(rows: list[dict], key: str) -> float:
    vals = [r[key] for r in rows]
    return sum(vals) / len(vals) if vals else 0.0


def _slice_avg(sub: list[dict], k_list: tuple[int, ...]) -> dict:
    out: dict = {"n": len(sub), "mrr": round(_avg(sub, "mrr"), 4)}
    out["hit@3"] = round(sum(1 for r in sub if r["hit@3"]) / len(sub), 4) if sub else 0.0
    out["section_hit@3"] = round(
        sum(1 for r in sub if r.get("section_hit@3")) / len(sub), 4) if sub else 0.0
    out["section_mrr"] = round(_avg(sub, "section_mrr"), 4)
    for k in k_list:
        out[f"recall@{k}"] = round(_avg(sub, f"recall@{k}"), 4)
    return out


def summarize(rows: list[dict], k_list: tuple[int, ...]) -> dict:
    """总体 + 切片（domain / lang_target / difficulty）汇总。"""
    summary = {"overall": _slice_avg(rows, k_list)}
    for dim in ("domain", "lang_target", "difficulty"):
        summary[dim] = {
            val: _slice_avg([r for r in rows if r[dim] == val], k_list)
            for val in sorted({r[dim] for r in rows})
        }
    return summary


def print_summary(mode: str, summary: dict, k_list: tuple[int, ...]) -> None:
    o = summary["overall"]
    ks = "  ".join(f"recall@{k}={o[f'recall@{k}']:.3f}" for k in k_list)
    print(f"\n[{mode}] 总体 n={o['n']}  {ks}  MRR={o['mrr']:.3f}  hit@3={o['hit@3']:.3f}  "
          f"section_hit@3={o['section_hit@3']:.3f}  section_mrr={o['section_mrr']:.3f}")
    for dim in ("lang_target", "difficulty", "domain"):
        for val, s in summary[dim].items():
            ks2 = " ".join(f"@{k}={s[f'recall@{k}']:.2f}" for k in k_list)
            print(f"  {dim}={val:<10} n={s['n']:>3}  recall {ks2}  mrr={s['mrr']:.2f}  "
                  f"hit3={s['hit@3']:.2f}  sec3={s['section_hit@3']:.2f}")


def save_archive(
    rows_by_mode: dict[str, list[dict]],
    summaries: dict[str, dict],
    tag: str,
) -> Path:
    """逐例明细 + 汇总写 evaluation/results/（该目录已 gitignore，存档不进仓库）。"""
    RESULTS_DIR.mkdir(exist_ok=True)
    ts = time.strftime("%Y%m%d-%H%M%S")
    path = RESULTS_DIR / f"golden_{tag}_{ts}.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for mode, rows in rows_by_mode.items():
            for r in rows:
                f.write(json.dumps({"type": "case", **r}, ensure_ascii=False) + "\n")
            f.write(json.dumps({"type": "summary", "mode": mode, **summaries[mode]}, ensure_ascii=False) + "\n")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description="黄金集检索评估 harness（批次五）")
    parser.add_argument("--mode", choices=["vector", "rerank", "both"], default="both")
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 条（试跑）")
    parser.add_argument("--tag", default="run", help="存档文件名标签；基线存档建议 --tag baseline")
    parser.add_argument("--no-save", action="store_true", help="不写存档（试跑用）")
    parser.add_argument("--rerank-engine", choices=["api", "local", "auto"], default=None,
                        help="覆盖精排引擎（ADR-006 对比评估用；local 需已安装 sentence-transformers）")
    args = parser.parse_args()

    from dotenv import load_dotenv

    load_dotenv()
    if args.rerank_engine:
        # 进程内覆盖 settings 单例（不改 .env）——对比跑只影响本次评估
        from config.settings import settings
        settings.RERANK_ENGINE = args.rerank_engine
        print(f"精排引擎覆盖为: {args.rerank_engine}")
    from storage.embedder import embed_texts

    cases = load_golden()
    if args.limit:
        cases = cases[: args.limit]
    modes = ["vector", "rerank"] if args.mode == "both" else [args.mode]

    print(f"黄金集 {len(cases)} 条 × 模式 {modes}（k={list(K_LIST)}，rerank 召回 {RECALL_K}）")
    qvecs = embed_texts([c["query"] for c in cases])  # 全量批量 embed 一次，两管线复用

    rows_by_mode: dict[str, list[dict]] = {}
    summaries: dict[str, dict] = {}
    for mode in modes:
        t0 = time.time()
        rows_by_mode[mode] = run_mode(mode, cases, qvecs, K_LIST)
        summaries[mode] = summarize(rows_by_mode[mode], K_LIST)
        print_summary(mode, summaries[mode], K_LIST)
        print(f"  [{mode}] 耗时 {time.time() - t0:.1f}s")

    if not args.no_save:
        path = save_archive(rows_by_mode, summaries, args.tag)
        print(f"\n存档: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
