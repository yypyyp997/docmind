"""黄金集标注验证器：LLM 出题+预标注的质检闸门。

验证规则（硬伤阻塞，弱标注警告）：
- 硬伤：id 重复 / 缺字段 / 枚举值非法 / 相关文档不存在 / 相关文档不含任何判定关键词
- 弱标注：部分判定关键词在该文档中缺失（判定按"任一关键词命中"计，弱标注可用但应修正）
- docx/pdf 走真实解析链路取文本（与检索命中的 content 同源，标注验证不失真）

批次七：DIFFS 增补 coreference（多轮指代追问，端到端口径 agentic_eval 的切片；
检索层 golden_eval 跳过带 history 的用例，62 条基线保持可比）。

批次十：section_hints 小节级标注核验（ADR-007）——hints 文档必须在金块集合内
（硬伤）；非空 key 必须在该文档至少一个 chunk 的 heading_path 中命中（硬伤，防
手误与语料改版后标注失效）；金块文档缺 hint 为弱标注。key 核验走数据库（与检索
命中同源），不可达时降级为告警跳过，不阻塞其余检查。

用法：python evaluation/validate_golden.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

KB_ROOT = ROOT / "docs" / "kb"
GOLDEN_PATH = ROOT / "evaluation" / "golden_set.jsonl"

DOMAINS = {"internal", "fastapi", "langchain", "mcp", "docker", "pgvector"}
LANGS = {"cn", "en"}
DIFFS = {"literal", "synonym", "cross", "coreference"}  # coreference：多轮指代追问（批次七）
REQUIRED_FIELDS = ("id", "query", "relevant_doc_names", "keywords", "domain", "lang_target", "difficulty")


def doc_text(path: Path) -> str:
    """取文档全文：docx/pdf 走解析器（与入库同源），其余按 UTF-8 文本。"""
    if path.suffix.lower() in {".docx", ".pdf"}:
        from ingest.factory import get_parser

        blocks = get_parser(str(path)).parse(str(path))
        return "\n".join(b.content for b in blocks)
    return path.read_text(encoding="utf-8", errors="ignore")


def kb_headings() -> dict[str, set[str]]:
    """按文档名取全部 chunk 的 heading_path（与检索命中同源，批次十）。

    数据库不可达/驱动缺失时返回空表——小节 key 核验降级为告警跳过，不阻塞其余检查。
    """
    try:
        from storage.db import get_connection

        out: dict[str, set[str]] = {}
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT d.doc_name, c.heading_path FROM chunks c "
                    "JOIN documents d ON c.doc_id = d.id")
                for dn, hp in cur.fetchall():
                    out.setdefault(dn, set()).add(hp or "")
        return out
    except Exception as exc:  # 降级：数据库不可达时其余检查照常跑
        print(f"warn: 小节 key 核验跳过（{exc}）")
        return {}


def main() -> int:
    cases = [
        json.loads(line)
        for line in GOLDEN_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    problems: list[tuple[str, str]] = []  # (级别, 描述)
    seen_ids: set[str] = set()
    all_headings = kb_headings()

    for c in cases:
        cid = c.get("id", "?")
        if cid in seen_ids:
            problems.append(("硬伤", f"{cid}: id 重复"))
        seen_ids.add(cid)
        for key in REQUIRED_FIELDS:
            if key not in c:
                problems.append(("硬伤", f"{cid}: 缺字段 {key}"))
        if c.get("domain") not in DOMAINS:
            problems.append(("硬伤", f"{cid}: domain 非法 {c.get('domain')!r}"))
        if c.get("lang_target") not in LANGS:
            problems.append(("硬伤", f"{cid}: lang_target 非法 {c.get('lang_target')!r}"))
        if c.get("difficulty") not in DIFFS:
            problems.append(("硬伤", f"{cid}: difficulty 非法 {c.get('difficulty')!r}"))
        if not c.get("relevant_doc_names"):
            problems.append(("硬伤", f"{cid}: 无相关文档"))
        if not c.get("keywords"):
            problems.append(("硬伤", f"{cid}: 无判定关键词"))

        for dn in c.get("relevant_doc_names", []):
            f = KB_ROOT / dn
            if not f.exists():
                problems.append(("硬伤", f"{cid}: 文档不存在 {dn}"))
                continue
            text = doc_text(f)
            hit_kws = [kw for kw in c.get("keywords", []) if kw in text]
            miss_kws = [kw for kw in c.get("keywords", []) if kw not in text]
            if not hit_kws:
                problems.append(("硬伤", f"{cid}: {dn} 不含任何关键词 {c.get('keywords')}"))
            elif miss_kws:
                problems.append(("弱标注", f"{cid}: {dn} 缺关键词 {miss_kws}（命中 {hit_kws}）"))

        # 批次十：小节级标注核验
        hints = c.get("section_hints") or []
        missing_hint_docs = set(c.get("relevant_doc_names", [])) - {h.get("doc") for h in hints}
        if missing_hint_docs:
            problems.append(("弱标注", f"{cid}: 金块文档缺 section_hints {sorted(missing_hint_docs)}"))
        for h in hints:
            if h.get("doc") not in c.get("relevant_doc_names", []):
                problems.append(("硬伤", f"{cid}: section_hints 文档不在金块集合 {h.get('doc')!r}"))
                continue
            key = h.get("key") or ""
            if not key or not all_headings:
                continue  # 空串 = 无标题语料的文档级标注，天然合法；库不可达时不核验
            heads = all_headings.get(h.get("doc"), set())
            if not heads:
                problems.append(("弱标注", f"{cid}: {h['doc']} 在库中无 chunk，小节 key {key!r} 未核验"))
            elif not any(key in hp for hp in heads):
                problems.append(("硬伤", f"{cid}: 小节 key {key!r} 在 {h['doc']} 标题中找不到（语料改版后标注失效？）"))

    dom = Counter(c.get("domain") for c in cases)
    diff = Counter(c.get("difficulty") for c in cases)
    lang = Counter(c.get("lang_target") for c in cases)
    n_keyed = sum(1 for c in cases if any(h.get("key") for h in c.get("section_hints") or []))
    n_hints = sum(len(c.get("section_hints") or []) for c in cases)
    uniq = "OK" if len(seen_ids) == len(cases) else "FAIL"

    print(f"共 {len(cases)} 条；id 唯一性: {uniq}")
    print(f"域分布: {dict(dom)}")
    print(f"难度分布: {dict(diff)}")
    print(f"语料语言分布: {dict(lang)}")
    print(f"小节标注: {n_hints} 条 hint，{n_keyed}/{len(cases)} 题带小节级 key（其余为文档级）")

    hard = [p for lvl, p in problems if lvl == "硬伤"]
    soft = [p for lvl, p in problems if lvl == "弱标注"]
    for p in hard:
        print("FAIL:", p)
    for p in soft:
        print("warn:", p)
    print(f"结论: 硬伤 {len(hard)}，弱标注 {len(soft)}")
    return 1 if hard else 0


if __name__ == "__main__":
    sys.exit(main())
