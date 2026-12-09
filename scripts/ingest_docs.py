"""知识库批量入库 / 全量重建：语料进库的唯一通道（见《知识库入库与运营管理》规范五）。

用法：
    python scripts/ingest_docs.py --dry-run                              # 清单模式：列将入库文件，不连库、不调外部 API
    python scripts/ingest_docs.py                                        # 增量同步：入库磁盘新增/哈希变化的文件，并对账磁盘-库差异
    python scripts/ingest_docs.py --rebuild --yes                        # 全量重建：清空文档与块表后按磁盘语料重建（破坏性，需二次确认）
    python scripts/ingest_docs.py --rebuild --yes --only team/mcp-en     # 只重建指定前缀（须以分组目录开头）

设计要点：
    1. doc_name = 相对 docs/kb 的 POSIX 路径（如 team/mcp-en/mcp-intro.md），全局结构化唯一。
       旧实现 doc_name 跟随传入目录（相对 base），同一文件换目录即换名、跨域同名互相覆盖——已废弃。
    2. 分组 = doc_name 首段（public/team/restricted）；批次十一 ACL 按该前缀鉴权
       （ADR-008：检索层 SQL 白名单收窄，api 层档位→分组映射）。
       不在分组目录下的语料文件一律跳过并列出，不静默入库。
    3. 全量重建以磁盘为唯一事实源：清空 documents/chunks 后重建，顺带清掉历史漂移行
       （如旧路径残留 tutorial\\testing.md）。清库是破坏性操作：--rebuild 必须搭配 --yes 才执行。
    4. 增量模式只增不删（对账告警提示漂移），删除走 API 或全量重建——脚本保持幂等可重放。
    5. 哈希一律按文件字节计算（文本与二进制统一、deterministic），与 api /api/ingest 的文本哈希互不混用。
    6. 入库提交成功后 save_document 内部 bump_kb_version 使响应缓存失效；rebuild 结束再兜底 bump 一次。
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

KB_ROOT = REPO_ROOT / "docs" / "kb"
GROUPS = ("public", "team", "restricted")


def classify(path: Path) -> tuple[str | None, str | None]:
    """返回 (分组, doc_name)；不在 public/team/restricted 之下返回 (None, None)。"""
    try:
        rel = path.relative_to(KB_ROOT)
    except ValueError:
        return None, None
    parts = rel.parts
    if len(parts) < 2 or parts[0] not in GROUPS:
        return None, None
    return parts[0], rel.as_posix()


def iter_corpus_files() -> tuple[list[Path], list[Path]]:
    """收集 docs/kb 分组目录下解析器支持的文件；返回 (语料文件, 忽略文件)。"""
    from ingest.factory import _PARSER_DICT

    files: list[Path] = []
    skipped: list[Path] = []
    for p in sorted(KB_ROOT.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in _PARSER_DICT:
            continue
        group, _ = classify(p)
        if group is None:
            skipped.append(p)
            continue
        files.append(p)
    return files, skipped


def file_hash(path: Path) -> str:
    """文件字节哈希：对文本与二进制格式统一、deterministic。"""
    return hashlib.md5(path.read_bytes()).hexdigest()


def ingest_one(path: Path, doc_name: str) -> tuple[str, int]:
    """单文件走 解析→切分→哈希→save_document 链路，返回 (状态, chunk 数)。"""
    from chunking.splitter import split_blocks
    from ingest.factory import get_parser
    from storage.document_store import save_document

    blocks = get_parser(str(path)).parse(str(path))
    chunks = split_blocks(blocks)
    saved = save_document(doc_name, chunks, content_hash=file_hash(path))
    if saved == 0:
        return "skipped", 0
    return "ok", saved


def ingest_batch(files: list[Path]) -> tuple[int, int, int, list[str]]:
    """批量入库，逐条打印；单文件失败不阻断批次。返回 (ok, skip, fail, 失败清单)。"""
    ok = skip = fail = 0
    failures: list[str] = []
    total = len(files)
    for i, path in enumerate(files, 1):
        _, doc_name = classify(path)
        if doc_name is None:
            fail += 1
            failures.append(f"{path}: 不在分组目录下")
            continue
        try:
            status, n = ingest_one(path, doc_name)
            if status == "skipped":
                skip += 1
                print(f"  [跳过] {doc_name}（内容未变）")
            else:
                ok += 1
                print(f"  [入库] {doc_name} ({n} chunks)")
        except Exception as e:
            fail += 1
            failures.append(f"{doc_name}: {type(e).__name__}: {str(e)[:100]}")
            print(f"  [失败] {doc_name}: {type(e).__name__}: {str(e)[:80]}")
        if i % 25 == 0:
            print(f"  进度 {i}/{total}")
    return ok, skip, fail, failures


def run_dry_run(files: list[Path], skipped: list[Path]) -> None:
    """清单模式：不连数据库、不解析文件、不调用向量化。"""
    from collections import Counter

    from ingest.factory import get_parser

    print(f"KB 根目录: {KB_ROOT}")
    print(f"将入库文件: {len(files)} 个；忽略: {len(skipped)} 个")
    by_group: dict[str, Counter] = {}
    for p in files:
        group, doc_name = classify(p)
        assert group is not None and doc_name is not None
        parser_name = type(get_parser(str(p))).__name__
        by_group.setdefault(group, Counter())[f"{p.suffix.lower()}({parser_name})"] += 1
    for group in GROUPS:
        counter = by_group.get(group)
        if not counter:
            print(f"  [{group}] 0 个")
            continue
        detail = ", ".join(f"{k}×{v}" for k, v in sorted(counter.items()))
        print(f"  [{group}] {sum(counter.values())} 个  {detail}")
    if skipped:
        print("忽略清单:")
        for p in skipped[:20]:
            print(f"  - {p.relative_to(KB_ROOT).as_posix()}")
    print("dry-run 结束：未连接数据库、未调用解析与向量化。")


def run_incremental(files: list[Path]) -> int:
    """增量同步：只入库新增/哈希变化的文件；对账打印库中多出的漂移行（不删除）。"""
    from storage.db import init_tables
    from storage.document_store import list_documents

    init_tables()
    started = time.time()
    ok, skip, fail, failures = ingest_batch(files)
    disk_names = {classify(p)[1] for p in files}
    stored = {d["doc_name"] for d in list_documents()}
    drift = sorted(stored - disk_names)
    print(f"增量完成: 入库 {ok}，跳过 {skip}，失败 {fail}，耗时 {time.time() - started:.1f}s")
    if drift:
        print(f"⚠ 对账发现 {len(drift)} 条漂移（库中有、磁盘无；增量模式不删除）:")
        for name in drift[:20]:
            print(f"  - {name}")
        if len(drift) > 20:
            print(f"  ...共 {len(drift)} 条")
        print("  → 运行 --rebuild --yes 全量重建可一键消除。")
    if failures:
        print("失败清单:")
        for line in failures:
            print(f"  - {line}")
    return 1 if fail else 0


def run_rebuild(files: list[Path], only: str | None) -> int:
    """全量重建：清空（或清空前缀）后按磁盘语料重建；磁盘是唯一事实源。"""
    from storage.cache import bump_kb_version
    from storage.db import get_connection, init_tables
    from storage.document_store import list_documents

    init_tables()
    before = len(list_documents())
    with get_connection() as conn:
        with conn.cursor() as cur:
            if only:
                cur.execute(
                    "DELETE FROM chunks WHERE doc_id IN "
                    "(SELECT id FROM documents WHERE doc_name LIKE %s)",
                    (only + "%",),
                )
                cur.execute("DELETE FROM documents WHERE doc_name LIKE %s", (only + "%",))
                print(f"已清空前缀 {only!r} 下的文档与块（重建前库内文档总数 {before}）")
            else:
                cur.execute("DELETE FROM chunks")
                cur.execute("DELETE FROM documents")
                print(f"已清空 documents/chunks（重建前 {before} 篇）")
        conn.commit()

    started = time.time()
    ok, skip, fail, failures = ingest_batch(files)
    bump_kb_version()  # rebuild 兜底：清空+重建后缓存整体失效（save_document 已逐篇 bump，幂等再保一次）

    stored = {d["doc_name"] for d in list_documents()}
    disk_names = {classify(p)[1] for p in files}
    drift = sorted(stored - disk_names)
    print(f"重建完成: 入库 {ok}，跳过 {skip}，失败 {fail}，耗时 {time.time() - started:.1f}s")
    if drift:
        print(f"⚠ 重建后仍有 {len(drift)} 条库内文档不在磁盘清单（多为本次入库失败遗留）:")
        for name in drift[:20]:
            print(f"  - {name}")
    if failures:
        print("失败清单:")
        for line in failures:
            print(f"  - {line}")
    return 1 if fail else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="知识库批量入库 / 全量重建（唯一入库通道）")
    parser.add_argument("--dry-run", action="store_true", help="只列清单，不连库、不调外部 API")
    parser.add_argument("--rebuild", action="store_true", help="全量重建：先清空再入库（破坏性）")
    parser.add_argument("--yes", action="store_true", help="--rebuild 的二次确认")
    parser.add_argument("--only", metavar="PREFIX", help="只处理该 doc_name 前缀（须以分组目录开头，如 team/mcp-en）")
    args = parser.parse_args()

    if not KB_ROOT.exists():
        print(f"语料目录不存在: {KB_ROOT}")
        return 2
    if args.only and not any(args.only == g or args.only.startswith(g + "/") for g in GROUPS):
        print(f"--only 前缀必须以分组目录开头（{'/'.join(GROUPS)}），收到: {args.only!r}")
        return 2

    files, skipped = iter_corpus_files()
    if args.dry_run:
        run_dry_run(files, skipped)
        return 0
    if args.rebuild and not args.yes:
        print("⚠ 全量重建将清空 documents/chunks 后按磁盘语料重建（破坏性操作）。")
        print("  确认执行请追加 --yes；先预览清单可用 --dry-run。")
        return 2
    if args.rebuild:
        return run_rebuild(files, args.only)
    return run_incremental(files)


if __name__ == "__main__":
    sys.exit(main())
