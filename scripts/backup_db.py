"""数据库备份（批次十五 v2，ADR-011）：清单审计 + 备份即演练 + GFS 分代保留。

企业备份思想在单机规模上的完整表达（四件套，缺一不可）：
1. **可审计**：每份备份配 manifest（JSON sidecar）——SHA-256、源库、pg_dump/服务器
   版本、表行数快照、耗时、验证状态。备份资产可查可追溯，不只是"有个文件"。
2. **备份即演练**：落盘后自动恢复到临时验证库逐表对账（--no-verify 跳过）——验证
   不过的备份按"不可用"处理（退出码 2）。没验证过的备份只是看起来存在。
3. **分代保留（GFS 祖孙三代）**：日备 7 / 周备 4 / 月备 2，按日期分桶留每代最新——
   覆盖"昨天误删但上周的还在"的经典场景；24 小时内的备份全部保留（热窗口）。
4. **语料同刻打包**：默认打包 docs/kb——语料虽已入 git（208 文件，含 licenses 与
   SOURCES.md），但 DB 快照必须和"产出这份 chunks 的语料版本"绑在同一份清单里，
   恢复时一致性才说得清；manifest 记录语料 zip 指纹 + 语料当前 git commit 与
   未提交文件数（>0 时 zip 才是该语料状态的权威副本）；--no-corpus 跳过。

为什么走 docker exec：本机 venv 只有 psycopg（纯 Python 驱动，不带 pg_dump），pg_dump
在 docmind-postgres-1 容器里；二进制流经 subprocess 管道直落文件——不能经 PowerShell
的 > 重定向（文本编码破坏二进制流，PS 5.1 实测）。

用法（仓库根，venv python）：
    python scripts/backup_db.py                          # 备份 + 语料打包 + 自动演练 + 分代清理
    python scripts/backup_db.py --list                   # 查看备份库存（清单摘要 + 新鲜度）
    python scripts/backup_db.py --no-verify              # 只备份不演练（不推荐）
    python scripts/backup_db.py --no-corpus              # 语料不打包（仅 DB）
    python scripts/backup_db.py --corpus-dir D:\\corpus  # 语料目录自定义（默认 docs/kb）
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import zipfile
from collections import OrderedDict
from datetime import date, datetime
from pathlib import Path
from urllib.parse import urlsplit

REPO = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _conn_params():
    """从 .env 的 DATABASE_URL 解析连接信息；环境变量优先（演练时可内联注入）。"""
    from dotenv import load_dotenv
    load_dotenv(REPO / ".env")
    url = os.environ.get("DATABASE_URL", "")
    parts = urlsplit(url)
    dbname = (parts.path or "/docmind").lstrip("/") or "docmind"
    user = parts.username or "docmind"
    return url, dbname, user


def _docker_exec(container, args):
    return subprocess.run(["docker", "exec", container] + args, capture_output=True)


def _server_versions(container, user, dbname):
    dump_v = _docker_exec(container, ["pg_dump", "--version"]).stdout.decode("utf-8", "replace").strip()
    srv_v = _docker_exec(container, ["psql", "-U", user, "-d", dbname, "-t", "-A",
                                     "-c", "SHOW server_version"]).stdout.decode("utf-8", "replace").strip()
    return dump_v, srv_v


def _git_info(repo: Path, corpus: Path):
    """语料版本锚点：当前 commit + 语料目录未提交文件数（>0 时 zip 才是该语料状态的权威副本）。"""
    def _run(*a):
        return subprocess.run(["git", "-C", str(repo), *a],
                              capture_output=True).stdout.decode("utf-8", "replace").strip()
    commit = _run("rev-parse", "--short=10", "HEAD")
    if not commit:
        return None, 0
    try:
        rel = corpus.resolve().relative_to(repo.resolve()).as_posix()
    except ValueError:
        return commit, 0
    out = _run("status", "--porcelain", rel)
    return commit, len([ln for ln in out.splitlines() if ln.strip()])


def _table_counts(url):
    import psycopg
    counts = {}
    with psycopg.connect(url, connect_timeout=5) as c:
        with c.cursor() as cur:
            cur.execute("SELECT tablename FROM pg_tables WHERE schemaname='public' ORDER BY 1")
            tables = [r[0] for r in cur.fetchall()]
            for t in tables:
                cur.execute(f"SELECT count(*) FROM {t}")
                counts[t] = cur.fetchone()[0]
    return counts


def _gfs_prune(out_dir: Path, dbname: str, args):
    """GFS 祖孙三代清理：以"备份代"（同一时间戳的全部文件）为单位。

    选择规则（并集保留，其余删除）：今天的热窗口全保；日代 = 最近 N 天每天最新一代；
    周代 = 最近 N 个 ISO 周每周最新一代；月代 = 最近 N 个自然月每月最新一代。
    """
    runs = {}
    for p in out_dir.iterdir():
        m = re.match(r"^(\w+)_(\d{8})_(\d{6})\.(dump|zip)(\.json)?$", p.name)
        if not m:
            continue
        ts = m.group(2) + "_" + m.group(3)
        runs.setdefault(ts, {"date": datetime.strptime(m.group(2), "%Y%m%d").date(),
                             "files": [], "is_db": False})
        runs[ts]["is_db"] = runs[ts]["is_db"] or (m.group(1) == dbname)  # 同代任一文件是 DB 备份即整代为 DB 代（首个文件不能定代性）
        runs[ts]["files"].append(p)

    def _newest_ts(day):
        cands = [ts for ts, r in runs.items() if r["date"] == day and r["is_db"]]
        return max(cands) if cands else None

    today = date.today()
    keep_ts = {ts for ts, r in runs.items()
               if r["is_db"] and (today - r["date"]).days == 0}          # 24h 热窗口
    dates = sorted({r["date"] for r in runs.values() if r["is_db"]}, reverse=True)
    for d in dates[:args.keep_daily]:                                     # 日代
        ts = _newest_ts(d)
        if ts:
            keep_ts.add(ts)
    by_week = OrderedDict()
    for d in dates:                                                       # 周代
        by_week.setdefault(d.isocalendar()[:2], []).append(d)
    for i, (_, ds) in enumerate(by_week.items()):
        if i >= args.keep_weekly:
            break
        ts = _newest_ts(ds[0])
        if ts:
            keep_ts.add(ts)
    by_month = OrderedDict()
    for d in dates:                                                       # 月代
        by_month.setdefault((d.year, d.month), []).append(d)
    for i, (_, ds) in enumerate(by_month.items()):
        if i >= args.keep_monthly:
            break
        ts = _newest_ts(ds[0])
        if ts:
            keep_ts.add(ts)

    removed = 0
    for ts, r in sorted(runs.items()):
        if ts not in keep_ts:
            for p in r["files"]:
                p.unlink()
                removed += 1
            print(f"分代清理: 删除 {ts} 代（{len(r['files'])} 个文件）")
    print(f"分代保留（日{args.keep_daily}/周{args.keep_weekly}/月{args.keep_monthly}）: "
          f"现存 {len(keep_ts)} 代，清理 {removed} 个文件")


def _cmd_backup(args):
    url, dbname, user = _conn_params()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    dump_file = out_dir / f"{dbname}_{stamp}.dump"

    t0 = time.perf_counter()
    print(f"[1/4] pg_dump {dbname}（容器 {args.container}，自定义格式）...", flush=True)
    proc = subprocess.run(["docker", "exec", args.container, "pg_dump", "-U", user,
                           "-Fc", "-d", dbname], capture_output=True)
    if proc.returncode != 0 or not proc.stdout:
        print(f"备份失败: pg_dump 退出码 {proc.returncode}")
        if proc.stderr:
            print("stderr:", proc.stderr.decode("utf-8", "replace")[:500])
        sys.exit(1)
    dump_file.write_bytes(proc.stdout)
    print(f"      {dump_file.name}  {len(proc.stdout) / 1048576:.1f} MB  "
          f"{time.perf_counter() - t0:.1f}s")

    dump_v, srv_v = _server_versions(args.container, user, dbname)
    tables = _table_counts(url)
    print(f"      表行数快照: {tables}")

    corpus_info = None
    corpus_src = Path(args.corpus_dir) if args.corpus_dir else REPO / "docs" / "kb"
    if args.no_corpus:
        print("[2/4] 语料不打包（--no-corpus；文本内容已含于 DB 备份）")
    elif not corpus_src.is_dir():
        print(f"[2/4] 语料目录不存在: {corpus_src}，跳过打包")
    else:
        print(f"[2/4] 打包语料 {corpus_src} ...", flush=True)
        zip_file = out_dir / f"corpus_{stamp}.zip"
        n = 0
        with zipfile.ZipFile(zip_file, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(corpus_src.rglob("*")):
                if p.is_file():
                    z.write(p, p.relative_to(corpus_src))
                    n += 1
        commit, dirty = _git_info(REPO, corpus_src)
        corpus_info = {"file": zip_file.name, "size_bytes": zip_file.stat().st_size,
                       "sha256": _sha256(zip_file), "files": n,
                       "source_dir": str(corpus_src),
                       "git_commit": commit, "git_uncommitted_files": dirty}
        print(f"      {zip_file.name}  {n} 个文件  "
              f"{corpus_info['size_bytes'] / 1048576:.1f} MB"
              + (f"  git:{commit}（未提交 {dirty}）" if commit else ""))

    manifest = {
        "schema": "docmind-backup-manifest/1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_db": dbname,
        "pg_dump_version": dump_v,
        "server_version": srv_v,
        "dump": {"file": dump_file.name, "size_bytes": dump_file.stat().st_size,
                 "sha256": _sha256(dump_file), "tables": tables},
        "corpus": corpus_info,
        "duration_s": round(time.perf_counter() - t0, 1),
        "keep_policy": {"daily": args.keep_daily, "weekly": args.keep_weekly,
                        "monthly": args.keep_monthly},
        "verify": {"status": "skipped" if args.no_verify else "pending"},
    }
    mf = out_dir / f"{dump_file.name}.json"
    mf.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[3/4] 清单已落盘: {mf.name}（SHA-256 + 表快照 + 保留策略）", flush=True)

    rc = 0
    if not args.no_verify:
        print("[4/4] 备份即演练：自动恢复到临时验证库逐表对账 ...", flush=True)
        rst = subprocess.run([sys.executable, str(SCRIPTS / "restore_db.py"), str(dump_file)])
        manifest["verify"] = {"status": "verified" if rst.returncode == 0 else "failed",
                              "at": datetime.now().isoformat(timespec="seconds")}
        mf.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        if rst.returncode != 0:
            print("!! 演练未通过：此备份按不可用处理（文件保留供排查，勿删），先排障再重备")
            rc = 2
        else:
            print("    演练通过，清单已标记 verified")

    _gfs_prune(out_dir, dbname, args)
    sys.exit(rc)


def _cmd_list(args):
    url, dbname, _ = _conn_params()
    out_dir = Path(args.out_dir)
    mfs = sorted(out_dir.glob(f"{dbname}_*.dump.json"), reverse=True)
    if not mfs:
        print(f"备份库存为空（{out_dir}）——还没有带清单的备份")
        return
    print(f"备份库存（{out_dir}，{len(mfs)} 份清单）：")
    for mf in mfs:
        m = json.loads(mf.read_text(encoding="utf-8"))
        d = m.get("dump", {})
        cor = m.get("corpus")
        v = m.get("verify", {}).get("status", "?")
        cor_s = (f"含语料({cor['file']}, {cor['files']}文件, git:{cor.get('git_commit', '?')})"
                 if cor else "未含语料")
        print(f"  {m['created_at']}  {d['file']}  {d['size_bytes'] / 1048576:.1f}MB  "
              f"sha256:{d['sha256'][:12]}  演练:{v}  {cor_s}")
    latest = json.loads(mfs[0].read_text(encoding="utf-8"))
    age_h = (datetime.now() - datetime.fromisoformat(latest["created_at"])).total_seconds() / 3600
    if age_h > 36:
        print(f"!! 最新备份距今 {age_h:.0f} 小时（超过 36h 视为过期，建议立即补备）")
    else:
        print(f"最新备份距今 {age_h:.1f} 小时（新鲜度 OK）")


def main():
    ap = argparse.ArgumentParser(
        description="docmind 数据库备份（清单审计 + 备份即演练 + GFS 分代保留）")
    ap.add_argument("--list", action="store_true", help="查看备份库存（清单摘要 + 新鲜度）")
    ap.add_argument("--out-dir", default=str(REPO / "backups"),
                    help="备份目录（默认 <仓库>/backups）")
    ap.add_argument("--container", default="docmind-postgres-1", help="pg_dump 所在容器名")
    ap.add_argument("--no-verify", action="store_true", help="跳过自动演练（不推荐）")
    ap.add_argument("--corpus-dir", default="",
                    help="语料目录（默认 docs/kb；打包为 zip 并入清单）")
    ap.add_argument("--no-corpus", action="store_true", help="语料不打包（仅 DB）")
    ap.add_argument("--keep-daily", type=int, default=7, help="日代保留天数（默认 7）")
    ap.add_argument("--keep-weekly", type=int, default=4, help="周代保留周数（默认 4）")
    ap.add_argument("--keep-monthly", type=int, default=2, help="月代保留月数（默认 2）")
    args = ap.parse_args()
    if args.list:
        _cmd_list(args)
    else:
        _cmd_backup(args)


if __name__ == "__main__":
    main()
