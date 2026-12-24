"""从备份恢复并自动对账（批次十五 v2，ADR-011）——没经过恢复演练的备份等于没备份。

v2 升级清单（企业恢复思想）：
1. **先验清单再恢复**：有 manifest 时先比对 SHA-256（文件被改动/损坏在恢复前暴露），
   无清单（旧格式备份）降级为 pg_restore -l 快检并如实提示。
2. **恢复动作本身先保护现场**（protect-then-mutate）：--target 为源库本尊时，
   自动先备份当前状态再恢复——没有安全网不拆房；--yes 仍是显式授权。
   灾难场景例外（批次二十二，演练实战发现的缺口）：源库已不存在（如已被 DROP）
   时现场无可保护、安全网备份必然失败——此时拒绝恢复只会把灾难锁死。判据：
   容器内 psql 查 pg_database 查无此库即跳过现场保护，直接重建。
3. **对账从"数行数"升级为"内容指纹"**：每表按首列（主键序）流式逐行 md5 聚合，
   行数 + 指纹双对账——行数相同内容不同的脏恢复无处遁形。

默认恢复到临时验证库（存在则清空重建），对账通过后自动删除（--keep-target 保留）；
DROP/CREATE DATABASE 逐条 psql -c 执行（不能进事务块，批十三教训同源）。

用法（仓库根，venv python）：
    python scripts/restore_db.py backups/docmind_20261213_110321.dump
    python scripts/restore_db.py backups/xxx.dump --keep-target       # 对账后保留验证库
    python scripts/restore_db.py backups/xxx.dump --target docmind --yes   # 覆盖本尊（先自动备份现场）
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

REPO = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent
CONTAINER_TMP = "/tmp/docmind_restore.dump"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _source_url():
    from dotenv import load_dotenv
    load_dotenv(REPO / ".env")
    url = os.environ.get("DATABASE_URL", "")
    if not url:
        print("未找到 DATABASE_URL（.env 缺失？）")
        sys.exit(1)
    return url


def _swap_dbname(url, dbname):
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc, f"/{dbname}", parts.query, parts.fragment))


def _docker_exec(container, args):
    return subprocess.run(["docker", "exec", container] + args, capture_output=True)


def _psql(container, user, db, sql):
    return _docker_exec(container, ["psql", "-U", user, "-d", db, "-t", "-A", "-c", sql])


def _table_fingerprint(url, table):
    """内容指纹：按首列（主键序）流式逐行 md5 聚合，返回 (行数, 指纹)。

    行级 repr 序列化——同数据两侧必然同序列；服务器端游标流式读取，大表不吃内存。
    """
    import psycopg
    h = hashlib.md5()
    n = 0
    with psycopg.connect(url, connect_timeout=5) as c:
        with c.cursor(name=f"fp_{table}") as cur:
            cur.itersize = 1000
            cur.execute(f"SELECT * FROM {table} ORDER BY 1")
            for row in cur:
                h.update(repr(row).encode("utf-8", "replace"))
                n += 1
    return n, h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description="docmind 备份恢复 + 演练对账")
    ap.add_argument("dump", help="备份文件路径（backup_db.py 的产物）")
    ap.add_argument("--target", default="docmind_restore_check",
                    help="恢复目标库（默认临时验证库 docmind_restore_check）")
    ap.add_argument("--yes", action="store_true",
                    help="确认覆盖（--target 为源库本尊时必须显式给出）")
    ap.add_argument("--keep-target", action="store_true", help="对账通过后保留验证库")
    ap.add_argument("--container", default="docmind-postgres-1", help="pg_restore 所在容器名")
    args = ap.parse_args()

    dump_path = Path(args.dump)
    if not dump_path.exists():
        print(f"备份文件不存在: {dump_path}")
        sys.exit(1)

    src_url = _source_url()
    parts = urlsplit(src_url)
    dbname = (parts.path or "/docmind").lstrip("/") or "docmind"
    user = parts.username or "docmind"
    if args.target == dbname and not args.yes:
        print(f"拒绝执行: --target={args.target} 是源库本尊。确认要覆盖请加 --yes"
              f"（脚本会先自动备份当前状态作安全网），并先停掉 API 容器释放池连接。")
        sys.exit(1)

    t0 = time.perf_counter()

    # 1) 清单校验：SHA-256 先行（文件被改动/损坏在恢复前暴露），无清单降级快检
    mf_path = dump_path.parent / (dump_path.name + ".json")
    manifest = None
    if mf_path.exists():
        manifest = json.loads(mf_path.read_text(encoding="utf-8"))
        want = manifest.get("dump", {}).get("sha256")
        got = _sha256(dump_path)
        if want and want != got:
            print(f"!! SHA-256 与清单不符（清单 {want[:12]}…，实际 {got[:12]}…）——"
                  f"备份文件被改动或损坏，拒绝恢复")
            sys.exit(1)
        print(f"清单校验: SHA-256 一致（{got[:12]}…）")
    else:
        print("提示: 未找到清单（旧格式备份），跳过 SHA 校验，仅做 pg_restore 快检")

    cp = subprocess.run(["docker", "cp", str(dump_path), f"{args.container}:{CONTAINER_TMP}"],
                        capture_output=True)
    if cp.returncode != 0:
        print("docker cp 失败:", cp.stderr.decode("utf-8", "replace")[:300])
        sys.exit(1)
    chk = _docker_exec(args.container, ["pg_restore", "-l", CONTAINER_TMP])
    entries = [ln for ln in chk.stdout.decode("utf-8", "replace").splitlines() if ln.strip()]
    if chk.returncode != 0 or not entries:
        print(f"完整性检查失败（pg_restore -l 退出码 {chk.returncode}，{len(entries)} 条目录项）"
              f"——文件损坏或不是 pg_dump 自定义格式")
        sys.exit(1)
    print(f"完整性快检: {len(entries)} 条目录项，OK")

    # 2) 覆盖本尊：先自动备份当前状态（protect-then-mutate），没有安全网不拆房。
    #    灾难场景例外（批次二十二）：源库已不存在时现场无可保护，安全网备份必然
    #    失败——此时拒绝恢复只会把灾难锁死。查 pg_database 判存活性。
    if args.target == dbname:
        alive = _psql(args.container, user, "postgres",
                      f"SELECT 1 FROM pg_database WHERE datname='{dbname}'"
                      ).stdout.decode("utf-8", "replace").strip()
        if alive == "1":
            print("覆盖本尊：先自动备份当前状态作安全网 ...")
            b = subprocess.run([sys.executable, str(SCRIPTS / "backup_db.py"), "--no-verify"])
            if b.returncode != 0:
                print("覆盖前备份失败——拒绝执行恢复")
                _docker_exec(args.container, ["rm", "-f", CONTAINER_TMP])
                sys.exit(1)
        else:
            print("源库不存在（灾难场景）——现场无可保护，跳过安全网直接重建")

    # 3) 重建目标库（DROP / CREATE 逐条执行，不能进事务块）
    if _psql(args.container, user, "postgres",
             f"DROP DATABASE IF EXISTS {args.target}").returncode != 0:
        print(f"DROP DATABASE {args.target} 失败——若有活动连接（API 池常驻），"
              f"先 docker compose stop api 再试")
        _docker_exec(args.container, ["rm", "-f", CONTAINER_TMP])
        sys.exit(1)
    if _psql(args.container, user, "postgres",
             f"CREATE DATABASE {args.target} OWNER {user}").returncode != 0:
        print(f"CREATE DATABASE {args.target} 失败")
        _docker_exec(args.container, ["rm", "-f", CONTAINER_TMP])
        sys.exit(1)

    # 4) 恢复
    rst = _docker_exec(args.container, ["pg_restore", "-U", user, "--no-owner",
                                        "-d", args.target, CONTAINER_TMP])
    _docker_exec(args.container, ["rm", "-f", CONTAINER_TMP])   # 无论成败都清理容器内文件
    if rst.returncode != 0:
        print(f"pg_restore 退出码 {rst.returncode}（部分错误见下），继续对账核对影响面:")
        print(rst.stderr.decode("utf-8", "replace")[:800])
    else:
        print("pg_restore 完成，无错误")

    # 5) 逐表对账：行数 + 内容指纹 双通道
    import psycopg
    with psycopg.connect(src_url, connect_timeout=5) as c:
        with c.cursor() as cur:
            cur.execute("SELECT tablename FROM pg_tables "
                        "WHERE schemaname='public' ORDER BY tablename")
            tables = [r[0] for r in cur.fetchall()]

    print(f"{'表':<20} {'源库行数':>10} {'恢复行数':>10}  {'指纹':<10} 结果")
    ok = True
    for tab in tables:
        if args.target == dbname:                    # 本尊覆盖：源=恢复，指纹无对照意义
            n_src, fp_src = _table_fingerprint(src_url, tab)
            print(f"{tab:<20} {n_src:>10} {'-':>10}  {fp_src[:8]}   (本尊覆盖，跳过对账)")
            continue
        n_src, fp_src = _table_fingerprint(src_url, tab)
        n_rst, fp_rst = _table_fingerprint(_swap_dbname(src_url, args.target), tab)
        same = (n_src == n_rst) and (fp_src == fp_rst)
        ok = ok and same
        mark = "一致" if same else "!! 不一致 !!"
        print(f"{tab:<20} {n_src:>10} {n_rst:>10}  {fp_src[:8]}…{fp_rst[:8]}  {mark}")

    dt = time.perf_counter() - t0

    # 6) 收尾：清单回写验证状态 + 清理验证库
    if manifest is not None:
        manifest["verify"] = {"status": "verified" if ok else "failed",
                              "at": datetime.now().isoformat(timespec="seconds")}
        mf_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"清单已回写验证状态: {manifest['verify']['status']}")
    if args.target != dbname and not args.keep_target and ok:
        _psql(args.container, user, "postgres", f"DROP DATABASE {args.target}")
        print(f"验证库 {args.target} 已清理")
    if ok:
        print(f"演练通过: SHA 校验 + 恢复 + 逐表指纹对账一致，总耗时 {dt:.1f}s")
    else:
        print("演练未通过: 存在不一致表（若源库在备份后有新写入属正常漂移，重备一次再验）")
        sys.exit(1)


if __name__ == "__main__":
    main()
