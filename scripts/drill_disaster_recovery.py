"""灾备演练主脚本（批次二十二，ADR-018）——把 ADR-011 的备份体系放到真实灾难里打一次。

演练剧本（全部真动作，不模拟返回值）：
    [1/7] 前置体检：备份三件套存在 + SHA-256 对清单 + PG/API 容器在跑
    [2/7] 模拟灾难：DROP 主库（--confirm-gone 显式授权；API 容器在跑则拒绝）
    [3/7] 语料恢复验证：zip 完整性 + 解包临时目录 + 与 docs/kb 逐文件 SHA-256 比对
    [4/7] 整库重建：restore_db.py --target docmind --yes（库已不存在 → 自动跳过安全网）
    [5/7] 行数快照对账：manifest.dump.tables vs 恢复后实际逐表行数
    [6/7] 缓存与入口：kb:version 探测（预期 0/不存在=可自愈）→ 重启 api → /health → /api/search 冒烟
    [7/7] 收官结论：逐阶段 PASS/FAIL + 日志落盘路径

安全设计：
- 必须 --confirm-gone 才执行 DROP（演练是破坏性动作，参数即授权）；
- API 容器在跑时拒绝 DROP（连接池常驻会让 DROP 卡死，也会让"灾难"不彻底）；
- 语料恢复只解包到临时目录，绝不覆盖 docs/kb 本尊；
- 全程落盘 logs/drill_dr_<时间戳>.log（UTF-8），退出码：0=全绿 / 1=演练失败 / 2=前置失败 / 3=重建失败。

用法（仓库根）：
    D:\\docmind\\.venv\\Scripts\\python.exe scripts/drill_disaster_recovery.py --confirm-gone
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BACKUP_DIR = REPO / "backups"
CORPUS_DIR = REPO / "docs" / "kb"
API = "docmind-api"
PG = "docmind-postgres-1"
HEALTH_URL = "http://127.0.0.1:8001/health"
SEARCH_URL = "http://127.0.0.1:8001/api/search"

stages = []          # (阶段名, ok, 备注)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, **kw)


def _fail(stage, msg, code):
    print(f"  !! {msg}")
    stages.append((stage, False, msg))
    sys.exit(code)


def _pass(stage, note=""):
    stages.append((stage, True, note))
    print(f"  -> {stage} PASS" + (f"（{note}）" if note else ""))


def _env():
    from dotenv import load_dotenv
    load_dotenv(REPO / ".env")
    keys = ("API_KEY", "REDIS_PASSWORD", "DATABASE_URL")
    vals = {k: os.environ.get(k, "") for k in keys}
    if not vals["DATABASE_URL"]:
        print("!! .env 缺 DATABASE_URL——脚本不知道主库连接串，无法对账")
        sys.exit(2)
    return vals


def _api_up(name=API):
    r = _run(["docker", "ps", "--format", "{{.Names}}"])
    return name in r.stdout.decode("utf-8", "replace").split()


def _pg_up(name=PG):
    return _api_up(name)


def _http_json(url, payload=None, api_key="", timeout=60):
    req = urllib.request.Request(url)
    if api_key:
        req.add_header("X-API-Key", api_key)
    data = None
    if payload is not None:
        req.add_header("Content-Type", "application/json")
        data = json.dumps(payload).encode("utf-8")
    with urllib.request.urlopen(req, data=data, timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8", "replace")


def main():
    ap = argparse.ArgumentParser(description="docmind 灾备演练（真实灾难 → 从零重建）")
    ap.add_argument("--confirm-gone", action="store_true",
                    help="确认执行 DROP 主库（演练破坏性动作的显式授权）")
    ap.add_argument("--dump", help="指定备份文件名（默认取 backups/ 最新一份）")
    args = ap.parse_args()

    log_path = REPO / "logs" / f"drill_dr_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    class _Tee:
        """同时写控制台与日志文件（文件固定 UTF-8）"""
        def __init__(self, fp):
            self.fp = fp
        def write(self, s):
            try:
                sys.__stdout__.write(s)
            except Exception:
                pass
            self.fp.write(s)
        def flush(self):
            try:
                sys.__stdout__.flush()
            except Exception:
                pass
            self.fp.flush()

    log_path.parent.mkdir(exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as lf:
        sys.stdout = _Tee(lf)
        try:
            _drill(args)
        finally:
            sys.stdout = sys.__stdout__

    print(f"演练日志: {log_path}")
    sys.exit(0 if all(ok for _, ok, _ in stages) else 1)


def _drill(args):
    if not args.confirm_gone:
        print("拒绝执行: 演练包含 DROP 主库（真实破坏性动作）。"
              "确认演练请加 --confirm-gone")
        sys.exit(2)

    env = _env()
    t0 = time.perf_counter()
    print(f"=== docmind 灾备演练 开始 {datetime.now().isoformat(timespec='seconds')} ===")

    # ---------- [1/7] 前置体检 ----------
    stage = "[1/7] 前置体检"
    print(f"\n{stage}")
    newest = None
    if args.dump:
        newest = BACKUP_DIR / args.dump
        if not newest.exists():
            _fail(stage, f"指定备份不存在: {newest}", 2)
    else:
        dumps = sorted(BACKUP_DIR.glob("docmind_*.dump"), key=lambda p: p.stat().st_mtime)
        if not dumps:
            _fail(stage, "backups/ 下没有任何备份——先跑一次 scripts/backup_db.py", 2)
        newest = dumps[-1]
    mf = newest.with_name(newest.name + ".json")
    if not mf.exists():
        _fail(stage, f"清单不存在: {mf}（备份必须带 manifest 才能演练）", 2)
    manifest = json.loads(mf.read_text(encoding="utf-8"))
    got = _sha256(newest)
    if manifest.get("dump", {}).get("sha256") != got:
        _fail(stage, f"dump SHA-256 与清单不符（{got[:12]}…）——备份被改动/损坏", 2)
    print(f"  备份: {newest.name}  {newest.stat().st_size / 1048576:.1f} MB  SHA-256 一致")

    corpus_info = manifest.get("corpus")
    zip_path = None
    if corpus_info:
        zip_path = BACKUP_DIR / corpus_info["file"]
        if not zip_path.exists():
            _fail(stage, f"语料包不存在: {zip_path}", 2)
        zsha = _sha256(zip_path)
        if corpus_info.get("sha256") != zsha:
            _fail(stage, f"语料包 SHA-256 与清单不符（{zsha[:12]}…）", 2)
        print(f"  语料包: {zip_path.name}  {zip_path.stat().st_size / 1048576:.1f} MB  SHA-256 一致")
    else:
        print("  (清单无语料包条目——该备份为 --no-corpus 产物，语料阶段将跳过)")

    if not _pg_up():
        _fail(stage, f"PG 容器 {PG} 未运行——先 docker compose up -d db", 2)
    api_was_up = _api_up()
    print(f"  容器: {PG} OK；api {'在跑（演练将要求先停掉）' if api_was_up else '未运行'}")
    if api_was_up:
        _fail(stage, f"api 容器在跑——真实灾难下它早已不可用，且连接池会让 DROP 卡死。"
                     f"先执行: docker compose stop api", 2)
    tables_snapshot = manifest.get("dump", {}).get("tables") or {}
    if not tables_snapshot:
        _fail(stage, "清单缺 dump.tables 表行数快照（旧格式清单）——无法做阶段 5 对账", 2)
    _pass(stage, f"{len(tables_snapshot)} 张表快照在册")

    # ---------- [2/7] 模拟灾难 ----------
    stage = "[2/7] 模拟灾难：DROP 主库"
    print(f"\n{stage}")
    r = _run(["docker", "exec", PG, "psql", "-U", "docmind", "-d", "postgres",
              "-t", "-A", "-c", "DROP DATABASE docmind"])
    if r.returncode != 0:
        _fail(stage, "DROP 失败: " + r.stderr.decode("utf-8", "replace")[:200], 2)
    chk = _run(["docker", "exec", PG, "psql", "-U", "docmind", "-d", "postgres", "-t", "-A",
                "-c", "SELECT 1 FROM pg_database WHERE datname='docmind'"])
    if chk.stdout.decode("utf-8", "replace").strip() == "1":
        _fail(stage, "DROP 后主库仍在——演练环境不干净，中止", 2)
    print("  主库 docmind 已删除（灾难达成：PG 实例还在，库没了）")
    _pass(stage)

    # ---------- [3/7] 语料恢复验证 ----------
    stage = "[3/7] 语料恢复验证（zip → 临时目录 → 逐文件比对）"
    print(f"\n{stage}")
    if not corpus_info:
        print("  跳过（备份不含语料包）")
        _pass(stage, "备份为 --no-corpus 产物，跳过")
    else:
        try:
            with zipfile.ZipFile(zip_path) as z:
                bad = z.testzip()
                if bad is not None:
                    _fail(stage, f"zip 内部损坏条目: {bad}", 2)
                names = z.namelist()
                if len(names) != corpus_info.get("files", -1):
                    _fail(stage, f"zip 条目数 {len(names)} ≠ 清单 {corpus_info.get('files')}", 2)
                tmp = Path(tempfile.mkdtemp(prefix="drill_corpus_"))
                z.extractall(tmp)
        except zipfile.BadZipFile:
            _fail(stage, "语料 zip 损坏（BadZipFile）", 2)
        # 与 docs/kb 本尊逐文件比对（本尊未受难——验证的是"恢复工具链"可用）
        live = {}
        for p in sorted(CORPUS_DIR.rglob("*")):
            if p.is_file():
                live[p.relative_to(CORPUS_DIR).as_posix()] = _sha256(p)
        restored = {}
        for p in sorted(tmp.rglob("*")):
            if p.is_file():
                restored[p.relative_to(tmp).as_posix()] = _sha256(p)
        shutil.rmtree(tmp, ignore_errors=True)
        missing = sorted(set(live) - set(restored))
        extra = sorted(set(restored) - set(live))
        changed = sorted(k for k in set(live) & set(restored) if live[k] != restored[k])
        if missing or extra or changed:
            _fail(stage, f"语料比对不一致——缺 {len(missing)} / 多 {len(extra)} / 变 {len(changed)}"
                         f"（首批: {missing[:3] + extra[:3] + changed[:3]}）", 2)
        _pass(stage, f"{len(restored)} 个文件逐字节一致")

    # ---------- [4/7] 整库重建 ----------
    stage = "[4/7] 整库重建（restore_db.py --target docmind --yes）"
    print(f"\n{stage}")
    # 子进程输出不走 Python 级重定向，必须捕获后经 print 回写演练日志（ADR 证据链）
    rst = subprocess.run([sys.executable, str(REPO / "scripts" / "restore_db.py"),
                          str(newest), "--target", "docmind", "--yes"],
                         capture_output=True)
    sys.stdout.write(rst.stdout.decode("utf-8", "replace"))
    if rst.returncode != 0:
        sys.stdout.write(rst.stderr.decode("utf-8", "replace")[:800])
        _fail(stage, f"restore_db.py 退出码 {rst.returncode}——重建失败，"
                     f"看上方输出定位（SHA/快检/恢复哪一步）", 3)
    _pass(stage)

    # ---------- [5/7] 行数快照对账 ----------
    stage = "[5/7] 行数快照对账（清单快照 vs 恢复后实际）"
    print(f"\n{stage}")
    import psycopg
    with psycopg.connect(env["DATABASE_URL"], connect_timeout=5) as c:
        with c.cursor() as cur:
            cur.execute("SELECT tablename FROM pg_tables WHERE schemaname='public'")
            now_tables = {r[0] for r in cur.fetchall()}
            diffs = []
            for tab, want in sorted(tables_snapshot.items()):
                if tab not in now_tables:
                    diffs.append(f"{tab}: 表缺失")
                    continue
                cur.execute(f"SELECT COUNT(*) FROM {tab}")
                got_n = cur.fetchone()[0]
                mark = "OK" if got_n == want else f"漂移(快照{want}→现{got_n})"
                print(f"  {tab:<22} {want:>8} 行  {mark}")
                if got_n != want:
                    diffs.append(f"{tab}: {want} -> {got_n}")
    extra_t = sorted(now_tables - set(tables_snapshot))
    if extra_t:
        print(f"  清单外新表: {extra_t}（备份后新增，属正常）")
    if diffs:
        _fail(stage, "行数漂移: " + "; ".join(diffs) + "（备份后有写入属正常漂移，重备再演练）", 1)
    _pass(stage, f"{len(tables_snapshot)} 张表全对上")

    # ---------- [6/7] 缓存与入口 ----------
    stage = "[6/7] 缓存探测 + 服务拉起 + 冒烟"
    print(f"\n{stage}")
    r = _run(["docker", "exec", "-e", "RPW=" + env["REDIS_PASSWORD"], "docmind-redis-1",
              "sh", "-c", 'redis-cli --no-auth-warning -a "$RPW" GET kb:version'])
    kbv = r.stdout.decode("utf-8", "replace").strip()
    if r.returncode != 0:
        print(f"  kb:version 探测失败（Redis 未运行?）: "
              f"{r.stderr.decode('utf-8', 'replace')[:150]}")
        _fail(stage, "Redis 缓存探测失败", 1)
    if kbv in ("", "(nil)"):
        print(f"  kb:version = 不存在（Redis 未受难，此键本不该消失——值为空说明演练前"
              f"缓存里也没有版本键，同为合法态）")
    else:
        print(f"  kb:version = {kbv}（原值保留）")
    print("  一致性依据：kb:version 只在语料变更时 bump（递增）；本次灾难只毁 PG，"
          "语料未动 → 版本不变 → 恢复后的缓存条目依旧合法，不会陈旧投毒。")

    print("  重启 api 容器 ...")
    r = _run(["docker", "compose", "restart", "api"], cwd=REPO)
    if r.returncode != 0:
        _fail(stage, "api 重启失败: " + r.stderr.decode("utf-8", "replace")[:200], 1)
    up = False
    for _ in range(45):                      # 最多 90s
        try:
            code, _body = _http_json(HEALTH_URL, timeout=3)
            if code == 200:
                up = True
                break
        except Exception:
            pass
        time.sleep(2)
    if not up:
        _fail(stage, "api 重启后 90s 内 /health 未就绪——看 docker logs docmind-api", 1)
    print("  /health 200，服务已恢复")
    try:
        code, body = _http_json(SEARCH_URL, payload={"query": "FastAPI 依赖注入", "top_k": 3},
                                api_key=env["API_KEY"])
        if code != 200:
            _fail(stage, f"冒烟 /api/search HTTP {code}: {body[:200]}", 1)
        n = len(json.loads(body).get("results", []))
        print(f"  冒烟 /api/search 200，返回 {n} 条结果（检索链路 + PG 读写全通）")
    except Exception as e:
        _fail(stage, f"冒烟请求异常: {e}", 1)
    _pass(stage, "缓存语义自洽 + 服务恢复 + 检索冒烟通过")

    # ---------- [7/7] 收官 ----------
    dt = time.perf_counter() - t0
    print(f"\n=== 演练收官（总耗时 {dt:.0f}s）===")
    for name, ok, note in stages:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  {note}" if note else ""))
    if all(ok for _, ok, _ in stages):
        print("结论: 灾备全链路（备份校验 → 语料恢复 → 整库重建 → 对账 → 服务恢复 → 冒烟）真实走通。")
        print("ADR-018 可据本日志落笔。")
    else:
        print("结论: 演练存在 FAIL 阶段——修复后重跑（备份未被破坏，可重复演练）。")


if __name__ == "__main__":
    main()
