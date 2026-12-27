"""数据库健康巡检（批次二十三，ADR-019）：一键体检 + 红线判定，退出码可接告警。

与 slow_queries.py（ADR-012）的分工——两张观测面各管一半：
- slow_queries 管"语句健康"：谁慢、谁溢出临时文件、谁吃 IO（应用视角）；
- db_health 管"库与容器健康"：连接水位、长事务、死元组、表尺寸、Redis 内存、
  容器内存限额水位（资源视角）。
巡检是日常体检，灾备演练（批次二十二）是年度大考——企业运维三件套互补。

红线（任一命中退出码 1，全绿退出码 0）：
- 服务端超时防线未武装（三超时任一为 0）——巡检能发现防线被拆；
- 长事务 > 60s（池共 8 连接，一条挂死事务占 1/8 容量，ADR-010）；
- 表死元组占比 > 30% 且 > 1000 行（autovacuum（自动清理进程）跟不上）；
- Redis 内存碎片率 > 1.5 且账面内存 > 100MB（数据量小时 RSS 含进程基础映像
  必然虚高——小数据量不判，只作观察项）；
- 任一容器内存用量 > 限额 80%（批次二十三 OOM 防线的告警线）。

用法（仓库根，venv python）：
    python scripts/db_health.py
    python scripts/db_health.py --out     # 报告落盘 logs/db_health_<时间戳>.txt
"""
import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

LONG_XACT_WARN_S = 60          # 长事务红线（秒）
DEAD_TUPLE_PCT = 30.0          # 死元组占比红线（%）
DEAD_TUPLE_MIN = 1000          # 死元组绝对量红线（小表占比高但量小，不报）
FRAG_WARN = 1.5                # Redis 碎片率红线
CONTAINER_MEM_PCT = 80.0       # 容器内存告警线（限额的百分比）

PG = "docmind-postgres-1"
REDIS = "docmind-redis-1"
CONTAINER_PREFIX = "docmind"


def _docker_exec(container, args):
    return subprocess.run(["docker", "exec", container] + args, capture_output=True)


class _Tee:
    """stdout 分流：屏幕照常打印，同步逐段落文件（UTF-8）——与 slow_queries 同款。"""

    def __init__(self, path):
        self._file = open(path, "w", encoding="utf-8")

    def write(self, s):
        try:
            sys.__stdout__.write(s)
        except Exception:
            pass
        self._file.write(s)
        return len(s)

    def flush(self):
        try:
            sys.__stdout__.flush()
        except Exception:
            pass
        self._file.flush()


def _resolve_out(out):
    if not out:
        return None
    d = REPO / "logs"
    d.mkdir(exist_ok=True)
    return str(d / f"db_health_{time.strftime('%Y%m%d_%H%M%S')}.txt")


def _connect():
    """运维脚本独立于应用配置链（应用配置损坏时巡检也必须能跑）：直接读 .env。"""
    from dotenv import load_dotenv
    load_dotenv(REPO / ".env")
    import psycopg
    url = os.environ.get("DATABASE_URL", "")
    if not url:
        print("未找到 DATABASE_URL（.env 缺失？）")
        sys.exit(1)
    return psycopg.connect(url, connect_timeout=5)


def _fmt_age(seconds):
    return f"{seconds:.1f}s" if seconds < 100 else f"{seconds / 60:.1f}min"


_UNIT_MS = {"ms": 1, "s": 1000, "min": 60000, "h": 3600000, "d": 86400000}


def _parse_guc_ms(raw):
    """PG 的超时参数（GUC）返回带单位形态（'30s'/'1min'/'5s'/'0'）——统一换算成毫秒。

    裸数字（无单位）按 PG 约定已是 ms；解析失败返回 None（判未武装）。
    教训（首版实测）：current_setting 返回的是人读形态而非纯数字——
    首版按 int(raw) 解析，把已武装的 '30s' 误判成未武装。
    """
    m = re.fullmatch(r"([\d.]+)\s*([a-z]*)", str(raw).strip())
    if not m:
        return None
    val, unit = float(m.group(1)), m.group(2)
    if not unit:
        return val
    return val * _UNIT_MS[unit] if unit in _UNIT_MS else None


def main():
    ap = argparse.ArgumentParser(
        description="数据库健康巡检：资源视角体检 + 红线判定（ADR-019）")
    ap.add_argument("--out", action="store_true", help="报告落盘 logs/db_health_<时间戳>.txt")
    args = ap.parse_args()

    out_path = _resolve_out(args.out)
    if out_path:
        sys.stdout = _Tee(out_path)
        print(f"（输出同步落盘: {out_path}）")

    warnings = []

    def _warn(msg):
        warnings.append(msg)
        print(f"  !! 红线: {msg}")

    try:
        conn = _connect()
    except Exception as e:                                   # noqa: BLE001
        print(f"连不上 PG（{str(e).splitlines()[0]}）——容器没跑？")
        sys.exit(1)

    with conn:
        with conn.cursor() as cur:
            # ---- 1. 防线状态：三超时是否武装（巡检能发现防线被拆）----
            print("=== 1. 服务端超时防线（批次二十三）===")
            for name, label in (
                ("statement_timeout", "单条语句自杀线"),
                ("idle_in_transaction_session_timeout", "挂死事务回收线"),
                ("lock_timeout", "锁排队线"),
            ):
                cur.execute(f"SELECT current_setting('{name}')")
                raw = cur.fetchone()[0]
                ms = _parse_guc_ms(raw)
                if ms:                                    # >0 = 已武装
                    print(f"  {label:<10} {ms / 1000:.0f}s（{name}）")
                else:
                    _warn(f"{label}未武装（{name}={raw}）——compose 启动参数被拆？")

            # ---- 2. 连接水位（池 8 连接 = 容量上限，ADR-010）----
            print("\n=== 2. 连接水位 ===")
            cur.execute("""SELECT count(*) FILTER (WHERE state='active'),
                                  count(*) FILTER (WHERE state='active' AND wait_event IS NOT NULL),
                                  count(*) FILTER (WHERE state='idle'),
                                  count(*)
                           FROM pg_stat_activity WHERE datname=current_database()""")
            active, waiting, idle, total = cur.fetchone()
            cur.execute("SELECT current_setting('max_connections')")
            max_conn = cur.fetchone()[0]
            print(f"  本库连接: {total} / max_connections={max_conn}"
                  f"（活跃 {active}，其中等锁/IO {waiting}，空闲 {idle}）")
            print(f"  应用连接池: 上限 8（ADR-010），本机调试面另占少量")

            # ---- 3. 长事务（挂死事务 = 连接黑洞）----
            print("\n=== 3. 长事务（>30s 视角，红线 60s）===")
            cur.execute("""SELECT pid, state, EXTRACT(epoch FROM now()-xact_start),
                                  left(query, 60)
                           FROM pg_stat_activity
                           WHERE xact_start IS NOT NULL
                             AND now()-xact_start > interval '30 seconds'
                             AND pid <> pg_backend_pid()
                           ORDER BY xact_start""")
            rows = cur.fetchall()
            if not rows:
                print("  （无——事务都在正常节奏内）")
            else:
                for pid, state, age_s, q in rows:
                    line = f"  pid={pid} {state} 已持续 {_fmt_age(age_s)}  {q}"
                    print(line)
                    if age_s > LONG_XACT_WARN_S:
                        _warn(f"长事务 pid={pid} 已持续 {_fmt_age(age_s)}（红线 {LONG_XACT_WARN_S}s）")

            # ---- 4. 死元组 Top5（膨胀 = 白占内存与 IO）----
            print("\n=== 4. 死元组 Top5（红线: 占比>30% 且 >1000 行）===")
            cur.execute("""SELECT relname, n_live_tup, n_dead_tup
                           FROM pg_stat_user_tables ORDER BY n_dead_tup DESC LIMIT 5""")
            rows = cur.fetchall()
            if not rows or all(r[2] == 0 for r in rows):
                print("  （全部干净——无死元组堆积）")
            for tab, live, dead in rows:
                pct = dead / max(live, 1) * 100
                print(f"  {tab:<22} 活 {live:>7}  死 {dead:>7}  ({pct:.1f}%)")
                if dead > DEAD_TUPLE_MIN and pct > DEAD_TUPLE_PCT:
                    _warn(f"{tab} 死元组 {dead} 行占比 {pct:.1f}%——autovacuum 跟不上，"
                          f"考虑 VACUUM ANALYZE {tab}")

            # ---- 5. 表尺寸 Top5 ----
            print("\n=== 5. 表尺寸 Top5（含索引/-toast 总占用）===")
            cur.execute("""SELECT relname, pg_size_pretty(pg_total_relation_size(relid)),
                                  pg_total_relation_size(relid) / 1048576.0
                           FROM pg_stat_user_tables
                           ORDER BY pg_total_relation_size(relid) DESC LIMIT 5""")
            for tab, pretty, mb in cur.fetchall():
                print(f"  {tab:<22} {pretty:>10}  ({mb:.1f} MB)")

    conn.close()

    # ---- 6. Redis 内存 ----
    print("\n=== 6. Redis 内存与键数 ===")
    from dotenv import load_dotenv
    load_dotenv(REPO / ".env")
    rpw = os.environ.get("REDIS_PASSWORD", "")
    if not rpw:
        _warn(".env 缺 REDIS_PASSWORD，跳过 Redis 探测")
    else:
        used = frag = dbsize = "?"
        used_bytes = 0
        # 密码经 $0 传进容器 shell（命令行不带密码，不进 ps 列表）
        r = _docker_exec(REDIS, ["sh", "-c",
                                 'export RPW="$0"; '
                                 'redis-cli --no-auth-warning -a "$RPW" INFO memory '
                                 '| grep -E "^used_memory_human|^used_memory:|^mem_fragmentation_ratio"; '
                                 'redis-cli --no-auth-warning -a "$RPW" DBSIZE', rpw])
        if r.returncode != 0:
            _warn(f"Redis 探测失败（容器没跑？）: {r.stderr.decode('utf-8', 'replace')[:120]}")
        else:
            for ln in r.stdout.decode("utf-8", "replace").splitlines():
                if "used_memory_human" in ln:
                    used = ln.split(":", 1)[1].strip()
                elif ln.startswith("used_memory:"):           # 字节数（判门槛用）
                    try:
                        used_bytes = int(ln.split(":", 1)[1].strip())
                    except ValueError:
                        pass
                elif "mem_fragmentation_ratio" in ln:
                    frag = ln.split(":", 1)[1].strip()
                elif ln.strip() and ":" not in ln:
                    dbsize = ln.strip()
            print(f"  账面内存: {used}   碎片率: {frag}   键数: {dbsize}")
            try:
                frag_f = float(frag)
            except ValueError:
                frag_f = None
            if frag_f is not None and frag_f > FRAG_WARN:
                if used_bytes > 100 * 1048576:                # 数据量大，碎片是真浪费
                    _warn(f"Redis 碎片率 {frag} > {FRAG_WARN}（账面 >100MB，真实碎片浪费）")
                else:                                         # 小数据量：RSS 含进程基础映像，必然虚高
                    print(f"  （碎片率 {frag} 偏高但账面仅 {used_bytes / 1048576:.1f}MB < 100MB"
                          f"——分母太小时 RSS 含进程基础映像必然虚高，观察项非红线）")

    # ---- 7. 容器内存水位（对照 compose 限额）----
    print("\n=== 7. 容器内存水位（红线: 限额的 80%）===")
    st = subprocess.run(["docker", "stats", "--no-stream", "--format",
                         "{{.Name}}|{{.MemUsage}}|{{.MemPerc}}"],
                        capture_output=True)
    if st.returncode != 0:
        print("  docker stats 读取失败（跳过）")
    else:
        seen = False
        for ln in st.stdout.decode("utf-8", "replace").splitlines():
            parts = ln.split("|")
            if len(parts) != 3 or not parts[0].startswith(CONTAINER_PREFIX):
                continue
            seen = True
            name, usage, pct = parts[0], parts[1].strip(), parts[2].strip("%").strip()
            print(f"  {name:<24} {usage:>18}  ({pct}%)")
            try:
                if float(pct) > CONTAINER_MEM_PCT:
                    _warn(f"容器 {name} 内存已用 {pct}%（红线 {CONTAINER_MEM_PCT:.0f}%）")
            except ValueError:
                pass
        if not seen:
            print("  （无 docmind 容器在跑——栈没起来？）")

    # ---- 判读 ----
    print("\n=== 判读 ===")
    if warnings:
        print(f"  {len(warnings)} 条红线命中：")
        for w in warnings:
            print(f"  - {w}")
        print("  处置顺序：先看长事务/防线被拆（影响当下），再看死元组/内存水位（影响趋势）。")
        sys.exit(1)
    print("  全绿：防线武装、连接/事务/死元组/内存全部在红线内。")


if __name__ == "__main__":
    main()
