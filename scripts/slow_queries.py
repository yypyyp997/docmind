"""慢查询监控面（批次十六，ADR-012）：pg_stat_statements 聚合账本 + 人话判读报告。

为什么两张观测面互补（账本 + 日志）：
- log_min_duration_statement=500ms（compose 装配）是事件流：每次慢语句发生都留现场，
  docker logs 里逐条排查用；
- pg_stat_statements 是聚合账本：自清零以来所有语句的累计/平均耗时、调用次数、
  缓存命中、临时文件溢出一表看清——回答"平时到底慢在哪、该治理谁"。

三个榜交叉看（单一指标会骗人）：
- 累计耗时榜：总盘子谁最大——优化它总收益最大；
- 平均耗时榜：单次谁最慢——慢查询治理对象（ADR-010 触发线 2 的数据源）；
- 调用频次榜：谁最热——缓存与限流决策的依据。

行尾标注含义：慢=平均 ≥100ms（本系统 DB 相位基线 ~15ms，超数倍即值得看）；
溢=用到临时文件（work_mem 不够，排序/散列落盘）；IO=缓存命中率 <99%。

用法（仓库根，venv python）：
    python scripts/slow_queries.py                 # 综合报告（总览 + 三榜 Top 5）
    python scripts/slow_queries.py --top 10        # 每榜 Top 10
    python scripts/slow_queries.py --min-ms 50     # 只看平均耗时 ≥50ms 的语句
    python scripts/slow_queries.py --reset         # 清零统计（开始新测量窗口，如基准前）
    python scripts/slow_queries.py --out           # 报告落盘 logs/slow_queries_<时间戳>.txt
                                                   # （批次十七：留档要趁窗口活着——
                                                   #  pg_stat_statements 重启即清零）
"""
import argparse
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

QUERY_EXCLUDE = "pg_stat_statements"   # 排除本脚本自身的观测开销
SLOW_MEAN_MS = 100.0                   # 平均耗时"慢"标注线
CACHE_FLOOR_PCT = 99.0                 # 缓存命中率标注线


class _Tee:
    """stdout 分流：屏幕照常打印，同步逐段落文件（UTF-8）——报告不再只活在屏幕上。"""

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


def _resolve_out(out, prefix):
    """--out 解析：None=不落盘；'auto'=logs/ 自动命名（该目录已 gitignore）；其余=显式路径。"""
    if not out:
        return None
    if out == "auto":
        d = REPO / "logs"
        d.mkdir(exist_ok=True)
        return str(d / f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}.txt")
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    return str(p)


def _connect():
    """运维脚本独立于应用配置链（应用配置损坏时观测脚本也必须能跑）：直接读 .env。"""
    from dotenv import load_dotenv
    load_dotenv(REPO / ".env")
    import psycopg
    url = os.environ.get("DATABASE_URL", "")
    if not url:
        print("未找到 DATABASE_URL（.env 缺失？）")
        sys.exit(1)
    return psycopg.connect(url, connect_timeout=5)


def _fetch_rows(cur, block_size):
    """拉全量语句统计（排除观测自身），返回行字典列表。"""
    cur.execute(
        """SELECT query, calls, total_exec_time, mean_exec_time, max_exec_time,
                  rows, shared_blks_hit, shared_blks_read, temp_blks_written
           FROM pg_stat_statements
           WHERE query NOT LIKE %s AND calls >= 1""",
        (f"%{QUERY_EXCLUDE}%",),
    )
    rows = []
    for (q, calls, total_ms, mean_ms, max_ms, n_rows,
         hit, read, temp_blks) in cur.fetchall():
        blocks = hit + read
        flags = []
        if mean_ms >= SLOW_MEAN_MS:
            flags.append("慢")
        if temp_blks > 0:
            flags.append("溢")
        if blocks and hit / blocks * 100 < CACHE_FLOOR_PCT:
            flags.append("IO")
        rows.append({
            "query": " ".join(q.split()),                      # 压成单行便于展示
            "calls": calls,
            "total_ms": total_ms,
            "mean_ms": mean_ms,
            "max_ms": max_ms,
            "rows_per_call": n_rows / calls if calls else 0.0,
            "cache_pct": hit / blocks * 100 if blocks else 100.0,
            "temp_mb": temp_blks * block_size / 1048576,
            "flags": "+".join(flags),
        })
    return rows


def _fmt_ms(v):
    return f"{v:.0f}ms" if v < 10000 else f"{v / 1000:.1f}s"


def _print_table(title, rows, top, min_ms):
    shown = [r for r in rows if r["mean_ms"] >= min_ms]
    print(f"\n=== {title}（Top {min(top, len(shown))} / 共 {len(shown)} 条）===")
    if not shown:
        print("  （无语句——测量窗口内没有达到过滤条件的调用）")
        return
    print(f"  {'调用':>8} {'累计':>9} {'平均':>8} {'最大':>8} {'行/次':>7} "
          f"{'缓存%':>6} {'临时MB':>7}  标注   语句")
    for r in shown[:top]:
        q = r["query"][:62] + ("…" if len(r["query"]) > 62 else "")
        print(f"  {r['calls']:>8} {_fmt_ms(r['total_ms']):>9} {_fmt_ms(r['mean_ms']):>8} "
              f"{_fmt_ms(r['max_ms']):>8} {r['rows_per_call']:>7.1f} {r['cache_pct']:>6.1f} "
              f"{r['temp_mb']:>7.2f}  {r['flags'] or '-':<4} {q}")


def main():
    ap = argparse.ArgumentParser(
        description="慢查询监控面：pg_stat_statements 聚合账本 + 人话判读（ADR-012）")
    ap.add_argument("--top", type=int, default=5, help="每榜显示条数（默认 5）")
    ap.add_argument("--min-ms", type=float, default=0.0,
                    help="只显示平均耗时 ≥ 此值的语句（毫秒）")
    ap.add_argument("--reset", action="store_true",
                    help="清零统计（开始新测量窗口；基准/对照前用）")
    ap.add_argument("--out", nargs="?", const="auto", default=None,
                    help="报告落盘：不带值=自动 logs/slow_queries_<时间戳>.txt；带值=指定路径")
    args = ap.parse_args()

    out_path = _resolve_out(args.out, "slow_queries")
    if out_path:
        sys.stdout = _Tee(out_path)
        print(f"（输出同步落盘: {out_path}）")

    try:
        with _connect() as conn:
            with conn.cursor() as cur:
                if args.reset:
                    cur.execute("SELECT pg_stat_statements_reset()")
                    print("统计已清零——从现在起进入新测量窗口（跑完负载再出报告）")
                    return
                cur.execute("SELECT current_setting('block_size')::int")
                block_size = cur.fetchone()[0]

                cur.execute("SELECT count(*) FROM pg_extension WHERE extname='pg_stat_statements'")
                if cur.fetchone()[0] == 0:
                    print("pg_stat_statements 未装配——先按 ADR-012 重建 PG 容器（compose 已带"
                          "启动参数），再执行 CREATE EXTENSION pg_stat_statements;")
                    sys.exit(1)

                print("=== 总览 ===")
                cur.execute("SELECT stats_reset FROM pg_stat_statements_info")
                reset = cur.fetchone()[0]
                cur.execute("SELECT now() - pg_postmaster_start_time(), "
                            "pg_size_pretty(pg_database_size(current_database()))")
                uptime, db_size = cur.fetchone()
                cur.execute("SELECT count(*), sum(calls) FROM pg_stat_statements "
                            "WHERE query NOT LIKE %s", (f"%{QUERY_EXCLUDE}%",))
                n_stmt, n_calls = cur.fetchone()
                print(f"  测量窗口起点: {reset}")
                print(f"  DB 运行时长: {str(uptime).split('.')[0]}   库大小: {db_size}")
                print(f"  已统计语句形态: {n_stmt} 种   总调用: {n_calls}")

                rows = _fetch_rows(cur, block_size)

                _print_table("累计耗时榜（总盘子谁最大）",
                             sorted(rows, key=lambda r: -r["total_ms"]), args.top, args.min_ms)
                _print_table("平均耗时榜（单次谁最慢·治理对象）",
                             sorted(rows, key=lambda r: -r["mean_ms"]), args.top, args.min_ms)
                _print_table("调用频次榜（谁最热）",
                             sorted(rows, key=lambda r: -r["calls"]), args.top, args.min_ms)

                print("\n判读提示：标注 = 慢(平均≥100ms) 溢(临时文件·work_mem不足落盘) "
                      "IO(缓存<99%)")
                print("  治理对象看平均耗时榜；ADR-010 触发线 2 复核：对照 search 语句的"
                      "平均耗时与基准延迟中的 DB 相位口径。")
    except Exception as e:                                   # noqa: BLE001——统一转人话出口
        msg = str(e).splitlines()[0]
        if "pg_stat_statements" in msg and "does not exist" in msg:
            print("pg_stat_statements 未装配——先按 ADR-012 重建 PG 容器（compose 已带"
                  "启动参数），再执行 CREATE EXTENSION pg_stat_statements;")
        else:
            print(f"读取失败: {msg}")
        sys.exit(1)


if __name__ == "__main__":
    main()
