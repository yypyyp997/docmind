"""负载基准（批次十四，ADR-010）：本地压测 /api/search（纯基建）与 /api/ask（端到端采样）。

用法（仓库根，venv python）：
    python scripts/bench_load.py --key <API_KEY> --mode search --levels 1,4,8,16 --n 24 --pg-sampling --gap-seconds 62
    python scripts/bench_load.py --mode ask --key <API_KEY> --levels 1,2 --n 6 --gap-seconds 62
    --out 不带值 = 结果自动落盘 logs/bench_<mode>_<时间戳>.txt（批次十七：留档不再靠截图）
    --out 路径   = 落盘到指定路径

限流注意：/api/search 认证档 30 次/分钟、/api/ask 认证档 10 次/分钟（60s 窗口）——
跨档位请用 --gap-seconds 62 留出窗口重置，否则后半程请求全是 429，延迟数字失真；
ask 的 --n 必须贴限流线（标准口径 --n 6，批次十七教训：漏带默认 24 → 14/24 被 429）。

口径：
- search = POST /api/search（不走 LLM）——量的是基建：PG + Redis + 连接池；
- ask = POST /api/ask stream=false（完整链路、真 LLM，费用几厘/次，n 自控），
  每问带唯一后缀避免命中响应缓存（缓存命中的延迟没有基准意义）；
- --pg-sampling 后台每 0.5s 采样 pg_stat_activity 连接数——验证池真的封顶。

输出：每档并发的 p50 / p95 / max 延迟与错误率；段级耗时 p50/p95 汇总
（批次十八：读响应体 timings 字段，端到端数字落到"检索/精排/生成各占多少"；
旧版服务无该字段时自动跳过，向后兼容）；PG 连接数基线与峰值。
"""
import argparse
import itertools
import os
import sys
import threading
import time
from pathlib import Path

import httpx


class _Tee:
    """stdout 分流：屏幕照常打印，同步逐段落文件（UTF-8）——结果不再只活在屏幕上。"""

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
    root = Path(__file__).resolve().parent.parent
    if out == "auto":
        d = root / "logs"
        d.mkdir(exist_ok=True)
        return str(d / f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}.txt")
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    return str(p)


def _pctl(values, p):
    if not values:
        return 0.0
    xs = sorted(values)
    k = max(0, min(len(xs) - 1, int(round((p / 100) * (len(xs) - 1)))))
    return xs[k]


def _worker(url, headers, path, make_payload, count, latencies, errors, segments, lock):
    for _ in range(count):
        t0 = time.perf_counter()
        try:
            with httpx.Client(timeout=120) as client:
                resp = client.post(f"{url}{path}", headers=headers,
                                   json=make_payload())
                if resp.status_code >= 400:
                    with lock:
                        errors.append(f"HTTP {resp.status_code}")
                else:
                    body = resp.json()
                    # 段级耗时采集（批次十八）：响应体 timings 缺席（旧版服务）
                    # 时静默跳过——汇总行不打印，向后兼容
                    for seg_name, ms in (body.get("timings") or {}).items():
                        try:
                            v = float(ms)
                        except (TypeError, ValueError):
                            continue
                        with lock:
                            segments.setdefault(seg_name, []).append(v)
        except Exception as e:
            with lock:
                errors.append(type(e).__name__)
        finally:
            with lock:
                latencies.append((time.perf_counter() - t0) * 1000)


def _pg_sampler(dsn, stop, samples, interval=0.5):
    import sys
    import psycopg
    if not dsn:
        print("PG 采样跳过：没有 --pg-dsn，环境里也没有 DATABASE_URL", file=sys.stderr)
        return
    try:
        conn = psycopg.connect(dsn, connect_timeout=5)
    except Exception as e:
        print(f"PG 采样连接失败，跳过采样: {type(e).__name__}: {str(e)[:120]}", file=sys.stderr)
        return
    fails = 0
    while not stop.is_set():
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT numbackends, sessions FROM pg_stat_database "
                            "WHERE datname = current_database()")
                samples.append(cur.fetchone())   # (当前活动连接数, 累计建连数，PG14+)
            fails = 0
        except Exception as e:
            fails += 1
            if fails == 1 or fails == 10:
                print(f"PG 采样查询失败(第{fails}次): {type(e).__name__}: {str(e)[:120]}",
                      file=sys.stderr)
            if fails >= 10:
                print("PG 采样连续失败 10 次，放弃采样", file=sys.stderr)
                return
        time.sleep(interval)
    conn.close()


def main():
    ap = argparse.ArgumentParser(description="docmind 负载基准（批次十四）")
    ap.add_argument("--url", default="http://localhost:8001")
    ap.add_argument("--key", default="", help="API Key（生产形态必传）")
    ap.add_argument("--mode", choices=["search", "ask"], default="search")
    ap.add_argument("--levels", default="1,4,8,16", help="并发档位，逗号分隔")
    ap.add_argument("--n", type=int, default=24, help="每档总请求数")
    ap.add_argument("--question", default="P0 级事件的响应时限要求是什么？")
    ap.add_argument("--pg-sampling", action="store_true", help="后台采样 PG 连接数")
    ap.add_argument("--pg-dsn", default="", help="PG 连接串（默认取 DATABASE_URL）")
    ap.add_argument("--gap-seconds", type=int, default=0,
                    help="并发档位之间的间隔秒数（给限流 60s 窗口留重置时间，建议 62）")
    ap.add_argument("--out", nargs="?", const="auto", default=None,
                    help="结果落盘：不带值=自动 logs/bench_<mode>_<时间戳>.txt；带值=指定路径")
    args = ap.parse_args()

    out_path = _resolve_out(args.out, f"bench_{args.mode}")
    if out_path:
        sys.stdout = _Tee(out_path)
        print(f"（输出同步落盘: {out_path}）")

    try:
        from dotenv import load_dotenv
        load_dotenv()
    except Exception:
        pass

    headers = {"Content-Type": "application/json; charset=utf-8"}
    if args.key:
        headers["X-API-Key"] = args.key
    path = "/api/search" if args.mode == "search" else "/api/ask"
    seq = itertools.count()

    def make_payload():
        i = next(seq)
        if args.mode == "search":
            return {"query": args.question, "top_k": 3}
        return {"question": f"{args.question}（基准第{i}次）", "stream": False}

    samples = []
    stop = threading.Event()
    if args.pg_sampling:
        dsn = args.pg_dsn or os.environ.get("DATABASE_URL") or ""
        threading.Thread(target=_pg_sampler, args=(dsn, stop, samples),
                         daemon=True).start()

    print(f"基准: {path}  档位 {args.levels}  每档 n={args.n}  连接池基准脚本 v1")
    print(f"{'并发':>4} {'总数':>4} {'p50ms':>8} {'p95ms':>8} {'maxms':>8} {'错误':>6}")
    levels = [int(x) for x in args.levels.split(",")]
    for level in levels:
        latencies, errors, lock = [], [], threading.Lock()
        segments: dict[str, list[float]] = {}
        per = max(1, args.n // level)
        threads = [threading.Thread(
            target=_worker,
            args=(args.url, headers, path, make_payload, per,
                  latencies, errors, segments, lock),
        ) for _ in range(level)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        err_n = len(errors)
        print(f"{level:>4} {len(latencies):>4} {_pctl(latencies, 50):>8.0f} "
              f"{_pctl(latencies, 95):>8.0f} {max(latencies, default=0):>8.0f} "
              f"{err_n:>4}/{len(latencies)}")
        # 段级汇总（批次十八）：按 p50 降序取前 6 段，p50/p95 两列——
        # 端到端延迟的主要归属直接可读（检索/精排/生成/向量化）
        if segments:
            ranked = sorted(
                ((k, _pctl(v, 50), _pctl(v, 95)) for k, v in segments.items()),
                key=lambda r: r[1], reverse=True)[:6]
            detail = "  ".join(f"{k} {p50:.0f}/{p95:.0f}" for k, p50, p95 in ranked)
            print(f"      段级 p50/p95: {detail}")
        if args.gap_seconds and level != levels[-1]:
            print(f"    （等 {args.gap_seconds}s 让限流窗口重置）")
            time.sleep(args.gap_seconds)
    stop.set()
    if samples:
        peak_backends = max(s[0] for s in samples)
        new_conns = samples[-1][1] - samples[0][1]
        print(f"PG 连接: 活动数峰值 {peak_backends}（采样 {len(samples)} 次） | "
              f"本次基准累计新建连接 {new_conns}")
        print("判读：池化后活动数应稳定在 min~max 区间、累计新建接近 0；")
        print("直连模式会话只存活几毫秒，pg_stat_activity/pg_stat_database 可能完全抓不到")
        print("（实测如此，属统计视图可见性盲区，非服务异常）——直连侧的证据看")
        print("容器内 /proc/net/tcp 的 :5432 TIME_WAIT 累积与每档延迟增长即可。")


if __name__ == "__main__":
    main()
