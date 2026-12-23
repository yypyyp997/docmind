"""负载基准（批次十四，ADR-010）：本地压测 /api/search（纯基建）与 /api/ask（端到端采样）。

用法（仓库根，venv python）：
    python scripts/bench_load.py --key <API_KEY> --mode search --levels 1,4,8,16,32,64 --n 64 --pg-sampling --probe --gap-seconds 10 --out auto
    python scripts/bench_load.py --key <API_KEY> --mode ask --levels 1,4,8,16,32,64 --n 64 --probe --gap-seconds 10 --out auto
    --out 不带值 = 结果自动落盘 logs/bench_<mode>_<时间戳>.txt（批次十七：留档不再靠截图）
    --out 路径   = 落盘到指定路径

限流注意（批次二十修订）：基准窗口先把限流放大——.env 注入 RATE_LIMIT_ASK_AUTH=1000 /
RATE_LIMIT_SEARCH=1000 后 docker compose up -d --force-recreate api，否则高并发档全是 429，
量的是限流器不是容量；窗口内档间 gap 10s 即可（给供应商喘息 + 熔断冷却），测完还原。
熔断器保持开启压测：若在高档位开闸，那本身就是容量结论的一部分（供应商配额即硬顶），
--probe 的 llm_breaker 快照会把它记进档案。

口径：
- search = POST /api/search（不走 LLM）——量的是基建：PG + Redis + 连接池 + 嵌入/精排；
- ask = POST /api/ask stream=false（完整链路、真 LLM，费用几厘/次，n 自控），
  每问带唯一后缀避免命中响应缓存（缓存命中的延迟没有基准意义）；
- --pg-sampling 后台每 0.5s 采样 pg_stat_activity 连接数——验证池真的封顶。

批次二十（容量标定，ADR-016）：
- 吞吐列 req/s（每档总请求数 / 墙钟）——"吞吐拐点"直接可读：并发加大而吞吐不再涨
  的位置就是容量顶；
- --n 均摊修正：旧实现 per=max(1,n//level) 在档位 > n 时超发请求（n=24、level=64
  实发 64 发，并发与口径双双失真）——改为把 n 均摊到 level 个线程（余数前置），
  实发恒等于 n；档位 > n 时实际并发 = n（请求数就是并发上限），要打真正的
  L64 波次必须 n ≥ 64；
- 降级列：开闸期/供应商限流的响应是 HTTP 200 + status=degraded，旧口径只数
  HTTP≥400 会把它们漏成"零错误"——单独计数一列；
- --probe：每档结束打一发 /health/deep，打印池指标（pool_available/
  requests_waiting）与 llm_breaker 快照——池排队与熔断开闸直接进基准档案；
- 客户端 v3（v2 扫描的教训）：v2 每请求新建 httpx.Client（构建连接池/SSL 上下文
  ~100-150ms 纯 Python CPU）在 64 线程下被 GIL 串行化，客户端自己成了瓶颈——
  v2 实测：客户端墙钟钉死 ~10s/档与并发无关、服务端延迟全程平坦（search 服务端
  p50 L1 339ms → L64 507ms，几乎零退化），8 秒级的"端到端膨胀"量在客户端不在
  服务端。v3 全程共享一个带连接池的 Client（keep-alive 连接复用），每请求开销
  降到毫秒级，能打出真实并发。

输出：每档并发的 p50 / p95 / max 延迟、错误率、降级数、吞吐 req/s；段级耗时
p50/p95 汇总（批次十八：读响应体 timings 字段，端到端数字落到"检索/精排/生成
各占多少"；旧版服务无该字段时自动跳过，向后兼容）；PG 连接数基线与峰值。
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


def _worker(url, client, headers, path, make_payload, count, latencies, errors, degraded, segments, lock):
    for _ in range(count):
        t0 = time.perf_counter()
        try:
            resp = client.post(f"{url}{path}", headers=headers, json=make_payload())
            if resp.status_code >= 400:
                with lock:
                    errors.append(f"HTTP {resp.status_code}")
            else:
                body = resp.json()
                # 降级计数（批次二十）：开闸期/供应商限流的响应是 200 + status=degraded，
                # 不进错误列——单独记，容量曲线才不会被"假零错误"糊住
                if body.get("status") == "degraded":
                    with lock:
                        degraded.append(1)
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


def _probe(url, client, headers):
    """档间探针（批次二十）：/health/deep 的池指标与熔断快照压进基准档案。

    池 avail 掉底 / waiting > 0 = 池成为瓶颈；breaker 非 closed = 供应商配额
    或故障开闸——两者都是容量结论的直接证据。探针失败不影响基准本身。
    """
    try:
        resp = client.get(f"{url}/health/deep", headers=headers)
        body = resp.json()
        pool = body.get("pool") or {}
        brk = body.get("llm_breaker") or {}
        print(f"      探针: 池 size={pool.get('pool_size')} "
              f"avail={pool.get('pool_available')} waiting={pool.get('requests_waiting')}"
              f" | 熔断 {brk.get('state', '未知')} 连续失败={brk.get('consecutive_failures')}")
    except Exception as e:
        print(f"      探针失败: {type(e).__name__}: {str(e)[:120]}")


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
    ap = argparse.ArgumentParser(description="docmind 负载基准（批次十四，批次二十扩容量标定）")
    ap.add_argument("--url", default="http://localhost:8001")
    ap.add_argument("--key", default="", help="API Key（生产形态必传）")
    ap.add_argument("--mode", choices=["search", "ask"], default="search")
    ap.add_argument("--levels", default="1,4,8,16", help="并发档位，逗号分隔")
    ap.add_argument("--n", type=int, default=24, help="每档总请求数")
    ap.add_argument("--question", default="P0 级事件的响应时限要求是什么？")
    ap.add_argument("--pg-sampling", action="store_true", help="后台采样 PG 连接数")
    ap.add_argument("--pg-dsn", default="", help="PG 连接串（默认取 DATABASE_URL）")
    ap.add_argument("--probe", action="store_true",
                    help="每档结束打一发 /health/deep（池指标 + 熔断快照，批次二十）")
    ap.add_argument("--gap-seconds", type=int, default=0,
                    help="并发档位之间的间隔秒数（限流放大后的窗口内建议 10；限流未放大时用 62）")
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

    # 客户端 v3（批次二十）：全程共享一个带连接池的 Client（线程安全，keep-alive
    # 连接复用）——v2 每请求新建 Client 的构建开销被 GIL 串行化，客户端自己成了
    # 瓶颈（教训详见模块 docstring）。连接上限按最高档位配，避免高档位连接排队。
    max_level = max(int(x) for x in args.levels.split(","))
    client = httpx.Client(
        timeout=120,
        limits=httpx.Limits(max_connections=max_level * 2 + 8,
                            max_keepalive_connections=max_level),
    )

    samples = []
    stop = threading.Event()
    if args.pg_sampling:
        dsn = args.pg_dsn or os.environ.get("DATABASE_URL") or ""
        threading.Thread(target=_pg_sampler, args=(dsn, stop, samples),
                         daemon=True).start()

    print(f"基准: {path}  档位 {args.levels}  每档 n={args.n}  基准脚本 v3（批次二十，共享客户端）")
    print(f"{'并发':>4} {'总数':>4} {'p50ms':>8} {'p95ms':>8} {'maxms':>8} "
          f"{'错误':>6} {'降级':>4} {'req/s':>8}")
    levels = [int(x) for x in args.levels.split(",")]
    for level in levels:
        latencies, errors, degraded, lock = [], [], [], threading.Lock()
        segments: dict[str, list[float]] = {}
        # n 均摊（批次二十修正）：把 n 拆到 level 个线程（余数前置）——
        # 档位 > n 时实际并发 = n（请求数就是并发上限），实发恒等于 n 不超发
        per, rem = divmod(args.n, level)
        counts = [per + (1 if i < rem else 0) for i in range(level)]
        t0 = time.perf_counter()
        threads = [threading.Thread(
            target=_worker,
            args=(args.url, client, headers, path, make_payload, c,
                  latencies, errors, degraded, segments, lock),
        ) for c in counts if c > 0]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall_ms = (time.perf_counter() - t0) * 1000
        rps = len(latencies) / wall_ms * 1000 if wall_ms > 0 else 0.0
        err_n = len(errors)
        print(f"{level:>4} {len(latencies):>4} {_pctl(latencies, 50):>8.0f} "
              f"{_pctl(latencies, 95):>8.0f} {max(latencies, default=0):>8.0f} "
              f"{err_n:>4}/{len(latencies)} {len(degraded):>4} {rps:>8.1f}")
        # 段级汇总（批次十八）：按 p50 降序取前 6 段，p50/p95 两列——
        # 端到端延迟的主要归属直接可读（检索/精排/生成/向量化）
        if segments:
            ranked = sorted(
                ((k, _pctl(v, 50), _pctl(v, 95)) for k, v in segments.items()),
                key=lambda r: r[1], reverse=True)[:6]
            detail = "  ".join(f"{k} {p50:.0f}/{p95:.0f}" for k, p50, p95 in ranked)
            print(f"      段级 p50/p95: {detail}")
        if args.probe:
            _probe(args.url, client, headers)
        if args.gap_seconds and level != levels[-1]:
            print(f"    （等 {args.gap_seconds}s 让限流窗口重置）")
            time.sleep(args.gap_seconds)
    stop.set()
    client.close()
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
