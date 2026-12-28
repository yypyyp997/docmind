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

批次二十四（并发长稳，ADR-020）v4 soak 扩展：
- --duration 秒数（>0 进入 soak 模式）：单档位跑到墙钟截止，每 --window 秒打一行
  窗口摘要（请求数 / p50 / p95 / 错误降级累计）——"多并发下稳定运行"的实证 =
  长跑全程延迟平稳、错误为零、资源曲线无单调爬坡；短压测只验"能不能扛"，
  soak 验"扛久了会不会漏"（内存泄漏 / 连接泄漏只有时间维度能暴露）；
- --rps 目标速率（soak）：全局匀速发车（所有线程共享一张发车时刻表）——不限速的
  32 线程突发 ~50 req/s 会同时顶穿应用限流窗口与供应商配额，量出来的"错误"是
  配置不是容量（批次二十四自检实录：60 秒 3005 发 → 2005 个 429 + 159 个 503）；
  soak 的本意是让基建在稳态速率下长时间运行，速率应低于限流窗口与供应商顶；
- 错误定性（自检实录教训二）：结论行打印错误类型分布——429 = 限流配置没生效
  或不够，503 = 供应商节流，其余看 docker logs——不再需要翻服务器日志判读；
- --resource-sampling：后台采样 api 容器 RSS（进程实际内存占用）与 Redis 账面内存
  （PG 连接数走 --pg-sampling，两者互补），收尾打首尾/峰值与泄漏判读；
- soak 默认 search 模式（纯基建，无 LLM 费用）；ask soak 的 LLM（大语言模型）按次
  计费、15 分钟量级费用可观，列触发器不默认跑；
- 定数模式（不给 --duration）行为与 v3 完全一致——ADR-016 基线可复现。

输出：每档并发的 p50 / p95 / max 延迟、错误率、降级数、吞吐 req/s；段级耗时
p50/p95 汇总（批次十八：读响应体 timings 字段，端到端数字落到"检索/精排/生成
各占多少"；旧版服务无该字段时自动跳过，向后兼容）；PG 连接数基线与峰值；
soak 模式另有窗口摘要序列与资源曲线判读。
"""
import argparse
import itertools
import os
import re
import subprocess
import sys
import threading
import time
from collections import Counter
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


class _Pacer:
    """全局匀速发车器（批次二十四）：所有线程共享一张发车时刻表。

    落后太多（故障积压/停顿）直接重置到当前时刻，不追发——soak 要的是稳态
    节奏不是补课。线程安全性靠一把锁：领票（拿到自己的发车时刻）与推进
    时刻表是原子的。
    """

    def __init__(self, rps, deadline):
        self._interval = 1.0 / rps
        self._next = time.perf_counter()
        self._deadline = deadline
        self._lock = threading.Lock()

    def wait_turn(self):
        with self._lock:
            now = time.perf_counter()
            if self._next < now - self._interval:
                self._next = now              # 落后重置，不追发
            turn = self._next
            self._next += self._interval
        wait = turn - time.perf_counter()
        if wait > 0:
            time.sleep(wait)


def _worker(url, client, headers, path, make_payload, count, latencies, errors, degraded,
            segments, lock, deadline=None, pacer=None):
    """deadline=None = 定数模式（跑 count 次）；有值 = soak 模式（跑到墙钟截止）。

    soak 模式下单请求失败后退避 0.5s 再继续——服务真挂了别把错误刷成百万条。
    pacer 有值时按全局匀速节奏发车（--rps），无值全速打。
    """
    done = 0
    while (deadline is None and done < count) or \
          (deadline is not None and time.perf_counter() < deadline):
        if pacer is not None:
            pacer.wait_turn()
            if time.perf_counter() >= deadline:
                break                          # 发车等待跨过了截止线，收工不补发
        err = False
        t0 = time.perf_counter()
        try:
            resp = client.post(f"{url}{path}", headers=headers, json=make_payload())
            if resp.status_code >= 400:
                err = True
                with lock:
                    errors.append(f"HTTP {resp.status_code}")
            else:
                body = resp.json()
                # 降级计数（批次二十）：开闸期/供应商限流的响应是 200 + status=degraded，
                # 不进错误列——单独记，容量曲线才不会被"假零错误"糊住
                if body.get("status") == "degraded":
                    err = True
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
            err = True
            with lock:
                errors.append(type(e).__name__)
        finally:
            with lock:
                latencies.append((time.perf_counter() - t0) * 1000)
        done += 1
        if deadline is not None and err:
            time.sleep(0.5)          # soak 故障退避：继续压但别热循环刷错误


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


def _resource_sampler(stop, interval, samples):
    """资源曲线采样（批次二十四 soak）：api 容器 RSS / Redis 账面内存。

    PG 连接数由 --pg-sampling 的采样线程负责，两者互补。单次采样失败静默跳过
    （docker 偶发超时不值得中断长跑），曲线缺点不影响首尾/峰值判读。
    """
    rpw = os.environ.get("REDIS_PASSWORD", "")
    while not stop.is_set():
        api_mb = None
        st = subprocess.run(["docker", "stats", "--no-stream", "--format",
                             "{{.Name}}|{{.MemUsage}}"], capture_output=True)
        for ln in st.stdout.decode("utf-8", "replace").splitlines():
            name, _, usage = ln.partition("|")
            if name.strip() == "docmind-api":
                m = re.match(r"([\d.]+)\s*([KMGT]?iB)", usage.strip())
                if m:
                    mult = {"KiB": 1 / 1024, "MiB": 1.0, "GiB": 1024.0}.get(m.group(2))
                    if mult:
                        api_mb = float(m.group(1)) * mult
        redis_mb = None
        if rpw:
            r = subprocess.run(["docker", "exec", "-e", f"RPW={rpw}", "docmind-redis-1",
                                "sh", "-c",
                                'redis-cli --no-auth-warning -a "$RPW" INFO memory '
                                '| grep "^used_memory:"'], capture_output=True)
            for ln in r.stdout.decode("utf-8", "replace").splitlines():
                try:
                    redis_mb = int(ln.split(":", 1)[1].strip()) / 1048576
                except (ValueError, IndexError):
                    pass
        samples.append((time.time(), api_mb, redis_mb))
        stop.wait(interval)


def main():
    ap = argparse.ArgumentParser(
        description="docmind 负载基准（批次十四；批次二十容量标定；批次二十四 soak 长稳）")
    ap.add_argument("--url", default="http://localhost:8001")
    ap.add_argument("--key", default="", help="API Key（生产形态必传）")
    ap.add_argument("--mode", choices=["search", "ask"], default="search")
    ap.add_argument("--levels", default="1,4,8,16", help="并发档位，逗号分隔")
    ap.add_argument("--n", type=int, default=24, help="每档总请求数（定数模式）")
    ap.add_argument("--duration", type=int, default=0,
                    help="soak 模式：跑到墙钟截止的秒数（>0 生效；0 = 定数模式）")
    ap.add_argument("--rps", type=float, default=0,
                    help="soak 目标速率（请求/秒，全局匀速发车；0 = 不限速全速打）")
    ap.add_argument("--window", type=int, default=30,
                    help="soak 窗口摘要与资源采样的间隔秒数（默认 30）")
    ap.add_argument("--resource-sampling", action="store_true",
                    help="后台采样 api 容器 RSS 与 Redis 内存（soak 泄漏判读用）")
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

    soak = args.duration > 0
    levels = [int(x) for x in args.levels.split(",")]
    if soak and len(levels) != 1:
        print("soak 模式一次只跑一个档位（--levels 32）；多档位扫描用定数模式（不给 --duration）")
        sys.exit(1)

    out_path = _resolve_out(args.out, f"bench_{args.mode}" + ("_soak" if soak else ""))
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
    max_level = max(levels)
    client = httpx.Client(
        timeout=120,
        limits=httpx.Limits(max_connections=max_level * 2 + 8,
                            max_keepalive_connections=max_level),
    )

    samples = []
    res_samples = []
    stop = threading.Event()
    stop_res = threading.Event()
    if args.pg_sampling:
        dsn = args.pg_dsn or os.environ.get("DATABASE_URL") or ""
        threading.Thread(target=_pg_sampler, args=(dsn, stop, samples),
                         daemon=True).start()
    if soak and args.resource_sampling:
        threading.Thread(target=_resource_sampler,
                         args=(stop_res, max(args.window, 10), res_samples),
                         daemon=True).start()

    print(f"基准: {path}  档位 {args.levels}  "
          + (f"soak {args.duration}s / 窗口 {args.window}s / 目标 {args.rps:.1f} req/s"
             if soak else f"每档 n={args.n}")
          + "  基准脚本 v4（批次二十四；共享客户端沿用 v3）")
    print(f"{'并发':>4} {'总数':>4} {'p50ms':>8} {'p95ms':>8} {'maxms':>8} "
          f"{'错误':>6} {'降级':>4} {'req/s':>8}")
    for level in levels:
        latencies, errors, degraded, lock = [], [], [], threading.Lock()
        segments: dict[str, list[float]] = {}
        t0 = time.perf_counter()
        if soak:
            deadline = t0 + args.duration
            pacer = _Pacer(args.rps, deadline) if args.rps > 0 else None
            threads = [threading.Thread(
                target=_worker,
                args=(args.url, client, headers, path, make_payload, 0,
                      latencies, errors, degraded, segments, lock, deadline, pacer),
            ) for _ in range(level)]
            for t in threads:
                t.start()
            # 窗口心跳：长跑期间每窗口一行摘要；小步轮询（0.5s）——收工后
            # 不多睡一个整窗，墙钟与 req/s 口径才准（自检实测教训：整窗 sleep
            # 把 10s 跑出 20s 墙钟，req/s 直接腰斩）
            cursor, win, k = 0, max(args.window, 5), 0
            boundary = t0 + win
            while any(t.is_alive() for t in threads):
                time.sleep(0.5)
                if time.perf_counter() >= boundary:
                    k += 1
                    with lock:
                        chunk = latencies[cursor:]
                        cursor += len(chunk)
                        n_err, n_deg = len(errors), len(degraded)
                    if chunk:
                        print(f"  窗口 {(k - 1) * win:4.0f}-{k * win:4.0f}s  n={len(chunk)}  "
                              f"p50={_pctl(chunk, 50):.0f}ms  p95={_pctl(chunk, 95):.0f}ms  "
                              f"错误累计 {n_err}  降级累计 {n_deg}")
                    boundary += win
        else:
            # n 均摊（批次二十修正）：把 n 拆到 level 个线程（余数前置）——
            # 档位 > n 时实际并发 = n（请求数就是并发上限），实发恒等于 n 不超发
            per, rem = divmod(args.n, level)
            counts = [per + (1 if i < rem else 0) for i in range(level)]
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
    stop_res.set()
    client.close()
    if errors:
        dist = ", ".join(f"{k} ×{v}" for k, v in Counter(errors).most_common())
        print(f"错误定性（批次二十四：分布直接可读，不用翻服务器日志）: {dist}")
        print("判读: HTTP 429 = 限流窗口不够（查 .env 的 RATE_LIMIT_SEARCH 是否已 force-recreate 生效）；"
              "HTTP 503 = 供应商嵌入节流（降 --rps 或对照 ADR-016 外部顶）；其余看 docker logs")
    if samples:
        peak_backends = max(s[0] for s in samples)
        new_conns = samples[-1][1] - samples[0][1]
        print(f"PG 连接: 活动数峰值 {peak_backends}（采样 {len(samples)} 次） | "
              f"本次基准累计新建连接 {new_conns}")
        print("判读：池化后活动数应稳定在 min~max 区间、累计新建接近 0；")
        print("直连模式会话只存活几毫秒，pg_stat_activity/pg_stat_database 可能完全抓不到")
        print("（实测如此，属统计视图可见性盲区，非服务异常）——直连侧的证据看")
        print("容器内 /proc/net/tcp 的 :5432 TIME_WAIT 累积与每档延迟增长即可。")
    if soak:
        # 资源曲线判读（批次二十四）：泄漏看趋势不盯瞬间——首尾对比 + 是否单调爬坡
        rs = [s for s in res_samples if s[1] is not None]
        if len(rs) >= 2:
            growth = rs[-1][1] - rs[0][1]
            peak = max(s[1] for s in rs)
            print(f"api 容器 RSS: 首 {rs[0][1]:.0f}MB → 尾 {rs[-1][1]:.0f}MB"
                  f"（峰值 {peak:.0f}MB，采样 {len(rs)} 次，增长 {growth:+.0f}MB）")
            print("判读: " + ("无泄漏信号（小幅波动属 GC（垃圾回收）/缓存正常）"
                            if growth < 50 else
                            "增长超 50MB——对照逐点曲线确认是否单调爬坡（泄漏嫌疑，立案）"))
        rd = [s for s in res_samples if s[2] is not None]
        if len(rd) >= 2:
            print(f"Redis 账面内存: 首 {rd[0][2]:.1f}MB → 尾 {rd[-1][2]:.1f}MB"
                  f"（峰值 {max(s[2] for s in rd):.1f}MB）")
        if errors:
            print(f"结论: soak 存在 {len(errors)} 个错误——按窗口摘要定位开始时间，"
                  f"对照 docker logs 排查")
        elif degraded:
            print(f"结论: soak 0 错误、{len(degraded)} 次降级——供应商侧压力（基建仍稳），"
                  f"对照段级耗时判读")
        else:
            print("结论: soak PASS——全程 0 错误 0 降级，多并发下稳定运行成立")


if __name__ == "__main__":
    main()
