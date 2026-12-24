"""推荐接口压测：服务端同口径 P95 + keep-alive 端到端时延（报告 5.1）。

用法：
    python scripts/bench.py --out runs/bench --n 200

口径说明（避免把不同测量相加）：
- 服务端阶段耗时由 app/main.py 在请求内用 perf_counter 记录，/api/stats 的
  stages 按 recompute / compute / cache_hit / batch 分别给 P50/P95：
    A. recompute：优化前等价路径，每条请求重新计算一次打分矩阵 score(R) 并构建推荐；
    B. compute  ：打分矩阵复用预热结果，但结果缓存未命中，仍需候选过滤与理由生成；
    C. cache_hit：结果缓存命中，直接返回；
    D. batch    ：一次请求为 10 个用户整批构建（请求带 nocache=1 强制绕过结果
                  缓存，重复使用同一用户组也仍是构建耗时；不与单用户直接比较）。
- 客户端时延通过复用 TCP 连接测量，是含 HTTP、序列化与本地回环的端到端数字，
  只能作为接口整体响应参考，不能替代服务端阶段 P95。
- 进程内单独测得的 score(R) 耗时只用于解释“打分本身”的量级，不与在线 P95 相加。

产物：<out>/bench.json 与 <out>/bench.md。
"""
from __future__ import annotations

import argparse
import http.client
import json
import platform
import statistics
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE_HOST = "127.0.0.1"
BASE_PORT = 8765


def wait_up(port: int, tries: int = 60) -> dict:
    for _ in range(tries):
        try:
            with urllib.request.urlopen(
                    f"http://{BASE_HOST}:{port}/api/stats", timeout=2) as r:
                return json.loads(r.read())
        except Exception:  # noqa: BLE001
            time.sleep(0.5)
    raise SystemExit("服务 30 秒内未起来，检查端口是否被占用")


def pct(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    i = min(len(xs) - 1, int(round(q * (len(xs) - 1))))
    return round(xs[i], 3)


class KeepAliveClient:
    """复用同一条 TCP 连接，避免每请求新建连接的握手抖动主导本地回环时延。"""

    def __init__(self, port: int):
        self.port = port
        self.conn = None
        self._connect()

    def _connect(self):
        self.conn = http.client.HTTPConnection(BASE_HOST, self.port, timeout=10)

    def get(self, path: str):
        t0 = time.perf_counter()
        try:
            self.conn.request("GET", path)
            resp = self.conn.getresponse()
            body = resp.read()
        except Exception:  # noqa: BLE001
            try:
                self.conn.close()
            finally:
                self._connect()
            t0 = time.perf_counter()
            self.conn.request("GET", path)
            resp = self.conn.getresponse()
            body = resp.read()
        return body, (time.perf_counter() - t0) * 1000


def run_phase(client: KeepAliveClient, name: str, path_fn, n: int) -> dict:
    lat, first_items = [], None
    for i in range(n):
        body, ms = client.get(path_fn(i))
        lat.append(ms)
        if i == 0:
            try:
                first_items = len(json.loads(body))
            except (ValueError, TypeError):
                first_items = None
    return {"phase": name, "n": n,
            "p50_ms": pct(lat, 0.50), "p95_ms": pct(lat, 0.95),
            "mean_ms": round(statistics.fmean(lat), 3),
            "max_ms": round(max(lat), 3), "min_ms": round(min(lat), 3),
            "first_items": first_items}


def score_only_microbench(repeats: int = 200) -> dict:
    """独立进程内的打分矩阵微基准，仅说明 score(R) 自身耗时，不与请求 P95 相加。"""
    sys.path.insert(0, str(ROOT / "ml"))
    import data as D  # noqa: E402
    import recommend as RC  # noqa: E402

    d = D.load_all(str(ROOT / "data"))
    r_mat = D.build_matrix(d["inter"], len(d["users"]), len(d["items"]))
    eng = RC.ItemKNN(topk=30).fit(r_mat)
    eng.score(r_mat)  # 预热
    xs = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        eng.score(r_mat)
        xs.append((time.perf_counter() - t0) * 1000)
    return {"repeats": repeats, "p50_ms": pct(xs, 0.50), "p95_ms": pct(xs, 0.95)}


def stage_row(stages: dict, name: str):
    s = stages.get(name)
    if not s:
        return None
    return {"n": s["n"], "p50_ms": s["p50_ms"], "p95_ms": s["p95_ms"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/bench")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--port", type=int, default=BASE_PORT)
    a = ap.parse_args()

    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)

    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--host", BASE_HOST,
         "--port", str(a.port), "--log-level", "warning"],
        cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        st = wait_up(a.port)
        print("服务已就绪:", {k: st.get(k) for k in ("warm_sec", "score_sec", "llm_model")})
        client = KeepAliveClient(a.port)

        def uid(i: int) -> str:
            return f"u{(i % 40) + 1:04d}"

        # A. 优化前等价：每请求重算 score(R)，且不读写结果缓存
        for i in range(40):  # 预热，避免首轮 numpy/连接初始化计入
            client.get(f"/api/recommend?user_id={uid(i)}&k=10&recompute=1")
        phase_a = run_phase(
            client, "A_recompute(每请求重算打分)",
            lambda i: f"/api/recommend?user_id={uid(i)}&k=10&recompute=1", a.n)
        print("A:", phase_a)

        # B. 优化后缓存命中：先为 40 个用户填满缓存，再测命中
        for i in range(40):
            client.get(f"/api/recommend?user_id={uid(i)}&k=10")
        phase_b = run_phase(
            client, "B_cache_hit(结果缓存命中)",
            lambda i: f"/api/recommend?user_id={uid(i)}&k=10", a.n)
        print("B:", phase_b)

        # C. 批处理：每轮 10 个用户并带 nocache=1，强制整批实际构建。
        # 用户组按 t%20 轮转只是为了分散取样；“是否构建”由 nocache 保证，
        # 因此调大 --n 重复用到同一用户组时，batch 计时与 cache_miss 口径仍成立，
        # 不会出现重复命中缓存却仍被标成“未缓存”的情况。
        n_batch = max(20, a.n // 10)

        def batch_path(t: int) -> str:
            start = 41 + (t % 20) * 10
            ids = ",".join(f"u{j:04d}" for j in range(start, start + 10))
            return f"/api/recommend_batch?user_ids={ids}&k=10&nocache=1"

        phase_c = run_phase(client, "C_batch(10用户整批构建/强制绕过缓存)", batch_path, n_batch)
        print("C:", phase_c)

        stats = json.loads(client.get("/api/stats")[0])
        stages = stats.get("stages", {})
        score_only = score_only_microbench()

        rec = stage_row(stages, "recompute")
        hit = stage_row(stages, "cache_hit")

        result = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "env": {"python": sys.version.split()[0], "platform": platform.platform()},
            "method": {
                "client": "http.client keep-alive 复用连接",
                "server_timing": "请求内 perf_counter，按 stage 分组，见 /api/stats",
                "warning": "客户端端到端 P95 含 HTTP/序列化/回环，不与服务端阶段 P95 相加或混用",
            },
            "client_phases": [phase_a, phase_b, phase_c],
            "server_stages": {k: stage_row(stages, k)
                              for k in ("recompute", "compute", "cache_hit", "batch")},
            "cache": {"hit": stats.get("cache_hit"), "miss": stats.get("cache_miss")},
            "score_only_microbench": score_only,
            "warm": {"score_sec": stats.get("score_sec"), "warm_sec": stats.get("warm_sec")},
        }
        (out / "bench.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

        def fmt(row, key):
            return "—" if not row or row.get(key) is None else row[key]

        md = [
            "# 推荐接口压测（同口径服务端耗时 + 端到端参考）",
            "",
            f"生成时间：{result['generated_at']}；Python {result['env']['python']}；{result['env']['platform']}",
            "",
            "## 1. 服务端分阶段耗时（报告 5.1 主引用）",
            "",
            "| 阶段 | 样本数 | P50(ms) | P95(ms) | 含义 |",
            "|---|---:|---:|---:|---|",
            f"| A recompute | {fmt(rec,'n')} | {fmt(rec,'p50_ms')} | **{fmt(rec,'p95_ms')}** | 优化前等价：每请求重算 score(R) 并构建 |",
            f"| compute | {fmt(stage_row(stages,'compute'),'n')} | {fmt(stage_row(stages,'compute'),'p50_ms')} | {fmt(stage_row(stages,'compute'),'p95_ms')} | 复用打分矩阵、缓存未命中的构建 |",
            f"| B cache_hit | {fmt(hit,'n')} | {fmt(hit,'p50_ms')} | **{fmt(hit,'p95_ms')}** | 结果缓存命中直接返回 |",
            f"| C batch | {fmt(stage_row(stages,'batch'),'n')} | {fmt(stage_row(stages,'batch'),'p50_ms')} | {fmt(stage_row(stages,'batch'),'p95_ms')} | 10 个用户整批构建耗时（nocache 强制绕过缓存），不与单用户直接比较 |",
            "",
        ]
        if rec and hit:
            md += [
                f"- 请求内计时绝对值：每请求重算 {rec['p95_ms']}ms、"
                f"缓存查表 {hit['p95_ms']}ms。",
                "- cache_hit 阶段只包含缓存查找与计时记录，JSON 序列化在计时之外，"
                "因此不用两者比值作为端到端加速倍数；用户实际响应请看第 2 节。",
                "",
            ]
        md += [
            "## 2. 客户端 keep-alive 端到端时延（参考）",
            "",
            "| 阶段 | 请求数 | P50(ms) | P95(ms) | 均值(ms) |",
            "|---|---:|---:|---:|---:|",
        ]
        for p in result["client_phases"]:
            md.append(f"| {p['phase']} | {p['n']} | {p['p50_ms']} | **{p['p95_ms']}** | {p['mean_ms']} |")
        ca, cb = phase_a["p95_ms"], phase_b["p95_ms"]
        e2e_ratio = round(ca / cb, 2) if cb > 0 else None
        md += [
            "",
            f"- 复用连接的端到端 P95：A 重算路径 {ca}ms → B 缓存命中 {cb}ms"
            + (f"（本机约 {e2e_ratio}×，含 HTTP 与序列化，仅作本机参考）。" if e2e_ratio else "。"),
            "客户端数字包含本地回环 HTTP、uvicorn 调度与 JSON 序列化，单 worker 下仍有抖动，",
            "**不能等同于服务端计算 P95，也不与离线打分耗时相加**。",
            "",
            "## 3. 打分矩阵单独微基准（仅量级分解）",
            "",
            f"- 独立进程内重复 {score_only['repeats']} 次 `score(R)`："
            f"P50 {score_only['p50_ms']}ms / P95 {score_only['p95_ms']}ms。",
            f"- 预热时整矩阵打分一次耗时 {stats.get('score_sec')}s，优化后该成本只在启动/物品池变更时发生。",
            f"- 缓存命中 {stats.get('cache_hit')} 次 / 未命中 {stats.get('cache_miss')} 次"
            "（recompute 对照、普通冷请求与 batch 构建均计入；batch 带 nocache=1，"
            "按组内每个实际构建的用户计一次 miss；cache_hit 阶段只含请求内查表）。",
            "",
            "## 4. 口径与局限",
            "",
            "- recompute 与 cache_hit 均为单个推荐请求在服务端对应阶段的计时，可直接比较；",
            "  batch 为 10 个用户的整批计时，按用户折算时需除以 10。",
            "- batch 阶段固定传 nocache=1 强制构建，不依赖用户组首次未缓存；",
            "  因此增大 --n 导致用户组重复时，测到的仍是整批构建而非缓存命中。",
            "- 理由生成在默认 mock 后端为本地规则，未计入真实大模型网络延迟；接入在线模型后，",
            "  未命中路径会额外包含模型调用耗时，缓存收益会更明显。",
            "- 进一步降低端到端抖动可使用多 worker 与连接池，本报告不据此宣称端到端 P95 同比例下降。",
            "",
        ]
        (out / "bench.md").write_text("\n".join(md), encoding="utf-8")
        print("产物:", (out / "bench.json").relative_to(ROOT),
              (out / "bench.md").relative_to(ROOT))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
