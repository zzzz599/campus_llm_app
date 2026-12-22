"""冒烟测试：拿到基线工程后第一天跑一次，作为「接口冻结」的证据。

检查项：
  1. 数据文件是否齐全（D1~D4）以及规模是否符合任务书
  2. 关键模块能否 import（ml / app）
  3. Web 服务能否起来，四个页面 / 接口是否可达
  4. 推荐与审核接口是否返回可解析的 JSON

用法：
    python scripts/smoke_test.py                 # 只查文件与 import
    python scripts/smoke_test.py --base-url http://127.0.0.1:8000   # 连着服务一起查

产物：runs/smoke_<时间戳>/report.json（提交进仓库）
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"

EXPECTED = {
    "D1": {"file": "data/interactions.csv", "rows": 5290},
    "D2": {"file": "data/texts.csv", "rows": 900},
    "D3": {"file": "data/social.csv", "rows": 971},
    "D4": {"file": "data/context.csv", "rows": 5290},
}
ALT = {
    "D1": ["data/d1*", "data/*interact*"],
    "D2": ["data/d2*", "data/texts*.csv", "data/*corpus*"],
    "D3": ["data/d3*", "data/social*"],
    "D4": ["data/d4*", "data/context*"],
}


def find_data(tag: str) -> Path | None:
    exact = ROOT / EXPECTED[tag]["file"]
    if exact.exists():
        return exact
    for pat in ALT[tag]:
        hits = sorted(ROOT.glob(pat))
        hits = [h for h in hits if h.suffix.lower() in {".csv", ".json", ".jsonl", ".txt"}]
        if hits:
            return hits[0]
    return None


def count_rows(path: Path) -> int | None:
    try:
        if path.suffix.lower() in {".jsonl", ".txt"}:
            return sum(1 for line in path.open(encoding="utf-8") if line.strip())
        if path.suffix.lower() == ".json":
            obj = json.loads(path.read_text(encoding="utf-8"))
            return len(obj) if isinstance(obj, (list, dict)) else None
        with path.open(encoding="utf-8", errors="ignore") as f:
            return max(sum(1 for _ in f) - 1, 0)
    except Exception:
        return None


def check_data(results: list[dict]) -> None:
    for tag, spec in EXPECTED.items():
        path = find_data(tag)
        if path is None:
            results.append({"check": f"data_{tag}", "ok": False,
                            "detail": f"未找到，尝试过 {spec['patterns']}"})
            continue
        rows = count_rows(path)
        ok = rows is not None and abs(rows - spec["rows"]) <= spec["rows"] * 0.02
        results.append({
            "check": f"data_{tag}", "ok": ok,
            "detail": f"{path.relative_to(ROOT)} 行数={rows} 期望≈{spec['rows']}",
        })


def check_imports(results: list[dict]) -> None:
    """ml 与 app 不是包（没有 __init__.py），按脚本目录加入 sys.path 后导入。"""
    targets = [("ml.train", ROOT / "ml", "train"), ("app.main", ROOT / "app", "main")]
    for name, path, mod in targets:
        sys.path.insert(0, str(path))
        try:
            importlib.import_module(mod)
            results.append({"check": f"import_{name}", "ok": True, "detail": f"{mod}.py 可导入"})
        except ModuleNotFoundError as e:
            dep = str(e).split("'")[1] if "'" in str(e) else str(e)
            hint = "（缺依赖，先 pip install fastapi uvicorn）" if dep == "fastapi" else ""
            results.append({"check": f"import_{name}", "ok": False,
                            "detail": f"缺少模块 {dep}{hint}"})
        except Exception as e:  # noqa: BLE001
            results.append({"check": f"import_{name}", "ok": False,
                            "detail": f"{type(e).__name__}: {e}"})
        finally:
            sys.path.remove(str(path))


def http_get(url: str, timeout: float = 5.0):
    req = urllib.request.Request(url, headers={"User-Agent": "smoke-test"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read(4000).decode("utf-8", "ignore")


def check_http(base: str, results: list[dict]) -> None:
    # 与 app/main.py 的真实路由一致：用户编号是 u0001 形式，推荐接口参数名是 k
    probes = [
        ("page_index", "/"),
        ("api_stats", "/api/stats"),
        ("api_rec", "/api/recommend?user_id=u0001&k=10"),
        ("api_audit", "/api/audit?limit=15"),
    ]
    for name, path in probes:
        url = base.rstrip("/") + path
        try:
            status, body = http_get(url)
            ok = 200 <= status < 300
            if name == "api_rec" and ok:
                try:
                    json.loads(body)
                except json.JSONDecodeError:
                    ok = False
            results.append({"check": name, "ok": ok, "detail": f"{url} -> {status}"})
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            results.append({"check": name, "ok": False, "detail": f"{url} -> {e}"})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", help="已启动的服务地址，如 http://127.0.0.1:8000")
    args = ap.parse_args()

    results: list[dict] = []
    check_data(results)
    check_imports(results)
    if args.base_url:
        check_http(args.base_url, results)

    passed = sum(1 for r in results if r["ok"])
    out_dir = RUNS / f"smoke_{datetime.now():%Y%m%d_%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "base_url": args.base_url,
        "passed": passed,
        "total": len(results),
        "results": results,
    }
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    for r in results:
        print(f"{'PASS' if r['ok'] else 'FAIL'}  {r['check']:18s} {r['detail']}")
    print(f"\n{passed}/{len(results)} 通过，报告：{out_dir.relative_to(ROOT)}")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
