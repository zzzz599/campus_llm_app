"""统一实验入口：configs/*.json -> runs/<exp_id>/，保证「数字可复现」。

用法：
    python scripts/repro.py --list
    python scripts/repro.py --config configs/lr_grid.json
    python scripts/repro.py --config configs/lr_grid.json --tag rerun1 --seed 2026

产物（每次运行一个目录，全部提交到仓库）：
    runs/<exp_id>[_tag]/config.json    本次运行的完整配置快照（含 seed）
    runs/<exp_id>[_tag]/metrics.json   指标（报告里的数字从这里抄）
    runs/<exp_id>[_tag]/log.txt        运行日志

接实验：在下面的 EXPERIMENTS 里注册一个函数，函数返回 dict 即可。
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"


# ---------------------------------------------------------------- 种子与环境
def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass


def env_info() -> dict:
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cwd": str(Path.cwd()),
    }
    for pkg in ("numpy", "pandas", "sklearn", "torch", "fastapi"):
        try:
            info[pkg] = __import__(pkg).__version__
        except Exception:
            info[pkg] = None
    return info


# ---------------------------------------------------------------- 实验注册表
def exp_demo(cfg: dict, log) -> dict:
    """演示用：证明「配置 -> 运行 -> 产物」链路是通的，可随时删掉。"""
    time.sleep(0.2)
    log("demo: 用配置里的 search.values 模拟一组指标")
    values = cfg.get("search", {}).get("values", [])
    metrics = {f"synthetic_{i}": round(1.0 / (i + 2), 4) for i, _ in enumerate(values)}
    return {"synthetic": metrics, "n_values": len(values)}


def exp_lr_grid(cfg: dict, log) -> dict:
    """TODO(第 6 天)：逻辑回归 L2 网格搜索。

    参考实现思路：
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import cross_val_score, StratifiedKFold
        对 cfg["search"]["values"] 里每个 C，做 5 折 CV、重复 3 个 seed，
        记录 macro_f1 的均值/标准差，最后回写 metrics。
    必须记录：每组 C 的 macro_f1(mean±std)、最终选哪一组、为什么不选最高那组。
    """
    raise NotImplementedError("exp_lr_grid 未实现：从这里接你（或队友）的真实训练代码")


def exp_kmeans_grid(cfg: dict, log) -> dict:
    """TODO(第 7 天)：K-Means 的 k 搜索 + 轮廓系数。"""
    raise NotImplementedError("exp_kmeans_grid 未实现")


def exp_socialmf_cold(cfg: dict, log) -> dict:
    """TODO(第 9 天)：SocialMF 冷启动复现与改进方案对比。"""
    raise NotImplementedError("exp_socialmf_cold 未实现")


def exp_audit_eval(cfg: dict, log) -> dict:
    """TODO(第 10 天)：审核模块的准确率 / Macro-F1 / 证据回溯率评测。"""
    raise NotImplementedError("exp_audit_eval 未实现")


EXPERIMENTS = {
    "demo": exp_demo,
    "supervised_lr": exp_lr_grid,
    "unsupervised_kmeans": exp_kmeans_grid,
    "rec_socialmf": exp_socialmf_cold,
    "llm_audit": exp_audit_eval,
}


# ---------------------------------------------------------------- 主流程
def run(config_path: Path, tag: str | None, seed_override: int | None) -> int:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    seed = int(seed_override if seed_override is not None else cfg.get("seed", 42))
    cfg["seed"] = seed
    exp_id = cfg.get("exp_id") or config_path.stem
    run_name = f"{exp_id}_{tag}" if tag else exp_id
    out_dir = RUNS / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []

    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line)
        log_lines.append(line)

    log(f"exp_id={run_name} config={config_path.name} seed={seed}")
    set_seed(seed)
    info = env_info()
    log(f"env: python={info['python']} numpy={info['numpy']} sklearn={info['sklearn']}")

    (out_dir / "config.json").write_text(
        json.dumps({"config": cfg, "config_file": config_path.name, "env": info},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    module = cfg.get("module")
    fn = EXPERIMENTS.get(module)
    started = time.time()
    try:
        if fn is None:
            raise KeyError(f"module={module!r} 未注册，可选：{list(EXPERIMENTS)}")
        result = fn(cfg, log)
        status, err = "ok", None
    except NotImplementedError as e:
        result, status, err = {}, "not_implemented", str(e)
        log(f"未实现：{e}")
    except Exception as e:  # noqa: BLE001
        result, status, err = {}, "error", f"{type(e).__name__}: {e}"
        log("运行失败：\n" + traceback.format_exc())

    elapsed = round(time.time() - started, 3)
    metrics = {
        "exp_id": run_name,
        "module": module,
        "seed": seed,
        "status": status,
        "error": err,
        "elapsed_sec": elapsed,
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "metrics": result,
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "log.txt").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    log(f"产物已写入 {out_dir.relative_to(ROOT)}（status={status}, {elapsed}s）")
    if status == "ok":
        log("下一步：把 metrics.json 里的数字填进 reports/numbers.csv，再提交")
    return 0 if status == "ok" else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="实验统一入口")
    ap.add_argument("--config", type=Path, help="configs/xxx.json")
    ap.add_argument("--tag", help="同一实验多次运行时的后缀，如 rerun1")
    ap.add_argument("--seed", type=int, help="覆盖配置里的 seed")
    ap.add_argument("--list", action="store_true", help="列出已注册的实验模块")
    args = ap.parse_args()

    if args.list:
        print("已注册的实验模块：")
        for k, v in EXPERIMENTS.items():
            print(f"  {k:24s} -> {v.__name__}")
        print("\n可用的配置文件：")
        for p in sorted((ROOT / "configs").glob("*.json")):
            if p.name.startswith("_"):
                continue
            print(f"  {p.relative_to(ROOT)}")
        return 0

    if not args.config:
        ap.print_help()
        return 2
    return run(args.config, args.tag, args.seed)


if __name__ == "__main__":
    raise SystemExit(main())
