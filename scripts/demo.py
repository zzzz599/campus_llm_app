"""一键自检与快速复现入口。

按顺序执行以下检查，任一步失败则以非零状态退出：

1. 数据与模块自检：scripts/smoke_test.py（数据规模、关键模块可导入）；
2. 单元测试：pytest tests/（证据回溯、缓存一致性、数字表与提交挂钩）；
3. 注释不一致核验：scripts/verify_issues.py，并读取
   runs/issue_check/report.json 确认 8 条全部 FIXED；
4. 端到端训练冒烟：ml/train.py 在固定划分下重跑有监督模型，
   产物写入 runs/demo_smoke/，不覆盖 reports/ 下的给定基线。

用法：
    python scripts/demo.py                # 上述 1-4 步（有监督冒烟）
    python scripts/demo.py --skip-train   # 只做 1-3 步静态与测试检查
    python scripts/demo.py --full         # 第 4 步改为重跑全部基线（含推荐、聚类、审核）

说明：第 4 步是端到端冒烟，使用单次 75/25 划分，用于确认训练链路可运行；
报告中的网格搜索均值与标准差由 scripts/repro.py 按 configs/ 下配置多次重复生成，
两者口径不同，不直接互相替代。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable


def _run(title: str, cmd: list[str], cwd: Path = ROOT) -> bool:
    print("\n" + "=" * 72)
    print(f"[步骤] {title}")
    print("=" * 72)
    started = time.time()
    proc = subprocess.run(cmd, cwd=str(cwd))
    cost = time.time() - started
    if proc.returncode == 0:
        print(f"[通过] {title}（{cost:.1f}s）")
    else:
        print(f"[失败] {title}（{cost:.1f}s，退出码 {proc.returncode}）")
    return proc.returncode == 0


def check_verify_report() -> bool:
    """verify_issues.py 不以退出码区分 BUG，需读取其 JSON 报告判定。"""
    report_path = ROOT / "runs" / "issue_check" / "report.json"
    if not report_path.exists():
        print("[失败] 未生成 runs/issue_check/report.json")
        return False
    report = json.loads(report_path.read_text(encoding="utf-8"))
    checked = report.get("checked", 0)
    bug = report.get("bug", 0)
    fixed = report.get("fixed", 0)
    print(f"[核验] 注释不一致 {fixed}/{checked} 条 FIXED，未修正 {bug} 条")
    if checked < 8 or bug != 0:
        print("[失败] 注释核验未全部通过，明细见 runs/issue_check/report.json")
        return False
    return True


def print_smoke_metrics(out_dir: Path) -> None:
    metrics_path = out_dir / "supervised.json"
    if not metrics_path.exists():
        return
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    print(f"[产物] {metrics_path.relative_to(ROOT)}")
    print(f"[数据] 训练 {data.get('n_train')} 条 / 测试 {data.get('n_test')} 条，"
          f"特征 {data.get('n_features')} 维，二元特征={data.get('use_bigram')}")
    print("[指标] 测试集 Macro-F1 前三位：")
    for row in data.get("results", [])[:3]:
        params = {k: v for k, v in row.items()
                   if k not in ("model", "accuracy", "macro_f1", "sec")}
        print(f"  - {row['model']:<6} {params}  "
              f"Accuracy={row['accuracy']:.4f} Macro-F1={row['macro_f1']:.4f}")


def main() -> int:
    parser = argparse.ArgumentParser(description="一键自检与快速复现")
    parser.add_argument("--skip-train", action="store_true", help="跳过训练冒烟步骤")
    parser.add_argument("--full", action="store_true",
                        help="训练步骤重跑全部基线（ml/train.py --all）")
    args = parser.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

    results: list[tuple[str, bool]] = []

    results.append((
        "数据与模块自检",
        _run("数据与模块自检", [PY, "scripts/smoke_test.py"]),
    ))

    results.append((
        "单元测试",
        _run("单元测试（pytest tests/）", [PY, "-m", "pytest", "tests", "-q"]),
    ))

    verify_ok = _run("注释不一致核验", [PY, "scripts/verify_issues.py"])
    if verify_ok:
        verify_ok = check_verify_report()
    results.append(("注释不一致核验", verify_ok))

    if not args.skip_train:
        out_dir = ROOT / "runs" / "demo_smoke"
        out_dir.mkdir(parents=True, exist_ok=True)
        if args.full:
            train_cmd = [PY, "ml/train.py", "--all", "--out", out_dir.as_posix()]
            title = "全量基线复现（数据划分固定，产物写入 runs/demo_smoke/）"
        else:
            train_cmd = [PY, "ml/train.py", "--supervised", "--out", out_dir.as_posix()]
            title = "有监督模型训练冒烟（产物写入 runs/demo_smoke/）"
        train_ok = _run(title, train_cmd)
        if train_ok:
            print_smoke_metrics(out_dir)
        results.append(("训练复现", train_ok))

    print("\n" + "=" * 72)
    print("汇总")
    print("=" * 72)
    for name, ok in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")

    if all(ok for _, ok in results):
        print("\n全部检查通过。")
        return 0
    print("\n存在未通过步骤，请按上方日志定位；测试与产物均在仓库内可复查。")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
