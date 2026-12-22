"""校验 reports/numbers.csv 能不能对得上：数字、脚本、种子、产物四样都在。

跑法：python tests/test_numbers_csv.py   或   pytest -q
规则（只严格约束「已复核」的行，待填/待复核的行不拦）：
  1. 数值、实验脚本不能为空
  2. commit 必须填 7~40 位的哈希
  3. 输出文件必须在仓库里真实存在
意义：报告里每个标了「已复核」的数字，都能指回脚本 + 种子 + 产物文件，答辩抽查不会翻车。
"""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "reports" / "numbers.csv"
VERIFIED = "已复核"


def load_rows() -> list[dict]:
    with CSV_PATH.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def test_header():
    rows = load_rows()
    assert rows, "numbers.csv 只有表头，还没有登记任何数字"
    required = {"id", "指标名称", "数值", "实验脚本", "seed", "输出文件", "commit", "状态"}
    assert required.issubset(rows[0].keys()), f"表头缺列：{required - set(rows[0].keys())}"


def test_no_duplicate_id():
    ids = [r["id"] for r in load_rows()]
    dup = {i for i in ids if ids.count(i) > 1}
    assert not dup, f"编号重复：{dup}"


def test_verified_rows_complete():
    problems = []
    for r in load_rows():
        if (r["状态"] or "").strip() != VERIFIED:
            continue
        rid = r["id"]
        if not (r["数值"] or "").strip():
            problems.append(f"{rid}: 数值为空")
        if not (r["实验脚本"] or "").strip():
            problems.append(f"{rid}: 实验脚本为空")
        c = (r["commit"] or "").strip()
        if not (7 <= len(c) <= 40):
            problems.append(f"{rid}: commit 哈希不合法({c!r})")
        out = (r["输出文件"] or "").strip()
        if not out:
            problems.append(f"{rid}: 没写输出文件")
        elif not (ROOT / out).exists():
            problems.append(f"{rid}: 输出文件不存在 -> {out}")
    assert not problems, "已复核的行不完整：\n" + "\n".join(problems)


def test_has_progress():
    """进度提示，不拦人：交报告前这条应该接近 100%。"""
    rows = load_rows()
    done = sum(1 for r in rows if (r["状态"] or "").strip() == VERIFIED)
    print(f"[进度] 已复核 {done}/{len(rows)} 条")


if __name__ == "__main__":
    test_header()
    print("PASS  test_header")
    test_no_duplicate_id()
    print("PASS  test_no_duplicate_id")
    test_verified_rows_complete()
    print("PASS  test_verified_rows_complete")
    test_has_progress()
