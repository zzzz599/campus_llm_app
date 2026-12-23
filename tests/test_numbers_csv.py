"""校验 reports/numbers.csv 与仓库产物、提交的对应关系。

运行：python -m pytest tests/test_numbers_csv.py -q
或：  python tests/test_numbers_csv.py

规则：
1. 表头完整、编号不重复、每行字段数一致；
2. 状态为「已实测」「已复核」的行，数值、脚本、种子、输出文件、commit 均不能为空；
3. 输出列中出现的每个 reports/ 或 runs/ 路径必须在仓库中真实存在；
4. commit 必须是 7~40 位十六进制哈希，且能在当前 Git 历史中找到。
「给定基线」等教师产物行不强制数值口径，但填写了路径与 commit 时同样校验存在性。
"""
from __future__ import annotations

import csv
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "reports" / "numbers.csv"

STRICT_STATUS = {"已实测", "已复核"}
PATH_RE = re.compile(r"(?:reports|runs)/[A-Za-z0-9_./\-]+")
HASH_RE = re.compile(r"^[0-9a-f]{7,40}$")
REQUIRED_COLUMNS = {
    "id", "报告位置", "指标名称", "数值", "实验脚本",
    "seed", "输出文件", "commit", "状态",
}


def load_rows() -> list[dict]:
    with CSV_PATH.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    return rows


def git_commit_exists(h: str) -> bool:
    try:
        res = subprocess.run(
            ["git", "-C", str(ROOT), "cat-file", "-t", h],
            capture_output=True, text=True, encoding="utf-8",
        )
        return res.returncode == 0 and res.stdout.strip() == "commit"
    except OSError:
        return False


def extract_paths(cell: str) -> list[str]:
    return [p.rstrip("/") for p in PATH_RE.findall(cell or "")]


def test_header_and_shape():
    raw = CSV_PATH.read_text(encoding="utf-8-sig").splitlines()
    assert raw, "numbers.csv 为空"
    header = next(csv.reader([raw[0]]))
    missing = REQUIRED_COLUMNS - set(header)
    assert not missing, f"表头缺列：{missing}"
    ncol = len(header)
    bad = [i + 2 for i, line in enumerate(raw[1:]) if line.strip()
           and len(next(csv.reader([line]))) != ncol]
    assert not bad, f"以下行字段数不为 {ncol}，检查未转义逗号：{bad}"


def test_no_duplicate_id():
    ids = [r["id"] for r in load_rows()]
    dup = {i for i in ids if ids.count(i) > 1}
    assert not dup, f"编号重复：{dup}"


def test_output_paths_exist():
    missing = []
    for r in load_rows():
        for p in extract_paths(r.get("输出文件", "")):
            if not (ROOT / p).exists():
                missing.append(f"{r['id']}: {p}")
    assert not missing, "输出路径不存在：\n" + "\n".join(missing)


def test_strict_rows_complete():
    problems = []
    for r in load_rows():
        status = (r.get("状态") or "").strip()
        if status not in STRICT_STATUS:
            continue
        rid = r["id"]
        for col in ("数值", "实验脚本", "seed", "输出文件", "commit"):
            if not (r.get(col) or "").strip():
                problems.append(f"{rid}: {col} 为空")
        h = (r.get("commit") or "").strip()
        if h:
            if not HASH_RE.match(h):
                problems.append(f"{rid}: commit 格式非法 {h!r}")
            elif not git_commit_exists(h):
                problems.append(f"{rid}: commit 在当前 Git 历史中不存在 {h}")
        for p in extract_paths(r.get("输出文件", "")):
            if not (ROOT / p).exists():
                problems.append(f"{rid}: 输出文件不存在 -> {p}")
    assert not problems, "实测/复核行不完整：\n" + "\n".join(problems)


def test_commit_format_when_present():
    bad = []
    for r in load_rows():
        h = (r.get("commit") or "").strip()
        if h and not HASH_RE.match(h):
            bad.append(f"{r['id']}: {h!r}")
    assert not bad, "commit 列存在非法哈希：\n" + "\n".join(bad)


def test_progress_summary(capsys):
    rows = load_rows()
    strict = sum(1 for r in rows if (r.get("状态") or "").strip() in STRICT_STATUS)
    linked = sum(1 for r in rows if HASH_RE.match((r.get("commit") or "").strip()))
    print(f"[进度] 实测/复核 {strict}/{len(rows)} 条，已关联 commit {linked}/{len(rows)} 条")


if __name__ == "__main__":
    test_header_and_shape()
    print("PASS  test_header_and_shape")
    test_no_duplicate_id()
    print("PASS  test_no_duplicate_id")
    test_output_paths_exist()
    print("PASS  test_output_paths_exist")
    test_strict_rows_complete()
    print("PASS  test_strict_rows_complete")
    test_commit_format_when_present()
    print("PASS  test_commit_format_when_present")
    test_progress_summary()
