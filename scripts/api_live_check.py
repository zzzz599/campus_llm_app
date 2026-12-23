"""后端接口联机检查：启动真实 HTTP 服务，验证推荐、审核、记录与错误处理。

用法：
    python scripts/api_live_check.py
    python scripts/api_live_check.py --port 8011 --out runs/api_regression

产物（写入 --out 目录）：
    report.json   各检查项状态与说明
    report.md     汇总表
    samples.json  代表性响应样例
    server.log    服务进程输出
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def request(method: str, url: str, body: dict | None = None, timeout: int = 10):
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            payload = json.loads(e.read().decode("utf-8"))
        except Exception:
            payload = {}
        return e.code, payload


def wait_ready(base: str, proc: subprocess.Popen, deadline: float = 45.0):
    start = time.time()
    while time.time() - start < deadline:
        if proc.poll() is not None:
            return False, "服务进程提前退出，见 server.log"
        try:
            status, stats = request("GET", base + "/api/stats", timeout=3)
            if status == 200:
                return True, stats
        except Exception:
            time.sleep(0.5)
    return False, "等待 /api/stats 超时"


def main():
    ap = argparse.ArgumentParser(description="后端接口联机检查")
    ap.add_argument("--port", type=int, default=8011)
    ap.add_argument("--out", default="runs/api_regression")
    args = ap.parse_args()

    out_dir = (ROOT / args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    base = f"http://127.0.0.1:{args.port}"
    log_path = out_dir / "server.log"

    checks = []
    samples = {}

    def record(name: str, ok: bool, detail: str):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    with open(log_path, "wb") as logf:
        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app.main:app",
             "--host", "127.0.0.1", "--port", str(args.port)],
            cwd=str(ROOT), stdout=logf, stderr=subprocess.STDOUT,
        )
        try:
            ready, info = wait_ready(base, proc)
            if not ready:
                record("服务启动", False, str(info))
                _write_reports(out_dir, checks, samples)
                return 1
            record("服务启动与 /api/stats", True,
                   f"model={info.get('llm_model')}，用户 {info.get('users')}，"
                   f"内容 {info.get('items')}，交互 {info.get('interactions')}")
            samples["stats"] = info

            # 登录：正常与不存在用户
            st, login = request("POST", base + "/api/login", {"user_id": "u0001"})
            record("登录成功", st == 200 and login.get("user_id") == "u0001",
                   f"HTTP {st}，返回 {login}")
            st, _ = request("POST", base + "/api/login", {"user_id": "u9999"})
            record("登录未知用户返回 404", st == 404, f"HTTP {st}")

            # 推荐：字段、满读热门兜底、未读满用户的候选过滤、topk 兼容参数
            with open(ROOT / "data" / "interactions.csv", encoding="utf-8") as f:
                inter = list(csv.DictReader(f))
            read_map: dict[str, set] = {}
            for r in inter:
                read_map.setdefault(r["user_id"], set()).add(r["item_id"])

            st, rec = request("GET", base + "/api/recommend?user_id=u0001&k=10")
            hit_full = [x["item_id"] for x in rec if x["item_id"] in read_map.get("u0001", set())]
            fields_ok = all(
                {"item_id", "title", "category", "score", "fallback", "reason"} <= set(x)
                for x in rec
            )
            fallback_ok = bool(rec) and all(x.get("fallback") is True for x in rec)
            record("已读满用户返回热门兜底",
                   st == 200 and len(rec) == 10 and fields_ok and fallback_ok,
                   f"HTTP {st}，{len(rec)} 条，热门中与历史交互重合 {len(hit_full)} 条，fallback=True")
            samples["recommend_fallback"] = rec[0] if rec else None

            uid_filter = next(
                (u for u, s in sorted(read_map.items()) if u != "u0001" and len(s) < 50),
                None,
            )
            if uid_filter:
                st, rec_f = request("GET", base + f"/api/recommend?user_id={uid_filter}&k=10")
                hit = [x["item_id"] for x in rec_f if x["item_id"] in read_map[uid_filter]]
                non_fallback = all(x.get("fallback") is False for x in rec_f)
                record("未读满用户候选过滤",
                       st == 200 and len(rec_f) == 10 and not hit and non_fallback,
                       f"{uid_filter} 返回 {len(rec_f)} 条，已交互命中 {len(hit)} 条，fallback=False")
                samples["recommend_filtered"] = rec_f[0] if rec_f else None
            else:
                record("未读满用户候选过滤", False, "未找到已读少于 50 条的用户")

            st, rec5 = request("GET", base + "/api/recommend?user_id=u0001&topk=5")
            record("topk 参数兼容", st == 200 and len(rec5) == 5,
                   f"topk=5 返回 {len(rec5) if isinstance(rec5, list) else '非数组'} 条")

            st, _ = request("GET", base + "/api/recommend?user_id=u9999")
            record("推荐未知用户返回 404", st == 404, f"HTTP {st}")

            # 批处理
            st, batch = request(
                "GET", base + "/api/recommend_batch?user_ids=u0001,u0002&k=5")
            record("批量推荐",
                   st == 200 and batch.get("n") == 2 and
                   set(batch.get("results", {})) == {"u0001", "u0002"},
                   f"HTTP {st}，n={batch.get('n') if isinstance(batch, dict) else '-'}")

            # 发布：正常放行、违规拦截、短文本 400、证据可回溯
            normal_text = "图书馆三楼今晚七点自习，有人一起讨论课后题"
            st, pub_ok = request("POST", base + "/api/publish", {"text": normal_text})
            audit_ok = pub_ok.get("audit", {})
            record("正常内容发布放行",
                   st == 200 and pub_ok.get("published") is True and
                   audit_ok.get("label") == "normal",
                   f"label={audit_ok.get('label')}，published={pub_ok.get('published')}")

            ad_text = "第三章课后题资料免费领，加微信 138xxxx1234"
            st, pub_bad = request("POST", base + "/api/publish", {"text": ad_text})
            a = pub_bad.get("audit", {})
            spans = a.get("evidence") or []
            traceable = bool(spans) and all(
                ad_text[e["start"]:e["end"]] == e["span"] for e in spans
            )
            record("违规内容拦截且证据可回溯",
                   st == 200 and pub_bad.get("published") is False and traceable,
                   f"label={a.get('label')}，证据 {[e.get('span') for e in spans]}，"
                   f"attempts={a.get('attempts')}，degraded={a.get('degraded')}")
            samples["publish_violation"] = pub_bad

            st, _ = request("POST", base + "/api/publish", {"text": "ab"})
            record("过短文本返回 400", st == 400, f"HTTP {st}")

            # 独立审核接口与记录查询
            mark = "接口联机检查专用文本：二手自行车转让，食堂门口交接"
            st, only_audit = request("POST", base + "/api/audit", {"text": mark})
            record("POST /api/audit 返回审核结果",
                   st == 200 and "label" in only_audit and "evidence" in only_audit,
                   f"HTTP {st}，label={only_audit.get('label')}")

            st, records = request("GET", base + "/api/audit/records?limit=50")
            found_records = any(x.get("text") == mark for x in records)
            record("GET /api/audit/records 含本次记录",
                   st == 200 and isinstance(records, list) and found_records,
                   f"HTTP {st}，返回 {len(records) if isinstance(records, list) else '-'} 条")

            st, audit_list = request("GET", base + "/api/audit?limit=5")
            record("GET /api/audit 分页限制",
                   st == 200 and len(audit_list) <= 5,
                   f"limit=5 实际返回 {len(audit_list)} 条")
            samples["audit_records_count"] = len(records) if isinstance(records, list) else None
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()

    passed = sum(1 for c in checks if c["ok"])
    total = len(checks)
    _write_reports(out_dir, checks, samples, passed, total)
    print(f"\n{passed}/{total} 通过，产物目录：{out_dir}")
    return 0 if passed == total else 1


def _write_reports(out_dir: Path, checks, samples, passed=0, total=0):
    result = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "passed": passed,
        "total": total,
        "all_passed": passed == total and total > 0,
        "checks": checks,
    }
    (out_dir / "report.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "samples.json").write_text(
        json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# 后端接口联机检查",
        "",
        f"- 生成时间：{result['generated_at']}",
        f"- 结果：{passed}/{total} 通过",
        "- 方式：本机启动 uvicorn 服务后按真实 HTTP 请求验证，脚本为 `scripts/api_live_check.py`",
        "",
        "| 检查项 | 结果 | 说明 |",
        "|---|---|---|",
    ]
    for c in checks:
        lines.append(f"| {c['name']} | {'通过' if c['ok'] else '未通过'} | {c['detail']} |")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
