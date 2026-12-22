"""接口回归：确认 #1（推荐过滤）、#2（证据）、#3（mock 配置）、#4（社交正则）修好后行为正确。

用法：先 python app/main.py 启动服务，再 python scripts/http_regression.py
"""
import csv
import json
import sys
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8000"
ROOT = Path(__file__).resolve().parent.parent


def get(path):
    return json.loads(urllib.request.urlopen(BASE + path, timeout=10).read())


def post(path, body):
    req = urllib.request.Request(
        BASE + path, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    return json.loads(urllib.request.urlopen(req, timeout=10).read())


def main():
    stats = get("/api/stats")
    print("stats:", stats)

    with open(ROOT / "data" / "interactions.csv", encoding="utf-8") as f:
        inter = list(csv.DictReader(f))

    for uid in ("u0001", "u0050"):
        rec = get(f"/api/recommend?user_id={uid}&k=10")
        read = {r["item_id"] for r in inter if r["user_id"] == uid}
        hit = [x["item_id"] for x in rec if x["item_id"] in read]
        fb = rec[0]["fallback"] if rec else None
        print(f"\n{uid}: 推荐 {len(rec)} 条，其中已读 {len(hit)} 条，fallback={fb}")
        if rec:
            print("  理由:", rec[0]["reason"])

    print()
    for text in ("图书馆三楼自习，有人一起吗", "第三章课后题资料免费领，加微信 138xxxx1234"):
        a = post("/api/publish", {"text": text})["audit"]
        spans = [e["span"] for e in a["evidence"]]
        ok = all(text[e["start"]:e["end"]] == e["span"] for e in a["evidence"])
        print(f"审核[{a['label']}] 证据={spans} span与原文一致={ok} "
              f"attempts={a['attempts']} degraded={a['degraded']}")


if __name__ == "__main__":
    sys.exit(main())
