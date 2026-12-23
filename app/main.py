"""校园社群大模型推荐与审核平台后端。

启动: python app/main.py  ->  http://127.0.0.1:8000
页面: 登录 / 发布 / 推荐流 / 审核反馈
"""
import json
import os
import sys
import time

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ml"))
sys.path.insert(0, os.path.dirname(__file__))

import data as D  # noqa: E402
import llm_client  # noqa: E402
import recommend as RC  # noqa: E402

BASE = os.path.join(os.path.dirname(__file__), "..")
DATA = D.load_all(os.path.join(BASE, "data"))
N_U, N_I = len(DATA["users"]), len(DATA["items"])
R = D.build_matrix(DATA["inter"], N_U, N_I)
W = np.zeros((N_U, N_U), dtype=np.float32)
for a, b, w in D.social_edges(DATA["social"], N_U):
    W[a, b] = W[b, a] = w

app = FastAPI(title="Campus Rec & Moderation")
app.mount("/static", StaticFiles(directory=os.path.join(BASE, "app", "static")), name="static")
ENGINE = {"rec": None, "llm": llm_client.LLMClient(), "cache": {}, "audit": [],
          "timing": [], "cache_hit": 0, "cache_miss": 0}
TIMING_MAX = 500


def _record_timing(stage: str, t0: float, extra: dict | None = None):
    """把一次请求的分阶段耗时记进环形缓冲，/api/stats 里能直接算 P50/P95。"""
    row = {"stage": stage, "ms": round((time.perf_counter() - t0) * 1000, 3)}
    if extra:
        row.update(extra)
    ENGINE["timing"].append(row)
    if len(ENGINE["timing"]) > TIMING_MAX:
        del ENGINE["timing"][: len(ENGINE["timing"]) - TIMING_MAX]


@app.on_event("startup")
def _warm():
    t0 = time.time()
    ENGINE["rec"] = RC.ItemKNN(topk=30).fit(R)
    ENGINE["warm_sec"] = round(time.time() - t0, 2)
    # 预计算打分矩阵：320x60 一次算完，接口里不再每条请求重算（优化点 1）
    t1 = time.perf_counter()
    ENGINE["S"] = ENGINE["rec"].score(R)
    ENGINE["score_sec"] = round(time.perf_counter() - t1, 4)


@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(BASE, "app", "static", "index.html"), encoding="utf-8") as f:
        return f.read()


@app.post("/api/login")
def login(body: dict):
    uid = body.get("user_id", "")
    if uid not in {u["user_id"] for u in DATA["users"]}:
        raise HTTPException(404, "user not found")
    return {"user_id": uid, "name": f"用户{uid[1:]}"}


@app.post("/api/publish")
def publish(body: dict):
    """发布内容: 先过审核, 通过后才进入推荐池。"""
    text = (body.get("text") or "").strip()
    if len(text) < 4:
        raise HTTPException(400, "text too short")
    res = ENGINE["llm"].moderate(text)
    ENGINE["audit"].append({"text": text, **res})
    return {"audit": res, "published": res["label"] == "normal"}


def _build_recommend(user_id: str, k: int, S):
    """核心推荐逻辑：候选过滤 + 热门兜底 + 可核验理由（与缓存无关，便于批处理复用）。"""
    i = int(user_id[1:]) - 1
    cand = [j for j in np.argsort(S[i])[::-1] if R[i, j] == 0][:k]
    fallback = False
    if not cand:
        # 内容池只有 60 条，活跃用户可能全部看完：回退到全站热门，避免空页面
        pop = R.sum(axis=0)
        cand = list(np.argsort(pop)[::-1][:k])
        fallback = True
    items = {it["item_id"]: it for it in DATA["items"]}
    out = []
    for j in cand:
        it = items[f"i{j + 1:04d}"]
        reason = ("你已经看完当前内容池，这里是全站热门" if fallback
                  else f"与你关注方向相近的《{it['category']}》内容")
        out.append({"item_id": it["item_id"], "title": it["title"],
                    "category": it["category"], "score": round(float(S[i, j]), 4),
                    "fallback": fallback,
                    "reason": ENGINE["llm"].explain(user_id, it["title"], reason)})
    return out


@app.get("/api/recommend")
def recommend(user_id: str, k: int = 10, nocache: int = 0, topk: int | None = None):
    """给指定用户返回 Top-K 推荐, 并附可核验的理由。

    nocache=1 只用于压测对比（绕过缓存），页面和正常调用都走缓存。
    topk 为接口约定中的参数名，传入时与 k 等价。
    """
    if topk is not None:
        k = topk
    t_all = time.perf_counter()
    if user_id not in {u["user_id"] for u in DATA["users"]}:
        raise HTTPException(404, "user not found")
    ck = f"{user_id}:{k}"
    if not nocache and ck in ENGINE["cache"]:
        ENGINE["cache_hit"] += 1
        out = ENGINE["cache"][ck]
        _record_timing("cache_hit", t_all)
        return JSONResponse(out)
    if nocache:
        ENGINE["cache_miss"] += 1
    t0 = time.perf_counter()
    S = ENGINE["S"]
    out = _build_recommend(user_id, k, S)
    _record_timing("compute", t0, {"user": user_id})
    ENGINE["cache"][ck] = out
    return JSONResponse(out)


@app.get("/api/recommend_batch")
def recommend_batch(user_ids: str, k: int = 10):
    """批处理：一次请求算多个用户，打分矩阵只取一次、理由生成共享缓存。"""
    t_all = time.perf_counter()
    ids = [x.strip() for x in user_ids.split(",") if x.strip()]
    known = {u["user_id"] for u in DATA["users"]}
    bad = [x for x in ids if x not in known]
    if bad:
        raise HTTPException(404, f"user not found: {bad}")
    result = {}
    for uid in ids:
        ck = f"{uid}:{k}"
        if ck in ENGINE["cache"]:
            ENGINE["cache_hit"] += 1
            result[uid] = ENGINE["cache"][ck]
            continue
        ENGINE["cache_miss"] += 1
        result[uid] = _build_recommend(uid, k, ENGINE["S"])
        ENGINE["cache"][ck] = result[uid]
    _record_timing("batch", t_all, {"n": len(ids)})
    return JSONResponse({"n": len(ids), "results": result})


@app.get("/api/audit")
def audit(limit: int = 20):
    return ENGINE["audit"][-limit:]


@app.post("/api/audit")
def audit_moderate(body: dict):
    """只做审核并写入记录，不返回发布标记；返回审核结构化结果。"""
    text = (body.get("text") or "").strip()
    if len(text) < 4:
        raise HTTPException(400, "text too short")
    res = ENGINE["llm"].moderate(text)
    ENGINE["audit"].append({"text": text, **res})
    return res


@app.get("/api/audit/records")
def audit_records(limit: int = 50):
    """审核历史记录，与 /api/audit 同一数据源，limit 默认 50。"""
    return ENGINE["audit"][-limit:]


@app.get("/api/stats")
def stats():
    ms = [r["ms"] for r in ENGINE["timing"]]
    return {"users": N_U, "items": N_I, "interactions": len(DATA["inter"]),
            "llm_backend": ENGINE["llm"].backend, "llm_model": ENGINE["llm"].model,
            "warm_sec": ENGINE.get("warm_sec"), "score_sec": ENGINE.get("score_sec"),
            "cache_size": len(ENGINE["cache"]),
            "cache_hit": ENGINE["cache_hit"], "cache_miss": ENGINE["cache_miss"],
            "timing_p50_ms": round(float(np.percentile(ms, 50)), 3) if ms else None,
            "timing_p95_ms": round(float(np.percentile(ms, 95)), 3) if ms else None,
            "timing_n": len(ms)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)