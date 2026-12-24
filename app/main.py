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
N_U = len(DATA["users"])
R = D.build_matrix(DATA["inter"], N_U, len(DATA["items"]))
W = np.zeros((N_U, N_U), dtype=np.float32)
for a, b, w in D.social_edges(DATA["social"], N_U):
    W[a, b] = W[b, a] = w

# 类别与 data/items.csv 的五个取值保持一致；发布未显式传 category 时按关键词归类
CAT_KEYWORDS = {
    "课程资料": ("课", "作业", "考试", "资料", "图书馆", "自习", "论文", "复习", "读书", "答案", "教材"),
    "讲座信息": ("讲座", "宣讲会", "分享会", "报告会", "论坛", "沙龙"),
    "社团活动": ("社团", "招新", "聚会", "球赛", "比赛", "活动", "报名", "志愿", "演出"),
    "二手交易": ("二手", "转让", "闲置", "出售", "便宜出", "收一个", "交易", "自行车", "转出"),
    "失物招领": ("寻物", "丢了", "丢失", "拾到", "捡到", "招领", "钥匙", "校园卡", "借一下"),
}
DEFAULT_CATEGORY = "社团活动"

app = FastAPI(title="Campus Rec & Moderation")
app.mount("/static", StaticFiles(directory=os.path.join(BASE, "app", "static")), name="static")
ENGINE = {"rec": None, "llm": llm_client.LLMClient(), "cache": {}, "audit": [],
          "timing": [], "cache_hit": 0, "cache_miss": 0,
          "fresh": []}      # 审核通过后运行时入池的新发布物品（矩阵新列的元信息）
TIMING_MAX = 5000
FRESH_MIN_K = 5            # k<5 时不安排新内容探索位
FRESH_MAX_SLOTS = 3        # 单次推荐前置新鲜探索位上限
SIM_EPS = 1e-9


def _record_timing(stage: str, t0: float, extra: dict | None = None):
    """把一次请求的分阶段耗时记进环形缓冲，/api/stats 里按阶段算 P50/P95。"""
    row = {"stage": stage, "ms": round((time.perf_counter() - t0) * 1000, 3)}
    if extra:
        row.update(extra)
    ENGINE["timing"].append(row)
    if len(ENGINE["timing"]) > TIMING_MAX:
        del ENGINE["timing"][: len(ENGINE["timing"]) - TIMING_MAX]


def _quantile(xs: list[float], q: float):
    if not xs:
        return None
    return round(float(np.percentile(xs, q * 100)), 3)


def _infer_category(text: str) -> str:
    for cat, kws in CAT_KEYWORDS.items():
        if any(w in text for w in kws):
            return cat
    return DEFAULT_CATEGORY


def _known_users() -> set:
    return {u["user_id"] for u in DATA["users"]}


def _user_profile(i: int):
    """返回该用户已交互物品列、各类别交互次数与最高频类别，全部来自交互矩阵 R。"""
    read = np.where(R[i] > 0)[0]
    cat_count: dict[str, int] = {}
    for j in read:
        cat = DATA["items"][int(j)]["category"]
        cat_count[cat] = cat_count.get(cat, 0) + 1
    top_cat = max(cat_count, key=cat_count.get) if cat_count else None
    return read, cat_count, top_cat


def _most_similar_read(i: int, j: int, read: np.ndarray):
    """在用户已交互物品中找与候选 j 物品余弦相似度最高的一个，作为协同依据。"""
    rec = ENGINE.get("rec")
    if rec is None or not hasattr(rec, "S_") or len(read) == 0:
        return None
    sims = np.asarray(rec.S_[j, read]).ravel()
    r = int(read[int(np.argmax(sims))])
    s = float(sims.max())
    if s <= SIM_EPS:
        return None
    return r, round(s, 4)


def _fresh_slots(k: int) -> int:
    """前置新鲜探索位数量：k=5 给 1 个，k=10 给 2 个，k>=15 最多 3 个；k<5 不展示。"""
    if k < FRESH_MIN_K:
        return 0
    return min(FRESH_MAX_SLOTS, max(1, k // 5))


def _pick_one_fresh(top_cat, used: set, count_selection: bool = True):
    """选一条累计被选入推荐构建次数最少的新内容。

    排序依次为：累计选中次数少、与用户高频类别一致、发布时间更早。
    selection_count 是服务端“探索位分配次数”，只在实际构建推荐时递增，
    让连续发布的多条内容在不同用户间轮转，避免最新一条长期垄断新鲜位；
    类别与时间只在选中次数相同（公平）时作为次序依据。

    它不是客户端真实曝光埋点：结果缓存命中时直接返回、不重新选择，同一批
    结果被重复请求不会累加。recompute 是压测对照路径，传
    count_selection=False，避免重复计时请求推进轮转状态；nocache 对应一次
    实际按需构建，仍正常计数。
    """
    best = None
    best_key = None
    for f in ENGINE.get("fresh") or []:
        if f["col"] in used:
            continue
        key = (f.get("selection_count", 0),
               0 if f.get("category") == top_cat else 1,
               f["published_at"])
        if best_key is None or key < best_key:
            best_key, best = key, f
    if best is not None and count_selection:
        best["selection_count"] = best.get("selection_count", 0) + 1
    return best


def _reason_for(i: int, j: int, fallback: bool, is_fresh: bool,
                score_val: float, profile, fresh_meta=None):
    """生成可核验的推荐依据。

    返回 (面向用户的理由, 结构化证据, 事实骨架)。事实骨架直接引用交互计数、
    物品相似度、热度或发布时间，LLM 只负责改写措辞，不允许编造新事实。
    """
    read, cat_count, _ = profile
    item = DATA["items"][j]
    cat = item["category"]
    evidence: dict = {"category": cat}

    if is_fresh:
        cnt = cat_count.get(cat, 0)
        evidence.update({
            "basis": "fresh",
            "item_id": item["item_id"],
            "published_at": (fresh_meta or {}).get("published_at"),
            "user_category_interactions": cnt,
        })
        if cnt > 0:
            fact = f"这是新发布的《{cat}》内容，你历史有 {cnt} 次同类交互"
        else:
            fact = "这是站内刚发布的新内容，按发布时间优先展示"
        return ENGINE["llm"].explain(f"u{i + 1:04d}", item["title"], fact), evidence, fact

    if fallback:
        pop = int(R.sum(axis=0)[j])
        evidence.update({"basis": "popularity", "popularity": pop})
        fact = f"当前候选已读完，该内容全站累计交互 {pop} 次，按热度兜底"
        return ENGINE["llm"].explain(f"u{i + 1:04d}", item["title"], fact), evidence, fact

    sim = _most_similar_read(i, j, read)
    if sim is not None:
        r, s = sim
        matched = DATA["items"][r]
        evidence.update({
            "basis": "item_knn",
            "matched_item_id": matched["item_id"],
            "matched_title": matched["title"],
            "similarity": s,
        })
        fact = f"它与你交互过的《{matched['title']}》物品相似度为 {s:.2f}"
    elif cat_count.get(cat, 0) > 0:
        cnt = cat_count[cat]
        evidence.update({"basis": "category", "user_category_interactions": cnt})
        fact = f"你历史有 {cnt} 次《{cat}》类交互，该内容与你的偏好同类"
    else:
        sv = round(float(score_val), 4)
        evidence.update({"basis": "model_score", "score": sv})
        fact = f"按物品协同过滤预测分 {sv:.3f} 选出，你与该内容暂无已记录交互"
    return ENGINE["llm"].explain(f"u{i + 1:04d}", item["title"], fact), evidence, fact


def _build_recommend(user_id: str, k: int, S, count_selection: bool = True):
    """组装 Top-K：新鲜探索位 + 个性化老候选 + 剩余新内容 + 热门逐条补位。

    只有最后用全站热门补足的位置标记 fallback=true；新内容与个性化候选
    均不是兜底。任何情况下都尽量返回满 k 条（物品总数不足除外）。
    count_selection=False 时只按当前选中计数排序、不递增，供 recompute
    压测对照路径使用，避免计时请求改变线上探索轮转状态。
    """
    i = int(user_id[1:]) - 1
    profile = _user_profile(i)
    _, _, top_cat = profile

    fresh_cols = {f["col"] for f in (ENGINE.get("fresh") or [])}

    # 老内容候选：未交互且不是运行时新发布列（新内容统一由探索逻辑安排）
    cand = []
    for j in np.argsort(S[i])[::-1]:
        j = int(j)
        if R[i, j] == 0 and j not in fresh_cols:
            cand.append(j)
        if len(cand) >= k:
            break

    seq: list[tuple[int, str, object]] = []   # (列号, 类型, 新内容元信息)
    used: set[int] = set()

    def add_fresh() -> bool:
        f = _pick_one_fresh(top_cat, used, count_selection)
        if f is None:
            return False
        used.add(f["col"])
        seq.append((f["col"], "fresh", f))
        return True

    # 1) 有限的前置新鲜探索位
    for _ in range(_fresh_slots(k)):
        if len(seq) >= k or not add_fresh():
            break

    # 2) 个性化老候选
    for j in cand:
        if len(seq) >= k:
            break
        if j in used:
            continue
        used.add(j)
        seq.append((j, "normal", None))

    # 3) 老候选不足（例如读满老内容池）：把其余新内容也补入，给它们进入结果的机会
    while len(seq) < k:
        if not add_fresh():
            break

    # 4) 仍不足 k：用全站热门补足，这些补位项逐条标记 fallback
    if len(seq) < k:
        pop_order = np.argsort(R.sum(axis=0))[::-1]
        for j in pop_order:
            if len(seq) >= k:
                break
            j = int(j)
            if j in used or j in fresh_cols:
                continue
            used.add(j)
            seq.append((j, "popular", None))

    out = []
    for j, kind, fmeta in seq[:k]:
        it = DATA["items"][j]
        is_fresh = kind == "fresh"
        is_popular = kind == "popular"
        score_val = 0.0 if is_fresh else float(S[i, j])
        reason, evidence, _ = _reason_for(
            i, j, is_popular, is_fresh, score_val, profile, fmeta)
        out.append({
            "item_id": it["item_id"],
            "title": it["title"],
            "category": it["category"],
            "score": round(score_val, 4),
            "fallback": is_popular,
            "reason": reason,
            "evidence": evidence,
        })
    return out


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
    if uid not in _known_users():
        raise HTTPException(404, "user not found")
    return {"user_id": uid, "name": f"用户{uid[1:]}"}


@app.post("/api/publish")
def publish(body: dict):
    """发布内容: 先过审核；通过后追加物品池与矩阵列并使推荐缓存失效，违规不进池。"""
    global R
    text = (body.get("text") or "").strip()
    if len(text) < 4:
        raise HTTPException(400, "text too short")
    res = ENGINE["llm"].moderate(text)
    ENGINE["audit"].append({"text": text, **res})

    if res["label"] != "normal":
        return {"audit": res, "published": False}

    category = (body.get("category") or "").strip() or _infer_category(text)
    title = (body.get("title") or "").strip() or text[:24]
    col = R.shape[1]
    item_id = f"i{col + 1:04d}"
    DATA["items"].append({
        "item_id": item_id,
        "title": title,
        "category": category,
        "source": "publish",
    })

    # 新物品暂无交互：交互矩阵、物品相似度、打分矩阵各补一个零列，保持列与物品对齐
    R = np.pad(R, ((0, 0), (0, 1)))
    rec = ENGINE.get("rec")
    if rec is not None and hasattr(rec, "S_"):
        rec.S_ = np.pad(rec.S_, ((0, 1), (0, 1)))
    if ENGINE.get("S") is not None:
        ENGINE["S"] = np.pad(ENGINE["S"], ((0, 0), (0, 1)))

    meta = {"col": col, "item_id": item_id, "category": category,
            "title": title, "text": text, "published_at": time.time(),
            "selection_count": 0}
    ENGINE["fresh"].append(meta)
    ENGINE["cache"].clear()       # 物品池变化，旧推荐结果全部失效
    return {"audit": res, "published": True, "item_id": item_id, "category": category}


@app.get("/api/recommend")
def recommend(user_id: str, k: int = 10, nocache: int = 0, topk: int | None = None,
              recompute: int = 0):
    """给指定用户返回 Top-K 推荐, 并附可核验的理由。

    nocache=1 只绕过结果缓存（仍复用预热打分矩阵）；
    recompute=1 为压测对照路径：每条请求重新计算一次打分矩阵，且不读写结果缓存。
    topk 为接口约定中的参数名，传入时与 k 等价。
    """
    if topk is not None:
        k = topk
    if user_id not in _known_users():
        raise HTTPException(404, "user not found")

    ck = f"{user_id}:{k}"

    if not recompute and not nocache and ck in ENGINE["cache"]:
        ENGINE["cache_hit"] += 1
        t0 = time.perf_counter()
        out = ENGINE["cache"][ck]
        _record_timing("cache_hit", t0)
        return JSONResponse(out)

    if recompute:
        ENGINE["cache_miss"] += 1
        t0 = time.perf_counter()
        S = ENGINE["rec"].score(R)          # 优化前路径：每请求重算打分矩阵
        # 纯计时对照：不推进新鲜内容的探索选中计数，避免压测请求污染轮转
        out = _build_recommend(user_id, k, S, count_selection=False)
        _record_timing("recompute", t0, {"user": user_id})
        return JSONResponse(out)

    # 能走到这里说明结果缓存未命中且不是 recompute 对照路径；
    # 无论是否带 nocache，只要实际构建一次就计一次 cache_miss。
    ENGINE["cache_miss"] += 1
    t0 = time.perf_counter()
    out = _build_recommend(user_id, k, ENGINE["S"])
    _record_timing("compute", t0, {"user": user_id})
    ENGINE["cache"][ck] = out
    return JSONResponse(out)


@app.get("/api/recommend_batch")
def recommend_batch(user_ids: str, k: int = 10, nocache: int = 0):
    """批处理：一次请求算多个用户，打分矩阵只取一次、理由生成共享缓存。

    nocache=1 时不读结果缓存，组内每个用户都实际构建一次并逐用户计入
    cache_miss，供压测对同一批用户重复测量整批构建耗时。
    """
    t_all = time.perf_counter()
    ids = [x.strip() for x in user_ids.split(",") if x.strip()]
    bad = [x for x in ids if x not in _known_users()]
    if bad:
        raise HTTPException(404, f"user not found: {bad}")
    result = {}
    for uid in ids:
        ck = f"{uid}:{k}"
        if not nocache and ck in ENGINE["cache"]:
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
    by_stage: dict[str, list[float]] = {}
    for r in ENGINE["timing"]:
        by_stage.setdefault(r["stage"], []).append(r["ms"])
    stages = {
        name: {"n": len(v),
               "p50_ms": _quantile(v, 0.50),
               "p95_ms": _quantile(v, 0.95)}
        for name, v in sorted(by_stage.items())
    }
    return {"users": N_U, "items": len(DATA["items"]),
            "interactions": len(DATA["inter"]),
            "llm_backend": ENGINE["llm"].backend, "llm_model": ENGINE["llm"].model,
            "warm_sec": ENGINE.get("warm_sec"), "score_sec": ENGINE.get("score_sec"),
            "cache_size": len(ENGINE["cache"]),
            "cache_hit": ENGINE["cache_hit"], "cache_miss": ENGINE["cache_miss"],
            "fresh_items": len(ENGINE["fresh"]),
            "timing_p50_ms": _quantile(ms, 0.50),
            "timing_p95_ms": _quantile(ms, 0.95),
            "timing_n": len(ms),
            "stages": stages}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
