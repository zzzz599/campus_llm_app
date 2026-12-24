"""推荐边界测试：多条新内容曝光、读满用户热门补位、冷请求 miss 计数。

对应评审指出的三类问题：
1. 连续发布多条后只有最新一条获得曝光，其余新内容沉底；
2. 读满老内容的用户在有新内容时返回条数不足 k，且热门补位标记错误；
3. 普通首次请求未计入 cache_miss。

发布类用例会给运行时矩阵增加列，结束后按快照回滚，避免影响其他模块。
"""
import json
import os
import sys

import pytest

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "app"))

webapp = None


def setup_module(module=None):
    global webapp
    if webapp is None:
        import main as app_main
        webapp = app_main
        webapp._warm()


def _body(resp):
    return json.loads(resp.body)


@pytest.fixture
def pool_rollback():
    m = webapp
    n_col = m.R.shape[1]
    n_items = len(m.DATA["items"])
    n_fresh = len(m.ENGINE["fresh"])
    n_audit = len(m.ENGINE["audit"])
    yield
    m.R = m.R[:, :n_col]
    del m.DATA["items"][n_items:]
    if m.ENGINE.get("S") is not None:
        m.ENGINE["S"] = m.ENGINE["S"][:, :n_col]
    rec = m.ENGINE.get("rec")
    if rec is not None and hasattr(rec, "S_"):
        rec.S_ = rec.S_[:n_col, :n_col]
    del m.ENGINE["fresh"][n_fresh:]
    del m.ENGINE["audit"][n_audit:]
    m.ENGINE["cache"].clear()


def _publish_n(n, category, prefix):
    ids = []
    for t in range(n):
        res = webapp.publish({
            "text": f"{prefix}第{t + 1}条，欢迎同学报名参加活动",
            "category": category,
            "title": f"{prefix}{t + 1}",
        })
        assert res["published"] is True, res
        ids.append(res["item_id"])
    return ids


def _exposure_counts(item_ids):
    """对全部用户各请求一次 k=10，统计指定新内容作为 fresh 出现的次数。"""
    counts = {iid: 0 for iid in item_ids}
    for i in range(webapp.N_U):
        uid = f"u{i + 1:04d}"
        recs = _body(webapp.recommend(uid, k=10, nocache=1))
        for x in recs:
            if x.get("evidence", {}).get("basis") == "fresh" and x["item_id"] in counts:
                counts[x["item_id"]] += 1
    return counts


def test_multiple_same_category_fresh_all_exposed(pool_rollback):
    ids = _publish_n(4, "社团活动", "社团轮转探针")
    counts = _exposure_counts(ids)
    assert all(c > 0 for c in counts.values()), f"存在零曝光新内容: {counts}"
    # 曝光轮转下不应由最新一条垄断全部新鲜槽位
    assert max(counts.values()) < sum(counts.values())


def test_fresh_across_categories_all_exposed(pool_rollback):
    cats = ["课程资料", "讲座信息", "二手交易", "失物招领"]
    ids = []
    for idx, cat in enumerate(cats):
        res = webapp.publish({
            "text": f"跨类别探针{idx}，内容正常可发布",
            "category": cat,
            "title": f"跨类{cat}",
        })
        assert res["published"] is True, res
        ids.append(res["item_id"])
    counts = _exposure_counts(ids)
    assert all(c > 0 for c in counts.values()), f"跨类别新内容存在零曝光: {counts}"


def test_exhausted_user_fresh_then_popular_fill_k(pool_rollback):
    full = [i for i in range(webapp.N_U)
            if int((webapp.R[i] == 0).sum()) == 0]
    if not full:
        pytest.skip("当前数据没有读满老内容池的用户")
    uid = f"u{full[0] + 1:04d}"

    ids = _publish_n(4, "社团活动", "读满补位探针")
    out = _body(webapp.recommend(uid, k=10, nocache=1))

    assert len(out) == 10, "新内容不足时必须用热门补足到 k 条"
    fresh = [x for x in out if x["evidence"]["basis"] == "fresh"]
    popular = [x for x in out if x["fallback"]]

    assert {x["item_id"] for x in fresh} == set(ids)
    assert len(fresh) == 4
    assert len(popular) == 6
    assert all(x["fallback"] is False for x in fresh)
    assert all(x["evidence"]["basis"] == "popularity" for x in popular)
    assert all(x["fallback"] is True for x in popular)


def test_single_fresh_for_exhausted_user_still_returns_k(pool_rollback):
    full = [i for i in range(webapp.N_U)
            if int((webapp.R[i] == 0).sum()) == 0]
    if not full:
        pytest.skip("当前数据没有读满老内容池的用户")
    uid = f"u{full[0] + 1:04d}"

    _publish_n(1, "社团活动", "单条补位探针")
    out = _body(webapp.recommend(uid, k=10, nocache=1))

    assert len(out) == 10
    assert sum(1 for x in out if x["evidence"]["basis"] == "fresh") == 1
    assert sum(1 for x in out if x["fallback"]) == 9


def test_cold_request_increments_cache_miss():
    webapp.ENGINE["cache"].clear()
    uid = "u0001"
    k = 7  # 用独立 k，避免与其他用例的缓存键重叠

    hit0 = webapp.ENGINE["cache_hit"]
    miss0 = webapp.ENGINE["cache_miss"]
    _body(webapp.recommend(uid, k=k, nocache=0))
    assert webapp.ENGINE["cache_miss"] - miss0 == 1
    assert webapp.ENGINE["cache_hit"] - hit0 == 0

    hit1 = webapp.ENGINE["cache_hit"]
    miss1 = webapp.ENGINE["cache_miss"]
    _body(webapp.recommend(uid, k=k, nocache=0))
    assert webapp.ENGINE["cache_hit"] - hit1 == 1
    assert webapp.ENGINE["cache_miss"] == miss1


def test_recompute_path_does_not_advance_selection_count(pool_rollback):
    """recompute 是压测对照路径，重复构建不应推进新鲜内容的选中计数。"""
    ids = _publish_n(2, "社团活动", "对照计数探针")
    metas = {f["item_id"]: f for f in webapp.ENGINE["fresh"]}

    def total_selected():
        return sum(metas[i]["selection_count"] for i in ids)

    before = total_selected()
    for _ in range(3):
        _body(webapp.recommend("u0001", k=10, recompute=1))
    assert total_selected() == before, "recompute 对照请求不应递增 selection_count"

    # nocache 对应一次实际按需构建，仍应正常计数
    _body(webapp.recommend("u0002", k=10, nocache=1))
    assert total_selected() > before


def test_batch_nocache_forces_build_and_miss():
    """batch 带 nocache=1 时，重复请求同一组用户也逐用户构建并计 miss。"""
    webapp.ENGINE["cache"].clear()
    ids = "u0003,u0004"

    hit0 = webapp.ENGINE["cache_hit"]
    miss0 = webapp.ENGINE["cache_miss"]
    r1 = _body(webapp.recommend_batch(ids, k=10, nocache=1))
    assert r1["n"] == 2
    assert webapp.ENGINE["cache_miss"] - miss0 == 2
    assert webapp.ENGINE["cache_hit"] - hit0 == 0

    miss1 = webapp.ENGINE["cache_miss"]
    hit1 = webapp.ENGINE["cache_hit"]
    r2 = _body(webapp.recommend_batch(ids, k=10, nocache=1))
    assert r2["n"] == 2
    assert webapp.ENGINE["cache_miss"] - miss1 == 2
    assert webapp.ENGINE["cache_hit"] - hit1 == 0

    # nocache 构建结果会写缓存，随后不带 nocache 的同组请求应全部命中
    hit2 = webapp.ENGINE["cache_hit"]
    r3 = _body(webapp.recommend_batch(ids, k=10))
    assert r3["n"] == 2
    assert webapp.ENGINE["cache_hit"] - hit2 == 2
