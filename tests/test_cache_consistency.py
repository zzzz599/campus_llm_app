"""缓存和批处理不能改变结果，只能改变耗时。

这套测试对着 #1（候选过滤）和推荐接口的两个优化点写：
缓存命中、缓存绕过、批处理三条路径返回的 Top-K 必须一字不差，
并且已交互过的内容不能出现在推荐里。
"""
import json
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "app"))

webapp = None


def setup_module(module=None):
    """直接 import app/main.py 不会触发 FastAPI 的 startup 事件，这里手动预热一次。"""
    global webapp
    if webapp is None:
        import main as app_main
        webapp = app_main
        webapp._warm()


def _body(resp):
    return json.loads(resp.body)


def _pick_user(min_unread=10):
    """挑一个还没把内容池看完的用户，避免测到热门兜底那条分支。"""
    for i in range(webapp.N_U):
        if int((webapp.R[i] == 0).sum()) >= min_unread:
            return f"u{i + 1:04d}"
    raise AssertionError("找不到未读内容足够的用户，数据可能不对")


def test_cache_hit_returns_same_payload():
    uid = _pick_user()
    first = _body(webapp.recommend(uid, k=10, nocache=1))     # 绕过缓存算一遍
    hits_before = webapp.ENGINE["cache_hit"]
    second = _body(webapp.recommend(uid, k=10, nocache=0))    # 写缓存
    third = _body(webapp.recommend(uid, k=10, nocache=0))     # 读缓存
    assert first == second == third
    assert webapp.ENGINE["cache_hit"] > hits_before


def test_batch_matches_single():
    uid = _pick_user()
    single = _body(webapp.recommend(uid, k=5, nocache=1))
    batch = _body(webapp.recommend_batch(f"{uid},u0003", k=5))
    assert batch["n"] == 2
    assert batch["results"][uid] == single


def test_candidates_exclude_read_items():
    uid = _pick_user()
    i = int(uid[1:]) - 1
    for rec in _body(webapp.recommend(uid, k=10, nocache=1)):
        j = int(rec["item_id"][1:]) - 1
        assert webapp.R[i, j] == 0, f"{rec['item_id']} 已经交互过，不该再推荐"


def test_fallback_when_pool_exhausted():
    """内容池只有 60 条，读满的用户必须回退到全站热门，而不是返回空列表。"""
    full = [i for i in range(webapp.N_U) if int((webapp.R[i] == 0).sum()) == 0]
    if not full:
        return                      # 本轮数据里没有读满的用户就跳过
    uid = f"u{full[0] + 1:04d}"
    out = _body(webapp.recommend(uid, k=10, nocache=1))
    assert len(out) == 10
    assert all(x["fallback"] is True for x in out)
