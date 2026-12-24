"""发布闭环与推荐理由可核验性测试。

覆盖图片评审指出的两个缺口：
1. 审核通过的发布必须真正进入物品池/交互矩阵并能被推荐，违规内容不得入池；
2. 每条推荐的 evidence 必须能回到交互矩阵、类别计数、物品相似度或热度核对。

发布测试会给运行时矩阵增加一列，用快照在测试结束后回滚，避免影响其他模块。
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


def _pick_user(min_unread=10):
    for i in range(webapp.N_U):
        if int((webapp.R[i] == 0).sum()) >= min_unread:
            return f"u{i + 1:04d}"
    raise AssertionError("找不到未读内容足够的用户")


def _col(item_id: str) -> int:
    return int(item_id[1:]) - 1


@pytest.fixture
def pool_rollback():
    """记录物品池维度，测试后把运行时新增列、新物品、新鲜队列与缓存恢复。"""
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


def test_evidence_counts_match_matrix():
    """类别/热度依据里的数字必须与交互矩阵和物品表一致，不能是写死的话术。"""
    uid = _pick_user()
    i = _col(uid)
    items = _body(webapp.recommend(uid, k=10, nocache=1))
    assert items
    id_to_cat = {it["item_id"]: it["category"] for it in webapp.DATA["items"]}

    for rec in items:
        ev = rec.get("evidence")
        assert isinstance(ev, dict) and ev.get("basis"), f"缺少结构化依据: {rec}"
        j = _col(rec["item_id"])
        assert id_to_cat[rec["item_id"]] == ev["category"]

        if ev["basis"] == "category":
            expect = sum(
                1 for r in range(webapp.R.shape[1])
                if webapp.R[i, r] > 0
                and webapp.DATA["items"][r]["category"] == ev["category"]
            )
            assert ev["user_category_interactions"] == expect
            assert expect > 0
        elif ev["basis"] == "popularity":
            assert ev["popularity"] == int(webapp.R.sum(axis=0)[j])
        elif ev["basis"] == "item_knn":
            matched = ev["matched_item_id"]
            assert matched in id_to_cat
            assert 0 < ev["similarity"] <= 1
        elif ev["basis"] in ("model_score", "fresh"):
            pass
        else:
            raise AssertionError(f"未知依据类型: {ev['basis']}")


def test_normal_publish_enters_pool_and_is_recommended(pool_rollback):
    uid = _pick_user()
    before_col = webapp.R.shape[1]

    pub = webapp.publish({"text": "周末图书馆一楼有读书分享会，欢迎同学参加"})
    assert pub["published"] is True
    item_id = pub["item_id"]

    # 物品表、交互矩阵、打分矩阵都新增了对齐的一列
    assert webapp.R.shape[1] == before_col + 1
    assert len(webapp.DATA["items"]) == before_col + 1
    assert webapp.ENGINE["S"].shape[1] == before_col + 1
    assert webapp.ENGINE["fresh"][-1]["item_id"] == item_id

    recs = _body(webapp.recommend(uid, k=10, nocache=1))
    hit = next((x for x in recs if x["item_id"] == item_id), None)
    assert hit is not None, "审核通过的新发布内容必须能被推荐出来"
    assert hit["evidence"]["basis"] == "fresh"
    assert hit["reason"] and "推荐" in hit["reason"]


def test_blocked_publish_does_not_enter_pool(pool_rollback):
    before_col = webapp.R.shape[1]
    before_fresh = len(webapp.ENGINE["fresh"])

    pub = webapp.publish({"text": "加微信免费领期末复习资料和答案"})
    assert pub["published"] is False
    assert pub["audit"]["label"] in ("ad", "abuse", "privacy")

    assert webapp.R.shape[1] == before_col
    assert len(webapp.ENGINE["fresh"]) == before_fresh

    uid = _pick_user()
    recs = _body(webapp.recommend(uid, k=10, nocache=1))
    assert all("微信" not in x["title"] for x in recs)
