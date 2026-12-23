"""证据片段必须能回原文查到，重试和降级也得真的会触发。

这条测试是必做项③的验收物：报告里写「200/200 条证据可回溯」，
就靠 python -m pytest tests/test_evidence_span.py 现场复现。
"""
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "ml"))

import data as D          # noqa: E402
import llm_client as LC   # noqa: E402

N = 200


def _texts():
    return D.load_all(os.path.join(BASE, "data"))["texts"][:N]


def test_span_is_slice_of_text():
    """text[start:end] 必须等于 span，否则界面高亮就会错位。"""
    n_span = 0
    for t in _texts():
        for ev in LC.extract_evidence(t["text"], t["label"]):
            assert ev["span"] == t["text"][ev["start"]:ev["end"]]
            assert ev["span"], "空片段不能当证据"
            n_span += 1
    assert n_span >= N, f"200 条至少各出一条证据，实际 {n_span}"


def test_moderate_200_samples_traceable():
    """mock 后端跑 200 条，逐条断言证据可回溯，且不应当走降级。"""
    client = LC.LLMClient(backend="mock")
    ok = 0
    for t in _texts():
        res = client.moderate(t["text"])
        assert res["label"] in LC.LABELS
        assert res["degraded"] is False
        assert res["evidence"], "审核结果必须带证据"
        for ev in res["evidence"]:
            assert ev["span"] == t["text"][ev["start"]:ev["end"]]
        ok += 1
    assert ok == N


def test_retry_then_degrade(monkeypatch):
    """后端一直吐非 JSON 时，重试到上限后降级为规则判定，并标记 degraded。"""
    client = LC.LLMClient(backend="mock")
    monkeypatch.setattr(client, "chat", lambda *a, **k: "这不是 JSON")
    res = client.moderate("资料免费领，加微信", max_attempts=2)
    assert res["degraded"] is True
    assert res["attempts"] == 2
    assert res["label"] == "ad"
    assert res["evidence"][0]["span"] == "资料免费领，加微信"[res["evidence"][0]["start"]:res["evidence"][0]["end"]]
    assert "error" in res


def test_invalid_label_is_rejected(monkeypatch):
    """JSON 合法但 label 不在白名单里，也要按失败处理，不能直接返回。"""
    client = LC.LLMClient(backend="mock")
    monkeypatch.setattr(client, "chat", lambda *a, **k: '{"label": "spam", "confidence": 0.9}')
    res = client.moderate("图书馆三楼自习，有人一起", max_attempts=2)
    assert res["degraded"] is True
    assert res["label"] == "normal"
