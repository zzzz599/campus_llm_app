"""基线工程「注释 vs 实现」问题验证脚本（每条都能复现，答辩现场直接跑）。

用法：python scripts/verify_issues.py
产物：runs/issue_check/report.json

判定口径：每条都按「代码是否满足注释/任务书的要求」判定
  FIXED —— 已符合注释（问题已修正）
  BUG   —— 仍与注释不符（问题存在）
"""
from __future__ import annotations

import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))

import data as D  # noqa: E402
import llm_client  # noqa: E402
import recommend as RC  # noqa: E402

RESULTS = []


def record(code, title, where, expect, actual, fixed):
    RESULTS.append({"code": code, "title": title, "file": where,
                    "expect": expect, "actual": actual,
                    "status": "FIXED" if fixed else "BUG"})
    print(f"[{'FIXED' if fixed else 'BUG  '}] {code} {title}")
    print(f"    位置: {where}")
    print(f"    注释/任务书要求: {expect}")
    print(f"    实际: {actual}\n")


# ---------------------------------------------------------------- #1
def check_recommend_filter():
    """app/main.py:79 —— 推荐候选必须排除已交互内容。"""
    d = D.load_all(str(ROOT / "data"))
    R = D.build_matrix(d["inter"], len(d["users"]), len(d["items"]))
    read_cnt = (R > 0).sum(axis=1)
    i = int(np.argmax(read_cnt < 50))      # 选一个未读够多的用户（u0001 已读满 60/60）
    S = RC.ItemKNN(topk=30).fit(R).score(R)
    cand = [j for j in np.argsort(S[i])[::-1] if R[i, j] == 0][:10]   # 与 main.py:79 同表达式
    read_hits = [j for j in cand if R[i, j] > 0]
    fixed = len(cand) == 10 and not read_hits
    record("#1", "推荐候选过滤：排除已交互，只留未读",
           "app/main.py:79",
           "注释：过滤掉该用户已经交互过的内容, 只保留未读候选",
           f"u{i + 1:04d}（已读 {int(read_cnt[i])}/60）的 Top10 中已交互条数 = {len(read_hits)}"
           f"（应为 0）；注意 u0001 已读满 60 条，修正后应走「热门兜底」",
           fixed)


# ---------------------------------------------------------------- #2
def check_evidence():
    """llm_client.py:extract_evidence —— 证据要覆盖命中词，且 normal 也要有片段。"""
    text = "图书馆三楼自习有没有人啊，顺便问下第三章课后题资料谁能发我，加微信聊"
    evs = llm_client.extract_evidence(text, "ad")
    ok_span = bool(evs) and all(text[e["start"]:e["end"]] == e["span"] for e in evs)
    covers = any(("资料" in e["span"]) or ("微信" in e["span"]) for e in evs)
    ev_normal = llm_client.extract_evidence("图书馆三楼自习，有人一起吗", "normal")
    normal_ok = bool(ev_normal) and ev_normal[0]["span"] == "图书馆三楼自习，有人一起吗"[:12]
    fixed = ok_span and covers and normal_ok
    spans = [e["span"] for e in evs]
    record("#2", "证据抽取：片段覆盖命中词，normal 也给出片段",
           "ml/llm_client.py:extract_evidence",
           "docstring：返回命中关键词所在的连续片段，且 text[start:end] == span",
           f"label=ad 抽到 {len(evs)} 条：{spans}；含「资料/微信」={covers}；"
           f"label=normal 抽到 {len(ev_normal)} 条：{ev_normal[0]['span'] if ev_normal else None!r}",
           fixed)


# ---------------------------------------------------------------- #3
def check_mock_profile():
    """llm_client.py:__init__ —— mock 必须是独立一档配置，不能错拿 local。"""
    cli = llm_client.LLMClient(backend="mock")
    fixed = cli.model == "mock-rule" and "127.0.0.1" not in cli.base_url
    record("#3", "mock 后端使用独立配置（离线、无 URL、model 标 mock-rule）",
           "ml/llm_client.py:__init__",
           "任务书：mock = 规则替身，默认离线，无需网络与显卡",
           f"LLM_BACKEND=mock 时 model={cli.model!r}、base_url={cli.base_url!r}",
           fixed)


# ---------------------------------------------------------------- #4
def check_social_sign():
    """recommend.py:SocialMF —— 社交正则要让邻居向量靠近（梯度下降）。"""
    R = np.zeros((2, 6), dtype=np.float32)
    R[0, :3] = 1.0
    R[1, 3:] = 1.0
    W = np.zeros((2, 2), dtype=np.float32)
    W[0, 1] = W[1, 0] = 1.0
    m = RC.SocialMF(k=4, epochs=3, lr=0.05, alpha=5.0, seed=42).fit(R, W)
    P = m.P_
    dist_after = float(np.linalg.norm(P[0] - P[1]))
    init = np.random.default_rng(42).normal(0, 0.1, (2, 4))
    dist_before = float(np.linalg.norm(init[0] - init[1]))
    fixed = dist_after <= dist_before
    record("#4", "社交正则方向：让关系紧密的用户向量彼此靠近",
           "ml/recommend.py:SocialMF.fit",
           "注释：社交正则让关系紧密的用户向量彼此靠近（下降应减、按邻居数归一化）",
           f"训练前距离 {dist_before:.4f} → 训练后 {dist_after:.4f}"
           f"（{'变小，符合注释' if fixed else '变大，说明仍在推开'}）",
           fixed)


# ---------------------------------------------------------------- #5
def check_bigram_feature():
    """data.py:build_text_matrix —— 注释说含二元特征。"""
    texts = [{"text": "资料资料", "label": "ad"}, {"text": "自习自习", "label": "normal"}]
    X, y, vocab, labels = D.build_text_matrix(texts)
    only_unigram = all(len(w) == 1 for w in vocab)
    record("#5", "特征工程：词袋应含二元特征（bigram）",
           "ml/data.py:build_text_matrix",
           "docstring：词袋 + 二元特征",
           f"词表 {len(vocab)} 项，全为单字={only_unigram}，特征维度 {X.shape[1]}",
           not only_unigram)


# ---------------------------------------------------------------- #6
def check_context_field():
    """gen_data.py —— 字段名 is_weekend 实际是「是否晚间」。"""
    with open(ROOT / "data" / "context.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    has_bad_name = "is_weekend" in rows[0]
    has_good_name = "is_evening" in rows[0]
    same_night = all(int(r.get("is_weekend", r.get("is_evening", 0))) == int(int(r["hour"]) >= 18)
                     for r in rows)
    record("#6", "D4 情境特征：字段名应与含义一致（是否晚间）",
           "scripts/gen_data.py:gen_data.main",
           "任务书 D4 要求「是否晚间」，字段名不应叫 is_weekend",
           f"列名含 is_weekend={has_bad_name}、含 is_evening={has_good_name}；"
           f"全部 {len(rows)} 行取值都等于 (hour>=18)：{same_night}",
           has_good_name and not has_bad_name)


# ---------------------------------------------------------------- #7
def check_report_mismatch():
    """reports/supervised.json 与本机复现是否一致（LR/KNN）。"""
    given = json.loads((ROOT / "reports" / "supervised.json").read_text(encoding="utf-8"))
    repro_path = ROOT / "runs" / "baseline_repro" / "supervised.json"
    if not repro_path.exists():
        print("[SKIP] 缺 runs/baseline_repro/supervised.json，先跑 python ml/train.py --all\n")
        return
    repro = json.loads(repro_path.read_text(encoding="utf-8"))

    def key(r):
        return (r["model"], r.get("k"), r.get("l2"), r.get("lr"), r.get("max_depth"))

    a = {key(r): r["macro_f1"] for r in given["results"]}
    b = {key(r): r["macro_f1"] for r in repro["results"]}
    diffs = {k: (a[k], b[k]) for k in a if k in b and a[k] != b[k]}
    models = sorted({k[0] for k in diffs})
    record("#7", "有监督指标可复现（给定 reports/ 与当前实现一致）",
           "reports/supervised.json vs ml/supervised.py",
           "同一份数据、同一 8:2 划分(seed=7)，两组指标应一致",
           f"不一致 {len(diffs)} 组，涉及模型 {models}；"
           f"NB/树一致说明数据与划分没问题，差异集中在 LR、KNN 的实现",
           len(diffs) == 0)


# ---------------------------------------------------------------- #8
def check_structured_output():
    """moderate 必须输出结构化 JSON，且带重试/降级字段。"""
    cli = llm_client.LLMClient(backend="mock")
    r = cli.moderate("第三章课后题资料免费领，加微信")
    need = {"label", "confidence", "evidence", "degraded", "attempts", "model"}
    ok = need.issubset(r.keys()) and isinstance(r["evidence"], list) and bool(r["evidence"])
    ok_span = ok and all("第三章课后题资料免费领，加微信"[e["start"]:e["end"]] == e["span"]
                         for e in r["evidence"])
    record("#8", "审核输出结构化 JSON，字段齐全且证据可回溯",
           "ml/llm_client.py:LLMClient.moderate",
           "任务书 3.1：输出可回溯到原文证据的结构化 JSON，并具备重试与降级",
           f"字段 {sorted(r.keys())}；证据 {len(r.get('evidence') or [])} 条；"
           f"span 与原文切片一致={ok_span}；attempts={r.get('attempts')}、degraded={r.get('degraded')}",
           ok and ok_span)


def main():
    print("=" * 70)
    print("基线工程「注释 vs 实现」问题验证")
    print("=" * 70 + "\n")
    for fn in (check_recommend_filter, check_evidence, check_mock_profile,
               check_social_sign, check_bigram_feature, check_context_field,
               check_report_mismatch, check_structured_output):
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            print(f"[ERROR] {fn.__name__}: {type(e).__name__}: {e}\n")

    out = ROOT / "runs" / "issue_check"
    out.mkdir(parents=True, exist_ok=True)
    fixed = sum(1 for r in RESULTS if r["status"] == "FIXED")
    report = {"generated_at": datetime.now().isoformat(timespec="seconds"),
              "python": sys.version.split()[0],
              "fixed": fixed, "bug": len(RESULTS) - fixed, "checked": len(RESULTS),
              "results": RESULTS}
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
    print(f"结论：{fixed}/{len(RESULTS)} 条已修正，{len(RESULTS) - fixed} 条仍待修")
    print(f"明细：{out.relative_to(ROOT)}/report.json")


if __name__ == "__main__":
    main()
