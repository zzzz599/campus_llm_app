"""标注一致性统计：把「第二标注组」的判定复现出来，跟 D2 的主标签对齐算 Kappa。

为什么这么算：D2 是脚本合成的，每条只有一个 label，外加 label_source 标明它属于
groupA 还是 groupB（groupB 占 8%，生成时文本被换成了另一类的模板）。所以严格意义上
数据集里没有「两个人各标一遍」的两列。这里用 ml/llm_client.py 里的规则词表充当第二
标注者，对同一批文本再判一次，再跟主标签比，得到一个可以复现的一致性数（词表规则器
与主标签的一致度），既能量化标注噪声，也能顺带看出词表覆盖了哪些类。

输出（--out 指定，默认 runs/label_consistency）：
  metrics.json   总体一致率、Kappa、逐类 F1、groupA/groupB 分歧率
  confusion.csv  4x4 混淆矩阵
  report.md      给人看的表格与结论

用法：
  python scripts/label_consistency.py
  python scripts/label_consistency.py --data-dir data --out runs/label_consistency
"""
import argparse
import csv
import json
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "ml"))

import data as D           # noqa: E402
import llm_client as LC    # noqa: E402

LABELS = ["normal", "ad", "abuse", "privacy"]


def cohen_kappa(a, b, labels):
    """Cohen's Kappa 的手写实现，只依赖列表，方便逐行核对。"""
    n = len(a)
    if n == 0:
        return 0.0, 0.0, 0.0
    # 混淆矩阵行=主标签，列=规则器判定
    idx = {lb: i for i, lb in enumerate(labels)}
    m = [[0] * len(labels) for _ in labels]
    for x, y in zip(a, b):
        m[idx[x]][idx[y]] += 1
    po = sum(m[i][i] for i in range(len(labels))) / n
    row = [sum(m[i]) for i in range(len(labels))]
    col = [sum(m[i][j] for i in range(len(labels))) for j in range(len(labels))]
    pe = sum(row[i] * col[i] for i in range(len(labels))) / (n * n)
    kappa = (po - pe) / (1 - pe) if pe != 1 else 0.0
    return po, pe, kappa


def per_class_f1(a, b, labels):
    """以主标签为准、规则器为预测，算逐类 P/R/F1。"""
    out = {}
    for lb in labels:
        tp = sum(1 for x, y in zip(a, b) if x == lb and y == lb)
        fp = sum(1 for x, y in zip(a, b) if x != lb and y == lb)
        fn = sum(1 for x, y in zip(a, b) if x == lb and y != lb)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        out[lb] = {"precision": round(p, 4), "recall": round(r, 4),
                   "f1": round(f, 4), "support": tp + fn}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(BASE, "data"))
    ap.add_argument("--out", default=os.path.join(BASE, "runs", "label_consistency"))
    args = ap.parse_args()

    texts = D.load_all(args.data_dir)["texts"]
    main_label = [t["label"] for t in texts]
    rule_label = [LC._rule_label(t["text"]) for t in texts]
    src = [t.get("label_source", "groupA") for t in texts]

    po, pe, kappa = cohen_kappa(main_label, rule_label, LABELS)
    f1 = per_class_f1(main_label, rule_label, LABELS)

    # 按来源拆开看：groupB 那 8% 本来就是「另一类」，规则器与它的分歧应该更高
    def _disagree(rows_idx):
        if not rows_idx:
            return 0.0
        bad = sum(1 for i in rows_idx if main_label[i] != rule_label[i])
        return round(bad / len(rows_idx), 4)

    idx_a = [i for i, s in enumerate(src) if s == "groupA"]
    idx_b = [i for i, s in enumerate(src) if s == "groupB"]

    dist = {lb: main_label.count(lb) for lb in LABELS}
    rule_dist = {lb: rule_label.count(lb) for lb in LABELS}

    metrics = {
        "n": len(texts),
        "label_dist": dist,
        "rule_label_dist": rule_dist,
        "po": round(po, 4),
        "pe": round(pe, 4),
        "cohen_kappa": round(kappa, 4),
        "per_class": f1,
        "macro_f1": round(sum(v["f1"] for v in f1.values()) / len(LABELS), 4),
        "disagree_groupA": _disagree(idx_a),
        "disagree_groupB": _disagree(idx_b),
        "n_groupA": len(idx_a),
        "n_groupB": len(idx_b),
        "note": "统计脚本无随机过程，seed 不适用；第二标注组由 ml/llm_client.py 的词表规则复现",
    }

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    # 混淆矩阵单独存 csv，报告里直接贴表
    idx = {lb: i for i, lb in enumerate(LABELS)}
    m = [[0] * len(LABELS) for _ in LABELS]
    for x, y in zip(main_label, rule_label):
        m[idx[x]][idx[y]] += 1
    with open(os.path.join(args.out, "confusion.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["主标签\\规则器"] + LABELS)
        for i, lb in enumerate(LABELS):
            w.writerow([lb] + m[i])

    level = "高度一致" if kappa > 0.8 else ("中等一致" if kappa >= 0.6 else "一致性偏低")
    lines = [
        "# 标注一致性统计",
        "",
        f"- 样本数：{metrics['n']}（groupA {len(idx_a)} / groupB {len(idx_b)}）",
        f"- 主标签分布：{dist}",
        f"- 规则器判定分布：{rule_dist}",
        f"- 观察一致率 Po：{metrics['po']}，期望一致率 Pe：{metrics['pe']}",
        f"- **Cohen's Kappa：{metrics['cohen_kappa']}（{level}）**",
        f"- 宏平均 F1：{metrics['macro_f1']}",
        f"- groupA 分歧率：{metrics['disagree_groupA']}，groupB 分歧率：{metrics['disagree_groupB']}",
        "",
        "| 类别 | P | R | F1 | 样本数 |",
        "|---|---|---|---|---|",
    ]
    for lb in LABELS:
        v = f1[lb]
        lines.append(f"| {lb} | {v['precision']} | {v['recall']} | {v['f1']} | {v['support']} |")
    lines += ["", "混淆矩阵见 confusion.csv。", ""]
    with open(os.path.join(args.out, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print("产物：", args.out)


if __name__ == "__main__":
    main()
