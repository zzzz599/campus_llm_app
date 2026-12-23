"""groupB 标注噪声消融实验。

设计：
- D2 中 label_source=groupB 的 76 条文本在生成时被换成另一类模板，而 label 仍为原标签，
  属于已知标注噪声；groupA 为正常标注。
- 先在 groupA 内按 seed=7 做 75/25 划分，固定一份只含 groupA 的测试集。
- 含噪组训练集 = 除该测试集外的全部样本（groupA 训练部分 + 全部 groupB）；
  去噪组训练集 = 仅 groupA 训练部分。两组在同一份测试集上评估，差异只来自训练数据。
- 模型与 ml/train.py 中 LR 网格一致：lr=0.2、l2=0.01、200 epoch，未做列标准化。

产物：runs/groupb_ablation/metrics.json 与 report.md。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))

import data as D  # noqa: E402
import supervised as SV  # noqa: E402

SEED = 7
LR = 0.2
L2 = 0.01
EPOCHS = 200
OUT = ROOT / "runs" / "groupb_ablation"


def macro_f1(y, p):
    f1s = []
    for c in sorted(set(y)):
        tp = int(((y == c) & (p == c)).sum())
        fp = int(((y != c) & (p == c)).sum())
        fn = int(((y == c) & (p != c)).sum())
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(f1s))


def evaluate(X, y, train_idx, test_idx):
    model = SV.LogisticRegression(lr=LR, l2=L2, epochs=EPOCHS).fit(
        X[train_idx], y[train_idx]
    )
    pred = model.predict(X[test_idx])
    acc = float((y[test_idx] == pred).mean())
    f1 = macro_f1(y[test_idx], pred)
    return {
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "accuracy": round(acc, 4),
        "macro_f1": round(f1, 4),
    }


def main():
    texts = D.load_all(str(ROOT / "data"))["texts"]
    X, y, vocab, labels = D.build_text_matrix(texts)
    source = np.array([t["label_source"] for t in texts])

    group_a = np.where(source == "groupA")[0]
    train_a, test_a = D.train_test_split(list(group_a), 0.25, seed=SEED)
    test_idx = np.array(test_a)
    test_set = set(test_a)

    noisy_train = np.array([i for i in range(len(texts)) if i not in test_set])
    clean_train = np.array(train_a)

    noisy = evaluate(X, y, noisy_train, test_idx)
    clean = evaluate(X, y, clean_train, test_idx)
    delta = round(clean["macro_f1"] - noisy["macro_f1"], 4)

    result = {
        "exp_id": "groupb_ablation",
        "seed": SEED,
        "params": {"lr": LR, "l2": L2, "epochs": EPOCHS, "n_features": int(X.shape[1])},
        "protocol": (
            "固定 groupA 的 25% 作为同一干净测试集；含噪组训练集含全部 groupB，"
            "去噪组剔除全部 groupB；测试集不含 groupB。"
        ),
        "n_groupb": int((source == "groupB").sum()),
        "with_groupb": noisy,
        "without_groupb": clean,
        "macro_f1_delta_clean_minus_noisy": delta,
        "labels": labels,
    }

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    md = [
        "# groupB 标注噪声消融",
        "",
        f"- seed={SEED}，LR lr={LR}、l2={L2}、{EPOCHS} epoch，特征 {X.shape[1]} 维",
        f"- groupB 噪声样本 {result['n_groupb']} 条；测试集为 groupA 固定 25%（{len(test_idx)} 条）",
        "- 两组使用同一测试集，仅训练集是否包含 groupB 不同",
        "",
        "| 训练集 | 训练样本 | Accuracy | Macro-F1 |",
        "|---|---|---|---|",
        f"| 含 groupB | {noisy['n_train']} | {noisy['accuracy']} | {noisy['macro_f1']} |",
        f"| 剔除 groupB | {clean['n_train']} | {clean['accuracy']} | {clean['macro_f1']} |",
        "",
        f"Macro-F1 变化（剔除后 - 含噪）：{delta:+.4f}",
        "",
        "说明：剔除 groupB 同时减少了训练样本量，差值是噪声与样本量共同作用的结果，"
        "用于观察标注噪声对分类性能的影响方向，不作为严格的单因素因果估计。",
    ]
    (OUT / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
