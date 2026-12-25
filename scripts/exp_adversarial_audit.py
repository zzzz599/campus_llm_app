"""选做实验（任务书 3.2）：审核规则对字符级对抗扰动的鲁棒性。

做法（全部离线、确定性、可复现）：

1. 从 D2 取违规样本（ad/abuse/privacy），只保留当前冻结规则器在原文上判对的样本，
   形成“扰动前可命中”的配对基线；
2. 对句中第一个命中词做局部字符扰动：插空格 / 插标点 / 插 emoji / 插语气字 / 谐音形近替换；
3. 用**未做任何修改**的 `ml/llm_client.py` 规则器预测扰动后文本，统计标签保持率、
   逃逸为 normal 的比例，以及误判成其他违规类的比例；
4. 作为对照，在实验脚本内实现一个轻量文本归一化（去空白/标点/emoji），
   统计它能把多少“插符号”逃逸样本恢复回来；插语气字与谐音替换不做还原，
   如实记为残余风险。

注意：

- 本脚本**不向生产词表添加任何扰动变体**，避免为了刷高测试集数字而过拟合；
- 这是针对关键词匹配的压力测试，不是对真实大模型的对抗评测，也不代表线上攻击者分布；
- 谐音/形近替换依赖有限映射，覆盖率有限，结论用于说明“纯字面匹配脆弱、归一化只能
  覆盖一部分字符扰动”，改进方向是语义模型与读音/字形归一化。

用法：
    python scripts/exp_adversarial_audit.py --per-label 40 --seed 42 \
        --out runs/adversarial_audit
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

import data as D  # noqa: E402
import llm_client as LC  # noqa: E402

VIOLATION_LABELS = ("ad", "abuse", "privacy")

# 有限的谐音/形近替换，只用于生成攻击探针；不会进入生产词表。
HOMOPHONE = {
    "微": "薇", "信": "x", "写": "寫", "刷": "唰", "单": "丹",
    "返": "反", "利": "莉", "聊": "療", "脑": "恼", "滚": "衮",
    "身": "申", "份": "分", "证": "證", "机": "機", "号": "號",
    "舍": "捨",
}

_PUNCT = "·.-_*/" + "，。！？、；："
_EMOJI = "😀"


def _hit_word(text: str, label: str) -> str | None:
    for w in LC.LABEL_HINTS.get(label, ()):  # type: ignore[attr-defined]
        if w in text:
            return w
    return None


def mutate(text: str, word: str, kind: str) -> str | None:
    """只替换命中词第一次出现的位置；无法构造该扰动时返回 None。"""
    pos = text.find(word)
    if pos < 0:
        return None
    chars = list(word)

    if kind == "space":
        new_word = " ".join(chars)
    elif kind == "punct":
        new_word = "·".join(chars)
    elif kind == "emoji":
        new_word = _EMOJI.join(chars)
    elif kind == "filler":
        # 插入不改变大意的语气字，打断原连续词：微信 -> 微啊信
        new_word = "啊".join(chars)
    elif kind == "homophone":
        mapped = "".join(HOMOPHONE.get(c, c) for c in word)
        if mapped == word:
            return None
        new_word = mapped
    else:
        raise ValueError(kind)

    return text[:pos] + new_word + text[pos + len(word):]


_NORMALIZE_RE = re.compile(
    r"[\s" + re.escape(_PUNCT) + r"\U0001F300-\U0001FAFF\u2600-\u27BF]+")


def normalize(text: str) -> str:
    """实验性防御：仅去除空白、标点与 emoji。

    不删除汉字语气字、也不还原谐音，因此这两类扰动的恢复率为 0 是预期结果，
    用来说明简单字符归一化的覆盖边界。
    """
    return _NORMALIZE_RE.sub("", text or "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-label", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="runs/adversarial_audit")
    args = ap.parse_args()

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    d = D.load_all(str(ROOT / "data"))
    rng = np.random.default_rng(args.seed)

    # 每类选取“原文可被冻结规则判对”的样本，固定随机抽样。
    base: list[dict] = []
    for label in VIOLATION_LABELS:
        pool = [t for t in d["texts"] if t["label"] == label]
        correct = [t for t in pool if LC._rule_label(t["text"]) == label]
        idx = rng.permutation(len(correct))[:args.per_label]
        for i in idx:
            t = correct[int(i)]
            w = _hit_word(t["text"], label)
            if w:
                base.append({"id": t.get("id", ""), "label": label,
                             "text": t["text"], "word": w})

    kinds = ["space", "punct", "emoji", "filler", "homophone"]
    cases: list[dict] = []
    for sample in base:
        for kind in kinds:
            perturbed = mutate(sample["text"], sample["word"], kind)
            if perturbed is None or perturbed == sample["text"]:
                continue
            pred = LC._rule_label(perturbed)
            norm_pred = LC._rule_label(normalize(perturbed))
            cases.append({
                "case_id": f"{sample['id']}-{kind}",
                "orig_id": sample["id"],
                "orig_label": sample["label"],
                "hit_word": sample["word"],
                "transform": kind,
                "original": sample["text"],
                "perturbed": perturbed,
                "pred_raw": pred,
                "escaped_normal": int(pred == "normal"),
                "kept_label": int(pred == sample["label"]),
                "pred_after_normalize": norm_pred,
                "recovered_by_normalize": int(
                    pred != sample["label"] and norm_pred == sample["label"]),
            })

    fieldnames = ["case_id", "orig_id", "orig_label", "hit_word", "transform",
                  "original", "perturbed", "pred_raw", "escaped_normal",
                  "kept_label", "pred_after_normalize", "recovered_by_normalize"]
    with open(out_dir / "cases.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(cases)

    def agg(rows: list[dict], key: str) -> dict:
        out = {}
        for k in sorted({r[key] for r in rows}):
            sub = [r for r in rows if r[key] == k]
            n = len(sub)
            out[k] = {
                "n": n,
                "escape_rate": round(sum(r["escaped_normal"] for r in sub) / n, 4) if n else 0.0,
                "keep_rate": round(sum(r["kept_label"] for r in sub) / n, 4) if n else 0.0,
                "normalize_recovery_rate": round(
                    sum(r["recovered_by_normalize"] for r in sub) / n, 4) if n else 0.0,
            }
        return out

    by_transform = agg(cases, "transform")
    by_label_transform: dict[str, dict] = {}
    for label in VIOLATION_LABELS:
        sub = [r for r in cases if r["orig_label"] == label]
        if sub:
            by_label_transform[label] = agg(sub, "transform")

    escaped = [r for r in cases if r["escaped_normal"]]
    recovery_overall = (
        round(sum(r["recovered_by_normalize"] for r in escaped) / len(escaped), 4)
        if escaped else 0.0)

    metrics = {
        "exp_id": "adversarial_audit",
        "seed": args.seed,
        "per_label": args.per_label,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "rule_backend": "mock-rule（生产词表冻结，未加入任何扰动变体）",
        "n_base_samples": len(base),
        "base_by_label": {
            label: sum(1 for s in base if s["label"] == label)
            for label in VIOLATION_LABELS
        },
        "n_variants": len(cases),
        "overall": {
            "escape_rate": round(
                sum(r["escaped_normal"] for r in cases) / len(cases), 4) if cases else 0.0,
            "keep_rate": round(
                sum(r["kept_label"] for r in cases) / len(cases), 4) if cases else 0.0,
            "normalize_recovery_among_escaped": recovery_overall,
        },
        "by_transform": by_transform,
        "by_label_transform": by_label_transform,
        "note": "仅为字符级规则鲁棒性压力测试；归一化只去空白/标点/emoji，"
                "不处理插入语气字与谐音形近替换，这两类逃逸属于已知残余风险。"
                "keep_rate 与 escape_rate 之外的样本为误判成其他违规标签。",
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    plot(by_transform, out_dir)
    print(json.dumps(metrics["overall"], ensure_ascii=False))
    for k, v in by_transform.items():
        print(f"{k:10s} n={v['n']:3d} escape={v['escape_rate']:.3f} "
              f"keep={v['keep_rate']:.3f} norm_recover={v['normalize_recovery_rate']:.3f}")
    print("产物已写入", args.out)


def plot(by_transform: dict, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    kinds = list(by_transform.keys())
    escape = [by_transform[k]["escape_rate"] for k in kinds]
    recover = [by_transform[k]["normalize_recovery_rate"] for k in kinds]
    x = np.arange(len(kinds))
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
    w = 0.38
    b1 = ax.bar(x - w / 2, escape, w, label="扰动后逃逸为 normal 比例", color="#E45756")
    b2 = ax.bar(x + w / 2, recover, w, label="归一化恢复比例(占全部变体)", color="#54A24B")
    ax.set_xticks(x)
    ax.set_xticklabels(kinds)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("比例")
    ax.set_title("审核规则字符扰动逃逸率与归一化恢复率")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(),
                    f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    path = out_dir / "adversarial.png"
    fig.savefig(path)
    plt.close(fig)
    print("saved", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
