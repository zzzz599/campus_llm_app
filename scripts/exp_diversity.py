"""选做实验（任务书 3.2）：推荐多样性、新颖性与覆盖率的离线对比。

不依赖线上流量或 A/B，直接在 D1 交互上做按用户 8:2 留出，比较三种列表策略：

- popular：全站热门（非个性化基线）；
- itemknn：物品协同过滤（主推荐算法）；
- random：在未交互候选上均匀随机（固定 seed），作为多样性的参照上界，
  不代表可上线策略。

指标（均只在“留出测试集中至少有 1 个正例”的用户上统计，这些用户训练集未读满，
候选列表可以取满 k）：

- coverage：被至少一个评估用户推荐过的物品占全部物品比例；
- distinct_categories：单个列表内出现的类别数均值；
- category_entropy：列表类别分布的香农熵（bit）均值，并给归一化熵；
- ild：列表内平均物品间距离 1 - 余弦相似度（基于训练交互向量）；
- novelty：列表物品流行度自信息 -log2(pop_j / total) 均值，越大越不热门；
- precision@k / recall@k：留出集命中，作为多样性—准确性权衡的另一侧。

用法：
    python scripts/exp_diversity.py --k 10 --seed 42 --out runs/diversity
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

import data as D  # noqa: E402
import recommend as RC  # noqa: E402
from train import _leave_out  # noqa: E402


def _topk_by_score(score_row: np.ndarray, seen: np.ndarray, k: int) -> list[int]:
    order = np.argsort(-score_row)
    return [int(j) for j in order if not seen[j]][:k]


def _category_entropy(cats: list[str], n_cat: int) -> tuple[float, float]:
    if not cats:
        return 0.0, 0.0
    _, counts = np.unique(cats, return_counts=True)
    p = counts / counts.sum()
    ent = float(-(p * np.log2(p)).sum())
    return ent, ent / np.log2(n_cat) if n_cat > 1 else 0.0


def _ild(items: list[int], item_vec: np.ndarray) -> float:
    if len(items) < 2:
        return 0.0
    dists = []
    for a in range(len(items)):
        for b in range(a + 1, len(items)):
            va, vb = item_vec[items[a]], item_vec[items[b]]
            denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
            cos = float(va @ vb / denom) if denom > 1e-12 else 0.0
            dists.append(1.0 - cos)
    return float(np.mean(dists)) if dists else 0.0


def evaluate_strategy(name: str, lists: list[list[int]], eval_users: np.ndarray,
                      Rtr: np.ndarray, Rte: np.ndarray, categories: list[str],
                      pop: np.ndarray, n_cat: int, k: int) -> dict:
    item_vec = Rtr.T  # 每列是一个物品的用户交互向量
    total_pop = float(pop.sum())
    ent_bits, ent_norm, distinct, ilds, novelties = [], [], [], [], []
    hit = 0.0
    list_sizes = []
    for pos, u in enumerate(eval_users):
        rec = lists[pos]
        list_sizes.append(len(rec))
        if rec:
            cats = [categories[j] for j in rec]
            eb, en = _category_entropy(cats, n_cat)
            ent_bits.append(eb)
            ent_norm.append(en)
            distinct.append(len(set(cats)))
            ilds.append(_ild(rec, item_vec))
            nov = []
            for j in rec:
                pj = (float(pop[j]) + 1.0) / (total_pop + Rtr.shape[1])
                nov.append(-np.log2(pj))
            novelties.append(float(np.mean(nov)))
        hit += float(sum(Rte[u, j] for j in rec))

    union = {j for rec in lists for j in rec}
    n_eval = len(eval_users)
    total_test_pos = float(Rte[eval_users].sum())
    return {
        "users_with_full_k": int(sum(1 for s in list_sizes if s == k)),
        "avg_list_size": round(float(np.mean(list_sizes)), 4) if list_sizes else 0.0,
        "coverage": round(len(union) / Rtr.shape[1], 4),
        "distinct_categories": round(float(np.mean(distinct)), 4) if distinct else 0.0,
        "category_entropy_bits": round(float(np.mean(ent_bits)), 4) if ent_bits else 0.0,
        "category_entropy_norm": round(float(np.mean(ent_norm)), 4) if ent_norm else 0.0,
        "ild": round(float(np.mean(ilds)), 4) if ilds else 0.0,
        "novelty_self_info": round(float(np.mean(novelties)), 4) if novelties else 0.0,
        "precision_at_k": round(hit / (n_eval * k), 4),
        "recall_at_k": round(hit / total_test_pos, 4) if total_test_pos else 0.0,
    }


def build_lists(strategy: str, Rtr: np.ndarray, k: int, seed: int,
                eval_users: np.ndarray) -> list[list[int]]:
    n, m = Rtr.shape
    if strategy == "popular":
        pop = Rtr.sum(axis=0)
        score = np.tile(pop, (n, 1))
        return [_topk_by_score(score[u], Rtr[u] > 0, k) for u in eval_users]

    if strategy == "itemknn":
        model = RC.ItemKNN(topk=30).fit(Rtr)
        score = model.score(Rtr)
        return [_topk_by_score(score[u], Rtr[u] > 0, k) for u in eval_users]

    if strategy == "random":
        rng = np.random.default_rng(seed + 1)
        lists = []
        for u in eval_users:
            candidates = np.where(Rtr[u] == 0)[0]
            perm = rng.permutation(candidates)
            lists.append([int(j) for j in perm[:k]])
        return lists

    raise ValueError(f"未知策略: {strategy}")


def plot(results: dict, out_dir: Path, k: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    names = list(results.keys())
    metrics = [("coverage", "物品覆盖率"), ("ild", "列表内距离 ILD"),
               ("novelty_self_info", "新颖性(自信息 bit)"),
               ("recall_at_k", f"Recall@{k}")]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), dpi=150)
    for ax, (key, title) in zip(axes.flat, metrics):
        vals = [results[n][key] for n in names]
        bars = ax.bar(names, vals, color=["#4C78A8", "#F58518", "#54A24B"][:len(names)])
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(),
                    f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    fig.suptitle(f"多样性 / 新颖性 / 覆盖率与准确性权衡（k={k}）")
    fig.tight_layout()
    path = out_dir / "diversity.png"
    fig.savefig(path)
    plt.close(fig)
    print("saved", path.relative_to(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="runs/diversity")
    args = ap.parse_args()

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    d = D.load_all(str(ROOT / "data"))
    users, items = d["users"], d["items"]
    R = D.build_matrix(d["inter"], len(users), len(items))
    Rtr, Rte = _leave_out(R, ratio=0.2, seed=args.seed)
    eval_users = np.where(Rte.sum(axis=1) > 0)[0]

    categories = [it.get("category", "未知") for it in items]
    n_cat = len(set(categories))
    pop = Rtr.sum(axis=0)

    summary = {}
    rows = []
    for name in ("popular", "itemknn", "random"):
        lists = build_lists(name, Rtr, args.k, args.seed, eval_users)
        m = evaluate_strategy(name, lists, eval_users, Rtr, Rte,
                              categories, pop, n_cat, args.k)
        summary[name] = m
        rows.append({"strategy": name, **m})
        print(f"{name:8s} " + " ".join(f"{kk}={vv}" for kk, vv in m.items()))

    with open(out_dir / "strategy_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    payload = {
        "exp_id": "diversity",
        "seed": args.seed,
        "k": args.k,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "n_users_total": int(R.shape[0]),
        "n_eval_users": int(len(eval_users)),
        "n_items": int(R.shape[1]),
        "n_categories": n_cat,
        "protocol": "按用户 8:2 留出；仅评估留出正例用户；候选排除训练已交互；"
                    "random 仅作多样性参照上界，不是可上线策略。",
        "strategies": summary,
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    plot(summary, out_dir, args.k)
    print("产物已写入", args.out)


if __name__ == "__main__":
    main()
