# -*- coding: utf-8 -*-
"""把网格搜索落盘的 CSV 绘制成报告用曲线。

只读取 runs/ 下已有指标文件，不重新训练、不改动任何数值：
    runs/lr_grid/curve_loss.csv        -> curve_loss.png
    runs/lr_grid/curve_grid.csv        -> curve_grid.png
    runs/kmeans_grid/curve_silhouette.csv -> curve_selection.png
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def plot_lr_loss() -> None:
    path = ROOT / "runs" / "lr_grid" / "curve_loss.csv"
    rows = read_csv(path)
    series: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for r in rows:
        try:
            loss = float(r["loss"])
        except (ValueError, KeyError):
            continue
        if loss != loss or loss <= 0:  # 跳过 NaN 与非正值，保证对数轴可用
            continue
        series[r["C"]].append((int(r["epoch"]), loss))

    fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=150)
    for c, pts in sorted(series.items(), key=lambda kv: float(kv[0])):
        xs = [x for x, _ in pts]
        ys = [y for _, y in pts]
        ax.plot(xs, ys, label=f"C={float(c):g}", linewidth=1.4)
    ax.set_yscale("log")
    ax.set_xlabel("训练轮数 epoch")
    ax.set_ylabel("交叉熵损失 loss（对数轴）")
    ax.set_title("逻辑回归不同正则强度下的损失收敛曲线")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    out = path.with_name("curve_loss.png")
    fig.savefig(out)
    plt.close(fig)
    print("saved", out.relative_to(ROOT))


def plot_lr_grid() -> None:
    path = ROOT / "runs" / "lr_grid" / "curve_grid.csv"
    rows = read_csv(path)
    x = [float(r["log10C"]) for r in rows]
    mean = [float(r["macro_f1_mean"]) for r in rows]
    std = [float(r["macro_f1_std"]) for r in rows]
    c_labels = [f"{float(r['C']):g}" for r in rows]

    best_i = max(range(len(mean)), key=lambda i: mean[i])
    chosen_c = 0.1
    chosen_i = min(range(len(x)), key=lambda i: abs(float(rows[i]["C"]) - chosen_c))

    fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=150)
    ax.errorbar(x, mean, yerr=std, marker="o", capsize=3,
                color="#4c8dff", linewidth=1.6, label="Macro-F1 均值±标准差")
    ax.scatter([x[best_i]], [mean[best_i]], color="#f2555a", zorder=5, s=70,
               label=f"指标最高 C={c_labels[best_i]}")
    ax.scatter([x[chosen_i]], [mean[chosen_i]], color="#3ecf8e", zorder=5, s=90,
               marker="*", label=f"1-SE 最终选择 C={c_labels[chosen_i]}")
    ax.annotate(f"{mean[best_i]:.4f}", (x[best_i], mean[best_i]),
                textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9)
    ax.annotate(f"{mean[chosen_i]:.4f}", (x[chosen_i], mean[chosen_i]),
                textcoords="offset points", xytext=(0, -16), ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(c_labels)
    ax.set_xlabel("正则参数 C（对数刻度，刻度按 C 原值标注）")
    ax.set_ylabel("Macro-F1")
    ax.set_title("逻辑回归网格搜索结果（5 折 × 3 个随机种子）")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    out = path.with_name("curve_grid.png")
    fig.savefig(out)
    plt.close(fig)
    print("saved", out.relative_to(ROOT))


def plot_kmeans() -> None:
    path = ROOT / "runs" / "kmeans_grid" / "curve_silhouette.csv"
    rows = read_csv(path)
    k = [int(r["k"]) for r in rows]
    sil = [float(r["silhouette_mean"]) for r in rows]
    sil_std = [float(r["silhouette_std"]) for r in rows]
    inertia = [float(r["inertia_mean"]) for r in rows]

    best_i = max(range(len(sil)), key=lambda i: sil[i])
    chosen_k = 3
    chosen_i = k.index(chosen_k)

    fig, ax1 = plt.subplots(figsize=(8.2, 5.0), dpi=150)
    ax1.errorbar(k, sil, yerr=sil_std, marker="o", capsize=3,
                 color="#4c8dff", linewidth=1.6, label="轮廓系数均值±标准差")
    ax1.scatter([k[best_i]], [sil[best_i]], color="#f2555a", zorder=5, s=70,
                label=f"轮廓最高 k={k[best_i]}")
    ax1.scatter([k[chosen_i]], [sil[chosen_i]], color="#3ecf8e", zorder=5, s=90,
                marker="*", label=f"最终选择 k={chosen_k}")
    ax1.set_xlabel("簇数 k")
    ax1.set_ylabel("轮廓系数")
    ax1.set_xticks(k)
    ax1.grid(alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(k, inertia, color="#9aa4b2", linestyle="--", marker="s",
             linewidth=1.2, label="inertia（右轴）")
    ax2.set_ylabel("inertia（簇内平方和）")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=9, loc="center right")
    ax1.set_title("K-Means 选参曲线：轮廓系数与 inertia 随 k 变化")
    fig.tight_layout()
    out = path.with_name("curve_selection.png")
    fig.savefig(out)
    plt.close(fig)
    print("saved", out.relative_to(ROOT))


def plot_kmeans_convergence() -> None:
    """curve_convergence.csv -> curve_convergence.png：固定 k 的 EM 迭代收敛。"""
    path = ROOT / "runs" / "kmeans_grid" / "curve_convergence.csv"
    if not path.exists():
        print("skip curve_convergence.png（缺少 curve_convergence.csv）")
        return
    rows = read_csv(path)
    series: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
    for r in rows:
        try:
            series[int(r["k"])].append((
                int(r["iter"]), float(r["inertia"]), float(r["centroid_shift"])))
        except (ValueError, KeyError):
            continue

    ks = sorted(series)
    cmap = plt.cm.viridis
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6), dpi=150)
    for idx, k in enumerate(ks):
        pts = sorted(series[k])
        iters = [p[0] for p in pts]
        color = cmap(idx / max(1, len(ks) - 1))
        ax1.plot(iters, [p[1] for p in pts], marker="o", ms=3, lw=1.3,
                 color=color, label=f"k={k}")
        ax2.plot(iters, [p[2] for p in pts], marker="o", ms=3, lw=1.3,
                 color=color, label=f"k={k}")
    ax1.set_xlabel("EM 迭代轮数")
    ax1.set_ylabel("inertia（簇内平方和）")
    ax1.set_title("K-Means 逐轮 inertia 收敛（主 seed）")
    ax1.grid(alpha=0.3)
    ax2.set_xlabel("EM 迭代轮数")
    ax2.set_ylabel("质心位移  $\\|C_t-C_{t-1}\\|$")
    ax2.set_title("每轮质心更新幅度")
    ax2.grid(alpha=0.3)
    ax1.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    out = path.with_name("curve_convergence.png")
    fig.savefig(out)
    plt.close(fig)
    print("saved", out.relative_to(ROOT))


def main() -> None:
    plot_lr_loss()
    plot_lr_grid()
    plot_kmeans()
    plot_kmeans_convergence()


if __name__ == "__main__":
    main()
