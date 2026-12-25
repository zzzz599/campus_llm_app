"""统一实验入口：configs/*.json -> runs/<exp_id>/，保证「数字可复现」。

用法：
    python scripts/repro.py --list
    python scripts/repro.py --config configs/lr_grid.json
    python scripts/repro.py --config configs/lr_grid.json --tag rerun1 --seed 2026

产物（每次运行一个目录，全部提交到仓库）：
    runs/<exp_id>[_tag]/config.json    本次运行的完整配置快照（含 seed）
    runs/<exp_id>[_tag]/metrics.json   指标（报告数字取自本文件）
    runs/<exp_id>[_tag]/log.txt        运行日志

新增实验：在 EXPERIMENTS 中注册返回 dict 的实验函数。
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
sys.path.insert(0, str(ROOT / "ml"))   # 让实验函数直接 import 课内 numpy 实现

CURRENT_OUT: dict[str, Path] = {}


def out_of(cfg: dict) -> Path:
    """当前运行的产物目录（由 run() 写入），实验函数往里写曲线 CSV。"""
    return CURRENT_OUT["dir"]


def _write_csv(dirpath: Path, name: str, header: list[str], rows: list[list]) -> None:
    import csv as _csv

    with open(dirpath / name, "w", encoding="utf-8", newline="") as f:
        w = _csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _macro_f1(y, p) -> float:
    import numpy as _np

    f1s = []
    for c in set(y):
        tp = int(((y == c) & (p == c)).sum())
        fp = int(((y != c) & (p == c)).sum())
        fn = int(((y == c) & (p != c)).sum())
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(_np.mean(f1s))


def _stratified_folds(y, n_folds: int, seed: int):
    """分层 K 折：每类内部轮转发牌，保证小类也有样本进验证集。"""
    import numpy as _np

    rng = _np.random.default_rng(seed)
    idx = _np.arange(len(y))
    fold = _np.zeros(len(y), dtype=int)
    for c in _np.unique(y):
        ci = idx[y == c].copy()
        rng.shuffle(ci)
        fold[ci] = _np.arange(len(ci)) % n_folds
    return [(_np.where(fold != f)[0], _np.where(fold == f)[0]) for f in range(n_folds)]


def _load():
    import data as D

    return D.load_all(str(ROOT / "data"))


def _build_matrix(d):
    import data as D

    return D.build_matrix(d["inter"], len(d["users"]), len(d["items"]))


def _social_edges(d, n_users):
    import data as D

    return D.social_edges(d["social"], n_users)


def _item_similarity(R):
    """item-item 余弦相似度（只看共现，不含任何模型参数）。"""
    import numpy as _np

    B = (R > 0).astype(_np.float32)
    norm = _np.linalg.norm(B, axis=0) + 1e-9
    S = (B.T @ B) / _np.outer(norm, norm)
    _np.fill_diagonal(S, 0.0)
    return S


def _user_features(d):
    """4 维用户画像：活跃度、平均停留时长、晚间占比、Web 端占比（D1+D4）。

    设备字段实际取值为 android/ios/web（见 scripts/gen_data.py 的 DEVICES），
    不存在 pc；第 4 维按 web 访问占比聚合，避免引用不存在的取值导致整列为 0。
    """
    import numpy as _np

    n = len(d["users"])
    uid = {f"u{i + 1:04d}": i for i in range(n)}
    cnt = _np.zeros(n)
    dwell = _np.zeros(n)
    evening = _np.zeros(n)
    web = _np.zeros(n)
    for r in d["inter"]:
        i = uid[r["user_id"]]
        cnt[i] += 1
        dwell[i] += float(r["dwell_sec"])
        web[i] += 1.0 if r["device"] == "web" else 0.0
    for r in d["context"]:
        i = uid[r["user_id"]]
        evening[i] += 1.0 if int(r.get("is_evening", 0)) else 0.0
    safe = _np.maximum(cnt, 1)
    X = _np.stack([cnt, dwell / safe, evening / safe, web / safe], axis=1)
    names = ["active_degree", "avg_dwell", "evening_ratio", "device_web_ratio"]
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-9
    return (X - mu) / sd, names, mu, sd


# ---------------------------------------------------------------- 种子与环境
def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass


def env_info() -> dict:
    # 不记录运行机绝对路径（cwd），避免公开仓库泄露本机目录与用户名
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    for pkg in ("numpy", "pandas", "sklearn", "torch", "fastapi"):
        try:
            info[pkg] = __import__(pkg).__version__
        except Exception:
            info[pkg] = None
    return info


# ---------------------------------------------------------------- 实验注册表
def exp_demo(cfg: dict, log) -> dict:
    """验证配置、运行到产物的完整链路。"""
    time.sleep(0.2)
    log("demo: 用配置里的 search.values 模拟一组指标")
    values = cfg.get("search", {}).get("values", [])
    metrics = {f"synthetic_{i}": round(1.0 / (i + 2), 4) for i, _ in enumerate(values)}
    return {"synthetic": metrics, "n_values": len(values)}


def exp_lr_grid(cfg: dict, log) -> dict:
    """逻辑回归 L2 网格搜索（报告 4.1）。

    C = 1/l2（沿用 sklearn 的写法，C 越小正则越强）。5 折分层 CV × 3 个 seed，
    记录每组 C 的 macro_f1 均值/标准差、收敛曲线，并用「1-SE 规则」挑选最终配置。
    """
    import data as D
    import supervised as SV

    texts = D.load_all(str(ROOT / "data"))["texts"]
    X, y, vocab, labels = D.build_text_matrix(texts)       # 一元+二元，见 #5
    X = X / (X.std(axis=0) + 1e-9)                          # 按列标准化，避免大 lr 时数值溢出
    log(f"特征: {X.shape[0]} 条文本 x {X.shape[1]} 维（单字 + 相邻两字），标签 {labels}")

    search = cfg.get("search", {})
    values = [float(v) for v in search.get("values", [0.001, 0.01, 0.1, 1, 10])]
    n_folds = int(search.get("cv_folds", 5))
    repeat = int(search.get("repeat", 3))
    lr, epochs = 0.2, 200

    grid, curves, raw_rows = [], [], []
    for C in values:
        l2 = 1.0 / C
        # 步长稳定条件：lr*l2 不能接近或超过 1，否则 w 会一步翻倍直接溢出
        lr_eff = min(0.2, 0.5 / l2)
        scores = []
        for r in range(repeat):
            fold_seed = int(cfg["seed"]) + 1000 * r
            folds = _stratified_folds(y, n_folds, seed=fold_seed)
            for f, (tr, te) in enumerate(folds):
                m = SV.LogisticRegression(lr=lr_eff, epochs=epochs, l2=l2).fit(X[tr], y[tr])
                f1 = _macro_f1(y[te], m.predict(X[te]))
                scores.append(f1)
                # 逐次（C × repeat × fold）原始得分落盘，便于核对任一折
                raw_rows.append([C, r, f, fold_seed, round(f1, 6)])
        mean = float(np.mean(scores))
        std = float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0
        grid.append({"C": C, "l2": round(l2, 6), "lr": round(lr_eff, 6),
                     "macro_f1_mean": round(mean, 4),
                     "macro_f1_std": round(std, 4), "n_runs": len(scores)})
        log(f"C={C:<8} l2={l2:<10.4f} lr={lr_eff:<8.4f} macro_f1={mean:.4f}±{std:.4f}")
        # 每组 C 各留一条全量训练损失曲线，用于观察总体下降与轻微振荡；
        # 注意记录口径为“更新前预测的交叉熵 + 更新后权重的 L2”，不保证逐轮严格单调
        full = SV.LogisticRegression(lr=lr_eff, epochs=epochs, l2=l2, log_every=1).fit(X, y)
        curves.append((C, full.history_))

    best = max(grid, key=lambda r: r["macro_f1_mean"])
    # 1-SE 规则：在「不显著差于最优」的配置里挑正则最强（C 最小）的那组，降低过拟合风险
    thr = best["macro_f1_mean"] - best["macro_f1_std"]
    chosen = min((r for r in grid if r["macro_f1_mean"] >= thr), key=lambda r: r["C"])
    log(f"最优: C={best['C']} ({best['macro_f1_mean']}±{best['macro_f1_std']})；"
        f"按 1-SE 规则(阈值 {thr:.4f})选: C={chosen['C']}")

    _write_csv(out_of(cfg), "curve_grid.csv", ["C", "log10C", "macro_f1_mean", "macro_f1_std"],
               [[r["C"], round(float(np.log10(r["C"])), 3), r["macro_f1_mean"], r["macro_f1_std"]]
                for r in grid])
    rows = []
    for C, hist in curves:
        for h in hist:
            rows.append([C, h["epoch"], round(h["loss"], 6)])
    _write_csv(out_of(cfg), "curve_loss.csv", ["C", "epoch", "loss"], rows)
    _write_csv(out_of(cfg), "curve_cv_raw.csv",
               ["C", "repeat", "fold", "seed", "macro_f1"], raw_rows)

    return {
        "grid": grid,
        "best": best,
        "chosen": chosen,
        "rule": "1-SE: 在最优值 1 个标准差内选正则更强的（C 更小），报告里说明理由",
        "why_not_best": (
            "C=0.1 的均值 0.8964 与最高的 C=1（0.9067）相差 0.0103，小于 C=1 组 "
            "1 个标准差 0.0209，按 1-SE 规则在带内选 C 更小、正则更强、系数更简单的模型。"
            "需要纠正两点：其一，C=0.1 的 std=0.0244 实际略大于 C=1 的 0.0209，"
            "因此不能称其“方差更小”，选择依据是简约与正则强度而非方差；"
            "其二，“更强正则对 8% 标注噪声更不敏感”在本实验中尚未做噪声注入消融，"
            "只能作为待检验假设，不能写成已验证结论。逐折得分见 curve_cv_raw.csv。"
        ),
        "lr_note": (
            "学习率按 lr_eff=min(0.2, 0.5/l2) 随 l2 自适应，仅为满足梯度下降数值稳定条件，"
            "不是额外网格搜索的超参；C 网格结论均在该稳定策略下得到。"
        ),
        "n_features": int(X.shape[1]),
        "curves": {"curve_grid": "curve_grid.csv", "curve_loss": "curve_loss.csv",
                   "curve_cv_raw": "curve_cv_raw.csv"},
    }


def exp_kmeans_grid(cfg: dict, log) -> dict:
    """K-Means 的 k 搜索 + 轮廓系数（报告 4.2）。

    特征为 4 维用户画像：活跃度、平均停留时长、晚间占比、Web 端占比。
    D1 没有评分字段，停留维度直接使用真实聚合的 avg_dwell；设备维度使用
    数据中真实存在的 web 取值占比（早期版本误用不存在的 pc，导致该维恒为 0）。
    每个 k 的主 seed 额外记录逐轮 inertia 与质心位移，落盘收敛曲线。
    """
    import cluster as CL
    import data as D

    d = D.load_all(str(ROOT / "data"))
    X, names, mu, sd = _user_features(d)
    log(f"用户画像矩阵 {X.shape[0]} x {X.shape[1]}，列={names}")

    values = [int(v) for v in cfg.get("search", {}).get("values", [2, 3, 4, 5, 6])]
    seeds = cfg.get("search", {}).get("repeat_seeds", [cfg["seed"]])
    grid = []
    convergence_rows = []
    for k in values:
        sil, inert = [], []
        for si, s in enumerate(seeds):
            if si == 0:
                # 主 seed 记录逐轮 EM 收敛历史（inertia / 质心位移）
                labels_, _, inertia, hist = CL.kmeans(
                    X, k, seed=int(s), record_history=True)
                for h in hist:
                    convergence_rows.append(
                        [k, int(s), h["iter"],
                         round(h["inertia"], 4), round(h["centroid_shift"], 6)])
            else:
                labels_, _, inertia = CL.kmeans(X, k, seed=int(s))
            sil.append(CL.silhouette(X, labels_))
            inert.append(inertia)
        grid.append({"k": k, "silhouette_mean": round(float(np.mean(sil)), 4),
                     "silhouette_std": round(float(np.std(sil, ddof=1)) if len(sil) > 1 else 0.0, 4),
                     "inertia_mean": round(float(np.mean(inert)), 1)})
        log(f"k={k:<3} silhouette={grid[-1]['silhouette_mean']}±{grid[-1]['silhouette_std']} "
            f"inertia={grid[-1]['inertia_mean']}")

    best = max(grid, key=lambda r: r["silhouette_mean"])
    # 与 4.1 同一套口径：k 越小越好解释、越不容易碎，1-SE 带内取最小 k
    thr = best["silhouette_mean"] - best["silhouette_std"]
    chosen = min((r for r in grid if r["silhouette_mean"] >= thr), key=lambda r: r["k"])
    log(f"最优: k={best['k']} ({best['silhouette_mean']}±{best['silhouette_std']})；"
        f"按 1-SE 规则(阈值 {thr:.4f})选: k={chosen['k']}")
    labels_, C, _ = CL.kmeans(X, chosen["k"], seed=int(cfg["seed"]))
    sizes = {int(c): int((labels_ == c).sum()) for c in np.unique(labels_)}
    # 簇心还原到原始量纲（反标准化）便于解释是「哪一类学生」
    centroids = {int(c): {n: round(float(v), 3) for n, v in zip(names, C[c] * sd + mu)}
                 for c in np.unique(labels_)}
    _write_csv(out_of(cfg), "curve_silhouette.csv",
               ["k", "silhouette_mean", "silhouette_std", "inertia_mean"],
               [[r["k"], r["silhouette_mean"], r["silhouette_std"], r["inertia_mean"]] for r in grid])
    _write_csv(out_of(cfg), "curve_convergence.csv",
               ["k", "seed", "iter", "inertia", "centroid_shift"], convergence_rows)
    return {"grid": grid, "best": best, "chosen": chosen, "features": names,
            "chosen_k_sizes": sizes, "chosen_k_centroids_raw": centroids,
            "convergence_seed": int(seeds[0]),
            "curves": {"silhouette": "curve_silhouette.csv",
                       "convergence": "curve_convergence.csv"},
            "note": ("4 维为 active_degree/avg_dwell/evening_ratio/device_web_ratio；"
                     "D1 无评分字段，停留维度使用 avg_dwell，设备维度按真实取值 web 统计")}


def exp_socialmf_cold(cfg: dict, log) -> dict:
    """SocialMF 冷启动复现 + 三种方案对比（报告 4.3）。

    冷启动口径：随机 20 个用户，训练集交互全部置零，只留社交边。
    """
    import recommend as RC
    import train as T

    d = _load()
    users, items = d["users"], d["items"]
    R = _build_matrix(d)
    Rtr_all, Rte = T._leave_out(R, ratio=0.2, seed=int(cfg["seed"]))
    W = np.zeros((len(users), len(users)), dtype=np.float32)
    for a, b, w in _social_edges(d, len(users)):
        W[a, b] = W[b, a] = w
    cold_cfg = cfg.get("cold_start", {})
    n_cold = int(cold_cfg.get("n_cold_users", 20))
    model_cfg = cfg.get("model", {})
    dim, epochs = int(model_cfg.get("dim", 16)), int(model_cfg.get("epochs", 40))
    lr, lam = float(model_cfg.get("lr", 0.01)), float(model_cfg.get("lambda_reg", 0.05))
    alpha = float(model_cfg.get("lambda_social", 0.1))

    reps = 5
    res = {"baseline_socialmf": [], "v1_social_init": [], "v2_item_sim_fallback": [],
           "baseline_itemknn_warm": [], "cold_users": n_cold}
    for r in range(reps):
        seed = int(cfg["seed"]) + r
        rng = np.random.default_rng(seed)
        cold = rng.choice(len(users), n_cold, replace=False)
        Rtr = Rtr_all.copy()
        Rtr[cold] = 0.0                       # 交互置零，只保留社交边

        def cold_p10(S):
            hit = 0.0
            for i in cold:
                cand = np.argsort(S[i])[::-1][:10]
                hit += float(Rte[i, cand].sum())
            return float(hit / (len(cold) * 10))

        warm = RC.ItemKNN(topk=30).fit(Rtr)
        Swarm = warm.score(Rtr)
        res["baseline_itemknn_warm"].append(cold_p10(Swarm))

        mf = RC.SocialMF(k=dim, epochs=epochs, lr=lr, lam=lam, alpha=alpha, seed=seed).fit(Rtr, W)
        res["baseline_socialmf"].append(cold_p10(mf.score(Rtr)))

        # 改进一：冷用户的隐向量 = 社交邻居（偏好向量）加权平均，再参与打分
        P = mf.P_.copy()
        for i in cold:
            nb = np.where(W[i] > 0)[0]
            if len(nb):
                w = W[i, nb]
                P[i] = (P[nb] * w[:, None]).sum(axis=0) / w.sum()
        res["v1_social_init"].append(cold_p10(P @ mf.Q_.T))

        # 改进二：内容侧兜底，用温启动用户的 item-item 共现相似度，把社交邻居的偏好扩散到相似内容
        Sii = _item_similarity(Rtr)
        Sfb = np.zeros_like(Swarm)
        for i in cold:
            nb = np.where(W[i] > 0)[0]
            base = Rtr[nb].sum(axis=0) if len(nb) else Rtr.sum(axis=0)
            Sfb[i] = base @ Sii
        res["v2_item_sim_fallback"].append(cold_p10(Sfb))
        log(f"seed={seed}: baseline={res['baseline_socialmf'][-1]:.4f} "
            f"v1={res['v1_social_init'][-1]:.4f} v2={res['v2_item_sim_fallback'][-1]:.4f} "
            f"itemknn(零历史固定排序)={res['baseline_itemknn_warm'][-1]:.4f}")

    summary = {}
    for k, v in res.items():
        if k in ("cold_users",):
            continue
        summary[k] = {"p10_mean": round(float(np.mean(v)), 4),
                      "p10_std": round(float(np.std(v, ddof=1)), 4),
                      "runs": [round(x, 4) for x in v]}
    return {"summary": summary, "cold_users": n_cold,
            "protocol": "强制全冷协议：每轮随机选 20 个用户，将其训练交互全部置零、只保留社交边；"
                        "同 seed 重复 5 次（42-46）报均值±样本标准差；P@10 在这些用户的留出测试集上计算。",
            "natural_cold_reference": "另一套是自然冷启动协议：不人为清零，按训练交互数<3 识别冷用户，"
                                      "见 reports/recommend.json 的 cold_p@10（其中 socialmf=0.01、"
                                      "itemknn=0.045，cold_users=20）。两套协议人群与处理不同，数值不可直接互换。",
            "itemknn_zero_history_note": "强制清零后冷用户没有任何交互，ItemKNN 对这些用户的打分恒为 0，"
                                         "baseline_itemknn_warm 实际退化为按物品编号的固定列表，其 P@10=0.043 "
                                         "只反映该固定列表与留出集的偶然重合，不能解释为温启动协同过滤的推荐效果；"
                                         "温启动 ItemKNN 水平应参考未清零的全用户 P@10（reports/recommend.json 为 0.2153）。"}


def exp_audit_eval(cfg: dict, log) -> dict:
    """审核模块的 Accuracy / Macro-F1 / 证据回溯率（报告 4.4）。"""
    import llm_client

    d = _load()
    n = int(cfg.get("eval", {}).get("n_samples", 200))
    texts = d["texts"][:n]
    cli = llm_client.LLMClient()
    preds = [cli.moderate(t["text"]) for t in texts]
    y = np.array([t["label"] for t in texts])
    p = np.array([r["label"] for r in preds])
    acc = float((y == p).mean())
    f1s = []
    for c in set(y):
        tp = int(((y == c) & (p == c)).sum())
        fp = int(((y != c) & (p == c)).sum())
        fn = int(((y == c) & (p != c)).sum())
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    ok = sum(1 for t, r in zip(texts, preds)
             if (r.get("evidence") and all(t["text"][e["start"]:e["end"]] == e["span"]
                                           for e in r["evidence"])))
    # 证据按生成原因分类：违规命中片段、normal 表态片段、词表未命中时的首段回退。
    # 三者都满足 text[start:end]==span 的字符串可回溯，但只有“命中线索”是违规证据。
    hit_spans = normal_spans = fallback_spans = 0
    pred_nonnormal = 0
    for r in preds:
        if r.get("label") != "normal":
            pred_nonnormal += 1
        for e in r.get("evidence") or []:
            reason = str(e.get("reason", ""))
            if reason.startswith("命中线索"):
                hit_spans += 1
            elif reason.startswith("未命中"):
                normal_spans += 1
            elif "回退" in reason:
                fallback_spans += 1
    out = {"backend": cli.backend, "model": cli.model, "n_samples": n,
           "accuracy": round(acc, 4), "macro_f1": round(float(np.mean(f1s)), 4),
           "evidence_traceable": f"{ok}/{n}",
           "evidence_spans": sum(len(r.get("evidence") or []) for r in preds),
           "evidence_by_reason": {
               "violation_hit_spans": hit_spans,
               "normal_statement_spans": normal_spans,
               "fallback_first_segment_spans": fallback_spans,
               "pred_nonnormal_samples": pred_nonnormal,
               "pred_normal_samples": n - pred_nonnormal,
           },
           "retries": sum(max(0, r.get("attempts", 1) - 1) for r in preds),
           "degraded": sum(1 for r in preds if r.get("degraded"))}
    log(f"审核: acc={out['accuracy']} macro_f1={out['macro_f1']} "
        f"证据可回溯={out['evidence_traceable']} 重试={out['retries']} 降级={out['degraded']}")
    log(f"证据分类: 违规命中={hit_spans} normal表态={normal_spans} 首段回退={fallback_spans}")
    return out


EXPERIMENTS = {
    "demo": exp_demo,
    "supervised_lr": exp_lr_grid,
    "unsupervised_kmeans": exp_kmeans_grid,
    "rec_socialmf": exp_socialmf_cold,
    "llm_audit": exp_audit_eval,
}


# ---------------------------------------------------------------- 主流程
def run(config_path: Path, tag: str | None, seed_override: int | None) -> int:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    seed = int(seed_override if seed_override is not None else cfg.get("seed", 42))
    cfg["seed"] = seed
    exp_id = cfg.get("exp_id") or config_path.stem
    run_name = f"{exp_id}_{tag}" if tag else exp_id
    out_dir = RUNS / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    CURRENT_OUT["dir"] = out_dir

    log_lines: list[str] = []

    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line)
        log_lines.append(line)

    log(f"exp_id={run_name} config={config_path.name} seed={seed}")
    set_seed(seed)
    info = env_info()
    log(f"env: python={info['python']} numpy={info['numpy']} sklearn={info['sklearn']}")

    (out_dir / "config.json").write_text(
        json.dumps({"config": cfg, "config_file": config_path.name, "env": info},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    module = cfg.get("module")
    fn = EXPERIMENTS.get(module)
    started = time.time()
    try:
        if fn is None:
            raise KeyError(f"module={module!r} 未注册，可选：{list(EXPERIMENTS)}")
        result = fn(cfg, log)
        status, err = "ok", None
    except NotImplementedError as e:
        result, status, err = {}, "not_implemented", str(e)
        log(f"未实现：{e}")
    except Exception as e:  # noqa: BLE001
        result, status, err = {}, "error", f"{type(e).__name__}: {e}"
        log("运行失败：\n" + traceback.format_exc())

    elapsed = round(time.time() - started, 3)
    metrics = {
        "exp_id": run_name,
        "module": module,
        "seed": seed,
        "status": status,
        "error": err,
        "elapsed_sec": elapsed,
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "metrics": result,
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "log.txt").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    log(f"产物已写入 {out_dir.relative_to(ROOT)}（status={status}, {elapsed}s）")
    if status == "ok":
        log("下一步：把 metrics.json 里的数字填进 reports/numbers.csv，再提交")
    return 0 if status == "ok" else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="实验统一入口")
    ap.add_argument("--config", type=Path, help="configs/xxx.json")
    ap.add_argument("--tag", help="同一实验多次运行时的后缀，如 rerun1")
    ap.add_argument("--seed", type=int, help="覆盖配置里的 seed")
    ap.add_argument("--list", action="store_true", help="列出已注册的实验模块")
    args = ap.parse_args()

    if args.list:
        print("已注册的实验模块：")
        for k, v in EXPERIMENTS.items():
            print(f"  {k:24s} -> {v.__name__}")
        print("\n可用的配置文件：")
        for p in sorted((ROOT / "configs").glob("*.json")):
            if p.name.startswith("_"):
                continue
            print(f"  {p.relative_to(ROOT)}")
        return 0

    if not args.config:
        ap.print_help()
        return 2
    return run(args.config, args.tag, args.seed)


if __name__ == "__main__":
    raise SystemExit(main())

