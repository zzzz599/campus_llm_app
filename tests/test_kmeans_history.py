"""KMeans 迭代历史返回值测试。

覆盖评分核对指出的缺口：`kmeans(record_history=True)` 必须逐轮返回
inertia 与质心位移，且默认调用仍保持三元组旧接口。
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml.cluster import kmeans  # noqa: E402


def _three_blobs(seed=0):
    rng = np.random.default_rng(seed)
    centers = np.array([[0.0, 0.0], [8.0, 8.0], [0.0, 8.0]])
    parts = [c + rng.normal(0, 0.35, size=(40, 2)) for c in centers]
    return np.vstack(parts)


def test_kmeans_default_returns_three_values():
    X = _three_blobs()
    result = kmeans(X, k=3, seed=42)
    assert len(result) == 3
    labels, centers, inertia = result
    assert labels.shape == (len(X),)
    assert centers.shape == (3, 2)
    assert np.isfinite(inertia) and inertia >= 0


def test_kmeans_record_history_structure_and_final_inertia():
    X = _three_blobs()
    labels, centers, inertia, history = kmeans(
        X, k=3, seed=42, record_history=True
    )

    # 三个分离明显的簇，第一次分配后必然发生质心更新，因此至少记录一轮。
    assert len(history) >= 1
    assert len(history) <= 100  # 不超过默认迭代上限

    for step in history:
        assert set(step.keys()) == {"iter", "inertia", "centroid_shift"}
        assert isinstance(step["iter"], int)
        assert step["iter"] >= 1
        assert np.isfinite(step["inertia"]) and step["inertia"] >= 0
        assert np.isfinite(step["centroid_shift"]) and step["centroid_shift"] >= 0

    # 最后一轮记录的 inertia 应与函数最终返回值一致（同一套质心与标签）。
    assert abs(history[-1]["inertia"] - inertia) < 1e-6
    # 迭代轮次编号连续递增。
    iters = [step["iter"] for step in history]
    assert iters == list(range(1, len(history) + 1))


def test_kmeans_history_disabled_does_not_return_list():
    X = _three_blobs()
    # 显式传 False 时仍是三元组，避免旧调用方解包失败。
    assert len(kmeans(X, k=2, record_history=False)) == 3
