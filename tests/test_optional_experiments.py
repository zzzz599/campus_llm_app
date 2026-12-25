"""两项选做拓展实验的纯函数冒烟测试。

多样性（scripts/exp_diversity.py）与审核对抗
（scripts/exp_adversarial_audit.py）是选做内容，不参与四项必做指标评分；
这里只覆盖其不依赖全量数据训练的关键计算，避免脚本重构后静默失效。
"""
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _load_script(module_name: str, filename: str):
    path = ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


div = _load_script("exp_diversity", "exp_diversity.py")
adv = _load_script("exp_adversarial_audit", "exp_adversarial_audit.py")


# ---------- 多样性选做 ----------

def test_category_entropy_uniform_and_single():
    ent, norm = div._category_entropy(["a", "a", "a"], n_cat=3)
    assert ent == 0.0 and norm == 0.0

    ent2, norm2 = div._category_entropy(["a", "a", "b", "b"], n_cat=2)
    assert abs(ent2 - 1.0) < 1e-9
    assert abs(norm2 - 1.0) < 1e-9


def test_ild_identical_and_orthogonal():
    vecs = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    assert div._ild([0, 1], vecs) == 0.0
    # 正交单位向量余弦为 0，距离为 1。
    assert abs(div._ild([0, 2], vecs) - 1.0) < 1e-9


def test_topk_filters_seen_and_respects_k():
    scores = np.array([0.9, 0.1, 0.8, 0.7])
    seen = np.array([False, True, False, False])
    top = div._topk_by_score(scores, seen, k=2)
    assert top == [0, 2]  # 跳过已读的下标 1，按分数取前二


# ---------- 审核对抗选做 ----------

def test_space_perturbation_is_recovered_by_normalize():
    text = "加微信领资料"
    perturbed = adv.mutate(text, "微信", "space")
    assert perturbed == "加微 信领资料"
    # 归一化只去空白/符号，可恢复插空格的逃逸样本。
    assert adv.normalize(perturbed) == text


def test_filler_character_is_not_removed_by_normalize():
    text = "加微信领资料"
    perturbed = adv.mutate(text, "微信", "filler")
    assert perturbed == "加微啊信领资料"
    # 归一化不删除汉字语气字，因此语气字扰动不在恢复范围内（文档已声明）。
    assert adv.normalize(perturbed) == perturbed
    assert adv.normalize(perturbed) != text


def test_mutate_returns_none_when_word_absent():
    assert adv.mutate("没有线索词的句子", "微信", "space") is None
