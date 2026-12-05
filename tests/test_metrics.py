import math

from recsys.metrics import bootstrap_ci, ndcg_at_k, paired_bootstrap_p, recall_at_k


def test_recall_caps_denominator_at_k():
    assert recall_at_k([1, 2, 3], {1, 9, 8, 7, 6}, k=2) == 0.5
    assert recall_at_k([1, 2], {1, 2}, k=10) == 1.0
    assert recall_at_k([1, 2], set(), k=10) == 0.0


def test_ndcg_perfect_and_shifted():
    assert ndcg_at_k([5, 6], {5, 6}, k=10) == 1.0
    shifted = ndcg_at_k([0, 5], {5}, k=10)
    assert math.isclose(shifted, 1 / math.log2(3))


def test_bootstrap_interval_contains_mean():
    mean, lo, hi = bootstrap_ci([0.1, 0.2, 0.3, 0.4] * 50, samples=200)
    assert lo <= mean <= hi


def test_paired_bootstrap_detects_clear_win():
    a = [1.0] * 100
    b = [0.0] * 100
    assert paired_bootstrap_p(a, b, samples=200) == 0.0
