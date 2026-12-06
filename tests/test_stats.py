import pytest

from repoqa.stats import holm, paired_bootstrap, weighted_kappa


def test_bootstrap_no_difference():
    r = paired_bootstrap([0.5, 1, 0], [0.5, 1, 0], ["x", "x", "y"], n=500)
    assert r["diff"] == 0 and r["lo"] == r["hi"] == 0 and r["p"] == 1


def test_bootstrap_always_better():
    r = paired_bootstrap([1, 1, 1, 1], [0, 0.5, 0, 0.5], ["x", "x", "y", "y"], n=500)
    assert r["diff"] == pytest.approx(0.75)
    assert r["p"] == 0 and 0.5 <= r["lo"] <= r["hi"] <= 1


def test_bootstrap_mixed_is_not_significant():
    a = [1, 0, 1, 0, 1, 0, 1, 0]
    b = [0, 1, 0, 1, 0, 1, 0, 1]
    r = paired_bootstrap(a, b, ["x"] * 4 + ["y"] * 4, n=2000)
    assert r["diff"] == 0 and r["lo"] < 0 < r["hi"] and r["p"] > 0.5


def test_bootstrap_is_reproducible():
    args = ([1, 0, 1, 1], [0, 0, 1, 0], ["x", "x", "y", "y"])
    assert paired_bootstrap(*args, n=300) == paired_bootstrap(*args, n=300)


def test_holm():
    # thresholds after sorting: 0.05/3 = 0.0167, 0.05/2 = 0.025, 0.05
    assert holm([0.01, 0.04, 0.03]) == [True, False, False]   # 0.03 > 0.025: stop
    assert holm([0.01, 0.02, 0.04]) == [True, True, True]
    # sorted 0.001 <= 0.0167, 0.02 <= 0.025, 0.5 > 0.05
    assert holm([0.02, 0.001, 0.5]) == [True, True, False]
    # the smallest fails its threshold, so nothing is rejected
    assert holm([0.02, 0.03, 0.04]) == [False, False, False]


def test_kappa_perfect_and_weighted():
    assert weighted_kappa([0, 1, 2, 2], [0, 1, 2, 2]) == pytest.approx(1)
    # an off-by-one disagreement costs less than an off-by-two one
    assert weighted_kappa([0, 1, 2, 0, 2], [0, 1, 2, 1, 2]) > weighted_kappa([0, 1, 2, 0, 2], [0, 1, 2, 2, 2])
