import numpy as np

from uavnav.stats import bootstrap_diff, compare_paired, mcnemar_exact


def test_mcnemar_known_values():
    assert mcnemar_exact(0, 0) == 1.0
    assert abs(mcnemar_exact(0, 6) - 2 / 64) < 1e-12          # all 6 discordant pairs favour B
    assert mcnemar_exact(5, 5) == 1.0


def test_bootstrap_and_compare():
    a = np.array([1, 0, 0, 1, 0, 1, 0, 0, 1, 0] * 4, bool)
    b = np.array([1, 1, 0, 1, 1, 1, 0, 1, 1, 0] * 4, bool)
    d, lo, hi = bootstrap_diff(a, b)
    assert lo <= d <= hi and abs(d - 0.3) < 1e-12
    r = compare_paired(a, b)
    assert r["a_only"] == 0 and r["b_only"] == 12 and r["p_mcnemar"] < 0.001
