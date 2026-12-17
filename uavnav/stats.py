"""Paired statistics over scenes: McNemar test and bootstrap confidence intervals.

Two methods are compared on the SAME scenes. For a binary outcome (success) the counts
of discordant pairs b (A succeeds, B fails) and c (A fails, B succeeds) drive the exact
McNemar test; the 95 % interval of the success-rate difference comes from a bootstrap
over scenes.
"""
import math

import numpy as np


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value from the discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def bootstrap_diff(a, b, n_boot=10000, seed=0, level=0.95):
    """a, b: paired per-scene values (0/1 or real). Returns (mean(b - a), low, high)."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    d = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boot = d[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(d.mean()), float(lo), float(hi)


def compare_paired(succ_a, succ_b, seed=0):
    """succ_a, succ_b: paired boolean arrays over scenes (A = reference)."""
    a = np.asarray(succ_a, bool); b = np.asarray(succ_b, bool)
    n10 = int(np.sum(a & ~b)); n01 = int(np.sum(~a & b))
    diff, lo, hi = bootstrap_diff(a, b, seed=seed)
    return dict(n=len(a), rate_a=float(a.mean()), rate_b=float(b.mean()), a_only=n10, b_only=n01,
                diff=diff, ci_low=lo, ci_high=hi, p_mcnemar=mcnemar_exact(n10, n01))
