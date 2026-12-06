"""Paired bootstrap (resampling questions within each repo), Holm correction, weighted kappa."""
from __future__ import annotations

import numpy as np

N_BOOT = 10_000
SEED = 0


def paired_bootstrap(a: list[float], b: list[float], strata: list[str],
                     n: int = N_BOOT, seed: int = SEED) -> dict:
    """Mean of a - b with a 95% percentile CI and a two-sided p-value.

    Each resample draws, within every stratum (repo), as many questions as it has, with
    replacement. p = 2 * min(P(diff* <= 0), P(diff* >= 0)), capped at 1.
    """
    d = np.asarray(a, float) - np.asarray(b, float)
    strata = np.asarray(strata)
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(strata == s) for s in sorted(set(strata.tolist()))]
    means = np.empty(n)
    for i in range(n):
        idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        means[i] = d[idx].mean()
    p = min(1.0, 2 * min((means <= 0).mean(), (means >= 0).mean()))
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi), "p": float(p), "n": len(d)}


def holm(pvals: list[float], alpha: float = 0.05) -> list[bool]:
    """Step-down: compare sorted p-values to alpha/m, alpha/(m-1), ...; stop at the first failure."""
    m = len(pvals)
    reject = [False] * m
    for rank, i in enumerate(sorted(range(m), key=lambda i: pvals[i])):
        if pvals[i] > alpha / (m - rank):
            break
        reject[i] = True
    return reject


def weighted_kappa(a: list[int], b: list[int]) -> float:
    from sklearn.metrics import cohen_kappa_score
    return float(cohen_kappa_score(a, b, weights="quadratic"))
