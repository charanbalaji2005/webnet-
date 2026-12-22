"""Rank-fusion baselines: Reciprocal Rank Fusion and fixed-weight hybrid scoring."""

from __future__ import annotations

from collections import defaultdict

import numpy as np


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60, weights: list[float] | None = None) -> list[tuple[str, float]]:
    """RRF (Cormack et al., 2009): score(d) = sum_r w_r / (k + rank_r(d))."""
    weights = weights or [1.0] * len(rankings)
    scores: dict[str, float] = defaultdict(float)
    for w, ranking in zip(weights, rankings):
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] += w / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])


def normalize_scores(scores: dict[str, float], method: str = "minmax") -> dict[str, float]:
    if not scores:
        return {}
    v = np.fromiter(scores.values(), dtype=np.float64)
    if method == "minmax":
        lo, hi = v.min(), v.max()
        return {k: (s - lo) / (hi - lo) if hi > lo else 0.0 for k, s in scores.items()}
    if method == "zscore":
        mu, sd = v.mean(), v.std() or 1.0
        return {k: (s - mu) / sd for k, s in scores.items()}
    raise ValueError(method)


def fixed_weight_hybrid(lexical: dict[str, float], dense: dict[str, float], alpha: float = 0.5) -> list[tuple[str, float]]:
    """Convex combination of min-max normalised lexical and dense scores (missing = 0)."""
    ln, dn = normalize_scores(lexical), normalize_scores(dense)
    keys = set(ln) | set(dn)
    return sorted(((k, alpha * dn.get(k, 0.0) + (1 - alpha) * ln.get(k, 0.0)) for k in keys), key=lambda x: -x[1])
