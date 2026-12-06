"""Reciprocal rank fusion: s(d) = sum over lists of 1 / (k + rank(d)), rank starting at 1.

A chunk missing from a list gets 0 from it.
"""
from __future__ import annotations

RRF_K = 60
DEPTH = 100


def rrf(*ranked_lists: list[tuple[str, float]], k: int = RRF_K, depth: int = DEPTH) -> list[tuple[str, float]]:
    score: dict[str, float] = {}
    for lst in ranked_lists:
        for r, (cid, _) in enumerate(lst[:depth], 1):
            score[cid] = score.get(cid, 0.0) + 1.0 / (k + r)
    return sorted(score.items(), key=lambda x: (-x[1], x[0]))
