"""Retrieval metrics. They read only RunRecords (plus each chunk's location).

A gold span is hit when the union of the given chunks covers >= 50% of its
lines; lines only count on the same path.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping

from .schema import Question, RunRecord

COVERAGE = 0.5
Span = tuple[str, int, int]           # (path, start, end), 1-based inclusive


def parse_id(chunk_id: str) -> Span:
    """'flask:src/flask/app.py:904-920' (optionally '#part') -> ('src/flask/app.py', 904, 920)."""
    body = chunk_id.split("#", 1)[0]
    _repo, rest = body.split(":", 1)
    path, rng = rest.rsplit(":", 1)
    a, b = rng.split("-")
    return path, int(a), int(b)


def coverage(gold: Span, chunks: Iterable[Span]) -> float:
    path, a, b = gold
    covered: set[int] = set()
    for p, s, e in chunks:
        if p == path and s <= b and e >= a:
            covered.update(range(max(s, a), min(e, b) + 1))
    return len(covered) / (b - a + 1)


def hit(gold: Span, chunks: Iterable[Span], threshold: float = COVERAGE) -> bool:
    return coverage(gold, chunks) >= threshold


def recall(golds: list[Span], chunks: list[Span]) -> float:
    return sum(hit(g, chunks) for g in golds) / len(golds)


def _spans(ids: Iterable[str], loc: Mapping[str, Span] | None) -> list[Span]:
    return [loc[i] if loc is not None else parse_id(i) for i in ids]


def recall_at_k(q: Question, rec: RunRecord, k: int, loc=None) -> float:
    return recall(q.gold, _spans([r[0] for r in rec.ranked[:k]], loc))


def recall_at_budget(q: Question, rec: RunRecord, loc=None) -> float:
    """Recall@4k: scored on the packed context, i.e. what the LLM actually sees."""
    return recall(q.gold, _spans(rec.packed, loc))


def reciprocal_rank(q: Question, rec: RunRecord, max_k: int = 50, loc=None) -> float:
    """1/r for the smallest k whose top-k union hits some gold span; 0 if none in the top max_k."""
    spans = _spans([r[0] for r in rec.ranked[:max_k]], loc)
    for k in range(1, len(spans) + 1):
        if any(hit(g, spans[:k]) for g in q.gold):
            return 1.0 / k
    return 0.0


def mrr(qs: list[Question], recs: Mapping[str, RunRecord], max_k: int = 50, loc=None) -> float:
    return sum(reciprocal_rank(q, recs[q.qid], max_k, loc) for q in qs) / len(qs)
