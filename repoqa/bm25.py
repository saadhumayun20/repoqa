"""BM25 with a code-aware tokenizer (our own implementation; k1=1.2, b=0.75).

score(q, d) = sum_{t in q} ln(1 + (N - n_t + 0.5) / (n_t + 0.5))
              * f(t,d) (k1+1) / (f(t,d) + k1 (1 - b + b |d| / avgdl))

Query terms are a set: a word repeated in the question counts once.
"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

from .schema import Chunk
from .tokens import chunk_body

K1, B = 1.2, 0.75

_WORD = re.compile(r"[A-Za-z0-9_]+")
_CAMEL = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")


def tokenize(text: str) -> list[str]:
    """'full_dispatch_request' -> full_dispatch_request, full, dispatch, request
       'HTTPServer'            -> httpserver, http, server"""
    out = []
    for word in _WORD.findall(text):
        parts = [p.lower() for piece in word.split("_") for p in _CAMEL.findall(piece)]
        whole = word.strip("_").lower()
        if whole and parts != [whole]:
            out.append(whole)
        out.extend(parts)
    return out


class BM25:
    def __init__(self, docs: list[list[str]], ids: list[str], k1: float = K1, b: float = B):
        self.ids, self.k1, self.b = ids, k1, b
        self.N = len(docs)
        self.dl = np.array([len(d) for d in docs], dtype=np.float64)
        self.avgdl = self.dl.mean() if self.N else 0.0
        post: dict[str, tuple[list[int], list[int]]] = {}
        for i, d in enumerate(docs):
            for t, f in Counter(d).items():
                p = post.setdefault(t, ([], []))
                p[0].append(i)
                p[1].append(f)
        self.post = {t: (np.array(ix), np.array(tf, dtype=np.float64)) for t, (ix, tf) in post.items()}

    @classmethod
    def from_chunks(cls, chunks: list[Chunk], **kw) -> "BM25":
        return cls([tokenize(chunk_body(c.header, c.text)) for c in chunks], [c.id for c in chunks], **kw)

    def idf(self, t: str) -> float:
        n = len(self.post[t][0]) if t in self.post else 0
        return math.log(1 + (self.N - n + 0.5) / (n + 0.5))

    def scores(self, query_tokens: list[str]) -> np.ndarray:
        s = np.zeros(self.N)
        norm = self.k1 * (1 - self.b + self.b * self.dl / self.avgdl)
        for t in set(query_tokens):
            if t not in self.post:
                continue
            ix, tf = self.post[t]
            s[ix] += self.idf(t) * tf * (self.k1 + 1) / (tf + norm[ix])
        return s

    def search(self, query: str, k: int = 50) -> list[tuple[str, float]]:
        """Top k (chunk id, score), best first; only chunks with score > 0."""
        s = self.scores(tokenize(query))
        k = min(k, self.N)
        top = np.argpartition(-s, k - 1)[:k] if k < self.N else np.arange(self.N)
        top = sorted(top, key=lambda i: (-s[i], i))           # ties: index order, deterministic
        return [(self.ids[i], float(s[i])) for i in top if s[i] > 0]
