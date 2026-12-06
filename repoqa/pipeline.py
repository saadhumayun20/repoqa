"""retrieve -> rerank (optional) -> graph expand (optional, AST only) -> pack into the token budget.

Config names list the stages that are on: "window+bm25", "ast+hybrid+rr+graph".
Chunks and embeddings are cached under artifacts/, keyed by a hash of the chunker code,
so a change to a chunker never silently reuses stale chunks.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from . import chunk_ast, chunk_window, dense
from .bm25 import BM25
from .hybrid import rrf
from .repos import ROOT
from .schema import Chunk, Question, RunRecord, read_jsonl, write_jsonl
from .tokens import chunk_body

ART = ROOT / "artifacts"
BUDGET = 4000
N_CAND = 50
CHUNKERS = {"window": chunk_window, "ast": chunk_ast}
RETRIEVERS = ("bm25", "dense", "hybrid")


# ---- configs ---------------------------------------------------------------

@dataclass(frozen=True)
class Config:
    chunker: str
    retriever: str
    rr: bool = False
    graph: bool = False

    @classmethod
    def parse(cls, name: str) -> "Config":
        chunker, retriever, *flags = name.split("+")
        if chunker not in CHUNKERS or retriever not in RETRIEVERS or not set(flags) <= {"rr", "graph"}:
            raise ValueError(f"bad config {name!r}")
        cfg = cls(chunker, retriever, "rr" in flags, "graph" in flags)
        if cfg.graph and chunker != "ast":
            raise ValueError("graph expansion needs AST chunks")
        return cfg

    @property
    def name(self) -> str:
        return "+".join([self.chunker, self.retriever] + ["rr"] * self.rr + ["graph"] * self.graph)


def all_configs() -> list[Config]:
    out = []
    for chunker in CHUNKERS:
        for ret in RETRIEVERS:
            for rr in (False, True):
                for graph in ((False, True) if chunker == "ast" else (False,)):
                    out.append(Config(chunker, ret, rr, graph))
    return out


# ---- index -----------------------------------------------------------------

def _code_tag(chunker: str) -> str:
    files = [Path(CHUNKERS[chunker].__file__), ROOT / "repoqa" / "tokens.py", ROOT / "repoqa" / "chunk_window.py"]
    return hashlib.sha1(b"".join(f.read_bytes() for f in files)).hexdigest()[:8]


def load_chunks(repo: str, chunker: str) -> list[Chunk]:
    path = ART / "chunks" / f"{repo}.{chunker}.{_code_tag(chunker)}.jsonl"
    if path.exists():
        return read_jsonl(path, Chunk)
    chunks = CHUNKERS[chunker].chunk_repo(repo)
    write_jsonl(path, chunks)
    return chunks


class Index:
    def __init__(self, repo: str, chunker: str):
        self.repo, self.chunker = repo, chunker
        self.chunks = load_chunks(repo, chunker)
        self.ids = [c.id for c in self.chunks]
        self.by_id = {c.id: c for c in self.chunks}
        self.texts = {c.id: chunk_body(c.header, c.text) for c in self.chunks}
        self.bm25 = BM25.from_chunks(self.chunks)

    @cached_property
    def emb(self) -> np.ndarray:
        base = ART / "emb" / f"{self.repo}.{self.chunker}.{_code_tag(self.chunker)}"
        npy, ids_file = base.with_suffix(".npy"), base.with_suffix(".ids.json")
        if npy.exists() and json.loads(ids_file.read_text()) == self.ids:
            return np.load(npy)
        v = dense.embed([self.texts[i] for i in self.ids], progress=True)
        npy.parent.mkdir(parents=True, exist_ok=True)
        np.save(npy, v)
        ids_file.write_text(json.dumps(self.ids))
        return v

    def dense_search(self, query: str, k: int) -> list[tuple[str, float]]:
        return [(self.ids[i], s) for i, s in dense.top_k(self.emb, query_vec(query), k)]

    @cached_property
    def expander(self):
        """Manit's graph expansion. Contract: expand(ranked, qtype) -> ranked, where ranked is
        [(chunk id, score, "retrieved" | "graph")], best first."""
        from .expand import make_expander
        return make_expander(self.repo, self.chunks)


_QCACHE = ART / "emb" / "queries.json"
_qvecs: dict[str, list[float]] | None = None


def query_vec(text: str) -> np.ndarray:
    global _qvecs
    if _qvecs is None:
        _qvecs = json.loads(_QCACHE.read_text()) if _QCACHE.exists() else {}
    if text not in _qvecs:
        _qvecs[text] = dense.embed([text])[0].tolist()
        _QCACHE.parent.mkdir(parents=True, exist_ok=True)
        _QCACHE.write_text(json.dumps(_qvecs))
    return np.asarray(_qvecs[text], dtype=np.float32)


# ---- stages ----------------------------------------------------------------

def candidates(q: Question, cfg: Config, idx: Index, n: int = N_CAND) -> list[tuple[str, float]]:
    if cfg.retriever == "bm25":
        return idx.bm25.search(q.question, n)
    if cfg.retriever == "dense":
        return idx.dense_search(q.question, n)
    return rrf(idx.bm25.search(q.question, 100), idx.dense_search(q.question, 100))[:n]


def pack(ranked: list[tuple[str, float, str]], n_tokens: dict[str, int],
         budget: int = BUDGET) -> tuple[list[str], int]:
    """Walk the ranked list; add each chunk that fits in what is left of the budget, skip the rest."""
    packed, used = [], 0
    for cid, _, _ in ranked:
        if used + n_tokens[cid] <= budget:
            packed.append(cid)
            used += n_tokens[cid]
    return packed, used


def run(q: Question, cfg: Config, idx: Index, rr_cache=None, budget: int = BUDGET) -> RunRecord:
    t0 = time.perf_counter()
    ranked = [(cid, s, "retrieved") for cid, s in candidates(q, cfg, idx)]
    if cfg.rr:
        s = rr_cache.scores(q.qid, q.question, [r[0] for r in ranked], idx.texts)
        ranked = sorted(((cid, s[cid], src) for cid, _, src in ranked), key=lambda r: -r[1])
    if cfg.graph:
        ranked = idx.expander(ranked, q.type)
    packed, used = pack(ranked, {c: idx.by_id[c].n_tokens for c, _, _ in ranked}, budget)
    return RunRecord(config=cfg.name, qid=q.qid, ranked=ranked, packed=packed,
                     packed_tokens=used, seconds=time.perf_counter() - t0)
