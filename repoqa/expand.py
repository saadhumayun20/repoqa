"""One-hop call-graph expansion over ranked AST chunks.

Contract used by pipeline.Index:
  make_expander(repo, chunks) -> expand
  expand(ranked, qtype) -> ranked

ranked is [(chunk_id, score, "retrieved"|"graph")], best first.
"""
from __future__ import annotations

from collections import defaultdict

from .graph import build_from_chunks, counts
from .schema import Chunk

ALPHA = 0.5
K_E = 5

# explain follows callees (what it uses); cross_file follows callers (what leads to it).
DIRECTION = {
    "explain": ("callees",),
    "cross_file": ("callers",),
    "locate": ("callees", "callers"),
}


def make_expander(repo: str, chunks: list[Chunk]):
    """Build the graph once; return expand(ranked, qtype)."""
    table, edges = build_from_chunks(repo, chunks)
    return make_expander_from(table, edges, chunks)


def make_expander_from(table, edges, chunks: list[Chunk]):
    """Same contract as make_expander, from an already-built table and edge list (for tests)."""
    by_id = {c.id: c for c in chunks}

    callees: dict[str, list[tuple[str, float]]] = defaultdict(list)   # src -> [(dst, w)]
    callers: dict[str, list[tuple[str, float]]] = defaultdict(list)   # dst -> [(src, w)]
    for e in edges:
        callees[e.src].append((e.dst, e.weight))
        callers[e.dst].append((e.src, e.weight))

    # symbol -> chunk ids that hold it (own parts, or the enclosing class chunk)
    sym_chunks = {name: list(sym.chunks) for name, sym in table.symbols.items()}

    def seed_symbols(chunk: Chunk) -> list[str]:
        """Symbols whose edges fire for this chunk. A whole-class chunk includes its methods."""
        if not chunk.symbol or chunk.symbol not in table.symbols:
            return []
        out = [chunk.symbol]
        if table.symbols[chunk.symbol].kind == "class":
            prefix = chunk.symbol + "."
            for name, sym in table.symbols.items():
                if name.startswith(prefix) and chunk.start <= sym.start and sym.end <= chunk.end:
                    out.append(name)
        return out

    def expand(ranked: list[tuple[str, float, str]], qtype: str) -> list[tuple[str, float, str]]:
        if not ranked:
            return []
        dirs = DIRECTION.get(qtype, ("callees", "callers"))
        scores = [s for _, s, _ in ranked]
        lo, hi = min(scores), max(scores)
        if hi == lo:
            rescaled = {cid: 1.0 for cid, _, _ in ranked}   # one seed / flat list
        else:
            rescaled = {cid: (s - lo) / (hi - lo) for cid, s, _ in ranked}

        best: dict[str, tuple[float, str]] = {cid: (rescaled[cid], src) for cid, s, src in ranked}

        seeds = [(cid, rescaled[cid]) for cid, _, _ in ranked
                 if by_id.get(cid) is not None and by_id[cid].symbol][:K_E]
        for cid, parent in seeds:
            neigh: list[tuple[str, float]] = []
            for symbol in seed_symbols(by_id[cid]):
                if "callees" in dirs:
                    neigh.extend(callees.get(symbol, []))
                if "callers" in dirs:
                    neigh.extend(callers.get(symbol, []))
            for dst, w in neigh:
                score = ALPHA * w * parent
                for nid in sym_chunks.get(dst, []):
                    if nid not in by_id:
                        continue
                    prev = best.get(nid)
                    if prev is None:
                        best[nid] = (score, "graph")
                    elif score > prev[0]:
                        # Keep the retrieved tag if it was already retrieved.
                        best[nid] = (score, prev[1])

        return sorted(((cid, s, src) for cid, (s, src) in best.items()),
                      key=lambda r: -r[1])

    expand.edges = edges
    expand.table = table
    expand.counts = counts(edges)
    return expand
