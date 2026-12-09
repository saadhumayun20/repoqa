"""Streamlit demo: ask a question about Flask or Django and see what each retrieval setup packs.

  streamlit run app/demo.py

Pick a chunker, retriever, reranker and graph expansion in the sidebar. The packed context is
listed in rank order; chunks added by graph expansion are marked, and for the frozen test
questions so are the chunks that hit a gold span. With ANTHROPIC_API_KEY set (environment or
.env), the packed context can be sent to the LLM for a cited answer.
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from repoqa import answer, metrics  # noqa: E402
from repoqa.pipeline import ART, BUDGET, Config, Index, run  # noqa: E402
from repoqa.repos import REPOS  # noqa: E402
from repoqa.rerank import RerankCache  # noqa: E402
from repoqa.schema import Question, read_jsonl  # noqa: E402

QTYPES = ["explain", "cross_file", "locate"]
DIRECTION = {"explain": "callees", "cross_file": "callers", "locate": "callers and callees"}


# ---- cached resources ------------------------------------------------------

@st.cache_resource(show_spinner="Loading chunks and BM25 index...")
def get_index(repo: str, chunker: str) -> Index:
    return Index(repo, chunker)


@st.cache_resource
def get_rerank(repo: str, chunker: str) -> RerankCache:
    return RerankCache(ART / "rerank" / f"{repo}.{chunker}.json")


@st.cache_data
def test_questions(repo: str) -> list[Question]:
    return read_jsonl(ROOT / "data" / "questions" / f"{repo}.jsonl", Question)


def api_key() -> str | None:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    return os.environ.get("ANTHROPIC_API_KEY")


def guess_type(text: str) -> str:
    """Keyword guess at the question type; the user can override it."""
    t = text.lower().strip()
    if t.startswith("where") or "which file" in t:
        return "locate"
    if any(w in t for w in ("end up", "reach", "get turned", "get populated", "get run",
                            "how does a request", "how is", "flow", "at the end")):
        return "cross_file"
    return "explain"


def run_config(q: Question, cfg: Config, budget: int):
    idx = get_index(q.repo, cfg.chunker)
    rr = get_rerank(q.repo, cfg.chunker) if cfg.rr else None
    if cfg.graph:
        with st.spinner("Building the call graph..."):
            idx.expander                                    # built once per index
    spin = "Retrieving" + (" (embedding the question)" if cfg.retriever != "bm25" else "") + "..."
    with st.spinner(spin):
        rec = run(q, cfg, idx, rr, budget)
    if rr is not None:
        rr.save()
    return idx, rec


# ---- rendering -------------------------------------------------------------

def gold_hits(q: Question, idx: Index, ids: list[str]) -> dict[str, list]:
    """chunk id -> gold spans it overlaps (empty for own questions)."""
    out = {}
    for cid in ids:
        c = idx.by_id[cid]
        out[cid] = [g for g in q.gold if g[0] == c.path and c.start <= g[2] and c.end >= g[1]]
    return out


def show_summary(q: Question, idx: Index, rec, budget: int):
    src = {cid: s for cid, _, s in rec.ranked}
    n_graph = sum(src[c] == "graph" for c in rec.packed)
    cols = st.columns(4)
    cols[0].metric("Packed chunks", len(rec.packed))
    cols[1].metric("Tokens used", f"{rec.packed_tokens:,} / {budget:,}")
    cols[2].metric("Added by graph", n_graph)
    if q.gold:
        spans = [metrics.parse_id(c) for c in rec.packed]
        hit = [metrics.hit(g, spans) for g in q.gold]
        cols[3].metric("Gold spans hit", f"{sum(hit)} / {len(hit)}")
    else:
        cols[3].metric("Time", f"{rec.seconds:.2f}s")


def show_chunks(q: Question, idx: Index, rec, limit: int | None = None):
    src = {cid: (s, tag) for cid, s, tag in rec.ranked}
    rank = {cid: i for i, (cid, _, _) in enumerate(rec.ranked, 1)}
    hits = gold_hits(q, idx, rec.packed)
    for cid in rec.packed[:limit]:
        c = idx.by_id[cid]
        score, tag = src[cid]
        badges = [":violet-badge[graph]" if tag == "graph" else ":blue-badge[retrieved]"]
        if hits[cid]:
            badges.append(":green-badge[gold]")
        name = c.symbol or c.kind
        label = (f"#{rank[cid]} `{c.path}:{c.start}-{c.end}` · {name} · "
                 f"score {score:.3f} · {c.n_tokens} tok")
        with st.expander(" ".join(badges) + " " + label, expanded=False):
            st.code(c.text, language="python", line_numbers=False)


def show_answer(q: Question, idx: Index, rec, key: str):
    if not api_key():
        st.info("Add ANTHROPIC_API_KEY to .env to generate a cited answer from this context.")
        return
    if st.button("Generate answer from this context", key=f"btn-{key}"):
        import anthropic
        chunks = [idx.by_id[c] for c in rec.packed]
        system, user = answer.build_prompt(q.repo, REPOS[q.repo]["commit"][:7], chunks, q.question)
        with st.spinner(f"Asking {answer.MODEL}..."):
            st.session_state[key] = answer.ask(anthropic.Anthropic(), system, user)
    res = st.session_state.get(key)
    if not res:
        return
    st.markdown(res["text"])
    cites = answer.citations(res["text"])
    packed_spans = [metrics.parse_id(c) for c in rec.packed]
    in_ctx = answer.grounded(cites, packed_spans)
    line = f"{len(cites)} citations · " + ("all inside the packed context" if in_ctx
                                           else "some cite lines outside the packed context")
    if q.gold:
        line += " · " + ("cites a gold span" if answer.on_target(cites, q.gold) else "no gold span cited")
    st.caption(line)


# ---- page ------------------------------------------------------------------

st.set_page_config(page_title="RepoQA", layout="wide")
st.title("RepoQA: structure-aware retrieval over a repository")
st.caption("AST chunks, BM25 / dense / hybrid retrieval, cross-encoder reranking and "
           "one-hop call-graph expansion, packed into a fixed token budget.")

with st.sidebar:
    st.header("Setup")
    repo = st.selectbox("Repository", list(REPOS), format_func=lambda r: f"{r} @ {REPOS[r]['commit'][:7]}")
    chunker = st.radio("Chunker", ["ast", "window"], horizontal=True,
                       help="AST: one chunk per function, method or class. Window: 512-token windows.")
    retriever = st.radio("Retriever", ["hybrid", "bm25", "dense"], horizontal=True)
    rr = st.toggle("Reranker (bge-reranker-base)", value=False)
    graph = st.toggle("Graph expansion", value=chunker == "ast", disabled=chunker != "ast",
                      help="Needs AST chunks: graph nodes are functions and methods.")
    graph = graph and chunker == "ast"
    budget = st.slider("Token budget", 1000, 8000, BUDGET, step=500)
    compare = st.toggle("Compare with window+hybrid", value=False,
                        help="Run the baseline from the pre-registration side by side.")

cfg = Config(chunker, retriever, rr, graph)

mode = st.radio("Question", ["Frozen test question", "Your own question"], horizontal=True)
if mode == "Frozen test question":
    qs = test_questions(repo)
    picked = st.selectbox("Test question", qs, format_func=lambda q: f"{q.qid} · {q.question}")
    qtype = picked.type
    q = picked
    st.caption(f"Type: **{qtype}** · gold spans: "
               + ", ".join(f"`{p}:{a}-{b}`" for p, a, b in q.gold))
else:
    text = st.text_input("Ask about the code", placeholder="How does a request reach the view function?")
    guessed = guess_type(text) if text else "explain"
    qtype = st.selectbox("Question type (decides graph direction)", QTYPES, index=QTYPES.index(guessed),
                         help="Guessed from the wording; change it if the guess is wrong.")
    qid = "demo-" + hashlib.sha1(text.encode()).hexdigest()[:10]
    q = Question(qid=qid, repo=repo, type=qtype, has_identifier=False, split="demo",
                 question=text, gold=[], key_points=[], author="demo")

if graph:
    st.caption(f"Graph expansion follows **{DIRECTION[qtype]}** for {qtype} questions.")

if st.button("Retrieve", type="primary", disabled=not q.question):
    st.session_state["last"] = (q, cfg, budget, compare)

if "last" in st.session_state:
    q, cfg, budget, compare = st.session_state["last"]
    key = f"ans|{cfg.name}|{q.qid}|{budget}"
    if compare and cfg.name != "window+hybrid":
        left, right = st.columns(2)
        with left:
            st.subheader(cfg.name)
            idx, rec = run_config(q, cfg, budget)
            show_summary(q, idx, rec, budget)
            show_chunks(q, idx, rec)
        with right:
            base = Config("window", "hybrid")
            st.subheader(base.name)
            bidx, brec = run_config(q, base, budget)
            show_summary(q, bidx, brec, budget)
            show_chunks(q, bidx, brec)
        show_answer(q, idx, rec, key)
    else:
        st.subheader(cfg.name)
        idx, rec = run_config(q, cfg, budget)
        show_summary(q, idx, rec, budget)
        show_answer(q, idx, rec, key)
        show_chunks(q, idx, rec)
