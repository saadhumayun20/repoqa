# Repo QA: structure-aware retrieval for question answering over GitHub repositories

COMP 3106 (Introduction to AI), Carleton University, Fall 2026. Saad Humayun and Manit Singh.

An LLM can't read a whole repository, so a retriever picks about 4,000 tokens of code for it, and it answers from those with `[path:start-end]` citations.
We study **how to cut the code into chunks and how to find the right ones**, on two pinned Python repositories (Flask and Django), with 40 hand-written questions that have line-level gold answers.

Research questions, all measured as **Recall@4k** (the share of gold code inside the 4,000-token context the LLM sees):

- **(a)** Do AST chunks (one function, method or class each) beat fixed 512-token windows?
- **(b)** Does one-hop call-graph expansion help on cross-file questions?
- **(c)** Does a cross-encoder reranker help?

The three tests were fixed in [PREREGISTRATION.md](PREREGISTRATION.md) (git tag `test-frozen`) before any test run.

## Results

Full tables: [results/retrieval.md](results/retrieval.md), [results/explore.md](results/explore.md), [results/grading.md](results/grading.md).

| Pre-registered test (Recall@4k) | Difference | 95% CI | p | Significant after Holm |
| --- | --- | --- | --- | --- |
| P1 `ast+hybrid` vs `window+hybrid` (40 questions) | +0.054 | [−0.050, +0.160] | 0.33 | no |
| P2 `ast+hybrid+graph` vs `ast+hybrid` (16 cross-file) | +0.000 | [−0.047, +0.047] | 1.00 | no |
| P3 `ast+hybrid+rr` vs `ast+hybrid` (40 questions) | −0.029 | [−0.098, +0.031] | 0.41 | no |

- **Best config overall:** `ast+dense+graph`, with Recall@4k 0.871. This was found during exploration, not pre-registered.
- **Chunking:** AST chunks beat windows at every budget from 1k to 8k tokens.
- **Graph:** it mostly works by boosting chunks that retrieval already found. Newly added neighbours rarely hold gold code.

LLM answers (`claude-haiku-5-5`) were graded blind by both authors, 0–2 against the key points. Agreement on the 30 shared answers: quadratic-weighted kappa 0.60.

| Context given to the LLM | Mean score | Share scoring 2 |
| --- | --- | --- |
| none (closed-book) | 1.40 | 42% |
| `window+hybrid` | 1.55 | 60% |
| `ast+hybrid+graph` | 1.68 | 70% |

## How it works

```
pinned repo ─> chunker ─────> index ─────────────> retrieve ────────> rerank? ─> graph? ─> pack 4k ─> LLM answer
               window | AST   BM25 + embeddings    bm25|dense|hybrid  bge        1 hop     greedy     with citations
```

| Stage | Module | What it does |
| --- | --- | --- |
| Window chunks | `repoqa/chunk_window.py` | 512-token windows of whole lines, about 64 tokens of overlap |
| AST chunks | `repoqa/chunk_ast.py` | tree-sitter parse; one chunk per function, method or class up to 512 tokens; larger units split at statement boundaries |
| BM25 | `repoqa/bm25.py` | Our own implementation (k1 = 1.2, b = 0.75). Its tokenizer also splits `snake_case` and `camelCase` names into their parts. |
| Dense | `repoqa/dense.py` | `jinaai/jina-embeddings-v2-base-code`, exact cosine search in numpy |
| Hybrid | `repoqa/hybrid.py` | Reciprocal rank fusion (k = 60) over the BM25 and dense top 100 |
| Reranker | `repoqa/rerank.py` | `BAAI/bge-reranker-base` cross-encoder on the top 50; scores cached |
| Graph | `repoqa/symbols.py`, `repoqa/graph.py`, `repoqa/expand.py` | Exact call edges only (`self.m()`, same-module names, imports). One hop from the top 5 chunks, in a direction set by the question type. |
| Pipeline | `repoqa/pipeline.py` | The 18 configs (e.g. `ast+hybrid+rr+graph`), caching, packing into the token budget |
| Metrics, stats | `repoqa/metrics.py`, `repoqa/stats.py` | Recall@k, Recall@budget, MRR; paired bootstrap within repo, Holm, weighted kappa |
| Answers | `repoqa/answer.py` | Prompt, one cached answer per question, citation checks (grounded, on target) |

All token counts use the embedding model's tokenizer (`repoqa/tokens.py`).

## Setup

You need Python 3.13. It was tested on an Apple M1 Pro (MPS); CPU also works but is slower.

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
scripts/fetch_repos.sh                 # clones Flask and Django into data/repos/ at the pinned commits
python scripts/sanity_check.py         # downloads the embedding and reranker models (about 2 GB) and checks they run
```

**Version pin:** `transformers` must stay at 4.51.x, because the jina embedding model's remote code breaks on newer versions.

| Repo | Commit | Indexed |
| --- | --- | --- |
| Flask | `85c5d93cbd049c4bd0679c36fd1ddcae8c37b642` | `src/flask/` |
| Django | `14fc2e97036fc9d7acb55ada4f16f1aa3bdc5ec7` | `django/` |

**LLM answers** need an Anthropic API key. Put it in `.env` in the repo root, which is gitignored:

```
ANTHROPIC_API_KEY=sk-ant-...
```

## Usage

```bash
python scripts/index.py                    # chunk and embed both repos (about 8 min on an M1 Pro; cached in artifacts/)
python scripts/evaluate.py                 # all 18 configs and P1–P3 -> artifacts/tables/retrieval.<commit>.md
python scripts/evaluate.py --budget 2000   # same, at another token budget
python scripts/explore.py                  # subgroups, budget sweep, α sweep, graph contribution
python scripts/answer.py --runs artifacts/runs/<commit> --dry-run   # cost estimate
python scripts/answer.py --runs artifacts/runs/<commit>             # 120 answers, generated once and cached
python scripts/grading.py make             # blind grading sheets (HTML to read, CSV to score)
python scripts/grading.py report           # kappa and scores per setup
python scripts/edge_precision.py make      # sample 50 call edges for hand labelling; `report` once labelled
python scripts/check_questions.py data/questions/flask.jsonl         # validate a question file
```

### Demo

```bash
HF_HUB_OFFLINE=1 streamlit run app/demo.py
```

The demo opens at http://localhost:8501:

- Choose a repository, chunker, retriever, reranker, graph expansion and token budget.
- Ask a test question or your own.
- See the packed chunks with badges for retrieved, graph-added and gold chunks.
- Compare the current setup with `window+hybrid` side by side.
- Optionally generate a cited answer (needs the API key).

The demo calls the same `run()` as the evaluation. Everything except answer generation works offline once the models are downloaded.

## Tests

```bash
pytest          # 58 tests
```

## Repository layout

```
repoqa/            library: chunkers, retrieval, graph, pipeline, metrics, stats, answers
scripts/           index, evaluate, explore, answer, grading, edge precision, question checker
app/demo.py        Streamlit demo
data/questions/    40 test questions (20 Flask, 20 Django) with gold spans and key points
tests/             unit tests
results/           final tables, hand grades and the 120 answers (see results/README.md)
PREREGISTRATION.md the fixed design and the three planned comparisons
artifacts/         caches and run outputs (gitignored)
data/repos/        the cloned repositories (gitignored)
```

## Deviation from the pre-registration

The first full run (commit `3a947c0`) put graph neighbours on min-max-rescaled scores, but left retrieved chunks on their raw scores. The pre-registration specifies rescaled scores for both. Because of this, the graph had no effect with BM25 or dense, and with hybrid it pushed the top chunks down (P2 = −0.036).

Commit `d74c10e` rescales both before expansion, as pre-registered. All reported results use the fixed code.
