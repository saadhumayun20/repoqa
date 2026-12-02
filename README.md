# Repo QA: structure-aware retrieval for question answering over GitHub repositories

COMP 3106 (Introduction to AI), Carleton University, Fall 2026. Saad Humayun and Manit Singh.

Indexes a pinned repository (Flask, Django) and answers questions about it with `[path:start-end]` citations.
It compares fixed 512-token windows with AST chunks, BM25, dense and hybrid retrieval, a cross-encoder reranker, and one-hop call-graph expansion.

## Setup

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Clones go in `data/repos/` (gitignored), at the pinned commits:

| Repo | Commit |
| --- | --- |
| Flask | `85c5d93cbd049c4bd0679c36fd1ddcae8c37b642` |
| Django | `14fc2e97036fc9d7acb55ada4f16f1aa3bdc5ec7` |

## Tests

```bash
pytest
```
