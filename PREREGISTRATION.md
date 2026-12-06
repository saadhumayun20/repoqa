# Pre-registration

Written and frozen on Sun Dec 6, 2026 (git tag `test-frozen`), **before any retrieval run on the test questions**.
After this tag, the question files change only to fix typos. Everything below is fixed in advance; there is no dev set and no tuning.

## Questions

40 test questions in `data/questions/{flask,django}.jsonl`, written by reading library code (tests are not indexed).

| Repo | Author | cross_file | explain | locate | with identifiers |
| --- | --- | --- | --- | --- | --- |
| Flask `85c5d93` | Saad | 8 | 6 | 6 | 8 |
| Django `14fc2e9` | Manit | 8 | 6 | 6 | 7 |

Gold spans are whole functions or the relevant part of one; locate has 1 span, explain 1–2, cross_file 2–4 in at least 2 files.
Every gold span can be covered ≥50% by a single chunk under both chunkers (checked before freezing).

## Systems

- **Window:** 512-token windows of whole lines, ~64 tokens of overlap (`repoqa/chunk_window.py`).
- **AST:** tree-sitter, after cAST (`repoqa/chunk_ast.py`). A function, method or class that fits in 512 tokens is one chunk (so a small class keeps its methods); larger units are split at statement boundaries, with later parts repeating the signature; code between definitions is merged into module chunks.
- Token counts come from the embedding model's tokenizer, without special tokens. The embedder's `max_seq_length` is 514 so a 512-token chunk plus [CLS]/[SEP] is not truncated (Jina v2 uses ALiBi and handles longer inputs).
- **BM25** (own code, code-aware tokenizer), **dense** (`jinaai/jina-embeddings-v2-base-code`, exact cosine search), **hybrid** (RRF over the top 100 of each).
- **Reranker** (`rr`): `BAAI/bge-reranker-base` cross-encoder on the top 50.
- **Graph** (`graph`, AST only): exact call edges; one-hop expansion from the top 5 chunks; explain → callees, cross_file → callers, locate → both; neighbour score $\alpha\, w_e\, \tilde s_{\text{parent}}$ with min-max-rescaled scores. A method inside a whole-class chunk maps to that class chunk.
- **Packing:** walk the ranked list and add each chunk that fits in the remaining 4,000 tokens.

**Config grid (18).** Window × {bm25, dense, hybrid} × rr {off, on} = 6; AST × {bm25, dense, hybrid} × rr {off, on} × graph {off, on} = 12.

## Fixed parameters

Budget 4,000 tokens · coverage threshold 0.5 · 50 candidates · BM25 $k_1=1.2$, $b=0.75$ · RRF $k=60$ · $\alpha=0.5$ · $k_e=5$ · bootstrap 10,000 resamples, seed 0.

## Metrics

A gold span is hit when the union of the chunks covers ≥50% of its lines (same path only).
Primary metric: **Recall@4k**, the share of gold spans hit by the packed context. Also reported: Recall@{5,10,20}, MRR.

## Pre-registered comparisons (primary metric Recall@4k)

| | Question | Compare | Questions |
| --- | --- | --- | --- |
| P1 | (a) AST chunks | `ast+hybrid` vs `window+hybrid` | all 40 |
| P2 | (b) graph expansion | `ast+hybrid+graph` vs `ast+hybrid` | 16 cross_file |
| P3 | (c) reranker | `ast+hybrid+rr` vs `ast+hybrid` | all 40 |

- Paired bootstrap over questions, resampled with replacement within each repo; 95% CI from the 2.5th–97.5th percentiles of the mean difference; two-sided p = twice the smaller tail around 0.
- Holm correction across P1–P3 at family-wise α = 0.05.
- Everything else (other configs; breakdowns by type, `has_identifier`, repo; budget 1k–8k; varying α; how often graph-added chunks hold gold) is **exploratory**: means with CIs, no p-values.

## Answers

`claude-haiku-5-5`, no sampling parameters (the model does not accept them); each answer generated once and cached.
Setups, all 40 questions: closed-book, `window+hybrid`, `ast+hybrid+graph` (120 answers).
Hand grading on key points: 2 = all key points and nothing wrong, 1 = some or one minor error, 0 = wrong or missing.
Both graders score the same 30 answers, shuffled with the setup hidden; we report quadratic-weighted kappa, resolve disagreements, then split the rest.
Also reported per setup: grounded rate (every citation inside the packed context) and on-target rate (some citation overlaps a gold span).
