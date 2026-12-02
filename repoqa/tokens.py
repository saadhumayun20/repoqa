"""The one token counter. Every token count in the project comes from here.

Uses the embedding model's own tokenizer, so "512 tokens" means the same thing
to the chunkers as it does to the embedder. Counts exclude the [CLS]/[SEP]
special tokens the model adds at encode time.
"""
from __future__ import annotations

from functools import lru_cache

MODEL = "jinaai/jina-embeddings-v2-base-code"


@lru_cache(maxsize=1)
def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL)


def count(text: str) -> int:
    return len(tokenizer()(text, add_special_tokens=False, verbose=False)["input_ids"])


def count_many(texts: list[str]) -> list[int]:
    if not texts:
        return []
    ids = tokenizer()(texts, add_special_tokens=False, verbose=False)["input_ids"]
    return [len(x) for x in ids]


def chunk_body(header: str, text: str) -> str:
    """The string that gets counted, embedded, BM25-indexed and reranked."""
    return f"{header}\n{text}"
