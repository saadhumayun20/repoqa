"""Dense retrieval: jina-embeddings-v2-base-code, normalized vectors, exact search with numpy."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

MODEL = "jinaai/jina-embeddings-v2-base-code"
MAX_SEQ = 514    # 512 chunk tokens + [CLS]/[SEP]; Jina v2 uses ALiBi, so this is safe


@lru_cache(maxsize=1)
def model():
    import torch
    from sentence_transformers import SentenceTransformer
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    m = SentenceTransformer(MODEL, trust_remote_code=True, device=device)
    m.max_seq_length = MAX_SEQ
    return m


def embed(texts: list[str], batch_size: int = 16, progress: bool = False) -> np.ndarray:
    v = model().encode(texts, batch_size=batch_size, normalize_embeddings=True,
                       convert_to_numpy=True, show_progress_bar=progress)
    return v.astype(np.float32)


def top_k(matrix: np.ndarray, qv: np.ndarray, k: int) -> list[tuple[int, float]]:
    """Exact cosine search: one matrix-vector product, then argpartition. Rows and qv are unit vectors."""
    s = matrix @ qv
    k = min(k, len(s))
    top = np.argpartition(-s, k - 1)[:k] if k < len(s) else np.arange(len(s))
    top = sorted(top, key=lambda i: (-s[i], i))
    return [(int(i), float(s[i])) for i in top]
