"""Cross-encoder reranking with BAAI/bge-reranker-base, scores cached by (qid, chunk id).

sentence-transformers applies a sigmoid to this one-logit model, so scores are in (0, 1);
the order is the same as for raw logits.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

MODEL = "BAAI/bge-reranker-base"


@lru_cache(maxsize=1)
def model():
    import torch
    from sentence_transformers import CrossEncoder
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    return CrossEncoder(MODEL, max_length=512, device=device)


class RerankCache:
    def __init__(self, path: Path):
        self.path = path
        self.data: dict[str, float] = json.loads(path.read_text()) if path.exists() else {}
        self.dirty = False

    def scores(self, qid: str, question: str, ids: list[str], texts: dict[str, str]) -> dict[str, float]:
        keys = {cid: f"{qid}|{cid}" for cid in ids}
        todo = [cid for cid in ids if keys[cid] not in self.data]
        if todo:
            s = model().predict([(question, texts[cid]) for cid in todo], batch_size=16)
            for cid, v in zip(todo, s):
                self.data[keys[cid]] = float(v)
            self.dirty = True
        return {cid: self.data[keys[cid]] for cid in ids}

    def save(self):
        if self.dirty:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data))
            self.dirty = False
