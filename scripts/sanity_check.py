"""Download both models and check they run. Usage: python scripts/sanity_check.py"""
import time

import numpy as np
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer

device = "mps" if torch.backends.mps.is_available() else "cpu"
print("device:", device)

t = time.time()
emb = SentenceTransformer("jinaai/jina-embeddings-v2-base-code", trust_remote_code=True, device=device)
emb.max_seq_length = 512
v = emb.encode(["def add(a, b): return a + b", "how do I add two numbers", "class HTTPServer: ..."],
               normalize_embeddings=True)
print("embeddings:", v.shape, f"load+encode {time.time() - t:.1f}s")
print("cos(add-code, add-question) =", round(float(v[0] @ v[1]), 3),
      " cos(add-question, server) =", round(float(v[1] @ v[2]), 3))

t = time.time()
docs = ["def f():\n" + "    x = compute(x)\n" * 60] * 64            # ~512-token chunks
emb.encode(docs, batch_size=16)
print(f"64 long chunks: {time.time() - t:.1f}s")

rr = CrossEncoder("BAAI/bge-reranker-base", max_length=512, device=device)
s = rr.predict([("how does flask dispatch a request", "def dispatch_request(self): ..."),
                ("how does flask dispatch a request", "def add(a, b): return a + b")])
print("rerank scores (relevant, irrelevant):", np.round(s, 3))
