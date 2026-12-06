"""Chunk and embed every repo with every chunker; everything is cached under artifacts/.

Usage: python scripts/index.py [repo ...]
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from repoqa.pipeline import CHUNKERS, Index  # noqa: E402
from repoqa.repos import REPOS  # noqa: E402

for repo in sys.argv[1:] or list(REPOS):
    for chunker in CHUNKERS:
        t = time.time()
        idx = Index(repo, chunker)
        n = len(idx.chunks)
        print(f"{repo}/{chunker}: {n} chunks ({time.time() - t:.0f}s); embedding...", flush=True)
        t = time.time()
        print(f"{repo}/{chunker}: embeddings {idx.emb.shape} ({time.time() - t:.0f}s)", flush=True)
