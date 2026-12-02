"""Data contracts shared by every component. Line numbers are 1-based and inclusive."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Chunk:
    id: str             # "flask:src/flask/app.py:904-920" (repo:path:start-end)
    repo: str
    path: str           # repo-relative, forward slashes
    start: int          # 1-based
    end: int            # inclusive
    kind: str           # "window" | "function" | "method" | "class" | "module"
    symbol: str | None  # "flask.app.Flask.full_dispatch_request"; None for windows/module code
    part: int           # 0, or 1, 2, ... when a long unit is split
    header: str         # "# src/flask/app.py\n# Flask.full_dispatch_request"
    text: str           # exactly lines start..end
    n_tokens: int       # header + text, counted by tokens.py

    @staticmethod
    def make_id(repo: str, path: str, start: int, end: int) -> str:
        return f"{repo}:{path}:{start}-{end}"


@dataclass
class Edge:             # caller -> callee, between symbols
    src: str
    dst: str
    how: str            # "same_module" | "import" | "self" | "name_match"
    weight: float       # 1.0, or 1/N for a name match


@dataclass
class Question:
    qid: str
    repo: str
    type: str           # "locate" | "explain" | "cross_file"
    has_identifier: bool
    split: str          # "test"
    question: str
    gold: list[tuple[str, int, int]]  # (path, start, end)
    key_points: list[str]
    author: str

    def __post_init__(self):
        self.gold = [tuple(g) for g in self.gold]  # JSON gives lists


@dataclass
class RunRecord:        # one per (config, question)
    config: str
    qid: str
    ranked: list[tuple[str, float, str]]  # (chunk id, score, "retrieved" | "graph")
    packed: list[str] = field(default_factory=list)
    packed_tokens: int = 0
    seconds: float = 0.0

    def __post_init__(self):
        self.ranked = [tuple(r) for r in self.ranked]


# ---- JSONL helpers -------------------------------------------------------

def write_jsonl(path: str | Path, items) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for it in items:
            f.write(json.dumps(asdict(it)) + "\n")


def read_jsonl(path: str | Path, cls):
    with Path(path).open() as f:
        return [cls(**json.loads(line)) for line in f if line.strip()]
