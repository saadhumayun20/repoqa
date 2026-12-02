"""Pinned repositories and which source files get indexed."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO_DIR = ROOT / "data" / "repos"

REPOS = {
    "flask": {"url": "https://github.com/pallets/flask.git",
              "commit": "85c5d93cbd049c4bd0679c36fd1ddcae8c37b642",
              "src": "src/flask"},
    "django": {"url": "https://github.com/django/django.git",
               "commit": "14fc2e97036fc9d7acb55ada4f16f1aa3bdc5ec7",
               "src": "django"},
}


def repo_root(repo: str) -> Path:
    return REPO_DIR / repo


def source_files(repo: str) -> list[str]:
    """Repo-relative, forward-slash paths of the indexed .py files, sorted."""
    root = repo_root(repo)
    src = root / REPOS[repo]["src"]
    return sorted(p.relative_to(root).as_posix() for p in src.rglob("*.py"))


def read_lines(repo: str, path: str) -> list[str]:
    """The file's lines, each keeping its trailing newline."""
    return (repo_root(repo) / path).read_text(encoding="utf-8").splitlines(keepends=True)
