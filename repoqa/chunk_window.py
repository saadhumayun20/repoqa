"""Fixed-size baseline: 512-token windows of whole lines with ~64 tokens of overlap."""
from __future__ import annotations

from typing import Callable

from . import tokens
from .repos import read_lines, source_files
from .schema import Chunk

MAX_TOKENS = 512
OVERLAP = 64


def window_chunks(repo: str, path: str, lines: list[str],
                  count: Callable[[str], int] = tokens.count,
                  max_tokens: int = MAX_TOKENS, overlap: int = OVERLAP) -> list[Chunk]:
    """Chunk one file. `lines` keep their newlines; `count` is injectable for tests."""
    header = f"# {path}"
    n = len(lines)
    hdr = count(header + "\n")
    lt = [count(l) for l in lines]            # per-line estimate, used to grow windows
    out: list[Chunk] = []

    def emit(start: int, end: int, text: str, part: int = 0) -> None:
        cid = Chunk.make_id(repo, path, start, end) + (f"#{part}" if part else "")
        out.append(Chunk(id=cid, repo=repo, path=path, start=start, end=end, kind="window",
                         symbol=None, part=part, header=header, text=text,
                         n_tokens=count(tokens.chunk_body(header, text))))

    i = 0                                     # 0-based index of the window's first line
    while i < n:
        if hdr + lt[i] > max_tokens:          # a single line too long for any window
            for p, piece in enumerate(_split_line(header, lines[i], count, max_tokens), 1):
                emit(i + 1, i + 1, piece, part=p)
            i += 1
            continue

        j, total = i, hdr                     # grow [i, j) while the estimate fits
        while j < n and total + lt[j] <= max_tokens:
            total += lt[j]
            j += 1
        # Token counts are not exactly additive across lines: shrink until the exact count fits.
        while j - 1 > i and count(tokens.chunk_body(header, "".join(lines[i:j]))) > max_tokens:
            j -= 1
        emit(i + 1, j, "".join(lines[i:j]))
        if j >= n:
            break
        if hdr + lt[j] > max_tokens:          # next line is oversized: no overlap into it
            i = j
            continue
        k, ov = j, 0                          # step back ~`overlap` tokens of whole lines
        while k - 1 > i and ov + lt[k - 1] <= overlap:
            k -= 1
            ov += lt[k]
        i = k
    return out


def _split_line(header: str, line: str, count, max_tokens: int) -> list[str]:
    """Cut one oversized line into the longest prefixes that fit (binary search on chars)."""
    pieces, rest = [], line
    while rest:
        lo, hi = 1, len(rest)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if count(tokens.chunk_body(header, rest[:mid])) <= max_tokens:
                lo = mid
            else:
                hi = mid - 1
        pieces.append(rest[:lo])
        rest = rest[lo:]
    return pieces


def chunk_repo(repo: str) -> list[Chunk]:
    out = []
    for path in source_files(repo):
        out.extend(window_chunks(repo, path, read_lines(repo, path)))
    return out
