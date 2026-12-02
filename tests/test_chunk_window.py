import pytest

from repoqa.chunk_window import window_chunks
from repoqa.tokens import chunk_body


def words(text: str) -> int:
    """Toy token counter: whitespace-separated words. Deterministic and fast."""
    return len(text.split())


def make_lines(n: int, width: int = 5) -> list[str]:
    return [" ".join(f"w{i}_{k}" for k in range(width)) + "\n" for i in range(n)]


def check_invariants(chunks, lines, count, max_tokens):
    covered = set()
    for c in chunks:
        covered.update(range(c.start, c.end + 1))
        assert c.n_tokens <= max_tokens
        assert count(chunk_body(c.header, c.text)) == c.n_tokens
        if c.part == 0:
            assert c.text == "".join(lines[c.start - 1:c.end])
    assert covered == set(range(1, len(lines) + 1)), "every line is in at least one window"
    assert len({c.id for c in chunks}) == len(chunks), "ids are unique"


def test_windows_cover_fit_and_overlap():
    lines = make_lines(100)                       # 5 tokens per line, 500 total
    chunks = window_chunks("toy", "a.py", lines, count=words, max_tokens=52, overlap=10)
    check_invariants(chunks, lines, words, 52)
    # header "# a.py" = 2 tokens -> 10 lines per window; step back 2 lines (10 tokens)
    assert (chunks[0].start, chunks[0].end) == (1, 10)
    assert (chunks[1].start, chunks[1].end) == (9, 18)
    for a, b in zip(chunks, chunks[1:]):
        assert a.start < b.start <= a.end + 1      # progress, and windows touch or overlap


def test_small_file_is_one_window():
    lines = make_lines(3)
    chunks = window_chunks("toy", "a.py", lines, count=words, max_tokens=512)
    assert [(c.start, c.end) for c in chunks] == [(1, 3)]
    assert chunks[0].id == "toy:a.py:1-3"


def test_empty_file_has_no_windows():
    assert window_chunks("toy", "a.py", [], count=words) == []


def test_oversized_line_is_split_into_parts():
    lines = make_lines(4) + [" ".join(["x"] * 120) + "\n"] + make_lines(4)
    chunks = window_chunks("toy", "a.py", lines, count=words, max_tokens=52, overlap=10)
    check_invariants(chunks, lines, words, 52)
    parts = [c for c in chunks if c.part]
    assert len(parts) == 3 and all(c.start == c.end == 5 for c in parts)
    assert "".join(c.text for c in parts) == lines[4]


@pytest.mark.slow
def test_real_flask():
    from repoqa.chunk_window import chunk_repo
    from repoqa.repos import read_lines, repo_root
    if not repo_root("flask").exists():
        pytest.skip("flask not cloned")
    from repoqa import tokens
    chunks = chunk_repo("flask")
    by_path = {}
    for c in chunks:
        by_path.setdefault(c.path, []).append(c)
    for path, cs in by_path.items():
        check_invariants(cs, read_lines("flask", path), tokens.count, 512)
