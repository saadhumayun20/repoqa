import textwrap
from collections import Counter

import pytest

from repoqa.chunk_ast import ast_chunks, module_name, parse_units
from repoqa.tokens import chunk_body


def words(text: str) -> int:
    """Toy token counter: whitespace-separated words. Deterministic and fast."""
    return len(text.split())


def src(code: str) -> list[str]:
    return textwrap.dedent(code).lstrip("\n").splitlines(keepends=True)


def check_invariants(chunks, lines, count, max_tokens):
    seen = Counter()
    for c in chunks:
        assert c.n_tokens <= max_tokens
        assert count(chunk_body(c.header, c.text)) == c.n_tokens
        full = "".join(lines[c.start - 1:c.end])
        if c.text == full:
            seen.update(range(c.start, c.end + 1))
        else:                                   # one piece of an oversized line
            assert c.start == c.end and c.part and c.text in full
            seen[c.start] = 1
    for i, line in enumerate(lines, 1):
        if line.strip():
            assert seen[i] == 1, f"line {i} is in {seen[i]} chunks"
    assert len({c.id for c in chunks}) == len(chunks), "ids are unique"


def spans(chunks):
    return [(c.start, c.end, c.kind, c.symbol, c.part) for c in chunks]


SMALL = src('''
    import os
    X = 1


    # helps with f
    @decorator
    def f(a):
        """Doc of f."""
        def inner():
            return a
        return inner


    class A(Base):
        """Doc of A."""
        y = 2

        def m(self):
            return self.y
''')


def test_module_name():
    assert module_name("src/flask/app.py") == "flask.app"
    assert module_name("src/flask/json/__init__.py") == "flask.json"
    assert module_name("django/db/models/base.py") == "django.db.models.base"


def test_parse_units_tree():
    units, starts = parse_units(SMALL)
    assert [(u.kind, u.qualname, u.start, u.end) for u in units] == [
        ("function", "f", 5, 11), ("class", "A", 14, 19)]
    assert [(u.kind, u.qualname) for u in units[1].children] == [("method", "A.m")]
    assert units[0].signature == "def f(a):" and units[0].doc == "Doc of f."
    assert starts[:2] == [1, 2]


def test_small_units_stay_whole():
    chunks = ast_chunks("toy", "pkg/mod.py", SMALL, count=words)
    check_invariants(chunks, SMALL, words, 512)
    assert spans(chunks) == [
        (1, 2, "module", None, 0),              # top-level statements merged
        (5, 11, "function", "pkg.mod.f", 0),    # leading comment, decorator, nested def
        (14, 19, "class", "pkg.mod.A", 0),      # fits, so methods stay inside
    ]
    assert chunks[1].header == "# pkg/mod.py\n# f"
    assert chunks[0].id == "toy:pkg/mod.py:1-2"


def test_big_class_is_split_into_members():
    lines = src('''
        class A(Base):
            """Doc of A."""
            y = 2

            def m1(self):
                return self.y + one + two + three

            z = 3

            def m2(self):
                return self.z + one + two + three
    ''')
    chunks = ast_chunks("toy", "m.py", lines, count=words, max_tokens=16)
    check_invariants(chunks, lines, words, 16)
    assert spans(chunks) == [
        (1, 3, "class", "m.A", 0),
        (5, 6, "method", "m.A.m1", 0),
        (8, 8, "class", "m.A", 0),
        (10, 11, "method", "m.A.m2", 0),
    ]
    assert chunks[0].header == "# m.py\n# A"
    assert chunks[2].header == "# m.py\n# A\n# class A(Base):\n# Doc of A."   # repeats the signature


def test_long_function_splits_at_statement_boundaries():
    body = "".join(f"    v{i} = call(\n        a, b, c, d)\n" for i in range(12))
    lines = src('''
        def f(a):
            """Doc of f."""
    ''') + body.splitlines(keepends=True)
    chunks = ast_chunks("toy", "m.py", lines, count=words, max_tokens=40)
    check_invariants(chunks, lines, words, 40)
    assert len(chunks) > 1
    assert [c.part for c in chunks] == list(range(1, len(chunks) + 1))
    assert all(c.id.endswith(f"#{c.part}") and c.symbol == "m.f" for c in chunks)
    for c in chunks[1:]:
        assert c.header == "# m.py\n# f\n# def f(a):\n# Doc of f."
        assert lines[c.start - 1].lstrip().startswith("v"), "parts start on a statement"


def test_split_into_two_is_balanced():
    lines = src('''
        def f():
    ''') + [f"    x{i} = {i}\n" for i in range(10)]   # 31 words, budget 24: two parts
    chunks = ast_chunks("toy", "m.py", lines, count=words, max_tokens=24)
    check_invariants(chunks, lines, words, 24)
    assert len(chunks) == 2
    assert min(c.n_tokens for c in chunks) >= 12


def test_long_module_code_splits_at_top_level_statements():
    lines = [f"X{i} = [\n    {i},\n]\n" for i in range(10)]
    lines = "".join(lines).splitlines(keepends=True)
    chunks = ast_chunks("toy", "m.py", lines, count=words, max_tokens=12)
    check_invariants(chunks, lines, words, 12)
    assert all(c.kind == "module" and c.symbol is None for c in chunks)
    assert all(lines[c.start - 1].startswith("X") for c in chunks)


def test_oversized_line_is_split_into_parts():
    lines = src('''
        def f():
            return 1
    ''') + ["S = '" + " ".join(["x"] * 60) + "'\n"]
    chunks = ast_chunks("toy", "m.py", lines, count=words, max_tokens=24)
    check_invariants(chunks, lines, words, 24)
    parts = [c for c in chunks if c.start == c.end == 3]
    assert len(parts) == 3 and "".join(c.text for c in parts) == lines[2]


def test_broken_syntax_still_covers_every_line():
    lines = src('''
        def ok():
            return 1

        def broken(:
            return

        class B:
            def m(self):
                pass
    ''')
    chunks = ast_chunks("toy", "m.py", lines, count=words)
    check_invariants(chunks, lines, words, 512)
    assert "m.ok" in {c.symbol for c in chunks}


def test_empty_and_blank_files_have_no_chunks():
    assert ast_chunks("toy", "m.py", [], count=words) == []
    assert ast_chunks("toy", "m.py", ["\n", "   \n"], count=words) == []


@pytest.mark.slow
def test_real_flask():
    from repoqa import tokens
    from repoqa.chunk_ast import chunk_repo
    from repoqa.repos import read_lines, repo_root
    if not repo_root("flask").exists():
        pytest.skip("flask not cloned")
    by_path = {}
    for c in chunk_repo("flask"):
        by_path.setdefault(c.path, []).append(c)
    for path, cs in by_path.items():
        check_invariants(cs, read_lines("flask", path), tokens.count, 512)
