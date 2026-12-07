import textwrap
from collections import Counter

from repoqa.chunk_ast import ast_chunks
from repoqa.expand import ALPHA, make_expander_from
from repoqa.graph import build, counts
from repoqa.schema import Edge
from repoqa.symbols import build as build_table


def words(text: str) -> int:
    return len(text.split())


def src(code: str) -> list[str]:
    return textwrap.dedent(code).lstrip("\n").splitlines(keepends=True)


FILES = {
    "src/pkg/__init__.py": src('''
        from .app import App as App, helper
    '''),
    "src/pkg/app.py": src('''
        from .util import tidy

        class App:
            def run(self):
                self.prep()
                tidy(self)
                helper()
                Other()

            def prep(self):
                return 1

        def helper():
            return tidy(0)

        class Other:
            def __init__(self):
                pass
    '''),
    "src/pkg/util.py": src('''
        def tidy(x):
            return x

        def unused():
            mystery()
            obj.m()
    '''),
}


def table_and_edges():
    # Small max_tokens so App splits into per-method chunks (needed for expand tests).
    chunks = [c for p, lines in FILES.items()
              for c in ast_chunks("toy", p, lines, count=words, max_tokens=12)]
    table = build_table("toy", FILES, chunks)
    return chunks, table, build(table, FILES)


def test_exact_edges_only():
    _, _, edges = table_and_edges()
    pairs = {(e.src, e.dst, e.how) for e in edges}
    assert ("pkg.app.App.run", "pkg.app.App.prep", "self") in pairs
    assert ("pkg.app.App.run", "pkg.util.tidy", "import") in pairs
    assert ("pkg.app.App.run", "pkg.app.helper", "same_module") in pairs
    # C() -> class and __init__
    assert ("pkg.app.App.run", "pkg.app.Other", "same_module") in pairs
    assert ("pkg.app.App.run", "pkg.app.Other.__init__", "same_module") in pairs
    assert ("pkg.app.helper", "pkg.util.tidy", "import") in pairs
    # unresolved calls dropped (no name_match)
    assert all(e.how != "name_match" for e in edges)
    assert not any("mystery" in e.dst or e.dst.endswith(".m") for e in edges)
    assert all(e.weight == 1.0 for e in edges)
    assert counts(edges) == Counter(e.how for e in edges)


def test_expand_direction_rescale_dedup():
    chunks, table, edges = table_and_edges()
    expand = make_expander_from(table, edges, chunks)
    by_id = {c.id: c for c in chunks}
    run = next(c for c in chunks if c.symbol == "pkg.app.App.run")
    prep = next(c for c in chunks if c.symbol == "pkg.app.App.prep")
    tidy = next(c for c in chunks if c.symbol == "pkg.util.tidy")
    helper = next(c for c in chunks if c.symbol == "pkg.app.helper")

    # explain -> callees of run
    out = expand([(run.id, 10.0, "retrieved")], "explain")
    ids = {c for c, _, _ in out}
    assert prep.id in ids and tidy.id in ids and helper.id in ids
    # only seed -> rescaled parent 1.0 -> neighbour score = alpha
    assert all(abs(s - ALPHA) < 1e-9 for c, s, t in out if t == "graph")
    assert all(t == "graph" for c, _, t in out if c != run.id)

    # cross_file -> callers of tidy: run and helper (not prep)
    out = expand([(tidy.id, 4.0, "retrieved")], "cross_file")
    ids = {c for c, _, _ in out}
    assert run.id in ids and helper.id in ids
    assert prep.id not in ids

    # locate -> both; dedup keeps the higher score when two seeds reach tidy
    out = expand([(run.id, 8.0, "retrieved"), (helper.id, 2.0, "retrieved")], "locate")
    by = {c: (s, t) for c, s, t in out}
    assert abs(by[tidy.id][0] - ALPHA * 1.0) < 1e-9          # from run (rescaled 1.0)

    # already-retrieved neighbour keeps the "retrieved" tag when graph score wins
    out = expand([(run.id, 8.0, "retrieved"), (prep.id, 0.1, "retrieved")], "explain")
    by = {c: (s, t) for c, s, t in out}
    assert by[prep.id] == (ALPHA * 1.0, "retrieved")
    assert by_id[run.id].symbol == "pkg.app.App.run"


def test_edge_schema():
    e = Edge(src="a", dst="b", how="import", weight=1.0)
    assert e.how in {"self", "same_module", "import", "name_match"}
