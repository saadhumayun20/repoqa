import textwrap

import pytest

from repoqa.chunk_ast import ast_chunks
from repoqa.symbols import build


def words(text: str) -> int:
    return len(text.split())


def src(code: str) -> list[str]:
    return textwrap.dedent(code).lstrip("\n").splitlines(keepends=True)


FILES = {
    "src/pkg/__init__.py": src('''
        from .app import App as App
        from . import helpers
    '''),
    "src/pkg/app.py": src('''
        import os.path as osp
        from .helpers import tidy, shout as yell
        from pkg.sub.deep import *

        class App:
            def run(self):
                return tidy(self)

            def stop(self):
                pass

        def make():
            return App()
    '''),
    "src/pkg/helpers.py": src('''
        def tidy(x):
            return x

        def shout(x):
            from .app import make
            return make()
    '''),
    "src/pkg/sub/__init__.py": [],
    "src/pkg/sub/deep.py": src('''
        from ..helpers import tidy

        def dig():
            return tidy(1)
    '''),
}


@pytest.fixture
def table():
    chunks = [c for p, lines in FILES.items() for c in ast_chunks("toy", p, lines, count=words)]
    return build("toy", FILES, chunks)


def test_symbols_and_kinds(table):
    assert {n: s.kind for n, s in table.symbols.items()} == {
        "pkg.app.App": "class", "pkg.app.App.run": "method", "pkg.app.App.stop": "method",
        "pkg.app.make": "function", "pkg.helpers.tidy": "function",
        "pkg.helpers.shout": "function", "pkg.sub.deep.dig": "function"}
    assert table.modules["pkg"] == "src/pkg/__init__.py"
    assert sorted(table.by_short["tidy"]) == ["pkg.helpers.tidy"]


def test_methods_inside_a_whole_class_point_at_the_class_chunk(table):
    run, app = table.symbols["pkg.app.App.run"], table.symbols["pkg.app.App"]
    assert run.chunks == app.chunks == ["toy:src/pkg/app.py:5-10"]
    assert (run.start, run.end) == (6, 7)


def test_imports(table):
    assert table.imports["pkg.app"] == {
        "osp": "os.path", "tidy": "pkg.helpers.tidy", "yell": "pkg.helpers.shout"}
    assert table.stars["pkg.app"] == ["pkg.sub.deep"]
    assert table.imports["pkg.sub.deep"] == {"tidy": "pkg.helpers.tidy"}         # `..` from a subpackage
    assert table.imports["pkg"] == {"App": "pkg.app.App", "helpers": "pkg.helpers"}
    assert table.imports["pkg.helpers"] == {"make": "pkg.app.make"}              # function-level import


def test_resolve_follows_imports_and_reexports(table):
    assert table.lookup("pkg.app", "tidy") == "pkg.helpers.tidy"
    assert table.lookup("pkg.app", "yell") == "pkg.helpers.shout"               # alias
    assert table.lookup("pkg.app", "make") == "pkg.app.make"                    # same module
    assert table.lookup("pkg.app", "dig") == "pkg.sub.deep.dig"                 # star import
    assert table.resolve("pkg.App.run") == "pkg.app.App.run"                    # re-export, then attribute
    assert table.resolve("pkg.helpers.tidy") == "pkg.helpers.tidy"
    assert table.lookup("pkg", "helpers.shout") == "pkg.helpers.shout"          # imported module


def test_unknown_names_resolve_to_none(table):
    assert table.lookup("pkg.app", "osp.join") is None                          # outside the repo
    assert table.lookup("pkg.app", "nothing") is None
    assert table.resolve("other.thing") is None


def test_import_cycle_terminates():
    files = {"a.py": src("from b import x\n"), "b.py": src("from a import x\n")}
    t = build("toy", files, [])
    assert t.lookup("a", "x") is None
