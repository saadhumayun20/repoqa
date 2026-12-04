"""Symbol table: every function, method and class, which chunks hold it, and what each module imports.

Names are dotted and global: "flask.ctx.RequestContext.push". `resolve` turns a name as
written in some module into the symbol it refers to, following imports and re-exports
(`flask.Flask` -> `flask.app.Flask`). It does not follow inheritance or assignments.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .chunk_ast import Unit, module_name, parse_units, parser
from .repos import read_lines, source_files
from .schema import Chunk

MAX_HOPS = 10       # import chains longer than this are treated as unresolved (guards cycles)


@dataclass
class Symbol:
    name: str           # "flask.ctx.RequestContext.push"
    kind: str           # "function" | "method" | "class"
    module: str         # "flask.ctx"
    path: str
    start: int
    end: int
    chunks: list[str]   # ids of the chunk(s) holding it: its own parts, or the class chunk it sits in


@dataclass
class SymbolTable:
    symbols: dict[str, Symbol] = field(default_factory=dict)
    modules: dict[str, str] = field(default_factory=dict)              # module -> path
    imports: dict[str, dict[str, str]] = field(default_factory=dict)   # module -> {local name: dotted target}
    stars: dict[str, list[str]] = field(default_factory=dict)          # module -> modules it `import *`s
    by_short: dict[str, list[str]] = field(default_factory=dict)       # "push" -> every symbol named push

    def resolve(self, name: str, hops: int = 0) -> str | None:
        """The symbol a global dotted name refers to, or None if it is not defined in this repo."""
        if name in self.symbols:
            return name
        if hops > MAX_HOPS:
            return None
        parts = name.split(".")
        for i in range(len(parts) - 1, 0, -1):          # longest prefix that is a module
            mod = ".".join(parts[:i])
            if mod not in self.modules:
                continue
            head, rest = parts[i], parts[i + 1:]
            target = self.imports.get(mod, {}).get(head)
            if target:
                return self.resolve(".".join([target, *rest]), hops + 1)
            for star in self.stars.get(mod, []):
                found = self.resolve(".".join([star, head, *rest]), hops + 1)
                if found:
                    return found
            return None
        return None

    def lookup(self, module: str, local: str) -> str | None:
        """What `local` (e.g. "Flask" or "ctx.RequestContext") means inside `module`."""
        return self.resolve(f"{module}.{local}")


def build(repo: str, files: dict[str, list[str]], chunks: list[Chunk]) -> SymbolTable:
    """`files` maps repo-relative path -> lines; `chunks` are that repo's AST chunks."""
    table = SymbolTable()
    by_path: dict[str, list[Chunk]] = {}
    for c in chunks:
        by_path.setdefault(c.path, []).append(c)
    for path, lines in files.items():
        mod = module_name(path)
        table.modules[mod] = path
        units, _ = parse_units(lines)
        for u in _flatten(units):
            name = f"{mod}.{u.qualname}"
            table.symbols[name] = Symbol(name=name, kind=u.kind, module=mod, path=path,
                                         start=u.start, end=u.end,
                                         chunks=_chunks_for(name, u, by_path.get(path, [])))
            table.by_short.setdefault(u.qualname.rsplit(".", 1)[-1], []).append(name)
        table.imports[mod], table.stars[mod] = _imports(lines, mod, path.endswith("__init__.py"))
    return table


def build_repo(repo: str, chunks: list[Chunk]) -> SymbolTable:
    return build(repo, {p: read_lines(repo, p) for p in source_files(repo)}, chunks)


def _flatten(units: list[Unit]):
    for u in units:
        yield u
        yield from _flatten(u.children)


def _chunks_for(name: str, u: Unit, chunks: list[Chunk]) -> list[str]:
    own = [c.id for c in chunks if c.symbol == name]
    if own:
        return own
    return [c.id for c in chunks if c.start <= u.start and u.end <= c.end]


# ---- imports -------------------------------------------------------------

def _imports(lines: list[str], mod: str, is_package: bool) -> tuple[dict[str, str], list[str]]:
    """Every import in the file, at any depth (function-level imports included)."""
    root = parser().parse("".join(lines).encode("utf-8")).root_node
    package = mod if is_package else mod.rpartition(".")[0]
    names, stars = {}, []
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type == "import_statement":
            for item in node.children_by_field_name("name"):
                target, alias = _name_and_alias(item)
                names[alias or target.split(".")[0]] = target if alias else target.split(".")[0]
        elif node.type == "import_from_statement":
            base = _from_module(node.child_by_field_name("module_name"), package)
            if any(c.type == "wildcard_import" for c in node.children):
                stars.append(base)
            for item in node.children_by_field_name("name"):
                target, alias = _name_and_alias(item)
                names[alias or target] = f"{base}.{target}" if base else target
        else:
            stack.extend(node.children)
    return names, stars


def _name_and_alias(item) -> tuple[str, str | None]:
    if item.type == "aliased_import":
        return item.child_by_field_name("name").text.decode(), item.child_by_field_name("alias").text.decode()
    return item.text.decode(), None


def _from_module(node, package: str) -> str:
    """`from ..utils import x` inside package `flask.json` -> "flask.utils"."""
    if node.type != "relative_import":
        return node.text.decode()
    dots = sum(len(c.text) for c in node.children if c.type == "import_prefix")
    rest = next((c.text.decode() for c in node.children if c.type == "dotted_name"), "")
    parts = package.split(".") if package else []
    base = parts[:len(parts) - (dots - 1)] if dots > 1 else parts
    return ".".join(p for p in [*base, rest] if p)
