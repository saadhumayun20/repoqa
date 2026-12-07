"""Exact call graph between symbols. No name-matching: unresolved calls are dropped.

Edges are caller -> callee with how in {"self", "same_module", "import"} and weight 1.0.
Resolution rules (as written in the call):
  self.m()      -> method m on the enclosing class          (self)
  f()           -> function/class f in this module or import
  C()           -> class C, and C.__init__ if it exists
  g.h() / D.m() -> attribute chain resolved through imports
Anything else (obj.m(), self.x.y(), (a+b).m(), ...) is skipped.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from .chunk_ast import module_name, parser
from .repos import read_lines, source_files
from .schema import Edge
from .symbols import SymbolTable


def build(table: SymbolTable, files: dict[str, list[str]]) -> list[Edge]:
    """Build edges from `files` (path -> lines) using an already-built symbol table."""
    seen: dict[tuple[str, str], Edge] = {}
    for path, lines in files.items():
        mod = module_name(path)
        root = parser().parse("".join(lines).encode("utf-8")).root_node
        _walk(root, table, mod, class_qual="", func_qual="", out=seen)
    return list(seen.values())


def build_from_chunks(repo: str, chunks) -> tuple[SymbolTable, list[Edge]]:
    from .symbols import build_repo as build_table
    table = build_table(repo, chunks)
    files = {p: read_lines(repo, p) for p in source_files(repo)}
    return table, build(table, files)


def counts(edges: list[Edge]) -> Counter:
    return Counter(e.how for e in edges)


def write_edges(path: str | Path, edges: list[Edge]) -> None:
    from .schema import write_jsonl
    write_jsonl(path, edges)


# ---- walk ----------------------------------------------------------------

def _walk(node, table: SymbolTable, mod: str, class_qual: str, func_qual: str, out: dict):
    if node.type == "decorated_definition":
        defn = node.child_by_field_name("definition")
        if defn is not None:
            _walk(defn, table, mod, class_qual, func_qual, out)
        return

    if node.type == "class_definition":
        name = node.child_by_field_name("name")
        body = node.child_by_field_name("body")
        if name is None or body is None:
            return
        qual = f"{class_qual}.{name.text.decode()}" if class_qual else name.text.decode()
        for c in body.children:
            _walk(c, table, mod, qual, func_qual="", out=out)
        return

    if node.type == "function_definition":
        name = node.child_by_field_name("name")
        body = node.child_by_field_name("body")
        if name is None or body is None:
            return
        qual = f"{class_qual}.{name.text.decode()}" if class_qual else name.text.decode()
        full = f"{mod}.{qual}"
        # Nested defs are not in the symbol table: keep the enclosing caller.
        new_func = qual if full in table.symbols else func_qual
        for c in body.children:
            _walk(c, table, mod, class_qual, new_func, out)
        return

    if node.type == "call" and func_qual:
        src = f"{mod}.{func_qual}"
        for dst, how in _resolve_call(node, table, mod, class_qual):
            if dst == src or dst not in table.symbols:
                continue
            key = (src, dst)
            edge = Edge(src=src, dst=dst, how=how, weight=1.0)
            prev = out.get(key)
            if prev is None or edge.weight > prev.weight:
                out[key] = edge

    for c in node.children:
        _walk(c, table, mod, class_qual, func_qual, out)


def _resolve_call(node, table: SymbolTable, mod: str, class_qual: str) -> list[tuple[str, str]]:
    """Return [(target_symbol, how), ...] for one call node."""
    fn = node.child_by_field_name("function")
    if fn is None:
        return []

    written = _dotted(fn)
    if written is None:
        return []

    if written.startswith("self."):
        rest = written[5:]
        if not class_qual or "." in rest:          # only direct self.m(), not self.x.y()
            return []
        target = table.resolve(f"{mod}.{class_qual}.{rest}")
        is_self = True
    else:
        target = table.lookup(mod, written)
        is_self = False

    if target is None:
        return []

    how = _how(table, mod, written, is_self)
    out = [(target, how)]
    # C() also links to C.__init__ when the callee is a class.
    if table.symbols[target].kind == "class":
        init = f"{target}.__init__"
        if init in table.symbols:
            out.append((init, how))
    return out


def _how(table: SymbolTable, mod: str, written: str, is_self: bool) -> str:
    if is_self or written.startswith("self."):
        return "self"
    head = written.split(".", 1)[0]
    if head in table.imports.get(mod, {}):
        return "import"
    for star in table.stars.get(mod, []):
        if table.resolve(f"{star}.{head}"):
            return "import"
    return "same_module"


def _dotted(node) -> str | None:
    """'g.h' / 'self.m' from an identifier or pure attribute chain; else None."""
    if node.type == "identifier":
        return node.text.decode()
    if node.type == "attribute":
        obj = node.child_by_field_name("object")
        attr = node.child_by_field_name("attribute")
        if obj is None or attr is None:
            return None
        base = _dotted(obj)
        if base is None:
            return None
        return f"{base}.{attr.text.decode()}"
    return None
