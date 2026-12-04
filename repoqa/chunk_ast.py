"""AST chunks: one per function, method or class, cut at tree-sitter node boundaries (after cAST).

Rules, applied top-down:
- A module is always broken into its top-level definitions. The code between two
  definitions (imports, constants, `if __name__ == ...`) is merged into "module" chunks.
- A class that fits in MAX_TOKENS is one chunk, methods included. A bigger class is
  broken into its methods and nested classes, and the rest of its body (header,
  docstring, attributes) becomes "class" chunks.
- A function or method that fits is one chunk; nested functions stay inside it.
  A bigger one is split into parts at statement boundaries, and every part after the
  first repeats the signature and docstring summary in its header.
- Decorators, and comment lines directly above a definition, belong to that definition.

Every non-blank line lands in exactly one chunk; blank lines between chunks are dropped.
"""
from __future__ import annotations

import re
from bisect import bisect_right
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable

from . import tokens
from .chunk_window import MAX_TOKENS, _split_line
from .repos import read_lines, source_files
from .schema import Chunk

DEFS = {"function_definition", "class_definition"}
CLAUSES = {"elif_clause", "else_clause", "except_clause", "except_group_clause",
           "finally_clause", "case_clause"}
MIN_FILL = 0.5      # a statement-boundary cut must fill at least this share of the budget


@lru_cache(maxsize=1)
def parser():
    import tree_sitter_python as tsp
    from tree_sitter import Language, Parser
    return Parser(Language(tsp.language()))


def module_name(path: str) -> str:
    """'src/flask/json/__init__.py' -> 'flask.json'; 'django/db/models/base.py' -> 'django.db.models.base'."""
    parts = path.removesuffix(".py").split("/")
    if parts[0] == "src" and len(parts) > 1:
        parts = parts[1:]
    if parts[-1] == "__init__" and len(parts) > 1:
        parts = parts[:-1]
    return ".".join(parts)


@dataclass
class Unit:
    """A function or class definition. Lines are 1-based, inclusive, and include decorators and leading comments."""
    kind: str               # "function" | "method" | "class"
    qualname: str           # "Flask.full_dispatch_request"
    start: int
    end: int
    signature: str          # "def full_dispatch_request(self) -> Response:", whitespace collapsed
    doc: str                # first line of the docstring, or ""
    body_starts: list[int]  # first line of each direct statement in the body
    deep_starts: list[int]  # first line of every statement or clause at any depth in the body
    children: list[Unit] = field(default_factory=list)  # methods and nested classes (classes only)


class _Source:
    """Maps tree-sitter byte offsets onto `lines`, so line numbers agree with repos.read_lines."""

    def __init__(self, lines: list[str]):
        self.lines = lines
        self.data = "".join(lines).encode("utf-8")
        self.starts, off = [], 0
        for line in lines:
            self.starts.append(off)
            off += len(line.encode("utf-8"))

    def line(self, byte: int) -> int:
        return bisect_right(self.starts, byte)

    def span(self, node) -> tuple[int, int]:
        return self.line(node.start_byte), self.line(max(node.end_byte - 1, node.start_byte))

    def text(self, node_or_start, end: int | None = None) -> str:
        if end is None:
            node_or_start, end = node_or_start.start_byte, node_or_start.end_byte
        return self.data[node_or_start:end].decode("utf-8", errors="replace")


def parse_units(lines: list[str]) -> tuple[list[Unit], list[int]]:
    """Top-level definitions of a file, and the first line of every top-level statement."""
    src = _Source(lines)
    root = parser().parse(src.data).root_node
    return _units(root, src, "", in_class=False, floor=1), [src.span(c)[0] for c in root.named_children]


def _units(block, src: _Source, prefix: str, in_class: bool, floor: int) -> list[Unit]:
    out = []
    for node in block.named_children:
        defn = node.child_by_field_name("definition") if node.type == "decorated_definition" else node
        if defn is None or defn.type not in DEFS:
            continue
        name, body = defn.child_by_field_name("name"), defn.child_by_field_name("body")
        if name is None or body is None:
            continue
        qual = f"{prefix}.{src.text(name)}" if prefix else src.text(name)
        start, end = src.span(node)
        start = _leading_comments(src.lines, start, floor)
        is_class = defn.type == "class_definition"
        u = Unit(kind="class" if is_class else "method" if in_class else "function",
                 qualname=qual, start=start, end=end,
                 signature=" ".join(src.text(defn.start_byte, body.start_byte).split()),
                 doc=_doc(body, src),
                 body_starts=[src.span(c)[0] for c in body.named_children],
                 deep_starts=_deep_starts(body, src))
        if is_class:
            u.children = _units(body, src, qual, in_class=True, floor=start + 1)
        out.append(u)
        floor = end + 1
    return out


def _leading_comments(lines: list[str], start: int, floor: int) -> int:
    """Move `start` up over comment lines directly above it at the same indentation."""
    indent = _indent(lines[start - 1])
    while start - 1 >= max(floor, 1):
        prev = lines[start - 2]
        if not (prev.lstrip().startswith("#") and _indent(prev) == indent):
            break
        start -= 1
    return start


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def _doc(body, src: _Source) -> str:
    first = body.named_children[0] if body.named_children else None
    if first is None or first.type != "expression_statement" or not first.named_children \
            or first.named_children[0].type != "string":
        return ""
    for line in src.text(first).splitlines():
        line = re.sub(r"""^[rRuUbBfF]*("{3}|'{3}|"|')""", "", line.strip())
        line = re.sub(r"""("{3}|'{3}|"|')$""", "", line).strip()
        if line:
            return line
    return ""


def _deep_starts(body, src: _Source) -> list[int]:
    out, stack = set(), [body]
    while stack:
        node = stack.pop()
        for c in node.named_children:
            if node.type == "block" or c.type in CLAUSES:
                out.add(src.span(c)[0])
            stack.append(c)
    return sorted(out)


# ---- chunking ------------------------------------------------------------

def ast_chunks(repo: str, path: str, lines: list[str],
               count: Callable[[str], int] = tokens.count,
               max_tokens: int = MAX_TOKENS) -> list[Chunk]:
    """Chunk one file. `lines` keep their newlines; `count` is injectable for tests."""
    if not any(l.strip() for l in lines):
        return []
    units, stmt_starts = parse_units(lines)
    b = _Builder(repo, path, lines, count, max_tokens)
    head = f"# {path}"
    b.block(1, len(lines), units, stmt_starts, "module", None, head, head)
    return sorted(b.out, key=lambda c: (c.start, c.part))


class _Builder:
    def __init__(self, repo, path, lines, count, max_tokens):
        self.repo, self.path, self.lines = repo, path, lines
        self.mod = module_name(path)
        self.count, self.max = count, max_tokens
        self.lt = [count(l) for l in lines]     # per-line estimates, used to grow parts
        self.out: list[Chunk] = []

    def text(self, a: int, b: int) -> str:
        return "".join(self.lines[a - 1:b])

    def fits(self, header: str, a: int, b: int) -> bool:
        return self.count(tokens.chunk_body(header, self.text(a, b))) <= self.max

    def emit(self, kind, symbol, a, b, header, text, part):
        cid = Chunk.make_id(self.repo, self.path, a, b) + (f"#{part}" if part else "")
        self.out.append(Chunk(id=cid, repo=self.repo, path=self.path, start=a, end=b, kind=kind,
                              symbol=symbol, part=part, header=header, text=text,
                              n_tokens=self.count(tokens.chunk_body(header, text))))

    def block(self, lo, hi, units, stmt_starts, kind, symbol, first_header, rest_header):
        """Lines lo..hi: each unit on its own, and the code between units as `kind` chunks."""
        cur = lo
        for u in units:
            self.gap(cur, u.start - 1, stmt_starts, kind, symbol,
                     first_header if cur == lo else rest_header, rest_header)
            self.unit(u)
            cur = max(cur, u.end + 1)
        self.gap(cur, hi, stmt_starts, kind, symbol,
                 first_header if cur == lo else rest_header, rest_header)

    def gap(self, a, b, stmt_starts, kind, symbol, first_header, rest_header):
        while a <= b and not self.lines[a - 1].strip():
            a += 1
        while b >= a and not self.lines[b - 1].strip():
            b -= 1
        if a > b:
            return
        if self.fits(first_header, a, b):
            self.emit(kind, symbol, a, b, first_header, self.text(a, b), 0)
        else:
            self.pack(a, b, [stmt_starts], kind, symbol, first_header, rest_header)

    def unit(self, u: Unit):
        symbol = f"{self.mod}.{u.qualname}"
        header = f"# {self.path}\n# {u.qualname}"
        context = f"{header}\n# {u.signature}" + (f"\n# {u.doc}" if u.doc else "")
        if self.fits(header, u.start, u.end):
            self.emit(u.kind, symbol, u.start, u.end, header, self.text(u.start, u.end), 0)
        elif u.kind == "class":
            self.block(u.start, u.end, u.children, u.body_starts, "class", symbol, header, context)
        else:
            self.pack(u.start, u.end, [u.body_starts, u.deep_starts], u.kind, symbol, header, context)

    def pack(self, s, e0, tiers, kind, symbol, first_header, rest_header):
        """Split lines s..e0 into parts 1, 2, ... that each fit, preferring cuts at earlier tiers."""
        part = 0
        while s <= e0:
            if part and not self.lines[s - 1].strip():
                s += 1
                continue
            part += 1
            header = first_header if part == 1 else rest_header
            end = self.cut(s, e0, tiers, header)
            if end is None:                     # line s alone is too long: cut it by characters
                pieces = _split_line(header, self.lines[s - 1], self.count, self.max)
                for i, piece in enumerate(pieces):
                    self.emit(kind, symbol, s, s, header, piece, part + i)
                part += len(pieces) - 1
                s += 1
                continue
            last = end
            while last > s and not self.lines[last - 1].strip():
                last -= 1
            self.emit(kind, symbol, s, last, header, self.text(s, last), part)
            s = end + 1

    def cut(self, s, e0, tiers, header) -> int | None:
        """Last line of the part starting at s, or None if line s does not fit on its own."""
        total, e = self.count(header + "\n"), s - 1
        while e < e0 and total + self.lt[e] <= self.max:
            total += self.lt[e]
            e += 1
        if e < s:
            return None
        if e == e0 and self.fits(header, s, e0):
            return e0
        hdr = self.count(header + "\n")
        rest = sum(self.lt[s - 1:e0])
        if rest + 2 * hdr <= 2 * self.max:      # two parts suffice: cut near the middle
            for tier in tiers:
                cands = [b for b in tier if s < b <= e + 1
                         and hdr + sum(self.lt[b - 1:e0]) <= self.max]
                cands.sort(key=lambda b: abs(sum(self.lt[s - 1:b - 1]) - rest / 2))
                for b in cands:
                    if self.fits(header, s, b - 1):
                        return b - 1
        fill = MIN_FILL * self.max
        for tier in tiers:
            for b in sorted((x for x in tier if s < x <= e + 1), reverse=True):
                if hdr + sum(self.lt[s - 1:b - 1]) < fill:
                    break
                if self.fits(header, s, b - 1):
                    return b - 1
        while e > s and not self.fits(header, s, e):
            e -= 1
        return e if self.fits(header, s, e) else None


def chunk_repo(repo: str) -> list[Chunk]:
    out = []
    for path in source_files(repo):
        out.extend(ast_chunks(repo, path, read_lines(repo, path)))
    return out
