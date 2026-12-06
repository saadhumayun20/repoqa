"""LLM answers with [path:start-end] citations, and the citation checks.

claude-haiku-5-5 accepts no temperature/top_p/top_k, so each answer is generated once and
cached; it is never regenerated. Effort is pinned to "medium" (the model's default) so the
setting is explicit in the code. Thinking is adaptive (the default) and billed as output.
"""
from __future__ import annotations

import re

from .schema import Chunk

MODEL = "claude-haiku-5-5"
EFFORT = "medium"
MAX_TOKENS = 16000

SYSTEM = (
    "You answer questions about the {repo} repository at commit {commit}.\n"
    "Use only the code below. After each claim, cite the lines it comes from as [path:start-end].\n"
    "If the code below does not contain the answer, say what is missing instead of guessing."
)
SYSTEM_CLOSED = (
    "You answer questions about the {repo} repository at commit {commit}.\n"
    "After each claim, cite the lines it comes from as [path:start-end].\n"
    "If you do not know the answer, say what is missing instead of guessing."
)

_CITE = re.compile(r"\[([\w./-]+\.py):(\d+)(?:-(\d+))?\]")


def build_prompt(repo: str, commit: str, chunks: list[Chunk] | None, question: str) -> tuple[str, str]:
    """(system, user). chunks=None means closed-book: same instructions, no code."""
    if chunks is None:
        return SYSTEM_CLOSED.format(repo=repo, commit=commit), f"Question: {question}"
    ctx = "\n".join(f"### {c.path}:{c.start}-{c.end}\n{c.text.rstrip()}\n" for c in chunks)
    return SYSTEM.format(repo=repo, commit=commit), f"{ctx}\nQuestion: {question}"


def ask(client, system: str, user: str) -> dict:
    r = client.messages.create(model=MODEL, max_tokens=MAX_TOKENS, system=system,
                               output_config={"effort": EFFORT},
                               messages=[{"role": "user", "content": user}])
    text = "".join(b.text for b in r.content if b.type == "text")
    return {"text": text, "stop_reason": r.stop_reason,
            "finished": r.stop_reason == "end_turn",
            "input_tokens": r.usage.input_tokens, "output_tokens": r.usage.output_tokens,
            "request_id": r._request_id}


# ---- citation checks -------------------------------------------------------

def citations(text: str) -> list[tuple[str, int, int]]:
    return [(p, int(a), int(b or a)) for p, a, b in _CITE.findall(text)]


def _lines(spans) -> dict[str, set[int]]:
    out: dict[str, set[int]] = {}
    for p, a, b in spans:
        out.setdefault(p, set()).update(range(a, b + 1))
    return out


def grounded(cites, packed_spans) -> bool:
    """Every cited line lies inside the packed context. False when there are no citations."""
    if not cites:
        return False
    ctx = _lines(packed_spans)
    return all(set(range(a, b + 1)) <= ctx.get(p, set()) for p, a, b in cites)


def on_target(cites, gold) -> bool:
    """At least one cited span overlaps a gold span on the same path."""
    return any(p == gp and a <= gb and b >= ga for p, a, b in cites for gp, ga, gb in gold)
