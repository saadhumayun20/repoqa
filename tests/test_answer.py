from repoqa.answer import build_prompt, citations, grounded, on_target
from repoqa.schema import Chunk


def test_citations_parse():
    t = "It pushes the context [src/flask/app.py:1479-1527] and matches [src/flask/ctx.py:360]. [not a cite]"
    assert citations(t) == [("src/flask/app.py", 1479, 1527), ("src/flask/ctx.py", 360, 360)]


def test_grounded():
    packed = [("a.py", 10, 20), ("a.py", 21, 30), ("b.py", 1, 5)]
    assert grounded([("a.py", 12, 25), ("b.py", 2, 3)], packed)     # spans two adjacent chunks
    assert not grounded([("a.py", 25, 35)], packed)                   # runs past the context
    assert not grounded([("c.py", 1, 2)], packed)
    assert not grounded([], packed)                                   # no citations
    assert not grounded([("a.py", 1, 2)], [])                         # closed-book


def test_on_target():
    gold = [("a.py", 100, 120)]
    assert on_target([("b.py", 1, 2), ("a.py", 118, 130)], gold)
    assert not on_target([("a.py", 121, 130), ("b.py", 100, 120)], gold)


def test_prompt():
    c = Chunk(id="r:a.py:3-4", repo="r", path="a.py", start=3, end=4, kind="window", symbol=None,
              part=0, header="# a.py", text="x = 1\ny = 2\n", n_tokens=5)
    system, user = build_prompt("flask", "85c5d93", [c], "What is y?")
    assert "flask repository at commit 85c5d93" in system and "Use only the code below" in system
    assert user == "### a.py:3-4\nx = 1\ny = 2\n\nQuestion: What is y?"
    system, user = build_prompt("flask", "85c5d93", None, "What is y?")
    assert "Use only the code below" not in system and user == "Question: What is y?"
