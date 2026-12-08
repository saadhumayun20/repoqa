import importlib.util
from pathlib import Path

from repoqa.schema import Question

spec = importlib.util.spec_from_file_location("grading", Path(__file__).parent.parent / "scripts" / "grading.py")
grading = importlib.util.module_from_spec(spec)
spec.loader.exec_module(grading)

Q = Question(qid="r-x-01", repo="r", type="cross_file", question="Is <a> & b?", gold=[("a.py", 2, 3), ("b.py", 1, 1)],
             key_points=["k1 <b>", "k2"], has_identifier=False, split="test", author="t")


def test_gold_code(monkeypatch):
    files = {"a.py": ["l1\n", "l2\n", "l3\n", "l4\n"], "b.py": ["only\n"]}
    monkeypatch.setattr(grading, "read_lines", lambda repo, path: files[path])
    assert grading.gold_code(Q) == "# a.py:2-3\n    2  l2\n    3  l3\n\n# b.py:1-1\n    1  only\n"


def test_html_escapes_and_hides_setup(monkeypatch):
    monkeypatch.setattr(grading, "read_lines", lambda repo, path: ["<x>\n"] * 5)
    page = grading.render_html("saad", [{"item": "A001", "qid": "r-x-01", "setup": "window+hybrid",
                                         "answer": "use <script>"}], {"r-x-01": Q})
    assert "Is &lt;a&gt; &amp; b?" in page and "k1 &lt;b&gt;" in page and "use &lt;script&gt;" in page
    assert "&lt;x&gt;" in page and "<script>" not in page
    assert "window+hybrid" not in page and "r-x-01" not in page
