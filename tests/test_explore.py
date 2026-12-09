import importlib.util
from pathlib import Path

from repoqa.schema import Question, RunRecord

spec = importlib.util.spec_from_file_location("explore", Path(__file__).parent.parent / "scripts" / "explore.py")
explore = importlib.util.module_from_spec(spec)
spec.loader.exec_module(explore)


def test_graph_contribution():
    q = Question(qid="r-x-01", repo="r", type="cross_file", has_identifier=False, split="test", question="?",
                 gold=[("a.py", 10, 19), ("b.py", 1, 10)], key_points=["k"], author="t")
    rec = RunRecord(config="ast+hybrid+graph", qid=q.qid,
                    ranked=[("r:a.py:10-14", 1.0, "retrieved"), ("r:a.py:15-19", 0.5, "graph"),
                            ("r:b.py:1-10", 0.4, "retrieved"), ("r:c.py:1-5", 0.3, "graph")],
                    packed=["r:a.py:10-14", "r:a.py:15-19", "r:b.py:1-10", "r:c.py:1-5"],
                    packed_tokens=100, seconds=0.0)
    # a.py gold is hit either way (lines 10-14 alone cover 50%); c.py is off gold.
    assert explore.graph_contribution(q, rec) == (2, 1, 0)
    rec.packed.remove("r:a.py:10-14")
    # now only the graph chunk covers a.py's gold span, so it decides that hit
    assert explore.graph_contribution(q, rec) == (2, 1, 1)


def test_mean_ci():
    assert explore.mean_ci([], []) == "—"
    assert explore.mean_ci([1.0, 1.0], ["a", "b"]).startswith("1.000 [1.00, 1.00]")
