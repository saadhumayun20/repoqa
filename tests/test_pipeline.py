import numpy as np
import pytest

from repoqa.dense import top_k
from repoqa.hybrid import rrf
from repoqa.pipeline import Config, all_configs, pack


def test_rrf_by_hand():
    # a: 1/61 + 1/62 = 0.032523   c: 1/63 + 1/61 = 0.032266   b: 1/62   d: 1/63
    out = rrf([("a", 9), ("b", 8), ("c", 7)], [("c", 0.9), ("a", 0.8), ("d", 0.7)])
    assert [cid for cid, _ in out] == ["a", "c", "b", "d"]
    assert out[0][1] == pytest.approx(1 / 61 + 1 / 62)
    assert dict(out)["d"] == pytest.approx(1 / 63)        # missing from list A: 0 from it


def test_rrf_depth_cuts_lists():
    out = dict(rrf([("a", 1), ("b", 1)], [("b", 1)], depth=1))
    assert set(out) == {"a", "b"} and out["b"] == pytest.approx(1 / 61)


def test_pack_skips_what_does_not_fit_and_keeps_going():
    ranked = [("a", 1, "retrieved"), ("b", 1, "retrieved"), ("c", 1, "graph"), ("d", 1, "retrieved")]
    sizes = {"a": 2000, "b": 2500, "c": 1500, "d": 600}
    assert pack(ranked, sizes, 4000) == (["a", "c"], 3500)
    assert pack(ranked, sizes, 4100) == (["a", "c", "d"], 4100)


def test_exact_dense_search():
    m = np.array([[1, 0], [0.6, 0.8], [0, 1]], dtype=np.float32)
    assert [i for i, _ in top_k(m, np.array([1, 0], dtype=np.float32), 2)] == [0, 1]
    assert top_k(m, np.array([0, 1], dtype=np.float32), 5)[0] == (2, pytest.approx(1.0))


def test_configs():
    names = [c.name for c in all_configs()]
    assert len(names) == 18 == len(set(names))
    assert sum("window" in n for n in names) == 6
    assert Config.parse("ast+hybrid+rr+graph") == Config("ast", "hybrid", True, True)
    assert Config.parse("ast+hybrid+rr+graph").name == "ast+hybrid+rr+graph"
    with pytest.raises(ValueError):
        Config.parse("window+bm25+graph")
    with pytest.raises(ValueError):
        Config.parse("ast+faiss")
