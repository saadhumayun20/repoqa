import math

import pytest

from repoqa.bm25 import BM25, tokenize


def test_tokenize_snake_and_camel():
    assert tokenize("full_dispatch_request()") == ["full_dispatch_request", "full", "dispatch", "request"]
    assert tokenize("HTTPServer") == ["httpserver", "http", "server"]
    assert tokenize("getUserName") == ["getusername", "get", "user", "name"]
    assert tokenize("def __init__(self):") == ["def", "init", "self"]
    assert tokenize("How does Flask route?") == ["how", "does", "flask", "route"]
    assert tokenize("x2 = 10") == ["x2", "x", "2", "10"]


# Toy corpus worked by hand.  N = 3, |d| = 2, 4, 1, avgdl = 7/3, k1 = 1.2, b = 0.75
#   d1 = apple banana          d2 = apple apple cherry date          d3 = cherry
# Length factor K(d) = k1 * (1 - b + b|d|/avgdl):
#   K(d1) = 1.2 * (0.25 + 0.75*6/7) = 1.071429
#   K(d2) = 1.2 * (0.25 + 0.75*12/7) = 1.842857
#   K(d3) = 1.2 * (0.25 + 0.75*3/7) = 0.685714
# IDF:  apple, cherry (n=2): ln(1 + 1.5/2.5) = ln 1.6 = 0.470004
#       banana (n=1):        ln(1 + 2.5/1.5) = ln(8/3) = 0.980829
DOCS = [["apple", "banana"], ["apple", "apple", "cherry", "date"], ["cherry"]]
IDS = ["d1", "d2", "d3"]


@pytest.fixture
def bm():
    return BM25(DOCS, IDS)


def test_idf(bm):
    assert bm.idf("apple") == pytest.approx(math.log(1.6))
    assert bm.idf("banana") == pytest.approx(math.log(8 / 3))
    assert bm.idf("zzz") == pytest.approx(math.log(1 + 3.5 / 0.5))


def test_single_term_scores(bm):
    # d1: 0.470004 * 1*2.2/(1+1.071429) = 0.499176
    # d2: 0.470004 * 2*2.2/(2+1.842857) = 0.538145   (tf 2 beats tf 1 despite longer doc)
    s = bm.scores(["apple"])
    assert s == pytest.approx([0.499176, 0.538145, 0.0], abs=1e-6)


def test_two_term_ranking(bm):
    # d1: banana 0.980829*2.2/2.071429 = 1.041708
    # d2: cherry 0.470004*2.2/2.842857 = 0.363722
    # d3: cherry 0.470004*2.2/1.685714 = 0.613395  (short doc wins over long doc, same tf)
    s = bm.scores(["banana", "cherry"])
    assert s == pytest.approx([1.041708, 0.363722, 0.613395], abs=1e-6)
    assert [i for i, _ in bm.search("banana cherry")] == ["d1", "d3", "d2"]


def test_repeated_query_term_counts_once(bm):
    assert bm.scores(["apple", "apple"]) == pytest.approx(bm.scores(["apple"]))


def test_search_drops_zero_scores_and_respects_k(bm):
    assert bm.search("apple") == [("d2", pytest.approx(0.538145, abs=1e-6)),
                                  ("d1", pytest.approx(0.499176, abs=1e-6))]
    assert len(bm.search("apple cherry", k=1)) == 1
    assert bm.search("nothing here") == []
