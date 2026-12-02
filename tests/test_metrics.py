import pytest

from repoqa.metrics import (coverage, hit, mrr, parse_id, recall_at_budget, recall_at_k,
                            reciprocal_rank)
from repoqa.schema import Question, RunRecord

G = ("a.py", 10, 20)                         # 11 lines


def q(gold, qid="q1"):
    return Question(qid=qid, repo="toy", type="explain", has_identifier=False, split="test",
                    question="?", gold=gold, key_points=[], author="t")


def rec(ids, packed=(), qid="q1"):
    return RunRecord(config="c", qid=qid, ranked=[(i, 1.0, "retrieved") for i in ids],
                     packed=list(packed))


# --- the three tests from the design doc ---

def test_partial_overlap_is_hit():
    assert coverage(G, [("a.py", 5, 15)]) == pytest.approx(6 / 11)
    assert hit(G, [("a.py", 5, 15)])


def test_two_chunks_hit_together():
    assert not hit(G, [("a.py", 10, 14)])    # 5/11 alone is not enough
    assert hit(G, [("a.py", 10, 14), ("a.py", 15, 20)])


def test_other_file_never_counts():
    assert coverage(G, [("b.py", 1, 100)]) == 0
    assert not hit(G, [("b.py", 10, 20)])


# --- extra edge cases ---

def test_overlapping_chunks_not_double_counted():
    assert coverage(G, [("a.py", 10, 14), ("a.py", 12, 14)]) == pytest.approx(5 / 11)


def test_exactly_half_is_hit():
    assert hit(("a.py", 1, 10), [("a.py", 1, 5)])


def test_parse_id():
    assert parse_id("flask:src/flask/app.py:904-920") == ("src/flask/app.py", 904, 920)
    assert parse_id("flask:a.py:5-5#2") == ("a.py", 5, 5)


def test_recall_and_mrr():
    question = q([("a.py", 10, 20), ("b.py", 1, 4)])
    r = rec(["t:c.py:1-50", "t:a.py:1-30", "t:b.py:1-2", "t:b.py:3-4"], packed=["t:a.py:1-30"])
    assert recall_at_k(question, r, 1) == 0
    assert recall_at_k(question, r, 2) == 0.5
    assert recall_at_k(question, r, 3) == 1.0            # b.py 1-2 covers exactly half: a hit
    assert recall_at_budget(question, r) == 0.5
    assert reciprocal_rank(question, r) == 0.5            # first hit at rank 2
    miss = rec(["t:c.py:1-50"], qid="q2")
    assert reciprocal_rank(q([G], "q2"), miss) == 0
    assert mrr([question, q([G], "q2")], {"q1": r, "q2": miss}) == 0.25


def test_rank_uses_union_of_top_k():
    # neither chunk hits alone; together they do -> rank 2
    question = q([G])
    r = rec(["t:a.py:10-14", "t:a.py:15-20"])
    assert reciprocal_rank(question, r) == 0.5
