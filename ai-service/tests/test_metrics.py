import pytest

from app.services.metrics import aggregate, answer_scores, retrieval_scores


def test_grades_and_duplicates():
    a = dict(document="a", start=0, end=10)
    b = dict(document="b", start=0, end=20, grade=2)
    scores = retrieval_scores([a, a, b], [a, b], 3)
    assert scores == pytest.approx(
        dict(precision=2 / 3, recall=1, mrr=1, ndcg=2.5 / 3.630929754)
    )
    assert retrieval_scores([b, a], [a], 2)["mrr"] == 0.5
    assert retrieval_scores([a], [], 2)["recall"] == 0
    assert retrieval_scores([dict(a, end=4)], [a], 1)["precision"] == 0


def test_answers():
    assert answer_scores("Red red fox", "red fox") == dict(exact=0, f1=0.8)
    assert answer_scores("Hello!", "hello")["exact"] == 1
    assert answer_scores("", "")["f1"] == 0
    assert aggregate([{"mrr": 0}, {"mrr": 1}])["mrr"] == 0.5
    assert aggregate([{}])["exact"] is None
